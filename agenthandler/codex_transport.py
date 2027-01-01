"""One ``codex app-server`` process per Codex turn, so a running turn can be steered and ask for approvals.

The protocol is line-delimited JSON-RPC over stdio (see ``codex app-server generate-json-schema``).
Only the thread that calls :meth:`CodexTransport.run` touches the pipes. ``steer``, ``decide`` and
``interrupt`` are safe to call from the UI thread: they queue bytes or send a signal and never block.
"""

import itertools
import json
import os
import secrets
import select
import signal
import subprocess
import threading
import time

from . import providers


APP_SERVER_COMMAND = ["codex", "app-server"]
SANDBOX_MODES = {"read": "read-only", "project": "workspace-write", "full": "danger-full-access"}
COMMAND_APPROVAL = "item/commandExecution/requestApproval"
FILE_APPROVAL = "item/fileChange/requestApproval"
PERMISSIONS_APPROVAL = "item/permissions/requestApproval"
LEGACY_APPROVALS = ("execCommandApproval", "applyPatchApproval")
COMMON_KEYS = {"threadId", "turnId", "itemId", "startedAtMs", "reason"}
APPROVAL_KEYS = {
    COMMAND_APPROVAL: COMMON_KEYS | {"approvalId", "command", "cwd", "commandActions", "environmentId", "kind",
                                     "networkApprovalContext", "proposedExecpolicyAmendment",
                                     "proposedNetworkPolicyAmendments"},
    FILE_APPROVAL: COMMON_KEYS | {"grantRoot"},
    PERMISSIONS_APPROVAL: COMMON_KEYS | {"cwd", "permissions", "environmentId"},
}
DETAIL_LIMIT = 4000  # a request too long to show in full is one the user cannot judge
EXIT_GRACE = 3  # seconds to exit after stdin closes, before the process group is stopped
PATCH_LIMIT = 20000  # the same for file changes, whose patches are legitimately longer


def _value(text):
    """TEXT verbatim but safe to show: control characters escaped, every line indented under its label."""
    safe = "".join(c if c.isprintable() or c == "\n" else repr(c)[1:-1] for c in str(text))
    return "    " + safe.replace("\n", "\n    ")


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing detail")
    return value


def _only(mapping, *keys):
    if not isinstance(mapping, dict) or any(v is not None and k not in keys for k, v in mapping.items()):
        raise ValueError("unknown detail")
    return mapping


def _file_scope(entry):
    _only(entry, "access", "path")
    path = entry["path"]
    kind = path.get("type") if isinstance(path, dict) else None
    if kind == "path":
        target = _text(_only(path, "type", "path")["path"])
    elif kind == "glob_pattern":
        target = "files matching " + _text(_only(path, "type", "pattern")["pattern"])
    elif kind == "special":
        special = _only(_only(path, "type", "value")["value"], "kind", "subpath")
        names = {"root": "the whole filesystem", "minimal": "minimal system files",
                 "project_roots": "the project roots", "tmpdir": "$TMPDIR", "slash_tmp": "/tmp"}
        target = names[special["kind"]] + (f", subfolder {special['subpath']}" if special.get("subpath") else "")
    else:
        raise ValueError("unknown path type")
    return f"{_text(entry['access'])} {target}"


def describe_approval(method, params, changes, cwd):
    """Everything an "allow" would grant, as text; None when any of it is missing or not understood."""
    try:
        _only(params, *APPROVAL_KEYS[method])
        lines = []
        if method == COMMAND_APPROVAL:
            if params.get("kind") not in (None, "command"):
                return None
            lines += ["Command:", _value(_text(params.get("command"))),
                      "Working directory:", _value(_text(params.get("cwd")))]
            scope = ["run this command once, beyond the sandbox limits if it needs to"]
            network = params.get("networkApprovalContext")
            if network is not None:
                _only(network, "host", "protocol")
                scope.append(f"network access: {_text(network['protocol'])} {_text(network['host'])}")
        elif method == FILE_APPROVAL:
            if not changes:
                return None
            patches = []
            for change in changes:
                _only(change, "path", "kind", "diff")
                kind = _only(change["kind"], "type", "move_path")
                if kind["type"] not in ("add", "delete", "update"):
                    return None
                moved = kind.get("move_path")
                diff = change.get("diff")
                if not isinstance(diff, str) or (not diff and kind["type"] == "update" and not moved):
                    return None
                patches += [f"{kind['type']} {_text(change['path'])}" + (f" -> {_text(moved)}" if moved else ""),
                            _value(diff)]
            lines += ["Changes:", _value("\n".join(patches)), "Working directory:", _value(cwd)]
            scope = ["apply these file changes"]
            if params.get("grantRoot") is not None:
                scope.append(f"AND write anywhere under {_text(params['grantRoot'])} for the rest of the session")
        else:
            permissions = _only(params.get("permissions"), "network", "fileSystem")
            scope = []
            if permissions.get("network") is not None:
                if _only(permissions["network"], "enabled").get("enabled") is True:
                    scope.append("network access")
            if permissions.get("fileSystem") is not None:
                files = _only(permissions["fileSystem"], "read", "write", "entries", "globScanMaxDepth")
                for access in ("read", "write"):
                    scope += [f"{access} {_text(path)}" for path in files.get(access) or []]
                scope += [_file_scope(entry) for entry in files.get("entries") or []]
            if not scope:
                return None
            scope.append("for the rest of this turn")
            lines += ["Working directory:", _value(_text(params.get("cwd")))]
        if params.get("environmentId") is not None:
            lines += ["Environment:", _value(params["environmentId"])]
        lines += ["Requested scope:", _value("\n".join(scope))]
        if params.get("reason"):
            lines += ["Reason given by Codex:", _value(params["reason"])]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    text = "\n".join(lines)
    return text if len(text) <= (PATCH_LIMIT if method == FILE_APPROVAL else DETAIL_LIMIT) else None


def _answer(method, params, allow):
    if method == PERMISSIONS_APPROVAL:
        return {"permissions": params["permissions"] if allow else {}, "scope": "turn"}
    if method in LEGACY_APPROVALS:
        return {"decision": "approved" if allow else "denied"}
    return {"decision": "accept" if allow else "decline"}


class CodexTransport:
    def __init__(self, emit, stop, prompt, cwd, model="", session="", access="project", images=(), ask=False, attended=False,
                 admit=None):
        self.emit = emit  # emit(kind, value) into the workspace's incoming queue
        self.stop = stop
        self.prompt, self.cwd, self.model, self.session = prompt, str(cwd), model, session or ""
        self.access, self.images = access, tuple(images)
        # read-only stays read-only and full never asks. An unattended turn's requests are declined at once,
        # so waiting workers cannot fill every executor slot.
        self.attended = attended
        self.admit = admit  # admit(send) calls send unless the turn was refused, else returns why
        self.approval_policy = "on-request" if ask and access == "project" else "never"
        self.process = self.thread_id = self.turn_id = None
        self.resolved = ""  # the model Codex says the thread runs
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self._out = bytearray()  # bytes waiting for the app-server's stdin
        self._in = b""
        self._approvals = {}  # our id -> (wire id, method, params)
        self._steers = {}  # unanswered turn/steer id -> where its bytes start in the stdin stream
        self._queued = self._written = 0  # stdin bytes
        self._changes = {}  # item id -> proposed file changes, which approval requests do not repeat
        self._deltas = {}
        self._diagnostics = []
        self._done = self._interrupted = self._signalled = self._failed = False

    # -- wire ----------------------------------------------------------------------

    def spawn(self):
        """Start the app-server; None if the turn was interrupted while it waited to start."""
        with self._lock:
            if self._interrupted:
                return None
            self.process = subprocess.Popen(
                APP_SERVER_COMMAND, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        return self.process

    def _send(self, message):
        with self._lock:
            line = (json.dumps(message, separators=(",", ":")) + "\n").encode()
            self._out += line
            self._queued += len(line)

    def _request(self, method, params):
        request_id = next(self._ids)
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        return request_id

    def _flush(self):
        with self._lock:
            if not self._out or self.process.stdin.closed:
                return
            try:
                sent = os.write(self.process.stdin.fileno(), self._out)
                del self._out[:sent]
                self._written += sent
            except BlockingIOError:
                pass
            except OSError:  # it stopped listening: end it, and the read side reports the exit
                self._out.clear()
                self._signal(signal.SIGTERM)

    def _read(self, deadline=None):
        """The next JSON message; also drains queued writes while waiting."""
        stdout = self.process.stdout.fileno()
        while True:
            line, newline, rest = self._in.partition(b"\n")
            if newline:
                self._in = rest
                text = line.decode("utf-8", errors="replace").strip()
                try:
                    message = json.loads(text)
                except ValueError:
                    if text:
                        self._diagnostics = [*self._diagnostics, text[:400]][-6:]
                    continue
                if isinstance(message, dict):
                    return message
                continue
            if self.stop.is_set():
                raise InterruptedError
            if deadline and time.monotonic() > deadline:
                raise TimeoutError
            self._flush()
            writers = [self.process.stdin.fileno()] if self._out else []
            readable, _, _ = select.select([stdout], writers, [], 0.1)
            if readable:
                chunk = os.read(stdout, 65536)
                if not chunk:
                    raise EOFError
                self._in += chunk
            elif self.process.poll() is not None:  # a descendant may still hold the pipe open
                raise EOFError

    def _call(self, method, params):
        return self._await(method, self._request(method, params))

    def _await(self, method, request_id):
        while True:
            message = self._read()
            if "method" not in message and message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {(message['error'] or {}).get('message') or message['error']}")
                return message.get("result") or {}
            self._handle(message)

    # -- the turn ------------------------------------------------------------------

    def run(self):
        """Run one turn to its end. Failures become "error" events."""
        try:
            self._call("initialize", {"clientInfo": {"name": "agenthandler", "title": "AgentHandler",
                                                     "version": "1"}})
            self._send({"jsonrpc": "2.0", "method": "initialized"})
            params = {"cwd": self.cwd, "approvalPolicy": self.approval_policy,
                      "sandbox": SANDBOX_MODES.get(self.access, "workspace-write")}
            if self.model:
                params["model"] = self.model
            if self.access == "project":
                params["config"] = {"sandbox_workspace_write": {"network_access": True}}
            if self.session:
                result = self._call("thread/resume", {**params, "threadId": self.session, "excludeTurns": True})
            else:
                result = self._call("thread/start", params)
            self.thread_id = result["thread"]["id"]
            self.resolved = str(result.get("model") or "")
            self.emit("session", self.thread_id)
            turn = {"threadId": self.thread_id, "input": [
                *({"type": "localImage", "path": str(path)} for path in self.images),
                {"type": "text", "text": self.prompt}]}
            if self.model:
                turn["model"] = self.model
            sent = []

            def send():
                sent.append(self._request("turn/start", turn))
                self._flush()

            if self.admit:
                if reason := self.admit(send):
                    self._error(reason)
                    return
            else:
                send()
            turn = self._await("turn/start", sent[0])["turn"]
            self.turn_id = self.turn_id or turn["id"]
            while not self._done:
                self._handle(self._read())
        except InterruptedError:
            pass
        except EOFError:
            if self._interrupted:
                self._error("Turn interrupted.")
            elif not self.stop.is_set():
                try:
                    status = self.process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    status = "unknown"
                detail = "\n".join(self._diagnostics)
                self._error(providers.hint(detail) if detail else f"codex exited with status {status}")
        except (RuntimeError, OSError) as error:
            self._error(providers.hint(str(error)))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            self._error(f"Invalid codex app-server response: {error!r}")
        finally:
            self._close()

    def _error(self, message):
        self._failed = True
        self.emit("error", message)

    def _handle(self, message):
        method, request_id = message.get("method"), message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if method is None:
            with self._lock:
                if self._steers.pop(request_id, None) is None:
                    return
            error = message.get("error")
            self.emit("steer", (request_id, str((error or {}).get("message") or error) if error else None))
        elif request_id is not None:
            self._server_request(method, request_id, params)
        else:
            self._notification(method, params)

    def _server_request(self, method, wire_id, params):
        if method not in APPROVAL_KEYS and method not in LEGACY_APPROVALS:
            self._send({"jsonrpc": "2.0", "id": wire_id,
                        "error": {"code": -32601, "message": f"Unsupported server request: {method}"}})
            return
        current = (not self._interrupted and self.approval_policy != "never"
                   and params.get("threadId") == self.thread_id and params.get("turnId") == self.turn_id)
        details = None
        if current and method in APPROVAL_KEYS:
            details = describe_approval(method, params, self._changes.get(params.get("itemId")), self.cwd)
        if details is None:
            self._send({"jsonrpc": "2.0", "id": wire_id, "result": _answer(method, params, False)})
            self.emit("activity", "Denied a Codex approval request: its details were missing, "
                                  "not understood or not for this turn.")
            return
        if not self.attended:
            self._send({"jsonrpc": "2.0", "id": wire_id, "result": _answer(method, params, False)})
            self.emit("notice", "Denied automatically: delegated turns cannot wait for approval. "
                                f"Codex asked:\n\n{details}")
            return
        with self._lock:
            # Random, so an "allow" left over from before a restart cannot match a new request.
            approval_id = secrets.token_hex(4)
            self._approvals[approval_id] = (wire_id, method, params)
        self.emit("approval", (approval_id, details))

    def _notification(self, method, params):
        if params.get("threadId") not in (None, self.thread_id):
            return
        turn = params.get("turn") if isinstance(params.get("turn"), dict) else {}
        if method == "turn/started":
            self.turn_id = self.turn_id or turn.get("id")
            return
        turn_id = params.get("turnId") or turn.get("id")
        if self.turn_id and turn_id and turn_id != self.turn_id:
            return  # another turn's news
        item = params.get("item") if isinstance(params.get("item"), dict) else {}
        if method == "turn/completed":
            self._complete(turn)
        elif method == "item/agentMessage/delta":
            item_id = params.get("itemId")
            self._deltas[item_id] = self._deltas.get(item_id, "") + str(params.get("delta") or "")
        elif method == "item/fileChange/patchUpdated":
            self._changes[params.get("itemId")] = params.get("changes")
        elif method in ("item/started", "item/completed"):
            self._item(item, method == "item/completed")
        elif method == "error":
            error = params.get("error") or {}
            message = str(error.get("message") or "Codex reported an error")
            if params.get("willRetry"):  # the protocol has no delay field; timing is only in its text
                details = error.get("additionalDetails")
                self.emit("activity", f"Codex retrying: {message}" + (f" ({details})" if details else ""))
            else:
                self._error(providers.hint(message))
        elif method == "serverRequest/resolved":
            with self._lock:
                gone = [key for key, value in self._approvals.items() if value[0] == params.get("requestId")]
                for key in gone:
                    del self._approvals[key]
            for key in gone:
                self.emit("approval", (key, None))

    def _item(self, item, completed):
        kind = item.get("type")
        if kind == "fileChange":
            self._changes[item.get("id")] = item.get("changes")
            if completed:
                self.emit("activity", "file change")
        elif kind == "commandExecution":
            command = providers.shell_command(item.get("command") or "")
            for index, (label, brief, background) in enumerate(providers.cli_launches(command)):
                call_id = item.get("id") if index == 0 else f"{item.get('id')}#{index}"
                self.emit(*providers.child(call_id, label, brief))
                if completed and not background:
                    failed = item.get("exitCode") not in (None, 0) or item.get("status") == "failed"
                    self.emit(*providers.child(call_id, status="error" if failed else "ok",
                                               result=item.get("aggregatedOutput")))
            if completed:
                self.emit("activity", providers.tool_line("shell", {"command": command}))
        elif kind == "mcpToolCall" and completed:
            self.emit("activity", "mcp tool call")
        elif kind == "collabAgentToolCall" and item.get("tool") in ("spawn_agent", "spawnAgent"):
            self.emit(*providers.child(item.get("id"), "Codex sub-agent", item.get("prompt")))
            if completed and item.get("status") == "failed":
                self.emit(*providers.child(item.get("id"), status="error"))
        elif kind == "agentMessage" and completed:
            buffered = self._deltas.pop(item.get("id"), "")
            if text := item.get("text") or buffered:
                self.emit("text", text)

    def _complete(self, turn):
        with self._lock:
            self._done = True
        if turn.get("status") == "interrupted":
            self._error("Turn interrupted.")
        elif error := turn.get("error"):
            self._error(providers.hint(str(error.get("message") or "Codex turn failed")))
        elif turn.get("status") == "failed" and not self._failed:
            self._error("Codex turn failed")

    # -- called from the UI thread -------------------------------------------------

    def steer(self, message):
        """Queue a follow-up for the running turn; its request id, or None if no turn can take it."""
        with self._lock:
            if self._done or self._interrupted or not self.turn_id:
                return None
            start = self._queued
            request_id = self._request("turn/steer", {
                "threadId": self.thread_id, "expectedTurnId": self.turn_id,
                "input": [{"type": "text", "text": message}]})
            self._steers[request_id] = start
        return request_id

    def decide(self, approval_id, allow):
        """Answer one pending approval; False when it is no longer pending."""
        with self._lock:
            if self._done or self._interrupted or approval_id not in self._approvals:
                return False
            wire_id, method, params = self._approvals.pop(approval_id)
            self._send({"jsonrpc": "2.0", "id": wire_id, "result": _answer(method, params, allow)})
        return True

    def interrupt(self):
        """Ask the turn to stop; a repeat request stops the process, then kills it."""
        with self._lock:
            if not self.process and not self._done:  # still waiting for an executor slot
                self._interrupted = True
                return True
            if self._done or self.process.poll() is not None:
                return False
            if self._interrupted or not self.turn_id:
                self._interrupted = True
                self._signal(signal.SIGKILL if self._signalled else signal.SIGTERM)
                self._signalled = True
                return True
            self._interrupted = True
            for wire_id, method, params in self._approvals.values():
                self._send({"jsonrpc": "2.0", "id": wire_id, "result": _answer(method, params, False)})
            self._approvals.clear()
            self._request("turn/interrupt", {"threadId": self.thread_id, "turnId": self.turn_id})
        return True

    # -- end -----------------------------------------------------------------------

    def _signal(self, number):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, number)
            except OSError:
                pass

    def _close(self):
        with self._lock:
            self._done = True
        for text in self._deltas.values():  # streamed words whose item never completed
            self.emit("text", text)
        self._deltas.clear()
        process = self.process
        # Codex may have taken a follow-up whose answer is still on the way: wait for it.
        deadline = time.monotonic() + EXIT_GRACE
        try:
            while self._steers:
                message = self._read(deadline)
                if "method" not in message:
                    self._handle(message)
        except (EOFError, OSError):  # includes the deadline and an app shutdown
            pass
        for request_id, start in list(self._steers.items()):
            if self._written <= start:  # not one byte left us, so sending it again is safe
                self.emit("steer", (request_id, "it was never sent"))
        process.stdin.close()
        # Let it exit on its own: signalling the group would also stop jobs the agent left running.
        deadline = time.monotonic() + (0 if self.stop.is_set() else EXIT_GRACE)
        while process.poll() is None and time.monotonic() < deadline:
            if select.select([process.stdout], [], [], 0.05)[0]:
                os.read(process.stdout.fileno(), 65536)
        for number in (signal.SIGTERM, signal.SIGKILL):
            if process.poll() is None:
                self._signal(number)
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        process.stdout.close()
