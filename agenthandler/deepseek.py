"""Standalone DeepSeek API agent: prints Claude-shaped JSON lines for AgentHandler.

Run by AgentHandler as: python -I -u deepseek.py [--model ID] [--session ID]
[--access read|project|full], prompt on stdin, cwd = the agent's directory.
"""

import argparse
import http.client
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from functools import partial
from pathlib import Path

MAX_CALLS = 100
MAX_OUTPUT = 30000
DEFAULT_MODEL = "deepseek-v4-pro"

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = (os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
CWD = Path.cwd()
ROOT = CWD.resolve()
RUNNING = None  # the bash subprocess, so a SIGTERM can reap it
BWRAP_PROBE = None  # (usable, detail) of the Bubblewrap probe, cached for the process
BWRAP_NOTED = False  # whether the "shell is not sandboxed" note was already shown

MODEL = DEFAULT_MODEL
ACCESS = "project"
SESSION = None


def emit(event):
    print(json.dumps(event), flush=True)


def fail(message):
    emit({"type": "error", "error": message})
    sys.exit(1)


def state_dir():
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    directory = base / "agenthandler" / "deepseek"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


STATE_DIR = state_dir()


def truncate(text):
    text = str(text)
    if len(text) <= MAX_OUTPUT:
        return text
    cut = len(text) - MAX_OUTPUT
    return text[: MAX_OUTPUT // 2] + f"\n... [{cut} characters cut] ...\n" + text[-(MAX_OUTPUT // 2):]


def resolve(path):
    path = Path(str(path))
    return path if path.is_absolute() else CWD / path


def display(path):
    try:
        return os.path.relpath(path, CWD)
    except ValueError:
        return str(path)


def ensure_inside(path, action="write"):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"refusing to {action} outside the project: {path}")
    return resolved


def check_read_path(path):
    """Keep read tools inside the project in read and project modes; full mode is free."""
    if ACCESS == "full":
        return Path(path)
    return ensure_inside(path, "read")


def read_file(args):
    path = check_read_path(resolve(args.get("path", "")))
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return f"cannot read {display(path)}: {error}", True
    lines = text.splitlines()
    try:
        offset = max(1, int(args.get("offset") or 1))
        limit = min(max(1, int(args.get("limit") or 2000)), 2000)
    except (ValueError, TypeError):
        return "offset and limit must be integers", True
    numbered = "\n".join(f"{offset + i:6d}\t{line}" for i, line in enumerate(lines[offset - 1: offset - 1 + limit]))
    return numbered or "(empty file)", False


def write_file(args):
    path = resolve(args.get("path", ""))
    if ACCESS == "project":
        path = ensure_inside(path)
    content = args.get("content", "")
    if not isinstance(content, str):
        content = str(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(content)
    except OSError as error:
        return f"cannot write {display(path)}: {error}", True
    return f"wrote {len(content)} characters to {display(path)}", False


def edit_file(args):
    path = resolve(args.get("path", ""))
    if ACCESS == "project":
        path = ensure_inside(path)
    old = args.get("old_string", "")
    new = args.get("new_string", "")
    try:
        text = path.read_text()
    except OSError as error:
        return f"cannot read {display(path)}: {error}", True
    count = text.count(old)
    if count == 0:
        return f"old_string not found in {display(path)}", True
    if count > 1 and not args.get("replace_all"):
        return f"old_string appears {count} times in {display(path)}; set replace_all to replace them all", True
    text = text.replace(old, new) if args.get("replace_all") else text.replace(old, new, 1)
    try:
        path.write_text(text)
    except OSError as error:
        return f"cannot write {display(path)}: {error}", True
    return f"edited {display(path)}", False


def glob_tool(args):
    pattern = args.get("pattern", "")
    check_read_path(resolve(pattern))
    entries = []
    for path in sorted(CWD.glob(pattern)):
        check_read_path(path)
        relative = path.relative_to(CWD)
        if ".git" in relative.parts:
            continue
        entries.append(str(relative))
        if len(entries) >= 500:
            break
    return "\n".join(entries) or "(no matches)", False


def grep_tool(args):
    pattern = args.get("pattern")
    if not pattern:
        return "grep needs a pattern", True
    try:
        regex = re.compile(pattern)
    except re.error as error:
        return f"invalid regex: {error}", True
    root = check_read_path(resolve(args.get("path")) if args.get("path") else CWD)
    if not root.is_dir():
        return f"{display(root)} is not a directory", True
    file_glob = args.get("glob")
    matches = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name != ".git"]
        for filename in sorted(filenames):
            if len(matches) >= 200:
                break
            if file_glob and not Path(filename).match(file_glob):
                continue
            path = Path(dirpath) / filename
            try:
                check_read_path(path)  # a symlink inside the project may point outside it
            except ValueError:
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\0" in raw:
                continue  # skip binary files
            for lineno, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{display(path)}:{lineno}: {line}")
                    if len(matches) >= 200:
                        break
    return "\n".join(matches) or "(no matches)", False


def bwrap_probe():
    """Whether Bubblewrap can sandbox bash, probed once per process: (usable, detail).

    detail is the bwrap path when usable, else why the shell cannot be sandboxed.
    """
    global BWRAP_PROBE
    if BWRAP_PROBE is None:
        path = shutil.which("bwrap")
        if not path:
            BWRAP_PROBE = (False, "bwrap not installed")
        else:
            try:
                done = subprocess.run([path, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                                       "--die-with-parent", "--", "true"], stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=10)
                if done.returncode == 0:
                    BWRAP_PROBE = (True, path)
                else:
                    lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
                    reason = lines[0] if lines else f"exit code {done.returncode}"
                    BWRAP_PROBE = (False, f"bwrap unusable: {reason}")
            except (OSError, subprocess.SubprocessError) as error:
                BWRAP_PROBE = (False, f"bwrap unusable: {error}")
    return BWRAP_PROBE


GIT_REF_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _plain_file(path):
    """An existing regular file that is not itself a symlink."""
    return not path.is_symlink() and path.is_file()


def _real_dir(path):
    """An existing directory that is not itself a symlink."""
    return not path.is_symlink() and path.is_dir()


def _dir_chain(root, *parts):
    """ROOT/PARTS when every component is a real directory (no symlinks), else None."""
    current = root
    for part in parts:
        current = current / part
        if not _real_dir(current):
            return None
    return current


def git_metadata_dirs(project):
    """Minimal Git metadata for a verified linked worktree, else ``[]``.

    A linked worktree's ``.git`` file points at ``<repo>/.git/worktrees/<name>``.
    That pointer is trusted only when Git itself wrote the reciprocal registration:
    ``worktrees/<name>/gitdir`` must name this project's ``.git`` file, the
    metadata must belong to a normal working repository (``<repo>/.git`` whose
    parent is the main checkout, never a bare or unrelated store), and the
    checked-out branch must match the registered AgentHandler worktree path.
    Directory shape alone grants
    nothing; anything missing, mismatched or ambiguous fails closed with ``[]``.

    Committing on that branch needs: the worktree's own
    gitdir (index, HEAD, per-worktree logs), the shared object store, and the
    branch's exact loose ref and reflog files. The shared config, hooks, main
    HEAD, other refs and the main checkout stay read-only.
    """
    try:
        project = Path(project).resolve()
    except OSError:
        return []
    pointer = project / ".git"
    if not _plain_file(pointer):
        return []  # a normal repository directory, or a symlinked pointer
    try:
        lines = pointer.read_text(errors="replace").strip().splitlines()
    except OSError:
        return []
    if len(lines) != 1 or not lines[0].startswith("gitdir:"):
        return []
    raw = lines[0].partition(":")[2].strip()
    listed = Path(raw)
    if not raw or not listed.is_absolute() or listed.is_symlink():
        return []  # Git records the absolute metadata path for a linked worktree
    if listed.parent.name != "worktrees" or listed.parent.parent.name != ".git":
        return []
    try:
        gitdir = listed.resolve()
        common = listed.parent.parent.resolve()
    except OSError:
        return []
    if gitdir.name in ("", ".", "..") or gitdir.parent != common / "worktrees":
        return []
    if not (_real_dir(common) and _dir_chain(common, "worktrees") and _real_dir(gitdir)):
        return []
    # The metadata must belong to a normal working repository that is not inside
    # the project (and does not contain it): the main checkout is common.parent.
    main = common.parent
    if (common.is_relative_to(project) or project.is_relative_to(common)
            or main.is_relative_to(project) or main == project):
        return []
    if not (_real_dir(main) and _dir_chain(main, ".git")):
        return []
    try:
        if (main / ".git").resolve() != common:
            return []  # a bare or unrelated metadata store
    except OSError:
        return []
    # Reciprocal registration: Git records the worktree's .git path back in the gitdir.
    backlink = gitdir / "gitdir"
    if not _plain_file(backlink):
        return []  # no registration: nothing vouches for this worktree
    try:
        registered = Path(backlink.read_text(errors="replace").strip())
    except OSError:
        return []
    if not registered.is_absolute() or registered.name != ".git":
        return []
    try:
        if registered.parent.resolve() != project:
            return []  # registered to a different worktree
    except OSError:
        return []
    commondir = gitdir / "commondir"
    if not _plain_file(commondir):
        return []
    try:
        pointer_common = Path(commondir.read_text(errors="replace").strip())
    except OSError:
        return []
    if not pointer_common.is_absolute():
        pointer_common = gitdir / pointer_common
    try:
        if pointer_common.resolve() != common:
            return []  # commondir does not lead back to this repository
    except OSError:
        return []
    # Git's registration records a path, not a branch. Workspace.make_worktree
    # maps <repo>-wt-<name> to ah/<name>. Never infer authority from HEAD.
    prefix = main.name + "-wt-"
    if not project.is_relative_to(main.parent):
        return []
    relative = project.relative_to(main.parent).as_posix()
    if not relative.startswith(prefix):
        return []
    parts = ["ah", *relative[len(prefix):].split("/")]
    if not all(GIT_REF_PART.fullmatch(part) and ".." not in part for part in parts):
        return []
    head = gitdir / "HEAD"
    try:
        if not _plain_file(head) or head.read_bytes() != ("ref: refs/heads/" + "/".join(parts) + "\n").encode():
            return []
    except OSError:
        return []
    refs = _dir_chain(common, "refs", "heads", *parts[:-1])
    objects = _dir_chain(common, "objects")
    logs = _dir_chain(common, "logs", "refs", "heads", *parts[:-1])
    if refs is None or objects is None or logs is None:
        return []
    ref, log = refs / parts[-1], logs / parts[-1]
    try:
        if any(not _plain_file(path) or path.stat().st_nlink != 1 for path in (ref, log)):
            return []
        if not re.fullmatch(rb"(?:[a-f0-9]{40}|[a-f0-9]{64})\n", ref.read_bytes()):
            return []  # never follow a symbolic ref to another branch
    except OSError:
        return []
    return [gitdir, objects, ref, log]


def shell_argv(cmd, access, project, cwd):
    """The bash argv for a command; project mode uses Bubblewrap when it works."""
    if access != "project" or not bwrap_probe()[0]:
        return ["/bin/bash", "-c", cmd]
    argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--bind", str(project), str(project)]
    try:
        root = Path(project).resolve()
    except OSError:
        root = None
    cache = str(Path.home() / ".cache")
    tail = ["--bind-try", cache, cache, "--die-with-parent", "--chdir", str(cwd),
            "bash", "-c", cmd]
    metadata = git_metadata_dirs(project)
    if not metadata or root is None or any(path.is_relative_to(root) for path in metadata):
        return argv + tail
    gitdir, objects, ref, log = metadata
    if not (_real_dir(gitdir) and _real_dir(objects) and _plain_file(ref) and _plain_file(log)):
        return argv + tail
    # /tmp is masked above. Restore the read-only repository metadata for
    # temporary checkouts before mounting the two writable host paths.
    common = objects.parent
    if common.is_relative_to("/tmp"):
        argv += ["--ro-bind", str(common), str(common)]
    for path in (gitdir, objects):
        argv += ["--bind", str(path), str(path)]

    # Both the loose ref and its log are private. Git publishes a single
    # compare-and-swap update, generating the shared reflog under its ref lock.
    publish = r"""
import os, re, stat, subprocess, sys, tempfile
from pathlib import Path

gitdir, ref, log = map(Path, sys.argv[1:4])
argv = sys.argv[4:]
common = gitdir.parent.parent
branch = str(ref.relative_to(common))

def read_file(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            sys.exit('Expected regular Git metadata')
        if limit < 0:
            stream.seek(max(0, os.fstat(fd).st_size + limit))
            limit = -limit
        return stream.read(limit)

def read_oid(path):
    value = read_file(path, 66)
    if not re.fullmatch(rb'(?:[a-f0-9]{40}|[a-f0-9]{64})\n', value):
        sys.exit('Invalid Git ref')
    return value

def check_head():
    expected = ('ref: ' + branch + '\n').encode()
    if read_file(gitdir / 'HEAD', len(expected) + 1) != expected:
        sys.exit('Worktree HEAD changed')

with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    check_head()
    old = read_oid(ref)
    mounts = []
    for path, directory in ((ref, 'refs'), (log, 'logs')):
        private = Path(tmp) / directory
        private.mkdir()
        (private / path.name).write_bytes(old if path == ref else path.read_bytes())
        mounts += ['--bind', str(private), str(path.parent)]
        for sibling in path.parent.iterdir():
            if sibling == path or sibling.is_symlink() or sibling.name.endswith('.lock'):
                continue
            if sibling.is_file() or sibling.is_dir():
                mounts += ['--ro-bind', str(sibling), str(sibling)]
    status = subprocess.call(argv[:-3] + mounts + argv[-3:])
    check_head()
    new = read_oid(Path(tmp) / 'refs' / ref.name)
    if new != old:
        # Only take the subject from the private log. Never replay untrusted
        # records, identities, or ref names into the shared repository.
        last = read_file(Path(tmp) / 'logs' / log.name, -4096).rstrip(b'\n').split(b'\n')[-1]
        message = last.partition(b'\t')[2] if last.startswith(old.strip() + b' ' + new.strip() + b' ') else b''
        subprocess.run(['git', '--git-dir=' + str(common), '-c', 'core.hooksPath=/dev/null',
                        'update-ref', '--no-deref', '-m', message or 'AgentHandler publication',
                        branch, new.strip(), old.strip()], cwd=common.parent, check=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')})
    sys.exit(status)
"""
    return [sys.executable, "-I", "-S", "-c", publish, str(gitdir), str(ref), str(log), *argv, *tail]


def bash_tool(args):
    command = args.get("command", "")
    if not isinstance(command, str):
        command = str(command)
    try:
        timeout = min(max(int(args.get("timeout") or 120), 1), 600)
    except (ValueError, TypeError):
        timeout = 120
    global RUNNING, BWRAP_NOTED
    note = ""
    if ACCESS == "project":
        usable, detail = bwrap_probe()
        if not usable and not BWRAP_NOTED:
            BWRAP_NOTED = True
            note = f"note: {detail}; shell is not sandboxed\n"
    argv = shell_argv(command, ACCESS, ROOT, CWD)
    process = subprocess.Popen(argv, cwd=CWD, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    RUNNING = process
    try:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = process.communicate()
            text = output.decode("utf-8", "replace")
            return note + f"{text}\ncommand timed out after {timeout}s and was killed", True
        text = output.decode("utf-8", "replace")
        return note + f"{text}\nexit code {process.returncode}", process.returncode != 0
    finally:
        RUNNING = None


def on_sigterm(signum, frame):
    process = RUNNING
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    sys.exit(143)


signal.signal(signal.SIGTERM, on_sigterm)


def schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


READ_TOOLS = [
    schema("read_file", "Read a text file with line numbers",
           {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"]),
    schema("glob", "List files and folders matching a glob pattern", {"pattern": {"type": "string"}}, ["pattern"]),
    schema("grep", "Search file contents with a regular expression",
           {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"]),
]
ALL_TOOLS = READ_TOOLS + [
    schema("write_file", "Create or overwrite a file",
           {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    schema("edit_file", "Replace text in a file",
           {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
            "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]),
    schema("bash", "Run a shell command",
           {"command": {"type": "string"}, "timeout": {"type": "integer"}}, ["command"]),
]

TOOLS_BY_NAME = {"read_file": read_file, "write_file": write_file, "edit_file": edit_file,
                 "glob": glob_tool, "grep": grep_tool, "bash": bash_tool}


def run_tool(name, args):
    function = TOOLS_BY_NAME.get(name)
    if function is None or ACCESS == "read" and name not in ("read_file", "glob", "grep"):  # not offered
        return f"unknown tool {name}", True
    try:
        return function(args)
    except Exception as error:
        return f"{name} failed: {error}", True


def parse_arguments(text):
    if not text.strip():
        return {}, None
    try:
        args = json.loads(text)
    except ValueError:
        return None, f"invalid JSON arguments: {text[:500]}"
    return (args if isinstance(args, dict) else {}), None


def _create_api_connection(address, timeout, source_address):
    sock = socket.create_connection(address, timeout=3, source_address=source_address)
    try:
        # Restore the request timeout before proxy negotiation, TLS, and response reads.
        sock.settimeout(timeout)
    except OSError:
        sock.close()
        raise
    return sock


def _api_connection(connection_class, host, **kwargs):
    connection = connection_class(host, **kwargs)
    # http.client uses this per-connection hook for the initial TCP dial.
    connection._create_connection = _create_api_connection
    return connection


class _APIHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        return self.do_open(partial(_api_connection, http.client.HTTPConnection), request)


class _APIHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(partial(_api_connection, http.client.HTTPSConnection), request,
                            context=self._context)


def _open_api_request(request):
    opener = urllib.request.build_opener(_APIHTTPHandler(), _APIHTTPSHandler())
    return opener.open(request, timeout=300)


class InterruptedTurn(Exception):
    """The DeepSeek stream ended early, was truncated, or lacked a terminal finish indication."""


USAGE_FIELDS = ("prompt_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
                "completion_tokens")


def call_api(messages, tools):
    request_id = uuid.uuid4().hex
    payload = json.dumps({"model": MODEL, "messages": messages, "tools": tools,
                          "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    request = urllib.request.Request(BASE_URL + "/chat/completions", data=payload, method="POST",
                                     headers={"Authorization": "Bearer " + KEY,
                                              "Content-Type": "application/json"})
    outcome, complete, finish_reason, terminal, interrupted = "error", False, None, False, ""
    with _open_api_request(request) as response:
        text_parts, reasoning_parts, tool_calls, prompt_tokens = [], [], {}, None
        usage_fields = None
        usage_emitted = False
        emitted = set()
        pending = []

        def flush_text():
            if pending:
                text = "".join(pending)
                pending.clear()
                emit({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}})

        def emit_usage_once():
            nonlocal usage_emitted
            if usage_emitted or not usage_fields:
                return
            usage_emitted = True
            captured = {key: usage_fields.get(key) for key in USAGE_FIELDS}
            captured.update({key: value for key, value in usage_fields.items() if key not in captured})
            reasoning_tokens = usage_fields.get("reasoning_tokens")
            details = usage_fields.get("completion_tokens_details")
            if reasoning_tokens is None and isinstance(details, dict):
                reasoning_tokens = details.get("reasoning_tokens")
            captured["reasoning_tokens"] = reasoning_tokens
            # usage_complete says every expected token metric was reported; complete says the stream finished.
            usage_complete = all(usage_fields.get(key) is not None for key in USAGE_FIELDS)
            event = {"type": "usage", "request_id": request_id, "model": MODEL,
                     "outcome": outcome, "complete": complete,
                     "usage_complete": usage_complete, "usage": captured}
            if finish_reason is not None:
                event["finish_reason"] = finish_reason
            if SESSION:
                event["session_id"] = SESSION
            emit(event)

        def emit_tool(index):
            slot = tool_calls[index]
            if index in emitted or not slot["name"] or not slot["id"]:
                return
            # Another index can arrive mid-object. Every offered tool
            # requires arguments, so an empty buffer is never a call.
            try:
                args = json.loads(slot["arguments"])
            except ValueError:
                return
            if not isinstance(args, dict) or (slot["name"] == "bash" and "command" not in args):
                return
            emitted.add(index)
            emit({"type": "assistant", "message": {"content": [{
                "type": "tool_use", "id": slot["id"], "name": slot["name"], "input": args}]}})

        try:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    terminal = True
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if usage_fields is None:
                        usage_fields = {}
                    usage_fields.update(usage)
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = usage["prompt_tokens"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                choice_finish = choice.get("finish_reason")
                if choice_finish is not None:
                    finish_reason = choice_finish
                    terminal = True
                    if choice_finish == "insufficient_system_resource":
                        interrupted = ("DeepSeek API: the model stopped early (insufficient system resource); "
                                       "the turn was interrupted. Retry the message.")
                    elif choice_finish == "length":
                        interrupted = ("DeepSeek API: the reply was truncated at the output token limit "
                                       "(finish_reason=length); the turn was interrupted and partial output "
                                       "was not saved. Retry the message or ask for a smaller result.")
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    text = delta["content"]
                    text_parts.append(text)
                    pending.append(text)
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                for call in delta.get("tool_calls") or []:
                    flush_text()
                    index = call.get("index", 0)
                    slot = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if call.get("id"):
                        slot["id"] += call["id"]
                    function = call.get("function") or {}
                    if function.get("name"):
                        slot["name"] += function["name"]
                    if function.get("arguments"):
                        slot["arguments"] += function["arguments"]
                    emit_tool(index)
            if not interrupted and not terminal:
                interrupted = ("DeepSeek API: the stream ended prematurely without a finish indication; "
                               "the turn was interrupted. Retry the message.")
            if interrupted:
                raise InterruptedTurn(interrupted)
            outcome, complete = "complete", True
        except InterruptedTurn:
            outcome, complete = "interrupted", False
            raise
        except BaseException:
            outcome, complete = "error", False
            raise
        finally:
            try:
                flush_text()
            finally:
                emit_usage_once()
        if prompt_tokens:
            emit({"type": "assistant", "message": {"content": [], "usage": {"input_tokens": prompt_tokens}}})
    return "".join(text_parts), "".join(reasoning_parts), [tool_calls[i] for i in sorted(tool_calls)], prompt_tokens


def load_messages(session_id):
    path = STATE_DIR / f"{session_id}.json"
    if path.is_file():
        try:
            messages = json.loads(path.read_text())
            if isinstance(messages, list):
                return messages
        except (OSError, ValueError):
            pass
    return []


def save_messages(session_id, messages):
    path = STATE_DIR / f"{session_id}.json"
    tmp = STATE_DIR / f"{session_id}.json.tmp"
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(messages, stream)
    os.replace(tmp, path)


def safe_to_save(messages):
    if not messages:
        return False
    last = messages[-1]
    return not (last.get("role") == "assistant" and last.get("tool_calls"))


def describe(path):
    """The one-line or block-scalar `description:` from a SKILL.md frontmatter."""
    try:
        lines = Path(path).read_text(errors="replace")[:4000].splitlines()
    except OSError:
        return ""
    for index, line in enumerate(lines):
        if not line.startswith("description:"):
            continue
        value = line.partition(":")[2].strip()
        if value.rstrip("+-") in (">", "|"):  # YAML block scalar: join the indented lines below
            parts = []
            for following in lines[index + 1:]:
                if following.strip() and not following[0].isspace():
                    break
                if following.strip():
                    parts.append(following.strip())
            return " ".join(parts).strip("\"'")
        return value.strip("\"'")
    return ""


def native_skill_manifests():
    """SKILL.md files the Claude and Codex CLIs load by themselves; a project link exists for only one of them."""
    home = Path.home()
    roots = [home / ".claude/skills", home / ".codex/skills", home / ".agents/skills"]
    try:
        installed = json.loads((home / ".claude/plugins/installed_plugins.json").read_text()).get("plugins", {})
        enabled = json.loads((home / ".claude/settings.json").read_text()).get("enabledPlugins", {})
        roots += [Path(installs[0]["installPath"]) / "skills" for plugin, installs in installed.items()
                  if enabled.get(plugin) and installs]
    except (OSError, ValueError, AttributeError, KeyError, IndexError, TypeError):
        pass
    for root in roots:
        # .system needs Codex-only tools; synced are Claude cloud skills that need its connectors
        yield from (m for m in sorted(root.rglob("SKILL.md")) if not {".system", "synced"} & set(m.parts))


def skill_index(cwd):
    """One line per skill visible from CWD (project links, built-ins and the CLIs' own skills), or ''."""
    found = {}
    for folder in (".claude/skills", ".agents/skills"):
        for manifest in sorted(Path(cwd).glob(f"{folder}/*/SKILL.md")):
            found.setdefault(manifest.parent.name, manifest)
    for manifest in native_skill_manifests():
        found.setdefault(manifest.parent.name, manifest)  # a skill is listed once, project copy first
    return "\n".join(f"- {name}: {describe(found[name])} (file: {found[name].resolve()})"
                     for name in sorted(found))


def system_message():
    text = (f"You are a coding agent working in {CWD}. Use the tools to read, edit and run code; "
            "paths are relative to that directory. When you are done, reply with a short report.")
    if ACCESS == "read":
        text += " You have read-only access: read files and answer; do not edit files or run commands."
    index = skill_index(CWD)
    if index:
        text += (" Skills available. When a task matches a skill description, read that SKILL.md "
                 "with your file-reading tool and follow it before acting:\n" + index)
    return {"role": "system", "content": text}


class Inbox:
    """Stream-json user messages on stdin, read without blocking between model calls."""

    def __init__(self):
        self.data = b""

    def peek(self, block=False):
        while b"\n" not in self.data and (block or select.select([0], [], [], 0)[0]):
            chunk = os.read(0, 65536)
            if not chunk:
                break
            self.data += chunk
        return b"\n" in self.data

    def take(self, block=False):
        """(uuid, text) of the next complete message, or None."""
        if not self.peek(block):
            return None
        line, self.data = self.data.split(b"\n", 1)
        message = json.loads(line)
        return message.get("uuid"), "\n".join(part.get("text", "") for part in message["message"]["content"])


def main():
    global MODEL, ACCESS, SESSION
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--session")
    parser.add_argument("--access", choices=("read", "project", "full"), default="project")
    parser.add_argument("--follow-ups", action="store_true",
                        help="stdin is one JSON user message per line; more may arrive while running")
    args = parser.parse_args()
    MODEL, ACCESS, SESSION = args.model, args.access, args.session

    if not KEY:
        fail("No DeepSeek API key. Set DEEPSEEK_API_KEY or run /deepseek-key KEY in AgentHandler, "
             "or use provider opencode with model deepseek/deepseek-v4-pro.")
    if SESSION and not re.fullmatch(r"[0-9a-f]{32}", SESSION):
        fail("Invalid session id; expected 32 hex characters.")
    inbox = Inbox() if args.follow_ups else None
    prompt = inbox.take(block=True)[1] if inbox else sys.stdin.read()
    session_id = SESSION or uuid.uuid4().hex
    SESSION = session_id
    emit({"type": "system", "subtype": "init", "session_id": session_id})
    messages = load_messages(session_id)
    resumed_history = bool(messages)
    if not messages:
        messages.append(system_message())
    messages.append({"role": "user", "content": prompt})
    tools = READ_TOOLS if ACCESS == "read" else ALL_TOOLS

    try:
        for _ in range(MAX_CALLS):
            while inbox and (taken := inbox.take()):
                uid, follow_up = taken
                messages.append({"role": "user", "content": follow_up})
                # The echo confirms delivery: the next call carries it.
                emit({"type": "user", "isReplay": True, "uuid": uid, "message": {"content": []}})
            text, reasoning, calls, prompt_tokens = call_api(messages, tools)
            assistant = {"role": "assistant", "content": text}
            if reasoning:
                assistant["reasoning_content"] = reasoning
            if calls:
                assistant["tool_calls"] = [{"id": call["id"], "type": "function",
                                            "function": {"name": call["name"], "arguments": call["arguments"]}}
                                           for call in calls]
            messages.append(assistant)
            parsed = [(call, *parse_arguments(call["arguments"])) for call in calls]
            if not calls and not (inbox and inbox.peek()):
                save_messages(session_id, messages)
                return
            for call, args, arg_error in parsed:
                output, is_error = (arg_error, True) if arg_error else run_tool(call["name"], args)
                output = truncate(output)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                emit({"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": call["id"], "content": output, "is_error": is_error}]}})
            save_messages(session_id, messages)
        fail(f"Stopped after {MAX_CALLS} model calls")
    except InterruptedTurn as error:
        if safe_to_save(messages):
            save_messages(session_id, messages)
        fail(str(error))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        detail = ""
        try:
            info = json.loads(body).get("error")
            detail = info.get("message") if isinstance(info, dict) else str(info or "")
        except ValueError:
            pass
        text = f"DeepSeek API: {error.code} {detail or body[:200]}"
        legacy_recovery = ""
        if resumed_history and re.search(r"reasoning[_ ]content", f"{detail} {body}", re.IGNORECASE):
            legacy_recovery = (
                " This saved session predates reasoning_content preservation: an older AgentHandler "
                "stripped reasoning_content from its history, so DeepSeek rejected the resumed session. "
                "Start a fresh session with /clear (or /clear <agent>) and send the message again; "
                "the saved history and chat are kept.")
            text += legacy_recovery
        if error.code == 401:
            text += " Check the key (/deepseek-key KEY)."
        if not legacy_recovery and safe_to_save(messages):
            save_messages(session_id, messages)
        fail(text)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        if safe_to_save(messages):
            save_messages(session_id, messages)
        fail(f"DeepSeek API: {error}")


if __name__ == "__main__":
    main()
