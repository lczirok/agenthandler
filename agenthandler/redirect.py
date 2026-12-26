"""The coordinator redirects or stops a worker's running turn, in a normal or a supervision turn.

Delivery: Codex uses turn/steer, Claude and DeepSeek read more stream-json user messages on stdin and echo
each one back once taken. Anything else is interrupted and resumed with the original task plus the new one.
An instruction not confirmed as delivered runs as its own turn afterwards, except that one Codex may
have taken is only reported, never resent. A turn on a frontier model can be stopped, not redirected.
"""

import json
from pathlib import Path
from queue import SimpleQueue
import uuid

from . import deepseek, providers

STEER = "New instruction from the coordinator (it overrides your current task where they conflict):\n"
RESUME = ("You were interrupted to take a new instruction. Keep the work already done.\n\n"
          "Your earlier task:\n{}\n\n" + STEER + "{}")
UNCONFIRMED = ("Delivery unconfirmed: it may or may not have received this instruction, which was not resent. "
               "Check the result before sending it again: {}\n")
STOPPED = "Stopped by the coordinator before it finished. Its partial file edits are kept."
INTERRUPTED = "Interrupted for your new instruction, which runs next; no result yet."
EARLIER = "[Result from before your new instruction, which has not run yet and runs next]\n"


def _line(text, request_id):
    return json.dumps({"type": "user", "uuid": request_id,
                       "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n"


class Pipe:
    """The stdin of one Claude or DeepSeek turn, kept open for follow-ups."""

    def __init__(self, first):
        self.lines = SimpleQueue()
        self.lines.put(first)
        self.waiting = set()  # ids not yet echoed back
        self.closed = False
        self.resolved = ""  # the model the CLI says it runs

    @classmethod
    def open(cls, provider, command, stdin):
        """(command, pipe) reading follow-ups; STDIN is what the one-shot command would have been given."""
        if provider == "deepseek":
            pipe = cls(_line(stdin, str(uuid.uuid4())))
            pipe.resolved = deepseek.DEFAULT_MODEL  # what a blank model runs
            return [*command, "--follow-ups"], pipe
        if "--input-format" not in command:  # with attachments it is stream-json already
            command = [*command, "--input-format", "stream-json"]
            stdin = _line(stdin, str(uuid.uuid4()))
        return [*command, "--replay-user-messages"], cls(stdin)

    def steer(self, message):
        """The id to wait for, or None when the turn is ending."""
        if self.closed:
            return None
        request_id = str(uuid.uuid4())
        self.waiting.add(request_id)
        self.lines.put(_line(message, request_id))
        return request_id

    def close(self):
        self.closed = True
        self.lines.put(None)

    def feed(self, stream):
        """Writer thread: the UI thread must never block on a full pipe."""
        try:
            while (line := self.lines.get()) is not None:
                stream.write(line.encode())
                stream.flush()
            stream.close()
        except (OSError, ValueError):  # the process is gone; nothing gets echoed, so it is sent again
            pass

    def read(self, line):
        """The id of a follow-up this output line confirms, else None."""
        try:
            event = json.loads(line)
            kind = event.get("type")
        except (ValueError, AttributeError):
            return None
        if kind == "system" and event.get("subtype") == "init":
            self.resolved = str(event.get("model") or self.resolved)
        elif kind == "result":  # Claude still runs what was already written, then exits
            self.close()
        elif kind == "user" and event.get("isReplay") and event.get("uuid") in self.waiting:
            self.waiting.discard(event["uuid"])
            return event["uuid"]


def check_redirectable(workspace, project, name):
    """A frontier approval is bound to one task: no new instruction may ride on such a turn."""
    key = project, name
    identity = workspace.active.get(key)
    if not identity:
        return
    provider, model = identity[2:]
    refused = ("frontier",)
    if not model and provider in ("claude", "codex"):  # the CLI's default, which may be a frontier model
        channel = workspace.transports.get(key) or workspace.pipes.get(key)
        model = getattr(channel, "resolved", "").partition("[")[0]
        refused = ("frontier", "blocked")  # not reported or not recognized
    if providers.agent_model_kind(provider, model)[0] in refused:
        raise ValueError(f"{name} is running on a frontier or unknown model and cannot be redirected, "
                         "only stopped; a new task needs its own approval")


def queued(workspace, key):
    """True while an instruction of the coordinator's waits for NAME; the user's messages do not count."""
    return any(entry[0] in ("Coordinator", "Supervisor") for entry in workspace.pending.get(key, ()))


def check_unchanged(workspace, project, name, item):
    """A running turn keeps its folder: refuse an item that asks for another."""
    check_redirectable(workspace, project, name)
    if "isolation" in item and not workspace.worktree(project, name):
        raise ValueError(f"{name} is running without a worktree; stop it first or use a new name")
    if "repo" in item:
        saved = workspace.setting(project, f"repo:{name}") or "."
        if workspace.worker_repo(project, name, item["repo"]) != workspace.worker_repo(project, name, saved):
            raise ValueError(f"{name} is running in another repo; stop it first or use a new name")


def _cut(workspace, key, why):
    """End the running turn on purpose; False when it has already ended."""
    before = workspace.cut.get(key)
    with workspace.lock:
        workspace.cut[key] = why  # run() does not start a turn marked here
        if key not in workspace.transports and key not in workspace.launched:
            return True
    if workspace.interrupt(*key) or before:
        return True
    workspace.cut.pop(key, None)
    return False


def send(workspace, project, name, task, author="Coordinator"):
    """Hand TASK from the coordinator to NAME's running turn now, or interrupt it, or queue it."""
    key = project, name
    workspace.add(project, name, author, task)
    queue, cut = workspace.pending[key], workspace.cut.get(key)
    if cut == "redirect" and queue:  # the resume has not started: add to it
        first, message, *rest = queue[0]
        queue[0] = (first, f"{message}\n\nThen also:\n{task}", *rest)
        return
    # Temporary turns, a changed model and anything already waiting go first.
    if not (cut or queued(workspace, key) or workspace.compacting.get(key) or key in workspace.switched
            or any(rejected for _, rejected in workspace.redirects.get(key, {}).values())):
        channel = workspace.transports.get(key) or workspace.pipes.get(key)
        request_id = channel.steer(STEER + task) if channel else None
        if request_id is not None:
            workspace.redirects.setdefault(key, {})[request_id] = [STEER + task, False]
            return
        ending = isinstance(channel, Pipe) and channel.closed
        original = "\n\n".join(workspace.carried.get(key, ()))
        if not ending and _cut(workspace, key, "redirect"):
            queue.appendleft((author, RESUME.format(original, task), None, ()))
            return
    queue.append((author, task, None, ()))
    workspace.start(project, name)


def stop(workspace, project, name):
    """Cancel NAME's turn and the instructions waiting for it. The user's own queued messages stay."""
    key = project, name
    queue = workspace.pending[key]
    kept = [entry for entry in queue if entry[0] == "You"]
    for entry in queue:
        if entry[0] != "You":
            workspace.discard_attachments(entry[3:] and entry[3])
    queue.clear()
    queue.extend(kept)
    workspace.redirects.pop(key, None)
    workspace._invalidate_frontier_requests(project, worker=name, statuses=("pending", "approved"))
    workspace.add(project, "coordinator", "System", f"Stopping {name}.")
    if key in workspace.active:
        _cut(workspace, key, "stop")
    else:
        workspace.add(project, "coordinator", f"Worker {name}",
                      "Stopped: it was not running. Its queued instructions were dropped.")


def requeue(workspace, key, provider, unconfirmed):
    """Queue first what the finished turn surely missed; return a note about what Codex may have taken."""
    unsure = [message for message, rejected in unconfirmed if provider == "codex" and not rejected]
    workspace.pending[key].extendleft(reversed([
        ("Coordinator", message, None, ()) for message, _ in unconfirmed if message not in unsure]))
    return "".join(UNCONFIRMED.format(message.removeprefix(STEER)) for message in unsure)


EDIT_TOOLS = {"edit", "multiedit", "write", "notebookedit", "edit_file", "write_file"}


def assignment(workspace, key):
    """What the running turn was asked to do, plus the files its tool lines show it edited."""
    asked = [*workspace.carried.get(key, ()), *(text for text, _ in workspace.redirects.get(key, {}).values())]
    text = " ".join(" ".join(asked).split())
    if len(text) > 300:
        text = f"{text[:200]} … {text[-100:]}"
    files = dict.fromkeys(Path(path).name for kind, value in workspace.live.get(key, ()) if kind == "activity"
                          for tool, _, path in [value.partition("  ")] if path and tool.lower() in EDIT_TOOLS)
    return text, ", ".join(list(files)[-6:])[:160]


def supervise(workspace, project, name, action):
    """Apply a supervision reply to NAME, whose turn is still the one it saw. It can stop or redirect only."""
    key = project, name
    direct = workspace.parent_of(project, name) == "coordinator"
    why = action.get("why")
    why = " ".join(why.split())[:300] if isinstance(why, str) else ""
    if set(action) - {"why"} == {"stop"}:
        if direct:
            stop(workspace, project, name)
        elif not workspace.interrupt(project, name):  # a subagent: interrupted, as before
            return workspace.add(project, "coordinator", "System", f"Could not interrupt {name}.")
        done = "stopped"
    elif set(action) - {"why"} == {"redirect", "message"}:
        message = action["message"]
        if (not direct or queued(workspace, key) or key in workspace.nudge_turns  # once per turn
                or not isinstance(message, str) or not 0 < len(message.strip()) <= 300):
            return
        try:
            check_redirectable(workspace, project, name)
        except ValueError as error:
            return workspace.add(project, "coordinator", "System", f"Supervision could not redirect: {error}")
        send(workspace, project, name, message.strip(), author="Supervisor")
        workspace.nudge_turns.add(key)
        done = "redirected"
    else:
        return
    workspace.add(project, "coordinator", "System",
                  f"Supervision {done} {name}: {why or 'no reason given'}")
