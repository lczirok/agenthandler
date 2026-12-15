"""Standalone DeepSeek API agent: prints Claude-shaped JSON lines for AgentHandler.

Run by AgentHandler as: python -I -u deepseek.py [--model ID] [--session ID]
[--access read|project|full], prompt on stdin, cwd = the agent's directory.
"""

import argparse
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

MAX_CALLS = 50
MAX_OUTPUT = 30000
DEFAULT_MODEL = "deepseek-v4-pro"

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = (os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
CWD = Path.cwd()
ROOT = CWD.resolve()
RUNNING = None  # the bash subprocess, so a SIGTERM can reap it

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


def ensure_inside(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"refusing to write outside the project: {path}")
    return resolved


def read_file(args):
    path = resolve(args.get("path", ""))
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
    entries = []
    for path in sorted(CWD.glob(args.get("pattern", ""))):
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
    root = resolve(args.get("path")) if args.get("path") else CWD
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


def bash_tool(args):
    command = args.get("command", "")
    if not isinstance(command, str):
        command = str(command)
    try:
        timeout = min(max(int(args.get("timeout") or 120), 1), 600)
    except (ValueError, TypeError):
        timeout = 120
    global RUNNING
    process = subprocess.Popen(["/bin/bash", "-c", command], cwd=CWD, stdin=subprocess.DEVNULL,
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
            return f"{text}\ncommand timed out after {timeout}s and was killed", True
        text = output.decode("utf-8", "replace")
        return f"{text}\nexit code {process.returncode}", process.returncode != 0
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


def call_api(messages, tools):
    payload = json.dumps({"model": MODEL, "messages": messages, "tools": tools,
                          "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    request = urllib.request.Request(BASE_URL + "/chat/completions", data=payload, method="POST",
                                     headers={"Authorization": "Bearer " + KEY,
                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        text_parts, reasoning_parts, tool_calls, prompt_tokens = [], [], {}, None
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
                prompt_tokens = usage["prompt_tokens"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for call in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(call.get("index", 0), {"id": "", "name": "", "arguments": ""})
                if call.get("id"):
                    slot["id"] += call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    slot["name"] += function["name"]
                if function.get("arguments"):
                    slot["arguments"] += function["arguments"]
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


def skill_index(cwd):
    """One line per skill visible from CWD (project links and built-ins), or ''."""
    found = {}
    for folder in (".claude/skills", ".agents/skills"):
        for manifest in sorted(Path(cwd).glob(f"{folder}/*/SKILL.md")):
            found.setdefault(manifest.parent.name, manifest)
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


def main():
    global MODEL, ACCESS, SESSION
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--session")
    parser.add_argument("--access", choices=("read", "project", "full"), default="project")
    args = parser.parse_args()
    MODEL, ACCESS, SESSION = args.model, args.access, args.session

    if not KEY:
        fail("No DeepSeek API key. Set DEEPSEEK_API_KEY or run /deepseek-key KEY in AgentHandler, "
             "or use provider opencode with model deepseek/deepseek-v4-pro.")
    if SESSION and not re.fullmatch(r"[0-9a-f]{32}", SESSION):
        fail("Invalid session id; expected 32 hex characters.")
    prompt = sys.stdin.read()
    session_id = SESSION or uuid.uuid4().hex
    emit({"type": "system", "subtype": "init", "session_id": session_id})
    messages = load_messages(session_id)
    for message in messages:  # reasoning_content belongs only to the turn that produced it
        message.pop("reasoning_content", None)
    if not messages:
        messages.append(system_message())
    messages.append({"role": "user", "content": prompt})
    tools = READ_TOOLS if ACCESS == "read" else ALL_TOOLS

    try:
        for _ in range(MAX_CALLS):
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
            blocks = [{"type": "text", "text": text}] if text else []
            blocks += [{"type": "tool_use", "id": call["id"], "name": call["name"],
                        "input": args if isinstance(args, dict) else {}} for call, args, _ in parsed]
            event = {"type": "assistant", "message": {"content": blocks}}
            if prompt_tokens:
                event["message"]["usage"] = {"input_tokens": prompt_tokens}
            emit(event)
            if not calls:
                save_messages(session_id, messages)
                return
            for call, args, arg_error in parsed:
                output, is_error = (arg_error, True) if arg_error else run_tool(call["name"], args)
                output = truncate(output)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                emit({"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": call["id"], "content": output, "is_error": is_error}]}})
            save_messages(session_id, messages)
        fail("Stopped after 50 model calls")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        detail = ""
        try:
            info = json.loads(body).get("error")
            detail = info.get("message") if isinstance(info, dict) else str(info or "")
        except ValueError:
            pass
        text = f"DeepSeek API: {error.code} {detail or body[:200]}"
        if error.code == 401:
            text += " Check the key (/deepseek-key KEY)."
        if safe_to_save(messages):
            save_messages(session_id, messages)
        fail(text)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        if safe_to_save(messages):
            save_messages(session_id, messages)
        fail(f"DeepSeek API: {error}")


if __name__ == "__main__":
    main()
