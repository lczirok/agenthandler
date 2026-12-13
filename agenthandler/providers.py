"""Translate agent CLI events into conversation updates."""

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time


AUTH_COMMANDS = {
    "codex": (["codex", "login", "status"], ["codex", "login"]),
    "claude": (["claude", "auth", "status", "--json"], ["claude", "auth", "login"]),
    "opencode": (["opencode", "--standalone", "auth", "list"], ["opencode", "auth", "login"]),
}


def connection_status(provider, cwd):
    if not shutil.which(provider):
        return "CLI missing"
    try:
        result = subprocess.run(AUTH_COMMANDS[provider][0], cwd=cwd,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=8, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "Check timed out"
    except OSError:
        return "CLI could not start"
    if provider == "claude":
        try:
            info = json.loads(result.stdout)
            logged_in = info.get("loggedIn")
            if logged_in is True:
                plan = info.get("subscriptionType") or info.get("authMethod") or ""
                return f"Signed in · {plan}".rstrip(" ·")
            if logged_in is False:
                return "CLI reports signed out"
            return "CLI could not report auth status"
        except (ValueError, AttributeError):
            return "CLI could not report auth status"
    if provider == "opencode":
        if result.returncode:
            return "Credential list unavailable"
        names = [re.split(r"\s{2,}", line.strip())[0] for line in result.stdout.splitlines() if line.strip().endswith("stored")]
        return "Stored: " + ", ".join(names) if names else "No stored credentials · env keys may still work"
    output = (result.stdout + result.stderr).strip()  # codex prints its status on stderr
    return output.splitlines()[0] if result.returncode == 0 and output else "Signed-in status unavailable"


def models(provider):
    """Known model IDs for the picker; empty means type one in."""
    if provider == "claude":
        # Aliases track the latest version; the full IDs come from the CLI's own cache in ~/.claude.json.
        config = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home())) / ".claude.json"
        try:
            data = json.loads(config.read_text())
            versions = sorted(data.get("additionalModelCostsCache") or {}, reverse=True)
            extras = [option["value"] for option in data.get("additionalModelOptionsCache") or []
                      if isinstance(option, dict) and option.get("value")]
        except (OSError, ValueError, AttributeError, TypeError):
            versions, extras = [], []
        return list(dict.fromkeys(["fable", "opus", "sonnet", "haiku", *extras, *versions]))
    if provider == "codex":  # the list Codex's own /model picker shows, cached by the CLI
        cache = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "models_cache.json"
        try:
            entries = json.loads(cache.read_text()).get("models", [])
        except (OSError, ValueError, AttributeError):
            return []
        return [entry["slug"] for entry in entries
                if isinstance(entry, dict) and entry.get("slug") and entry.get("visibility", "list") == "list"]
    if provider == "opencode" and shutil.which("opencode"):
        try:
            result = subprocess.run(["opencode", "models"], capture_output=True, text=True, timeout=30,
                                    stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [line.strip() for line in result.stdout.splitlines() if "/" in line]
    return []


def test(provider, model, cwd):
    """Send one tiny prompt: proves the login and model actually work, not just stored credentials."""
    start = time.monotonic()
    command_line, stdin = command(provider, model, None, "Reply with exactly: OK")
    try:
        result = subprocess.run(command_line, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "✗ no reply in 120s"
    except OSError as error:
        return f"✗ {error}"
    found = [item for line in result.stdout.splitlines() for item in events(provider, line)]
    errors = [value for kind, value in found if kind == "error"]
    if errors or result.returncode or not any(kind == "text" for kind, _ in found):
        return "✗ " + (errors[-1] if errors else hint((result.stderr or result.stdout).strip()[-200:] or "no reply"))
    return f"✓ OK in {time.monotonic() - start:.1f}s"


# What an agent may do without anyone to approve it. Turns run headless, so nothing can be asked.
ACCESS = {
    "read": "read and advise only, no edits or commands",
    "project": "edit files and run commands in the project",
    "full": "no permission checks or sandbox at all",
}
ACCESS_ARGS = {
    # Codex: -c works for new and resumed sessions alike (resume has no --sandbox flag).
    "codex": {"read": ["-c", 'sandbox_mode="read-only"'], "project": ["-c", 'sandbox_mode="workspace-write"'],
              "full": ["--dangerously-bypass-approvals-and-sandbox"]},
    "claude": {"read": ["--permission-mode", "plan"],
               "project": ["--permission-mode", "acceptEdits", "--allowedTools=Bash"],
               "full": ["--dangerously-skip-permissions"]},
    "opencode": {"read": [], "project": ["--auto"], "full": ["--auto"]},
}
OPENCODE_READ_ONLY = json.dumps({"permission": {"edit": "deny", "bash": "deny", "webfetch": "allow"}})


def command(provider, model, session, prompt, access="project"):
    if provider == "demo":
        return [sys.executable, "-u", "-c", DEMO], prompt
    model_args = ["--model", model] if model else []
    access_args = ACCESS_ARGS[provider][access]
    if provider == "codex":
        args = ["codex", "exec", *access_args]
        if session:
            args += ["resume", session]
        return args + ["--json", "--skip-git-repo-check", *model_args, "-"], prompt
    if provider == "claude":
        args = ["claude", "-p", "--verbose", "--output-format", "stream-json", *access_args]
        if session:
            args += ["--resume", session]
        return args + model_args, prompt
    env = ["env", f"OPENCODE_CONFIG_CONTENT={OPENCODE_READ_ONLY}"] if access == "read" else []
    args = [*env, "opencode", "--standalone", "run", "--format", "json", *access_args, *model_args]
    if session:
        args += ["--session", session]
    return args + ["--", prompt], ""


DETAIL_KEYS = ("command", "cmd", "file_path", "filePath", "path", "pattern", "url", "query", "description", "prompt")


def tool_line(name, args):
    """'Tool  what it acted on', e.g. 'Bash  pytest -q' or 'Read  src/app.py'."""
    if isinstance(args, dict):
        for key in DETAIL_KEYS:
            value = args.get(key)
            if isinstance(value, list):
                value = " ".join(map(str, value))
            if isinstance(value, str) and value.strip():
                return f"{name}  {' '.join(value.split())[:300]}"
    return name


def shell_command(command):
    """Codex wraps commands as /bin/bash -lc "..."; show the inner command."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return command
    return parts[2] if len(parts) == 3 and parts[1] in ("-lc", "-c") and parts[0].endswith("sh") else command


BAD_MODEL = re.compile(r"model\b.*(unavailable|unknown|not found|not supported|not exist)|"
                       r"(unknown|invalid|unsupported) model|issue with the selected model", re.IGNORECASE)


def hint(error):
    return f"{error}\nPick another with /model." if BAD_MODEL.search(error) else error


def events(provider, line):
    try:
        event = json.loads(line)
    except ValueError:
        return
    if not isinstance(event, dict):
        return
    kind = event.get("type")
    session = event.get("session_id") or event.get("sessionID") or event.get("thread_id")
    if session:
        yield "session", session
    if kind == "text":
        yield "text", event.get("part", {}).get("text", event.get("text", ""))
    elif kind == "item.completed":
        item = event.get("item", {})
        if item.get("type") == "agent_message":
            yield "text", item.get("text", "")
        elif item.get("type") in {"command_execution", "file_change", "mcp_tool_call"}:
            yield "activity", (tool_line("shell", {"command": shell_command(item["command"])}) if item.get("command")
                               else item["type"].replace("_", " "))
    elif kind == "assistant" and not event.get("error"):  # else Claude's error posing as a reply
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text":
                yield "text", block.get("text", "")
            elif block.get("type") == "tool_use":
                yield "activity", tool_line(block.get("name", "tool"), block.get("input"))
    elif kind == "tool_use":
        part = event.get("part", {})
        yield "activity", tool_line(part.get("tool", "tool"), (part.get("state") or {}).get("input"))
    elif kind in {"error", "turn.failed"} or event.get("is_error"):
        error = (event.get("error") or event.get("message") or event.get("result")
                 or "; ".join(map(str, event.get("errors") or [])) or kind)
        if isinstance(error, dict):
            error = error.get("message") or (error.get("data") or {}).get("message") or error
        yield "error", hint(str(error))
    if kind == "step_finish":
        cost = event.get("part", {}).get("cost")
        if isinstance(cost, (int, float)):
            yield "cost", cost


DEMO = r"""
import json, sys, time
prompt = sys.stdin.read()
time.sleep(0.7)
if prompt.startswith('Role: Coordinator') and 'demo delegate' in prompt.lower():
    words = prompt.rsplit('Current message:\n', 1)[-1].split()
    count = min(int(words[-1]), 20) if words[-1].isdigit() else 2
    jobs = [
        {'worker': f'review-{i + 1}', 'provider': ('claude', 'opencode', 'codex')[i % 3],
         'task': f'Review project component {i + 1}.'}
        for i in range(count)
    ]
    response = f'I assigned {count} workers.\n\n```delegate\n' + json.dumps(jobs) + '\n```'
else:
    response = 'Demo response to: ' + prompt.rsplit('Current message:\n', 1)[-1][:300]
print(json.dumps({'type': 'text', 'text': response}))
"""
