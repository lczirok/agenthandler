"""Translate agent CLI events into conversation updates."""

import http.client
import json
import os
from itertools import product
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import config
from .ollama import DEFAULT_BASE_URL as OLLAMA_BASE_URL
from .ollama import opener as ollama_opener, sanitized_endpoint


DEEPSEEK_MODELS = ("deepseek-v4-pro", "deepseek-flash")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
CHAT_ONLY_PROVIDERS = frozenset({"ollama"})
AGENT_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
AGENT_AFFORDABLE_MODELS = {
    "codex": (
        "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra", "gpt-5.6-luna",
    ),
    "claude": (
        "sonnet", "haiku", "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6",
        "claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-haiku-5-5",
    ),
    "deepseek": ("deepseek-v4-pro", "deepseek-flash"),
    "opencode": (
        "deepseek/deepseek-flash", "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4.1-flash-free",
        "openai/gpt-5.6-luna", "openai/gpt-5.6-luna-fast",
        "google/gemini-2.5-flash-lite", "google/gemini-4-hydrogen",
        "claude-agent/claude-haiku-4-5-20251001",
    ),
}
AGENT_FRONTIER_MODELS = {
    "codex": ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra"),
    "claude": (
        "opus", "fable", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
        "claude-opus-4-7", "claude-opus-4-6", "claude-fable-5", "claude-fable-5-2",
    ),
    "deepseek": (),
    "opencode": (
        "claude-agent/claude-fable-5", "claude-agent/claude-fable-5-1",
        "openai/gpt-6.3-astra", "openai/gpt-6.2-astra", "openai/gpt-6-astra",
    ),
}
OPENCODE_VENDORS = frozenset(model.partition("/")[0] for model in
                             AGENT_AFFORDABLE_MODELS["opencode"] + AGENT_FRONTIER_MODELS["opencode"])
AGENT_DEFAULT_MODELS = {
    "codex": ("gpt-6.2-sol", "gpt-6-sol", "gpt-6.1-terra", "gpt-6-luna"),
    "claude": ("sonnet", "haiku"),
    "deepseek": ("deepseek-v4-pro", "deepseek-flash"),
    "opencode": ("deepseek/deepseek-flash", "deepseek/deepseek-v4-pro"),
}
_AGENT_DEFAULT_PREFERENCE = {
    "claude": ("sonnet", "haiku"),
    "codex": ("sol", "luna", "terra"),
    "deepseek": ("v4-pro", "flash"),
    "opencode": ("deepseek-flash", "deepseek-v4-pro"),
}
AGENT_POLICY_TEXT = (
    "Agents may launch only affordable non-frontier models: Sol, Luna, Terra, Sonnet, Haiku, "
    "DeepSeek or supported Gemini routes. Never launch frontier models (Astra, Opus or Fable) "
    "without user approval; a coordinator may request one with a human-readable reason."
)


def _known_model_kind(provider, model):
    """'affordable', 'frontier' or '' for MODEL in PROVIDER's explicit supported mapping."""
    if model in AGENT_AFFORDABLE_MODELS.get(provider, ()):
        return "affordable"
    if model in AGENT_FRONTIER_MODELS.get(provider, ()):
        return "frontier"
    return ""


def agent_model_kind(provider, model):
    """Classify an agent launch model as (kind, error): exempt, affordable, frontier or blocked."""
    if provider in CHAT_ONLY_PROVIDERS or provider == "demo":
        return "exempt", ""
    if provider not in ("codex", "claude", "deepseek", "opencode"):
        return "blocked", f"Unknown provider {provider!r} for agent model policy."
    if not isinstance(model, str) or not model.strip():
        fallback = AGENT_DEFAULT_MODELS.get(provider, ("",))[0]
        hint = f" such as {fallback}" if fallback else ""
        return "blocked", (f"An explicit model is required for agent launches; CLI defaults are not allowed."
                           f" Set an affordable model{hint}.")
    if not AGENT_MODEL_ID.fullmatch(model) or model != model.strip():
        return "blocked", f"Invalid model id {model!r}."
    kind = _known_model_kind(provider, model)
    if kind:
        return kind, ""
    lower = model.lower()
    if provider == "opencode":
        vendor, sep, _ = model.partition("/")
        if not sep or vendor not in OPENCODE_VENDORS:
            return "blocked", (f"{model!r} uses an unsupported or spoofed OpenCode vendor; "
                               "use an explicit supported provider/model mapping.")
        if any(lower == item.lower() for item in AGENT_FRONTIER_MODELS["opencode"]):
            return "frontier", ""
        supported = list(AGENT_AFFORDABLE_MODELS["opencode"])
        sample = ", ".join(supported[:8]) + (" …" if len(supported) > 8 else "")
        return "blocked", (f"Unknown or invented OpenCode model {model!r}; spoofed vendor/model "
                           f"pairs and unknown models are rejected. Supported: {sample}")
    if any(lower == item.lower() for item in AGENT_FRONTIER_MODELS.get(provider, ())):
        return "frontier", ""
    supported = list(AGENT_AFFORDABLE_MODELS[provider])
    sample = ", ".join(supported[:8]) + (" …" if len(supported) > 8 else "")
    return "blocked", f"Unknown or invented {provider} model {model!r}. Supported: {sample}"


def agent_model_error(provider, model, supported=None):
    """Why MODEL cannot be launched by an agent for PROVIDER, or '' when the policy allows it.

    Ollama is chat-only/local and exempt; the manual picker does not use this policy.
    """
    kind, error = agent_model_kind(provider, model)
    if kind == "exempt":
        return ""
    if kind == "blocked":
        return error
    if kind == "frontier":
        marker = model if isinstance(model, str) else ""
        return (f"{marker!r} is a frontier model and may not be launched by agents without explicit "
                "user approval; use Sol, Luna, Terra, Sonnet, Haiku, DeepSeek or supported Gemini routes.")
    ids = [item for item in (supported or []) if isinstance(item, str) and item]
    if ids and model not in ids:
        if provider == "claude" and (
                model in ("sonnet", "haiku")
                or model.startswith(("claude-sonnet-", "claude-haiku-"))):
            return ""
        sample = ", ".join(ids[:8]) + (" …" if len(ids) > 8 else "")
        return f"Unknown {provider} model {model!r}. Supported: {sample}"
    return ""


def agent_model_allowed(provider, model, supported=None):
    """True when the centralized agent-model policy allows PROVIDER/MODEL."""
    return not agent_model_error(provider, model, supported)


def is_frontier_model(provider, model):
    """True for a supported frontier provider/model mapping that needs user approval."""
    return agent_model_kind(provider, model)[0] == "frontier"


def filter_agent_models(provider, models, supported=None):
    """Keep only model ids the agent-model policy allows, preserving order."""
    return [model for model in models if agent_model_allowed(provider, model, supported)]


def affordable_agent_model(provider, supported=None):
    """An explicit, policy-allowed default model for an omitted agent choice."""
    if provider in CHAT_ONLY_PROVIDERS or provider == "demo":
        return ""
    ids = [model for model in (supported or []) if agent_model_allowed(provider, model, supported)]
    candidates = AGENT_DEFAULT_MODELS.get(provider, ())
    if ids:
        for candidate in candidates:
            if candidate in ids:
                return candidate
        for token in _AGENT_DEFAULT_PREFERENCE.get(provider, ()):
            for model in ids:
                if token in model.lower():
                    return model
        return ids[0]
    for candidate in candidates:
        if agent_model_allowed(provider, candidate):
            return candidate
    return ""


AUTH_COMMANDS = {
    "codex": (["codex", "login", "status"], ["codex", "login"]),
    "claude": (["claude", "auth", "status", "--json"], ["claude", "auth", "login"]),
    "opencode": (["opencode", "--standalone", "auth", "list"], ["opencode", "auth", "login"]),
}


def default_provider():
    """The first installed agent CLI, in order codex, claude, opencode; None when none are."""
    return next((name for name in ("codex", "claude", "opencode") if shutil.which(name)), None)


def ollama_base_url(project=None):
    """The validated active Ollama endpoint, or None when it is unset or invalid."""
    url, _ = config.effective_ollama_endpoint(project)
    return url


def _ollama_tags(base):
    """Installed Ollama tags from /api/tags, plus the error when the endpoint is unavailable."""
    try:
        with ollama_opener().open(base + "/api/tags", timeout=5) as response:
            data = json.loads(response.read())
    except (OSError, ValueError, TypeError, AttributeError, urllib.error.URLError,
            http.client.HTTPException) as error:
        return [], error
    entries = data.get("models") if isinstance(data, dict) else None
    tags = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        tag = entry.get("name") or entry.get("model")
        if isinstance(tag, str) and tag and tag not in tags:
            tags.append(tag)
    return tags, None


def _ollama_error_reason(error):
    """Short, value-free reason an Ollama discovery request failed."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    reason = getattr(error, "reason", error)
    text = " ".join(str(reason or error.__class__.__name__).split())
    return text[:140] or error.__class__.__name__


def ollama_discovery(project=None, endpoint=None):
    """Endpoint, safe display origin, discovered tags and discovery error for Ollama."""
    if endpoint:
        base, config_error = config.resolve_ollama_url(endpoint)
    else:
        base, config_error = config.effective_ollama_endpoint(project)
    if config_error:
        return {"endpoint": None, "shown": "", "tags": [], "error": config_error, "config_error": True}
    tags, error = _ollama_tags(base)
    return {"endpoint": base, "shown": sanitized_endpoint(base), "tags": tags, "error": error,
            "config_error": False}


def ollama_model_error(model, known=None, project=None):
    """Actionable reason an Ollama tag cannot be used, or '' when it is known/valid."""
    if not model:
        base, _ = config.effective_ollama_endpoint(project)
        where = f" at {sanitized_endpoint(base)}" if base else ""
        return f"No Ollama model tag selected{where}. Pick an installed tag with /model."
    if not known:
        info = ollama_discovery(project)
        known = info["tags"]
    if known:
        if model in known:
            return ""
        base, _ = config.effective_ollama_endpoint(project)
        shown = sanitized_endpoint(base) if base else "the configured Ollama endpoint"
        sample = ", ".join(known[:8]) + (" …" if len(known) > 8 else "")
        return (f"Unknown ollama model {model!r} at {shown}. Installed tags: {sample}. "
                f"Pick one with /model or run `ollama pull {model}`.")
    if info["config_error"]:
        return f"{info['error']} Set a valid endpoint with /ollama-url [URL] or OLLAMA_BASE_URL."
    if info["error"]:
        return (f"Cannot verify Ollama model {model!r}: endpoint {info['shown']} is unavailable "
                f"({_ollama_error_reason(info['error'])}). Start Ollama (ollama serve) or change "
                "/ollama-url, then pick an installed tag with /model.")
    return (f"Unknown ollama model {model!r} at {info['shown']}: no models installed. "
            f"Pull it with `ollama pull {model}` or pick a tag with /model.")


def connection_status(provider, cwd):
    if provider == "ollama":
        info = ollama_discovery(cwd)
        if info["config_error"]:
            return info["error"]
        shown, tags = info["shown"], info["tags"]
        if info["error"]:
            return (f"Unavailable · {shown} · {_ollama_error_reason(info['error'])} · "
                    "check Ollama is running and /ollama-url")
        if not tags:
            return f"{shown} · connected, no models installed · pull one with ollama pull TAG"
        listed = ", ".join(tags[:3]) + (f" +{len(tags) - 3}" if len(tags) > 3 else "")
        return f"{shown} · {listed}"
    if provider == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY")
        if key:
            base = (os.environ.get("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL).rstrip("/")
            return f"API key {'…' + key[-4:]} · {base}"
        return "No key · /deepseek-key KEY (or use opencode)"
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


def models(provider, endpoint=None, project=None):
    """Known model IDs for the picker; empty means type one in."""
    if provider == "ollama":
        return ollama_discovery(project, endpoint)["tags"]
    if provider == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            return list(DEEPSEEK_MODELS)
        base = (os.environ.get("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL).rstrip("/")
        try:
            request = urllib.request.Request(base + "/models", headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(request, timeout=15) as response:
                data = json.loads(response.read())
            return [entry["id"] for entry in data.get("data", [])
                    if isinstance(entry, dict) and entry.get("id")]
        except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
            return list(DEEPSEEK_MODELS)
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
    endpoint = None
    if provider == "ollama":
        try:
            if not model:
                model = config.project_model(cwd, "ollama")
        except config.ConfigError as error:
            return f"✗ {error}"
        endpoint, error = config.effective_ollama_endpoint(cwd)
        if error:
            return f"✗ {error}"
    command_line, stdin = command(provider, model, None, "Reply with exactly: OK", endpoint=endpoint)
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
    # Network on in project mode so workers can reach the DeepSeek API, gh and package indexes.
    "codex": {"read": ["-c", 'sandbox_mode="read-only"'], "project": ["-c", 'sandbox_mode="workspace-write"',
                                                                    "-c", "sandbox_workspace_write.network_access=true"],
              "full": ["--dangerously-bypass-approvals-and-sandbox"]},
    "claude": {"read": ["--permission-mode", "plan"],
               "project": ["--permission-mode", "acceptEdits", "--allowedTools=Bash"],
               "full": ["--dangerously-skip-permissions"]},
    "opencode": {"read": [], "project": ["--auto"], "full": ["--auto"]},
    "deepseek": {"read": ["--access", "read"], "project": ["--access", "project"],
                 "full": ["--access", "full"]},
    "ollama": {"read": [], "project": [], "full": []},  # chat-only: no tools in any mode
}
OPENCODE_READ_ONLY = json.dumps({"permission": {"edit": "deny", "bash": "deny", "webfetch": "allow"}})


def command(provider, model, session, prompt, access="project", endpoint=None):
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
    if provider == "deepseek":
        args = [sys.executable, "-I", "-u", str(Path(__file__).with_name("deepseek.py")),
                *access_args, *model_args]
        if session:
            args += ["--session", session]
        return args, prompt
    if provider == "ollama":
        args = [sys.executable, "-I", "-u", str(Path(__file__).with_name("ollama.py"))]
        if endpoint:
            args += ["--endpoint", endpoint]
        if model:
            args += ["--model", model]
        if session:
            args += ["--session", session]
        return args, prompt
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


HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)(\w+)\1")  # << / <<- only: <<< is a here-string
SHELL_OPERATORS = set("();<>|&\n")
PIPELINE_OPERATORS = frozenset({"|", "|&"})
LIST_OPERATORS = frozenset({";", ";;", "\n", "&&", "||"})
COMMAND_BREAKS = PIPELINE_OPERATORS | LIST_OPERATORS | frozenset({"&", "(", ")", ""})
# Everything else shlex splits out is a redirection (> >> < << <<< >& &> <& >| ...): it ends a word list
# but not the simple command, so `cmd > log &` still backgrounds cmd.


def strip_heredocs(command):
    """Drop heredoc bodies, whose quotes would otherwise unbalance the shell lexing in cli_children."""
    kept, delimiter, indented = [], None, False
    for line in command.splitlines():
        if delimiter is not None:  # inside a body: skip up to and including the closing delimiter
            if (line.lstrip("\t") if indented else line) == delimiter:
                delimiter = None
            continue
        kept.append(line)
        match = HEREDOC.search(line)
        if match:
            indented, delimiter = match.group(0).startswith("<<-"), match.group(2)
    return "\n".join(kept)


def split_operators(token):
    """The shell operators a run of operator characters stands for: shlex glues '&\\n' into one token."""
    parts, pending = [], ""
    for character in token:
        if character == "\n":
            if pending in PIPELINE_OPERATORS:
                continue  # a newline after | only continues the pipeline on the next line
            if pending:
                parts.append(pending)
                pending = ""
            parts.append("\n")  # a newline always ends the command, whatever it is glued to
        else:
            pending += character
    if pending:
        parts.append(pending)
    return parts


def shell_segments(tokens):
    """Shell words grouped per command, each with the operator token that ended it."""
    segments, words = [], []
    for token in tokens:
        if set(token) <= SHELL_OPERATORS:
            for operator in split_operators(token):
                segments.append((words, operator))
                words = []
        else:
            words.append(token)
    segments.append((words, ""))
    return segments


def shell_commands(segments):
    """(indices, terminator) per simple command, joining the pieces a redirection split apart."""
    commands = []
    for index, (_, terminator) in enumerate(segments):
        if commands and commands[-1][1] not in COMMAND_BREAKS:
            commands[-1][0].append(index)
            commands[-1][1] = terminator
        else:
            commands.append([[index], terminator])
    return commands


def background_segments(segments):
    """Indices of the commands the shell starts asynchronously.

    A pipeline ending in & runs every member in the background, and so does the whole of a ( ... ) &
    subshell. Commands the shell waits for (; && || | at the end, a newline, nothing at all) report a
    real outcome, so their exit status says something about the CLI they launched.
    """
    background, frames = set(), [{"pipeline": [], "group": []}]
    for indices, terminator in shell_commands(segments):
        frame = frames[-1]
        frame["pipeline"] += indices
        frame["group"] += indices
        if terminator == "(":
            frames.append({"pipeline": [], "group": []})
        elif terminator == ")":
            if len(frames) > 1:  # the subshell is one member of whatever waits for it
                inner = frames.pop()
                frames[-1]["pipeline"] += inner["group"]
                frames[-1]["group"] += inner["group"]
        elif terminator == "&":
            background.update(frame["pipeline"])
            frame["pipeline"] = []
        elif terminator in LIST_OPERATORS:
            frame["pipeline"] = []
    return background


def cli_launches(command):
    """(label, brief, backgrounded) for every agent CLI a shell command starts; [] when none."""
    lexer = shlex.shlex(strip_heredocs(command).replace("\\\n", " "), posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace, lexer.whitespace_split = " \t\r", True
    try:
        tokens = list(lexer)
    except ValueError:  # unbalanced quotes
        return []
    segments = shell_segments(tokens)
    background = background_segments(segments)
    frames = []  # open loops: (var, values); var None is a while/until (one pass, no substitution)
    found = []
    for index, (words, _) in enumerate(segments):
        while words and words[0] in ("do", "then", "else", "{"):
            words = words[1:]
        if words and words[0] == "for" and len(words) >= 4 and words[2] == "in":
            frames.append((words[1], words[3:]))
            continue
        if words and words[0] in ("while", "until"):
            frames.append((None, [None]))
            continue
        if words and words[0] == "done" and frames:
            frames.pop()
            continue
        while words and (re.match(r"\w+=|-|\d", words[0]) or words[0] in ("env", "nohup", "timeout", "time")):
            words = words[1:]
        if not words:
            continue
        program, args = words[0].rsplit("/", 1)[-1], words[1:]
        if any(arg in ("--help", "-h", "--version", "-V") for arg in args):
            continue  # asking a CLI about itself, not starting a sub-agent
        if not (program == "opencode" and "run" in args or program == "codex" and "exec" in args
                or program == "claude" and ("-p" in args or "--print" in args)):
            continue
        model = next((value for flag, value in zip(args, args[1:]) if flag in ("-m", "--model")), "")
        rest = args[args.index("--") + 1:] if "--" in args else [
            arg for arg in args if not arg.startswith("-") and arg not in ("run", "exec", model)]
        brief = " ".join(rest) if "--" in args else max(rest, key=lambda arg: (" " in arg, len(arg)), default="")
        label = model.rsplit("/", 1)[-1] or program
        brief = brief or command
        for combo in product(*(values for _, values in frames)):
            text = brief
            for (var, _), value in zip(frames, combo):
                if var is not None:
                    text = text.replace(f"${var}", value).replace(f"${{{var}}}", value)
            found.append((label, text, index in background))
    return found


def cli_children(command):
    """(label, brief) for every agent CLI a shell command starts; [] when none."""
    return [(label, brief) for label, brief, _ in cli_launches(command)]


def child(call_id, label=None, brief="", status=None, result=""):
    """A sub-agent an agent started (label) and/or finished (status 'ok' or 'error')."""
    update = {"id": call_id}
    if label:
        update.update(label=" ".join(label.split())[:40], brief=str(brief or "")[:2000])
    if status:
        update.update(status=status, result=str(result or "")[:4000])
    return "child", update


def block_text(content):
    """Tool result content is a string or a list of text blocks."""
    if isinstance(content, list):
        return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content if isinstance(content, str) else ""


BACKGROUND_CALLS = {}  # Claude tool call ids that only launched a CLI in the background, oldest first
BACKGROUND_CALLS_LIMIT = 200


def remember_background_call(call_id):
    """Remember a tool call whose result will only report that the launching shell returned."""
    if not call_id:
        return
    BACKGROUND_CALLS[call_id] = True
    while len(BACKGROUND_CALLS) > BACKGROUND_CALLS_LIMIT:
        BACKGROUND_CALLS.pop(next(iter(BACKGROUND_CALLS)))


def child_launches(name, args):
    """(label, brief, backgrounded) for a shell or native sub-agent tool call; [] when none."""
    args = args if isinstance(args, dict) else {}
    if name in ("Agent", "Task", "task", "subagent"):
        kind = args.get("subagent_type") or args.get("agent") or str(args.get("model") or "").rsplit("/", 1)[-1]
        return [(f"Agent: {kind or args.get('description') or 'sub-agent'}", args.get("prompt", ""),
                 bool(args.get("run_in_background")))]
    if name in ("Bash", "shell", "bash") and isinstance(args.get("command"), str):
        found = cli_launches(args["command"])
        return [(label, brief, background or bool(args.get("run_in_background")))
                for label, brief, background in found]
    return []


def agent_child(name, args):
    """(label, brief) list for a shell or native sub-agent tool call; [] when none."""
    return [(label, brief) for label, brief, _ in child_launches(name, args)]


def child_events(event):
    """Sub-agent starts and ends in any of the three CLIs' events."""
    kind = event.get("type")
    if event.get("parent_tool_use_id"):  # inside a Claude sub-agent; one level is shown
        return
    if kind in ("assistant", "user"):
        content = event.get("message", {}).get("content", [])
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use":
                call_id = block.get("id")
                launches = child_launches(block.get("name"), block.get("input"))
                if any(background for _, _, background in launches):
                    remember_background_call(call_id)
                for i, (label, brief, _) in enumerate(launches):
                    yield child(call_id if i == 0 else f"{call_id}#{i}", label, brief)
            elif block.get("type") == "tool_result":
                extra = event.get("tool_use_result")
                extra = extra if isinstance(extra, dict) else {}
                if extra.get("isAsync") or extra.get("backgroundTaskId"):
                    continue  # only launched; a task_notification says when it ends
                background = BACKGROUND_CALLS.pop(block.get("tool_use_id"), False)
                if background and not block.get("is_error"):
                    continue  # the shell exited, not the CLI it started: outcome still unknown
                yield child(block.get("tool_use_id"), status="error" if block.get("is_error") else "ok",
                            result=block_text(extra.get("content") or block.get("content")))
    elif kind == "system" and event.get("subtype") == "task_notification" and event.get("tool_use_id"):
        yield child(event["tool_use_id"], status="ok" if event.get("status") == "completed" else "error",
                    result=event.get("summary"))
    elif kind == "tool_use":  # OpenCode reports a tool once, when it has ended
        part = event.get("part", {})
        state = part.get("state") or {}
        found = child_launches(part.get("tool"), state.get("input"))
        if found:
            exit_code = ((state.get("metadata") or {}).get("metadata") or {}).get("exit")
            failed = state.get("status") == "error" or exit_code not in (None, 0)
            call_id = part.get("id") or part.get("callID")
            for i, (label, brief, background) in enumerate(found):
                yield child(call_id if i == 0 else f"{call_id}#{i}", label, brief,
                            status=None if background else "error" if failed else "ok",
                            result=state.get("output") or state.get("error"))
    elif kind in ("item.started", "item.completed"):
        item = event.get("item", {})
        if item.get("type") == "command_execution":
            found = cli_launches(shell_command(item.get("command") or ""))
            if found:
                done = kind == "item.completed"
                call_id = item.get("id")
                for i, (label, brief, background) in enumerate(found):
                    yield child(call_id if i == 0 else f"{call_id}#{i}", label, brief,
                                status=("ok" if item.get("exit_code") == 0 else "error")
                                if done and not background else None, result=item.get("aggregated_output"))
        elif item.get("type") == "collab_tool_call" and item.get("tool") == "spawn_agent":
            # Codex says neither the brief nor when the sub-agent ends; it closes with the parent's turn.
            yield child(item.get("id"), "Codex sub-agent", item.get("prompt"),
                        status="error" if item.get("status") == "failed" else None)


def input_tokens(event):
    """The input tokens the model saw this call, from each CLI's usage; None when it reports none."""
    kind = event.get("type")
    if kind == "step_finish":  # opencode: sum input + cache read + cache write
        tokens = event.get("part", {}).get("tokens")
        if not isinstance(tokens, dict):
            return None
        cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
        values = (tokens.get("input"), cache.get("read"), cache.get("write"))
    elif kind == "assistant" and not event.get("parent_tool_use_id"):
        # claude: each top-level API call's usage. The result event sums the whole turn, so it is skipped.
        usage = (event.get("message") or {}).get("usage")
        if not isinstance(usage, dict):
            return None
        values = (usage.get("input_tokens"), usage.get("cache_read_input_tokens"),
                  usage.get("cache_creation_input_tokens"))
    else:
        return None
    numbers = [value for value in values if isinstance(value, (int, float))]
    return int(sum(numbers)) if numbers else None


def codex_context(session):
    """Input tokens of the last model call in a Codex session, from its rollout file; None if unknown.
    Codex's turn.completed usage is a running total for the whole session, so it cannot be used."""
    if not session:
        return None
    root = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "sessions"
    tokens = None
    for path in root.glob(f"*/*/*/rollout-*-{session}.jsonl"):
        try:
            with path.open(errors="replace") as stream:
                for line in stream:
                    if '"last_token_usage"' in line:
                        found = re.search(r'"last_token_usage":\s*\{"input_tokens":\s*(\d+)', line)
                        tokens = int(found.group(1)) if found else tokens
        except OSError:
            return None
    return tokens  # input_tokens already includes the cached part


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
    yield from child_events(event)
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
                if not event.get("parent_tool_use_id"):  # a sub-agent's words are not the agent's reply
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
    if kind == "usage":
        usage = event.get("usage")
        if isinstance(usage, dict) and usage:
            value = dict(event)
            value["usage"] = dict(usage)
            value.setdefault("provider", provider)
            reasoning = usage.get("reasoning_tokens")
            details = usage.get("completion_tokens_details")
            if reasoning is None and isinstance(details, dict):
                reasoning = details.get("reasoning_tokens")
            if reasoning is not None:
                value["usage"]["reasoning_tokens"] = reasoning
            if not isinstance(value.get("usage_complete"), bool):
                value["usage_complete"] = all(usage.get(key) is not None for key in (
                    "prompt_tokens", "prompt_cache_hit_tokens",
                    "prompt_cache_miss_tokens", "completion_tokens"))
            yield "usage", value
    tokens = input_tokens(event)
    if tokens is not None:
        yield "context", tokens


DEMO = r"""
import json, sys, time
prompt = sys.stdin.read()
time.sleep(0.7)
if prompt.startswith('Role: Coordinator') and 'demo delegate' in prompt.lower():
    words = prompt.rsplit('Current message:\n', 1)[-1].split()
    count = min(int(words[-1]), 20) if words[-1].isdigit() else 2
    jobs = [
        {'worker': f'review-{i + 1}', 'provider': ('claude', 'deepseek', 'codex')[i % 3],
         'task': f'Review project component {i + 1}.'}
        for i in range(count)
    ]
    response = f'I assigned {count} workers.\n\n```delegate\n' + json.dumps(jobs) + '\n```'
else:
    response = 'Demo response to: ' + prompt.rsplit('Current message:\n', 1)[-1][:300]
print(json.dumps({'type': 'text', 'text': response}))
"""
