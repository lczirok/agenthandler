"""Slash commands typed in the message box: completion and execution."""

import datetime
import os
from pathlib import Path

from . import config, knowledge
from .ollama import DEFAULT_BASE_URL, resolve_ollama_url, sanitized_endpoint
from .providers import ACCESS, AUTH_COMMANDS, CHAT_ONLY_PROVIDERS
from .workspace import PROVIDERS, WORKER_NAME

COMMANDS = {
    "new": ("/new NAME [PROVIDER] [MODEL]", "start a new agent in this project you talk to directly"),
    "close": ("/close [NAME|all]", "close a worker (default: the selected one) or all; chats are kept"),
    "clean": ("/clean stopped-agents", "close stopped workers and clear finished tasks and observed jobs"),
    "rename": ("/rename [OLD] NEW", "rename a worker (default: the selected one); its chat is kept"),
    "merge": ("/merge NAME", "merge worker NAME's worktree branch ah/NAME into the project"),
    "model": ("/model ID", "switch the selected agent's model (default = CLI default)"),
    "provider": ("/provider NAME [MODEL]", "switch the selected agent to claude, codex, opencode, deepseek or ollama"),
    "default": ("/default PROVIDER [MODEL]", "model new workers get for that provider"),
    "coder": ("/coder [PROVIDER MODEL|off]", "route implementation work to a cheap model"),
    "deepseek-key": ("/deepseek-key [KEY|off]", "set the DeepSeek API key (stored, shown masked)"),
    "deepseek-url": ("/deepseek-url [URL|default]", "DeepSeek API base URL, e.g. for a proxy"),
    "ollama-url": ("/ollama-url [URL|default]", "Ollama endpoint URL (default http://127.0.0.1:11434)"),
    "clear": ("/clear [NAME]", "start a fresh session for the selected agent (or NAME); chat is kept"),
    "compact": ("/compact [NAME]", "summarize the conversation, then start a fresh session with it"),
    "autocompact": ("/autocompact TOKENS|off", "auto-compact when an agent's context passes TOKENS (default 150000)"),
    "login": ("/login PROVIDER [TARGET]", "sign in (opencode TARGET e.g. deepseek), then test it"),
    "test": ("/test [PROVIDER] [MODEL]", "send one tiny real prompt (default: the selected agent's model)"),
    "permissions": ("/permissions read|project|full", "what agents may do in this project without asking"),
    "skill": ("/skill load|off|add|new NAME", "manage skills for this project"),
    "skills": ("/skills", "show every skill and whether it is active"),
    "remember": ("/remember [--global] TEXT", "append a note to PROJECT_MEMORY.md, or GLOBAL_MEMORY.md for all projects"),
    "agents": ("/agents", "view or edit AGENTS.md"),
    "memory": ("/memory", "view or edit PROJECT_MEMORY.md"),
    "project": ("/project [PATH]", "switch, browse or create projects (PATH opens or creates it)"),
    "settings": ("/settings", "connections, default models, coordinator"),
    "usage": ("/usage [today|7d|all]", "local token usage summary grouped by provider and model"),
    "interrupt": ("/interrupt", "stop the selected agent's current turn"),
    "frontier": ("/frontier approve|reject ID", "user-only: approve a frontier-model request, or reject/revoke it"),
    "refresh-models": ("/refresh-models [PROVIDER|all]", "refresh the model catalog (24h auto; cached last-good kept)"),
}
REQUIRED = {"merge": 1, "new": 1, "rename": 2, "model": 1, "provider": 1, "default": 1, "login": 1, "skill": 2,
            "remember": 1, "clean": 1, "frontier": 2}
SKILL_ACTIONS = {"load": "load into this project", "off": "offload from this project",
                 "add": "add from a folder path or git URL, then load", "new": "create one and open it in $EDITOR"}
USAGE_PERIODS = ("today", "7d", "all")


def options(app, head, done):
    """Values for the next argument, as (value, note) pairs."""
    project = app.project
    if head == "coder" and not done:
        return [("off", "clear the coder route"),
                *((name, "") for name in PROVIDERS if name not in CHAT_ONLY_PROVIDERS)]
    if head in ("provider", "default", "login", "test") and not done or head == "new" and len(done) == 1:
        return [(name, "") for name in PROVIDERS]
    if head in ("close", "rename") and not done:
        names = [(name, "") for name in app.workspace.agents(project)[1:]]
        return [*names, ("all", "every worker")] if head == "close" and names else names
    if head in ("clear", "compact") and not done:
        return [(name, "") for name in app.workspace.agents(project)]
    if head == "clean" and not done:
        return [("stopped-agents", "close stopped workers and clear finished tasks and jobs")]
    if head == "frontier" and not done:
        return [("approve", "allow that worker on that model until closed or restart"), ("reject", "deny or revoke it")]
    if head == "frontier" and len(done) == 1:
        return [(str(request["id"]),
                 f"{request['worker']} {request['provider']}/{request['model']}")
                for request in app.workspace.frontier_requests(project)
                if request["status"] == "pending" or (done[0] == "reject" and request["status"] == "approved")]
    if head == "merge" and not done:
        return [(name, "") for name in app.workspace.agents(project)[1:] if app.workspace.worktree(project, name)]
    if head == "login" and done == ["opencode"]:
        return [("deepseek", "API key"), ("openai", ""), ("anthropic", "")]
    if head == "permissions" and not done:
        return list(ACCESS.items())
    if (head == "model" and not done) or (head in ("provider", "default", "coder", "test") and len(done) == 1) \
            or (head == "new" and len(done) == 2):
        provider = done[-1] if done and head != "model" else app.workspace.configured_route(project, app.role)[0]
        return [("default", "CLI default"), *((model, "") for model in app.model_list(provider))]
    if head == "usage" and not done:
        return [("today", "since local midnight"), ("7d", "last seven days"), ("all", "all recorded calls")]
    if head == "refresh-models" and not done:
        return [(name, "") for name in (*PROVIDERS, "all")]
    if head == "skill" and not done:
        return list(SKILL_ACTIONS.items())
    if head == "skill" and len(done) == 1 and done[0] in ("load", "off"):
        wanted = ("loaded",) if done[0] == "off" else ("off", "global")
        return [(s["name"], f"{s['state']} · {s['where']}") for s in knowledge.skills(project) if s["state"] in wanted]
    return []


def candidates(app, text):
    """Completions for TEXT (starting with /) as (full text, label) pairs."""
    words = text[1:].split(" ")
    if len(words) == 1:
        found = [(f"/{name} ", f"{usage}  ·  {note}") for name, (usage, note) in COMMANDS.items()
                 if name.startswith(words[0]) and name != words[0]]
        # A complete command name already lists its first argument, e.g. "/model" shows the models.
        return found + candidates(app, text + " ") if words[0] in COMMANDS else found
    head, done, prefix = words[0], words[1:-1], words[-1]
    try:
        found = options(app, head, done)
    except (OSError, ValueError):
        return []
    stem = "/" + " ".join([head, *done]) + " "
    return [(stem + value + " ", f"{value}  {note}".rstrip()) for value, note in found if value.startswith(prefix)]


def ready(text):
    """True when TEXT is already a complete, valid command, so picking it can run it."""
    head, _, rest = text[1:].strip().partition(" ")
    args = rest.split()
    if head not in COMMANDS or len(args) < REQUIRED.get(head, 0):
        return False
    if head == "clean":
        return args == ["stopped-agents"]
    if head == "permissions":
        return len(args) == 1 and args[0] in ACCESS
    if head == "usage":
        return len(args) <= 1 and (not args or args[0] in USAGE_PERIODS)
    if head == "refresh-models":
        return len(args) <= 1 and (not args or args[0] in (*PROVIDERS, "all"))
    if head == "skill":
        return len(args) == 2 and args[0] in SKILL_ACTIONS
    if head == "frontier":
        return (len(args) == 2 and args[0] in ("approve", "reject")
                and args[1].isdigit() and int(args[1]) > 0)
    return True


def switch(app, provider, model):
    model = "" if model == "default" else model
    model = app.workspace.checked_model(app.project, provider, model)
    app.workspace.set_route(app.project, app.role, provider, model)
    label = model or ("no tag selected" if provider in CHAT_ONLY_PROVIDERS else "CLI default")
    return f"{app.role} now uses {provider} / {label}. The transcript carries over."


def _ollama_endpoint_report(workspace, project=None):
    url, error = config.effective_ollama_endpoint(project, workspace.setting("", "ollama_url"))
    if error:
        return error
    origin = sanitized_endpoint(url)
    label = f"default ({origin})" if url == DEFAULT_BASE_URL else origin
    return f"Ollama endpoint: {label}."


def _format_model_age(seconds):
    if seconds is None:
        return "never"
    seconds = int(max(0, seconds))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def model_catalog_summary(workspace, project, provider):
    """Per-provider refresh/fallback status line for settings and command reports."""
    status = workspace.model_catalog_status(project, provider)
    count = len(status.get("ids") or [])
    label = f"{count} model" + ("" if count == 1 else "s")
    kind = status.get("status")
    age = _format_model_age(status.get("age"))
    source = status.get("source") or ""
    last_status = status.get("last_status")
    if kind == "fresh" and last_status == "error" and status.get("last_good"):
        text = f"stale last-good retained · {label} · last success {age}"
    elif kind == "fresh" and last_status == "fallback" and status.get("last_good"):
        text = f"cached/bundled fallback · {label} · last success {age}"
    elif kind == "fresh":
        text = f"discovery completed · {label} · last success {age}"
    elif kind == "stale":
        text = f"stale last-good retained · {label} · last success {age}"
    elif kind == "fallback":
        when = f" · last success {age}" if status.get("refreshed_at") is not None else ""
        text = f"cached/bundled fallback · {label}{when}"
    elif kind == "refreshing":
        text = "refreshing…"
    else:
        text = "unavailable"
    if source and kind not in ("unavailable", "refreshing"):
        text += f" · {source}"
    error = status.get("last_error") or ""
    if error and kind not in ("unavailable", "refreshing"):
        text += f" · last attempt failed: {error}"
    return text


def _deliver_notify(app, message):
    if hasattr(app, "notify_models_refreshed"):
        app.notify_models_refreshed(message)
    elif hasattr(app, "notify"):
        app.notify(message)


def _views_changed(app):
    if hasattr(app, "refresh_model_views"):
        app.refresh_model_views()


def _refresh_after_change(app, workspace, project, provider, auth=False):
    """Invalidate the affected catalog scope, then reuse the shared cache to refresh it."""
    workspace.invalidate_models(project, provider, auth=auth)
    if workspace.demo:
        _views_changed(app)
        return None
    return workspace.refresh_models(
        project, provider, force=True,
        when_done=lambda _future=None: _views_changed(app))


def _completion_message(workspace, project, providers):
    lines = [f"{name}: {model_catalog_summary(workspace, project, name)}" for name in providers]
    if len(lines) == 1:
        return f"Model refresh {providers[0]}: {lines[0].split(': ', 1)[1]}"
    return "Model refresh results:\n" + "\n".join(lines)


def _run_refresh_command(app, workspace, project, args):
    if len(args) > 1 or (args and args[0] not in (*PROVIDERS, "all")):
        raise ValueError("Usage: /refresh-models [claude|codex|opencode|deepseek|ollama|all]")
    if workspace.demo:
        return "Model refresh skipped in demo mode."
    if not args or args[0] != "all":
        provider = workspace.configured_route(project, app.role)[0] if not args else args[0]

        def done(_future=None, p=provider):
            _deliver_notify(app, _completion_message(workspace, project, [p]))
            _views_changed(app)

        result = workspace.refresh_models(project, provider, force=True, when_done=done)
        if result.get("status") == "skipped":
            return f"Model refresh skipped for {provider} ({result.get('reason') or 'unavailable'})."
        if result.get("joined"):
            return f"Model refresh for {provider} is already running."
        return f"Refreshing {provider} models…"
    configured = workspace.configured_providers(project)
    skipped = [name for name in PROVIDERS if name not in configured]
    lines = {}
    remaining = [len(configured)]

    def finish(provider, _future=None):
        lines[provider] = f"{provider}: {model_catalog_summary(workspace, project, provider)}"
        remaining[0] -= 1
        if remaining[0] == 0:
            report = ["Model refresh results:"]
            for name in PROVIDERS:
                if name in lines:
                    report.append(lines[name])
                elif name in skipped:
                    report.append(f"{name}: skipped (not configured)")
            _deliver_notify(app, "\n".join(report))
            _views_changed(app)

    started, joined = [], []
    for provider in configured:
        result = workspace.refresh_models(
            project, provider, force=True,
            when_done=lambda _future=None, p=provider: finish(p))
        if result.get("started"):
            started.append(provider)
        elif result.get("joined"):
            joined.append(provider)
    if not started and not joined:
        return "Model refresh skipped: no configured providers."
    parts = []
    if started:
        parts.append("refreshing " + ", ".join(started))
    if joined:
        parts.append("already running " + ", ".join(joined))
    if skipped:
        parts.append("skipping unconfigured " + ", ".join(skipped))
    return "Model refresh: " + "; ".join(parts) + "…"


def run(app, text):
    """Execute a command; returns a message for the user. Raises ValueError on bad input."""
    head, _, rest = text[1:].strip().partition(" ")
    args = rest.split()
    workspace, project = app.workspace, app.project
    if head in ("close", "rename") and app.child:
        raise ValueError("Sub-agents are read-only; select the parent agent first.")
    if head == "refresh-models":
        return _run_refresh_command(app, workspace, project, args)
    if head == "frontier":
        if (len(args) != 2 or args[0] not in ("approve", "reject")
                or not args[1].isdigit() or int(args[1]) <= 0):
            raise ValueError("Usage: /frontier approve|reject ID")
        return workspace.decide_frontier(project, int(args[1]), args[0])
    if head == "model":
        if len(args) != 1:
            raise ValueError("Usage: /model ID   (Tab completes, 'default' = CLI default)")
        return switch(app, workspace.configured_route(project, app.role)[0], args[0])
    if head == "new":
        if not 1 <= len(args) <= 3 or (len(args) > 1 and args[1] not in PROVIDERS):
            raise ValueError("Usage: /new NAME [claude|codex|opencode|deepseek|ollama] [MODEL]")
        name, provider = args[0], args[1] if len(args) > 1 else "claude"
        if not WORKER_NAME.fullmatch(name) or name == "coordinator":
            raise ValueError(f"{name!r} is not a valid agent name (lowercase letters, digits, '-'; max 32).")
        if name in workspace.agents(project):
            raise ValueError(f"An agent named {name} already exists.")
        model = args[2] if len(args) > 2 else workspace.default_model(project, provider)
        model = "" if model == "default" else model
        model = workspace.checked_model(project, provider, model)
        assigned = workspace.add_workers(project, [(name, provider, model)])
        assigned_name = assigned[0] if assigned else name
        app.select(project, assigned_name)
        if assigned_name != name:
            return (f"{name} was closed; assigned {assigned_name} ({provider}). "
                    "Your next message goes to it.")
        return f"{name} ({provider}) is ready; your next message goes to it."
    if head == "clean":
        if args != ["stopped-agents"]:
            raise ValueError("Usage: /clean stopped-agents")
        return app.clean_stopped_agents(project)
    if head == "close":
        if args == ["all"]:
            app.close_all(project)
            return ""
        name = args[0] if args else app.role
        if len(args) > 1 or name not in workspace.agents(project)[1:]:
            raise ValueError("Usage: /close [WORKER|all]   (the coordinator cannot be closed)")
        app.close_agent(project, name)
        return ""
    if head == "merge":
        if len(args) != 1:
            raise ValueError("Usage: /merge WORKER")
        return workspace.merge(project, args[0])
    if head == "rename":
        if not 1 <= len(args) <= 2:
            raise ValueError("Usage: /rename [WORKER] NEW")
        old, new = (app.role, args[0]) if len(args) == 1 else args
        workspace.rename(project, old, new)
        app.renamed(project, old, new)
        return f"{old} is now {new}."
    if head == "provider":
        if not 1 <= len(args) <= 2 or args[0] not in PROVIDERS:
            raise ValueError("Usage: /provider claude|codex|opencode|deepseek|ollama [MODEL]")
        return switch(app, args[0], args[1] if len(args) == 2 else workspace.default_model(project, args[0]))
    if head == "default":
        if not 1 <= len(args) <= 2 or args[0] not in PROVIDERS:
            raise ValueError("Usage: /default claude|codex|opencode|deepseek|ollama [MODEL]")
        model = "" if len(args) == 1 or args[1] == "default" else args[1]
        workspace.set_default_model(project, args[0], model)
        fallback = "no tag selected" if args[0] in CHAT_ONLY_PROVIDERS else "the CLI default"
        return f"New {args[0]} workers use {model or fallback}."
    if head == "coder":
        if args == ["off"]:
            workspace.save_setting("", "coder", "")
            return "Coder route off."
        if not args:
            current = workspace.setting("", "coder")
            return f"Coder route: {current}" if current else "Coder route off."
        if not 1 <= len(args) <= 2 or args[0] not in PROVIDERS:
            raise ValueError("Usage: /coder [claude|codex|opencode|deepseek [MODEL]|off]")
        if args[0] in CHAT_ONLY_PROVIDERS:
            raise ValueError(f"{args[0]} is chat-only and cannot take implementation work.")
        provider, model = args[0], args[1] if len(args) == 2 else ""
        model = "" if model == "default" else model
        workspace.check_model(project, provider, model)
        workspace.save_setting("", "coder", f"{provider} {model}".strip())
        return f"Coder route: {provider} {model or 'CLI default'}."
    if head == "clear":
        name = args[0] if args else app.role
        if len(args) > 1 or name not in workspace.agents(project):
            raise ValueError("Usage: /clear [NAME]")
        if (project, name) in workspace.active:
            raise ValueError(f"{name} is running. Wait for it or interrupt it first.")
        workspace.clear_session(project, name)
        workspace.add(project, name, "System", "Context cleared. The next message starts a fresh session.")
        return ""
    if head == "compact":
        name = args[0] if args else app.role
        if len(args) > 1 or name not in workspace.agents(project):
            raise ValueError("Usage: /compact [NAME]")
        if (project, name) in workspace.active:
            raise ValueError(f"{name} is running. Wait for it or interrupt it first.")
        workspace.compact(project, name)
        return ""
    if head == "autocompact":
        if not args:
            current = workspace.setting("", "autocompact", "150000")
            return f"Auto-compact {'off' if current == '0' else f'at {current} tokens'}."
        if len(args) != 1 or (args[0] != "off" and not args[0].isdigit()):
            raise ValueError("Usage: /autocompact TOKENS|off")
        value = "0" if args[0] == "off" else args[0]
        workspace.save_setting("", "autocompact", value)
        return f"Auto-compact {'off' if value == '0' else f'at {value} tokens'}."
    if head == "login":
        if not 1 <= len(args) <= 2 or args[0] not in PROVIDERS:
            raise ValueError("Usage: /login claude|codex|opencode|deepseek|ollama [TARGET]")
        if args[0] == "ollama":
            raise ValueError("Ollama needs no login; set the endpoint with /ollama-url [URL].")
        if args[0] == "deepseek":
            raise ValueError("DeepSeek uses an API key: /deepseek-key KEY")
        command = AUTH_COMMANDS[args[0]][1] + args[1:2]
        app.run_login(args[0], command)
        return ""
    if head == "deepseek-key":
        if not args:
            key = os.environ.get("DEEPSEEK_API_KEY")
            if key:
                stored = workspace.setting("", "deepseek_key")
                source = "setting" if stored == key else "environment"
                return f"DeepSeek key: {'…' + key[-4:]} (from {source})."
            return "No DeepSeek key is set."
        if len(args) != 1:
            raise ValueError("Usage: /deepseek-key [KEY|off]")
        key = args[0]
        if key == "off":
            workspace.save_setting("", "deepseek_key", "")
            os.environ.pop("DEEPSEEK_API_KEY", None)
            workspace.models.pop("deepseek", None)
            _refresh_after_change(app, workspace, project, "deepseek", auth=True)
            return "DeepSeek key cleared."
        workspace.save_setting("", "deepseek_key", key)
        os.environ["DEEPSEEK_API_KEY"] = key
        workspace.models.pop("deepseek", None)
        _refresh_after_change(app, workspace, project, "deepseek", auth=True)
        return f"DeepSeek key saved ({'…' + key[-4:]})."
    if head == "deepseek-url":
        if not args:
            url = os.environ.get("DEEPSEEK_BASE_URL") or workspace.setting("", "deepseek_url")
            return f"DeepSeek base URL: {url}" if url else "DeepSeek base URL: default (https://api.deepseek.com)."
        if len(args) != 1:
            raise ValueError("Usage: /deepseek-url [URL|default]")
        url = args[0]
        if url == "default":
            workspace.save_setting("", "deepseek_url", "")
            os.environ.pop("DEEPSEEK_BASE_URL", None)
            workspace.models.pop("deepseek", None)
            _refresh_after_change(app, workspace, project, "deepseek")
            return "DeepSeek base URL: default (https://api.deepseek.com)."
        if not url.startswith(("http://", "https://")):
            raise ValueError("The URL must start with http:// or https://.")
        workspace.save_setting("", "deepseek_url", url)
        os.environ["DEEPSEEK_BASE_URL"] = url
        workspace.models.pop("deepseek", None)
        _refresh_after_change(app, workspace, project, "deepseek")
        return f"DeepSeek base URL: {url}."
    if head == "ollama-url":
        if not args:
            return _ollama_endpoint_report(workspace, project)
        if len(args) != 1:
            raise ValueError("Usage: /ollama-url [URL|default]")
        url = args[0]
        if url == "default":
            workspace.save_setting("", "ollama_url", "")
            os.environ.pop("OLLAMA_BASE_URL", None)
            workspace.models.pop("ollama", None)
            _refresh_after_change(app, workspace, project, "ollama")
            return _ollama_endpoint_report(workspace, project)
        resolved, error = resolve_ollama_url(url)
        if error:
            raise ValueError(error)
        workspace.save_setting("", "ollama_url", resolved)
        os.environ["OLLAMA_BASE_URL"] = resolved
        workspace.models.pop("ollama", None)
        _refresh_after_change(app, workspace, project, "ollama")
        return f"Ollama endpoint: {sanitized_endpoint(resolved)}."
    if head == "test":
        provider = args[0] if args else workspace.configured_route(project, app.role)[0]
        if len(args) > 2 or provider not in PROVIDERS:
            raise ValueError("Usage: /test [claude|codex|opencode|deepseek|ollama] [MODEL]")
        model = args[1] if len(args) == 2 else None
        app.check_provider(provider, "" if model == "default" else model)
        return f"Testing {provider}…"
    if head == "permissions":
        if len(args) != 1 or args[0] not in ACCESS:
            current = workspace.setting(project, "permissions", "project")
            raise ValueError(f"Now: {current}. Usage: /permissions read|project|full")
        workspace.save_setting(project, "permissions", args[0])
        return f"Agents in {project.name}: {ACCESS[args[0]]}. Applies from their next turn."
    if head == "skill":
        return skill(app, args)
    if head in ("skills", "agents", "memory"):
        app.open_project_screen({"skills": "skills", "agents": "AGENTS-md", "memory": "PROJECT_MEMORY-md"}[head])
        return ""
    if head == "remember":
        body = rest.strip()
        words = body.split(None, 1)
        is_global = words[:1] == ["--global"]
        if is_global:
            body = words[1] if len(words) > 1 else ""
        if not body.strip():
            raise ValueError("Usage: /remember [--global] TEXT")
        line = f"- {datetime.date.today()} ({app.role}): {' '.join(body.split())}\n"
        if is_global:
            target = knowledge.global_memory()
            target.parent.mkdir(parents=True, exist_ok=True)
            needs_newline = False
            if target.is_file() and target.stat().st_size:
                with target.open("rb") as existing:
                    existing.seek(-1, os.SEEK_END)
                    needs_newline = existing.read(1) != b"\n"
            with target.open("a") as stream:
                stream.write(("\n" if needs_newline else "") + line)
            app.refresh_knowledge()
            return ("Saved to GLOBAL_MEMORY.md. Every agent in every project reads it from its next "
                    "turn or session.")
        with (project / "PROJECT_MEMORY.md").open("a") as stream:
            stream.write(line)
        app.refresh_knowledge()
        return "Saved to PROJECT_MEMORY.md. Every agent reads it on its next turn."
    if head == "project":
        if not rest.strip():
            app.action_projects()
            return ""
        path = Path(rest.strip()).expanduser().resolve()
        if path.is_file():
            raise ValueError(f"{path} is a file.")
        created = not path.exists()
        path.mkdir(parents=True, exist_ok=True)
        app.open_project(path)
        return f"{'Created and opened' if created else 'Opened'} {path}."
    if head == "usage":
        if len(args) > 1 or (args and args[0] not in USAGE_PERIODS):
            raise ValueError("Usage: /usage [today|7d|all]")
        return _usage_report(workspace, project, args[0] if args else "today")
    if head == "settings":
        app.action_settings()
        return ""
    if head == "interrupt":
        app.action_interrupt()
        return ""
    raise ValueError(f"Unknown command /{head}. Type / to see the commands.")


def _usage_report(workspace, project, period):
    """Render the local token usage summary for PERIOD."""
    now = datetime.datetime.now()
    since = None
    label = "all recorded calls"
    if period == "today":
        since = datetime.datetime.combine(now.date(), datetime.time.min).timestamp()
        label = f"today ({now.date()})"
    elif period == "7d":
        since = now.timestamp() - 7 * 86400
        label = "last 7 days"
    summary = workspace.usage_summary(project, since=since)

    def show(value):
        return "unknown" if value is None else str(value)

    def hit_rate(value):
        return "unknown" if value is None else f"{value * 100:.1f}%"

    def stamp(value):
        return "unknown" if value is None else datetime.datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")

    def detail(entry):
        return (f"{entry['calls']} calls · input {show(entry['input_tokens'])} · "
                f"cache hit {show(entry['cache_hit_tokens'])} · "
                f"cache miss {show(entry['cache_miss_tokens'])} · "
                f"output {show(entry['output_tokens'])} · "
                f"cache hit rate {hit_rate(entry['cache_hit_rate'])} · "
                f"incomplete usage {entry['incomplete']}")

    if not summary["calls"]:
        return f"Usage {label}: no API calls recorded."
    lines = [
        f"Usage {label}: {detail(summary)} · "
        f"range {stamp(summary['start'])} to {stamp(summary['end'])}"
    ]
    for group in summary["groups"]:
        provider = group["provider"] or "unknown"
        model = group["model"] or "unknown"
        lines.append(f"{provider}/{model}: {detail(group)}")
    return "\n".join(lines)


def skill(app, args):
    if len(args) != 2 or args[0] not in SKILL_ACTIONS:
        raise ValueError("Usage: /skill load|off|add|new NAME   (add takes a folder or git URL)")
    action, name = args
    if action == "add":
        app.run_skill_add(name)
        return f"Adding skills from {name}…"
    if action == "new":
        path = knowledge.create(name)
        app.edit_file(path)
        action = "load"
    found = {entry["name"]: entry for entry in knowledge.skills(app.project)}
    if name not in found:
        raise ValueError(f"No skill named {name}. /skills lists them; /skill add imports new ones.")
    if action == "off":
        if found[name]["state"] != "loaded":
            raise ValueError(f"{name} is {found[name]['state']}; only skills loaded here can be offloaded.")
        app.set_skill(app.project, found[name], False)
    else:
        app.set_skill(app.project, found[name], True)
    app.refresh_knowledge()
    return f"{name} {'offloaded' if action == 'off' else 'loaded for Claude, Codex and OpenCode'} in this project."
