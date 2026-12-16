"""Project configuration: hidden .agenthandler.yaml, with legacy .agenthandler.json fallback.

The YAML file lives in the project root, next to the legacy JSON file. It is a
defaults layer only: explicit database settings (the slash commands, Settings
screen and worker routes) keep precedence over it.

Supported YAML is the small declarative subset AgentHandler needs: nested
mappings, simple ``- item`` lists, quoted/plain scalars, booleans, numbers and
comments. No third-party YAML dependency is required. A JSON object is also
valid YAML, and the legacy .agenthandler.json file is still read when no YAML
file exists.
"""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from .ollama import DEFAULT_BASE_URL, opener as ollama_opener, resolve_ollama_url, sanitized_endpoint

PROJECT_CONFIG = ".agenthandler.yaml"
LEGACY_PROJECT_CONFIG = ".agenthandler.json"

# Ollama server launching. The executable and the base environment come from the
# user's system configuration (PATH, OLLAMA_BINARY, os.environ), never from the
# project's YAML/JSON, which an untrusted repository can commit.
OLLAMA_BINARY_NAME = "ollama"
OLLAMA_BINARY_ENV = "OLLAMA_BINARY"
DEFAULT_STARTUP_TIMEOUT = 10.0
MIN_STARTUP_TIMEOUT = 0.1
MAX_STARTUP_TIMEOUT = 300.0
_UNSAFE_ENV_PREFIXES = ("LD_", "DYLD_")
_UNSAFE_ENV_NAMES = frozenset({
    "BASH_ENV", "ENV", "CDPATH", "IFS", "PROMPT_COMMAND", "ZDOTDIR",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE",
    "NODE_OPTIONS", "NODE_PATH", "PERL5LIB", "PERL5OPT", "RUBYOPT", "RUBYLIB",
    "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR",
    "GIT_CONFIG", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_SSH_COMMAND",
})


class ConfigError(ValueError):
    """A project config file could not be parsed or has an invalid shape."""


def _strip_comment(line):
    quote = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if quote:
            if char == "\\" and quote == '"':
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _scalar(text, where):
    text = text.strip()
    if not text:
        return None
    if text[0] == '"':
        if len(text) < 2 or text[-1] != '"':
            raise ConfigError(f"{where}: unterminated quoted string")
        try:
            return json.loads(text)
        except ValueError as error:
            raise ConfigError(f"{where}: invalid quoted string") from error
    if text[0] == "'":
        if len(text) < 2 or text[-1] != "'":
            raise ConfigError(f"{where}: unterminated quoted string")
        return text[1:-1].replace("''", "'")
    lowered = text.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "~"):
        return None
    if re.fullmatch(r"[-+]?\d+", text):
        try:
            return int(text)
        except ValueError:
            pass
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)", text):
        try:
            return float(text)
        except ValueError:
            pass
    return text


def _yaml_lines(text, name):
    lines = []
    for number, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ConfigError(f"{name}:{number}: indentation must use spaces, not tabs")
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip() or cleaned.strip() in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip(), number))
    return lines


def _parse_yaml_block(lines, index, indent, name):
    if index >= len(lines):
        return {}, index
    is_list = lines[index][1].startswith("- ") or lines[index][1] == "-"
    container = [] if is_list else {}
    while index < len(lines):
        current_indent, text, number = lines[index]
        if current_indent < indent:
            break
        if current_indent > indent:
            raise ConfigError(f"{name}:{number}: unexpected indentation")
        where = f"{name}:{number}"
        if is_list:
            if not (text == "-" or text.startswith("- ")):
                break
            value_text = text[1:].strip()
            if value_text:
                container.append(_scalar(value_text, where))
                index += 1
            elif index + 1 < len(lines) and lines[index + 1][0] > indent:
                value, index = _parse_yaml_block(lines, index + 1, lines[index + 1][0], name)
                container.append(value)
            else:
                container.append(None)
                index += 1
            continue
        if text == "-" or text.startswith("- "):
            raise ConfigError(f"{where}: unexpected list item")
        key, separator, rest = text.partition(":")
        key = key.strip()
        if not separator or not key:
            raise ConfigError(f"{where}: expected 'key: value'")
        if key in container:
            raise ConfigError(f"{where}: duplicate key {key!r}")
        if rest.strip():
            container[key] = _scalar(rest, where)
            index += 1
        elif index + 1 < len(lines) and lines[index + 1][0] > indent:
            value, index = _parse_yaml_block(lines, index + 1, lines[index + 1][0], name)
            container[key] = value
        else:
            container[key] = None
            index += 1
    return container, index


def parse_yaml(text, name="config.yaml"):
    """Parse the supported YAML subset into Python data; raises ConfigError."""
    lines = _yaml_lines(text, name)
    if not lines:
        return {}
    if lines[0][0] != 0:
        raise ConfigError(f"{name}:{lines[0][2]}: top-level keys must not be indented")
    value, index = _parse_yaml_block(lines, 0, 0, name)
    if index != len(lines):
        raise ConfigError(f"{name}:{lines[index][2]}: could not parse the remaining content")
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: the top level must be a mapping")
    return value


def project_config_path(project):
    """The canonical project config path for PROJECT, or None when there is none."""
    if not project:
        return None
    root = Path(project)
    yaml_path = root / PROJECT_CONFIG
    if yaml_path.is_file():
        return yaml_path
    legacy = root / LEGACY_PROJECT_CONFIG
    return legacy if legacy.is_file() else None


def load_project_config(project):
    """Read the project YAML (or legacy JSON fallback); return a dict or {}."""
    path = project_config_path(project)
    if path is None:
        return {}
    try:
        text = path.read_text()
    except OSError as error:
        raise ConfigError(f"{path.name}: cannot read project config: {error}") from error
    if path.suffix == ".json":
        try:
            data = json.loads(text)
        except ValueError as error:
            raise ConfigError(f"{path.name}: invalid JSON") from error
    else:
        data = parse_yaml(text, path.name)
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: the top level must be a mapping")
    return data


def _mapping(value, label):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a mapping")
    return value


def ollama_config(project=None):
    """Normalized ``ollama`` configuration: endpoint, model and server settings."""
    if not project:
        return {"endpoint": None, "model": "", "server": {}}
    config = load_project_config(project)
    section = _mapping(config.get("ollama"), "ollama")
    endpoint = section.get("endpoint")
    if endpoint is not None and not isinstance(endpoint, str):
        raise ConfigError("ollama.endpoint must be a string")
    model = section.get("model")
    if model is not None and not isinstance(model, str):
        raise ConfigError("ollama.model must be a string")
    server = _mapping(section.get("server"), "ollama.server")
    return {"endpoint": endpoint or None, "model": (model or "").strip(), "server": server}


def project_model(project, provider):
    """The project config default model for PROVIDER, or '' (database still wins)."""
    if provider != "ollama":
        return ""
    return ollama_config(project)["model"]


def effective_ollama_endpoint(project=None, saved=""):
    """``(url, error)`` using established precedence.

    Explicit database/env settings (``OLLAMA_BASE_URL`` or the saved global
    ``ollama_url`` setting) win, then the project YAML endpoint, then the
    legacy ``OLLAMA_HOST`` variable, then the loopback default.
    """
    explicit = os.environ.get("OLLAMA_BASE_URL") or saved
    if explicit:
        return resolve_ollama_url(explicit, allow_bare=False)
    if project:
        try:
            configured = ollama_config(project)["endpoint"]
        except ConfigError as error:
            return None, str(error)
        if configured:
            return resolve_ollama_url(configured, allow_bare=False)
    host = os.environ.get("OLLAMA_HOST")
    if host:
        return resolve_ollama_url(host, allow_bare=True)
    return DEFAULT_BASE_URL, ""


def _loopback_host(host):
    return host in ("localhost", "127.0.0.1", "::1")


def _inside_project(path, project):
    if not project:
        return False
    try:
        return Path(path).resolve().is_relative_to(Path(project).resolve())
    except (OSError, ValueError):
        return True  # unresolvable: treat as untrusted


def _trusted_search_dirs(project=None):
    """System PATH directories, minus relative entries and anything inside PROJECT."""
    raw = os.environ.get("PATH") or os.defpath
    directories = []
    for entry in raw.split(os.pathsep):
        if not entry or not os.path.isabs(entry):
            continue  # '' or a relative entry resolves against the cwd, which may be the project
        if _inside_project(entry, project) or entry in directories:
            continue
        directories.append(entry)
    return directories


def trusted_ollama_binary(project=None):
    """Resolve the Ollama executable from trusted system configuration, never the project.

    ``OLLAMA_BINARY`` (user environment) or the fixed ``ollama`` command is looked
    up in the inherited PATH, with relative and project directories removed; an
    explicit override must be an absolute path outside the project. A ``binary``
    key in the project's YAML/JSON is ignored. Returns '' when nothing safe is
    found.
    """
    override = (os.environ.get(OLLAMA_BINARY_ENV) or "").strip()
    if override and (os.sep in override or (os.altsep and os.altsep in override)):
        candidate = Path(override).expanduser()
        if not candidate.is_absolute() or _inside_project(candidate, project):
            return ""
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
        except OSError:
            return ""
        return ""
    directories = _trusted_search_dirs(project)
    if not directories:
        return ""
    found = shutil.which(override or OLLAMA_BINARY_NAME, path=os.pathsep.join(directories))
    if not found or _inside_project(found, project):
        return ""
    return found


def _startup_timeout(value):
    """A finite, positive, bounded timeout in seconds; malformed values use the default."""
    if value is None or isinstance(value, bool):
        return DEFAULT_STARTUP_TIMEOUT
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_STARTUP_TIMEOUT
    if not math.isfinite(seconds) or seconds <= 0:
        return DEFAULT_STARTUP_TIMEOUT
    return min(max(seconds, MIN_STARTUP_TIMEOUT), MAX_STARTUP_TIMEOUT)


def _env_text(value, label):
    """An environment value safe to hand to a child process (no control characters)."""
    text = str(value)
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in text):
        raise ConfigError(f"{label} contains control characters")
    return text


def _inherited_env(base=None):
    """The trusted part of BASE (os.environ by default), minus loader/interpreter injection."""
    env = {}
    for name, value in dict(os.environ if base is None else base).items():
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        if name in _UNSAFE_ENV_NAMES or name.startswith(_UNSAFE_ENV_PREFIXES):
            continue
        env[name] = value
    return env


def ollama_server_spec(project=None):
    """Resolved server settings from the project YAML, or None when not configured.

    Everything except the executable and the inherited environment is validated
    project configuration; the executable is resolved separately from trusted
    system configuration by ``trusted_ollama_binary``.
    """
    try:
        ollama = ollama_config(project)
    except ConfigError:
        return None
    server = ollama["server"]
    if not server:
        return None
    endpoint, error = effective_ollama_endpoint(project)
    if error:
        return {"error": error}
    parsed = urllib.parse.urlsplit(endpoint)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 11434)
    authority = f"[{host}]" if ":" in host else host
    if not _loopback_host(host):
        return {"error": f"Ollama server config only launches a local server; endpoint {sanitized_endpoint(endpoint)} is not loopback."}
    models = server.get("models")
    if models is not None and not isinstance(models, str):
        return {"error": "ollama.server.models must be a path string"}
    try:
        models_path = _env_text(str(Path(models).expanduser()), "ollama.server.models") if models else ""
    except ConfigError as error:
        return {"error": str(error)}
    spec = {
        "endpoint": endpoint,
        "host": host,
        "port": port,
        "authority": f"{authority}:{port}",
        "models": models_path,
        "noprune": bool(server.get("noprune", False)),
        "no_cloud": bool(server.get("no_cloud", False)),
        "startup_timeout": _startup_timeout(server.get("startup_timeout", DEFAULT_STARTUP_TIMEOUT)),
        "binary": trusted_ollama_binary(project),
    }
    return spec


def ollama_server_env(project=None, base=None):
    """Environment variables that make ``ollama serve`` use the YAML server settings.

    Only the four Ollama variables derived from validated spec fields are added;
    everything else comes from the inherited environment with loader/interpreter
    injection variables removed. The project YAML cannot set other variables.
    """
    spec = ollama_server_spec(project)
    if not spec or spec.get("error"):
        return None, (spec or {}).get("error", "No Ollama server configuration.")
    env = _inherited_env(base)
    env["OLLAMA_HOST"] = spec["authority"]
    if spec["models"]:
        env["OLLAMA_MODELS"] = spec["models"]
    if spec["noprune"]:
        env["OLLAMA_NOPRUNE"] = "1"
    if spec["no_cloud"]:
        env["OLLAMA_NO_CLOUD"] = "1"
    return env, ""


def _endpoint_ready(endpoint, timeout=1.0):
    try:
        with ollama_opener().open(endpoint + "/api/tags", timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True  # a response means something is listening
    except (OSError, ValueError, urllib.error.URLError):
        return False


def ensure_ollama_server(project=None):
    """Start the configured local Ollama server if it is not already reachable.

    Returns ``''`` when no server is configured, it is already running, or it
    started successfully; otherwise a short diagnostic. Only loopback endpoints
    are launched. The executable comes from trusted system configuration (never
    the project YAML/JSON), and the detached process gets OLLAMA_HOST/OLLAMA_MODELS
    from the validated project YAML so no shell exports are needed.
    """
    spec = ollama_server_spec(project)
    if spec is None:
        return ""
    if spec.get("error"):
        return spec["error"]
    if spec["models"] and not Path(spec["models"]).is_dir():
        return f"Ollama model store not found: {spec['models']}"
    if _endpoint_ready(spec["endpoint"]):
        return ""
    binary = spec["binary"]
    if not binary:
        return f"Ollama executable not found: {OLLAMA_BINARY_NAME}"
    env, error = ollama_server_env(project)
    if error:
        return error
    try:
        process = subprocess.Popen([binary, "serve"], env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
    except OSError as error:
        return f"Could not start Ollama server: {error}"
    deadline = time.monotonic() + spec["startup_timeout"]
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return f"Ollama server exited with status {process.returncode}; check model store and endpoint."
        if _endpoint_ready(spec["endpoint"], timeout=0.3):
            return ""
        time.sleep(0.1)
    return f"Ollama server did not become ready at {sanitized_endpoint(spec['endpoint'])}."
