"""Translate agent CLI events into conversation updates."""

import base64
import concurrent.futures
from collections import defaultdict
import gzip
import http.client
import json
import math
import os
import queue
from itertools import product
from pathlib import Path
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import tempfile
import sys
import threading
import time
import urllib.error
import urllib.request

from . import config
from .ollama import DEFAULT_BASE_URL as OLLAMA_BASE_URL
from . import clipboard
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
        "sonnet", "haiku", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6",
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
# Offline fallback only: the price catalog classifies newer frontier models by itself.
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


# Price awareness: a small extract of https://models.dev/api.json (USD per 1M tokens), treated as
# untrusted. It only widens the allowlist with plain versioned models of approved families, and adds
# plain versioned frontier models, which always need the user's approval whatever their price.
PRICE_URL = "https://models.dev/api.json"
PRICE_MAX_BYTES = 20_000_000
_PRICE_SPECS = {  # provider -> (models.dev vendor, strict id pattern, family prefix)
    "codex": ("openai", re.compile(r"gpt-\d+(?:\.\d+)*-(sol|luna|terra|astra)"), "gpt-"),
    "claude": ("anthropic", re.compile(r"claude-(sonnet|haiku|opus|fable)-\d+(?:-\d+)*"), "claude-"),
    "deepseek": ("deepseek", re.compile(r"deepseek-(flash)|deepseek-v\d+(?:\.\d+)*-(pro)"), "deepseek-"),
}
_PRICE_KEYS = ("input", "output", "cache_read")
_FRONTIER_FAMILIES = ("astra", "opus", "fable")
_OPENCODE_CATALOG = {"openai": "codex", "claude-agent": "claude"}  # opencode vendor -> catalog provider
_PRICES = {}  # provider -> {id: {"family", "release_date", "cost": {input, output, cache_read}}}
_PROBED = set()  # Claude ids a background `claude -p` probe has proven usable


def _price_family(provider, model):
    """Family of a plain versioned MODEL of a known family, '' for variants."""
    spec = _PRICE_SPECS.get(provider)
    match = spec and isinstance(model, str) and spec[1].fullmatch(model)
    if not match:
        return ""
    return spec[2] + next(group for group in match.groups() if group)


def _clean_prices(provider, models):
    """Keep only valid entries of MODELS (catalog or persisted shape); anything odd is dropped."""
    out = {}
    for model, entry in (models.items() if isinstance(models, dict) else ()):
        if not isinstance(entry, dict):
            continue
        family, cost, date = _price_family(provider, model), entry.get("cost"), entry.get("release_date")
        if not family or entry.get("family") != family or not isinstance(cost, dict) or \
                not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        values = [cost.get(key) for key in _PRICE_KEYS]
        if all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values):
            out[model] = {"family": family, "release_date": date, "cost": dict(zip(_PRICE_KEYS, values))}
    return out


def price_extract(data):
    """The needed part of a models.dev document, {} when it is unusable."""
    out = {}
    for provider, (vendor, _, _) in _PRICE_SPECS.items():
        vendor_data = data.get(vendor) if isinstance(data, dict) else None
        models = vendor_data.get("models") if isinstance(vendor_data, dict) else None
        if prices := _clean_prices(provider, models):
            out[provider] = prices
    return out


def set_price_catalog(extract):
    """Install a (re-validated) extract; the fixed lists stay the offline baseline."""
    global _PRICES
    extract = extract if isinstance(extract, dict) else {}
    _PRICES = {provider: prices for provider in _PRICE_SPECS
               if (prices := _clean_prices(provider, extract.get(provider)))}


def set_probed_models(ids):
    global _PROBED
    _PROBED = set(ids)


def price(provider, model):
    """(input, cached, output) USD per 1M tokens for MODEL, or None when unknown."""
    entry = _PRICES.get(provider, {}).get(model)
    return tuple(entry["cost"][key] for key in ("input", "cache_read", "output")) if entry else None


def fetch_price_catalog(url=PRICE_URL):
    """Download and reduce the public price catalog (worker thread only). Raises on any failure."""
    request = urllib.request.Request(url, headers={"User-Agent": "agenthandler", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.headers.get("Content-Encoding") == "gzip":  # the cap applies to the decompressed size
            response = gzip.GzipFile(fileobj=response)
        raw = response.read(PRICE_MAX_BYTES + 1)
    if len(raw) > PRICE_MAX_BYTES:
        raise ValueError("price catalog too large")
    if not (extract := price_extract(json.loads(raw))):
        raise ValueError("price catalog has no usable models")
    return extract


def run_daemon(function, *args):
    """Run FUNCTION in a daemon thread and return a Future; quitting never waits for it."""
    future = concurrent.futures.Future()
    def target():
        try:
            future.set_result(function(*args))
        except BaseException as error:
            future.set_exception(error)
    threading.Thread(target=target, daemon=True).start()
    return future


def probe_claude_model(model):
    """True when `claude -p` answers with MODEL; no tools, empty temporary folder (worker thread)."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            result = subprocess.run(
                ["claude", "-p", "--tools", "", "--no-session-persistence", "--model", model,
                 "Reply with exactly: OK"], cwd=folder, capture_output=True, text=True, timeout=120,
                stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return False
    return result.returncode == 0 and bool(result.stdout.strip())


def _not_dearer(new, old):
    return all(new["cost"][key] <= old["cost"][key] for key in _PRICE_KEYS)


def _newest_fixed(provider, family):
    """The priced fixed-allowlist model of FAMILY with the latest release date, or ''."""
    prices = _PRICES.get(provider, {})
    return max((m for m in AGENT_AFFORDABLE_MODELS[provider] if m in prices and prices[m]["family"] == family),
               key=lambda m: (prices[m]["release_date"], m), default="")


def _catalog_affordable(provider, model):
    """A catalog model no dearer than the newest priced fixed-allowlist model of its family."""
    prices = _PRICES.get(provider, {})
    entry = prices.get(model)
    base = entry and _newest_fixed(provider, entry["family"])
    return bool(base) and _not_dearer(entry, prices[base])


def _catalog_frontier(provider, model):
    if provider == "opencode":
        vendor, _, model = model.partition("/")
        provider = _OPENCODE_CATALOG.get(vendor)
    entry = _PRICES.get(provider, {}).get(model)
    return bool(entry) and entry["family"].rpartition("-")[2] in _FRONTIER_FAMILIES


def with_catalog_frontier(provider, ids):
    """IDS plus the catalog's frontier models, for pickers; an unknown (empty) list stays empty."""
    if provider == "opencode":
        vendors = {model.partition("/")[0] for model in ids}
        catalog = [f"{vendor}/{model}" for vendor, source in _OPENCODE_CATALOG.items() if vendor in vendors
                   for model in _PRICES.get(source, {})]
    else:
        catalog = _PRICES.get(provider, {})
    extras = sorted((m for m in catalog if _catalog_frontier(provider, m)), reverse=True)
    return list(dict.fromkeys([*ids, *extras])) if ids else ids


def newest_frontier(provider, ids, per_family=2):
    """The highest-versioned PER_FAMILY frontier ids of each family in IDS; bare aliases are skipped."""
    def version(model):  # 8-digit release stamps are not version parts
        return [int(n) for n in re.findall(r"\d+", model) if len(n) < 8], model
    found = defaultdict(list)
    for model in sorted((m for m in ids if "-" in m and is_frontier_model(provider, m)),
                        key=version, reverse=True):
        found[next((f for f in _FRONTIER_FAMILIES if f in model), "")].append(model)
    return [model for models in found.values() for model in models[:per_family]]


def _available(provider, model, supported, probing=False):
    if provider == "claude":  # the CLI's own list lags behind new models
        return probing or model in _PROBED or model in (supported or ())
    return model in (supported or ())


def default_candidate(provider, supported=None, probing=False):
    """(model, dearer, base): of the available models of the default's family released after BASE
    (the first default, or the newest fixed model for an alias), MODEL is the newest one no dearer
    than BASE and DEARER the newest overall when it is dearer."""
    prices, first = _PRICES.get(provider, {}), AGENT_DEFAULT_MODELS.get(provider, ("",))[0]
    base = _newest_fixed(provider, "claude-" + first) if first in ("sonnet", "haiku") else first
    if base not in prices:
        return "", "", ""
    newer = sorted((m for m, e in prices.items() if e["family"] == prices[base]["family"] and m != first
                    and e["release_date"] >= prices[base]["release_date"]
                    and _available(provider, m, supported, probing)),
                   key=lambda m: (prices[m]["release_date"], m), reverse=True)
    chosen = next((m for m in newer if _not_dearer(prices[m], prices[base])), "")
    dearer = newer[0] if newer and newer[0] != chosen and not _not_dearer(prices[newer[0]], prices[base]) else ""
    return chosen, dearer, base


def catalog_extras(provider, supported=None):
    """Allowed, available catalog ids missing from the CLI's own list, newest first."""
    prices = _PRICES.get(provider, {})
    return sorted((m for m in prices if m not in (supported or ()) and _available(provider, m, supported)
                   and (m in AGENT_AFFORDABLE_MODELS[provider] or _catalog_affordable(provider, m))),
                  key=lambda m: (prices[m]["release_date"], m), reverse=True)


def _known_model_kind(provider, model):
    """'affordable', 'frontier' or '' for MODEL in PROVIDER's explicit supported mapping."""
    if model in AGENT_AFFORDABLE_MODELS.get(provider, ()):
        return "affordable"
    if model in AGENT_FRONTIER_MODELS.get(provider, ()) or _catalog_frontier(provider, model):
        return "frontier"
    return "affordable" if _catalog_affordable(provider, model) else ""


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
    chosen = default_candidate(provider, supported)[0]
    if chosen and agent_model_allowed(provider, chosen, supported):
        return chosen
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


IMAGE_PROVIDERS = frozenset({"codex", "claude"})


def accepts_images(provider):
    """Whether PROVIDER can attach screenshot files to a turn."""
    return provider in IMAGE_PROVIDERS


def image_support_error(provider):
    """Clear user-facing feedback for a route that cannot accept image attachments."""
    if provider == "demo":
        return "Demo mode cannot attach images."
    return f"{provider} cannot attach images. Switch to codex or claude, or remove the attached image(s)."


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
    if not isinstance(entries, list):
        return [], _DiscoveryError("Ollama /api/tags returned a malformed response")
    tags = []
    for entry in entries:
        if not isinstance(entry, dict):
            return [], _DiscoveryError("Ollama /api/tags returned a malformed model entry")
        tag = entry.get("name") or entry.get("model")
        if not isinstance(tag, str) or not tag:
            return [], _DiscoveryError("Ollama /api/tags returned a malformed model entry")
        if tag not in tags:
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


# Read-only provider model discovery. Catalog membership is a picker hint, never launch authorization:
# agent_model_kind()/agent_model_error() above remain the only policy for starting a model.
DISCOVERY_SUCCESS = "success"
DISCOVERY_ERROR = "error"
DISCOVERY_FALLBACK = "fallback"
DEEPSEEK_TIMEOUT = 15.0
CODEX_DISCOVERY_TIMEOUT = 15.0
CODEX_PAGE_LIMIT = 100
CODEX_MAX_PAGES = 100
OPENCODE_HELP_TIMEOUT = 10.0
OPENCODE_MODELS_TIMEOUT = 30.0
MAX_DISCOVERY_MODELS = 5000
MAX_DISCOVERY_BYTES = 4 * 1024 * 1024
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
OPENCODE_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
_OPENCODE_CAPABILITY_CACHE = {}


class _DiscoveryError(Exception):
    """A provider discovery protocol or validation failure."""


class _DiscoveryTimeout(_DiscoveryError):
    """A provider discovery subprocess exceeded its deadline."""


class _DiscoveryOverflow(_DiscoveryError):
    """A provider discovery subprocess exceeded the output limit."""


def _strip_ansi(text):
    return ANSI_ESCAPE.sub("", text or "")


def _safe_diagnostic(value, secret=None):
    """A short, value-free diagnostic safe to keep or show."""
    if isinstance(value, urllib.error.HTTPError):
        text = f"HTTP {value.code}"
    else:
        text = str(value or "")
    if secret:
        text = text.replace(secret, "[redacted]")
    text = " ".join(text.split())
    text = "".join(char for char in text if char.isprintable())
    return text[:200] or "model discovery failed"


def _model_result(ids, metadata=None, *, source, status, error="", upstream_freshness="unknown"):
    ids = list(ids)
    meta = metadata if isinstance(metadata, dict) else {}
    clean = {}
    for model in ids:
        entry = meta.get(model)
        clean[model] = dict(entry) if isinstance(entry, dict) else {}
    return {"ids": ids, "metadata": clean, "source": source, "status": status,
            "error": error, "upstream_freshness": upstream_freshness}


def _valid_model_id(value):
    return (isinstance(value, str) and 0 < len(value) <= 200 and value == value.strip()
            and AGENT_MODEL_ID.fullmatch(value) is not None)


def _valid_opencode_model_id(value):
    return (isinstance(value, str) and 0 < len(value) <= 200 and value == value.strip()
            and OPENCODE_MODEL_ID.fullmatch(value) is not None)


def _claude_cache_models():
    # Aliases track the latest version; full IDs come from the CLI's own cache in ~/.claude.json.
    config_path = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home())) / ".claude.json"
    try:
        data = json.loads(config_path.read_text())
        versions = sorted(data.get("additionalModelCostsCache") or {}, reverse=True)
        extras = [option["value"] for option in data.get("additionalModelOptionsCache") or []
                  if isinstance(option, dict) and option.get("value")]
    except (OSError, ValueError, AttributeError, TypeError):
        versions, extras = [], []
    return list(dict.fromkeys(["fable", "opus", "sonnet", "haiku", *extras, *versions]))


def _codex_cache_models():
    # The list Codex's own /model picker shows, cached by the CLI.
    cache = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "models_cache.json"
    try:
        entries = json.loads(cache.read_text()).get("models", [])
    except (OSError, ValueError, AttributeError, TypeError):
        return []
    if not isinstance(entries, list):
        return []
    return [entry["slug"] for entry in entries
            if isinstance(entry, dict) and entry.get("slug") and entry.get("visibility", "list") == "list"]


def _deepseek_error_reason(error, secret):
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    reason = getattr(error, "reason", error)
    if isinstance(reason, TimeoutError) or isinstance(error, TimeoutError):
        return "request timed out"
    return _safe_diagnostic(reason, secret)


def _deepseek_discovery(endpoint=None):
    key = os.environ.get("DEEPSEEK_API_KEY")
    fallback = list(DEEPSEEK_MODELS)
    if not isinstance(key, str) or not key.strip():
        return _model_result(fallback, source="bundled", status=DISCOVERY_FALLBACK,
                             error="DEEPSEEK_API_KEY is not set")
    key = key.strip()
    base = (endpoint or os.environ.get("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL).rstrip("/")
    if not base:
        base = DEEPSEEK_BASE_URL
    request = urllib.request.Request(base + "/models", headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(request, timeout=DEEPSEEK_TIMEOUT) as response:
            raw = response.read(MAX_DISCOVERY_BYTES + 1)
    except (OSError, ValueError, TypeError, urllib.error.URLError, http.client.HTTPException) as error:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_deepseek_error_reason(error, key))
    if len(raw) > MAX_DISCOVERY_BYTES:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error="DeepSeek /models response exceeded the size limit")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error="DeepSeek /models returned malformed JSON")
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error="DeepSeek /models returned a malformed response")
    if len(entries) > MAX_DISCOVERY_MODELS:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error="DeepSeek /models returned too many models")
    ids, metadata = [], {}
    for entry in entries:
        if not isinstance(entry, dict) or not _valid_model_id(entry.get("id")):
            return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                                 error="DeepSeek /models returned a malformed model entry")
        model = entry["id"]
        if model in metadata:
            continue
        ids.append(model)
        metadata[model] = {name: entry[name] for name in ("object", "owned_by", "created")
                           if name in entry and isinstance(entry[name], (str, int, float, bool))}
    return _model_result(ids, metadata, source="provider-protocol", status=DISCOVERY_SUCCESS,
                         upstream_freshness="fresh")


def _ollama_discovery_result(project=None, endpoint=None):
    info = ollama_discovery(project, endpoint)
    if info["config_error"]:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_safe_diagnostic(info["error"]))
    if info["error"]:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_ollama_error_reason(info["error"]))
    return _model_result(info["tags"], source="provider-protocol", status=DISCOVERY_SUCCESS,
                         upstream_freshness="fresh")


def _claude_discovery():
    # Initialization-only Claude discovery still needs a verified, restriction-preserving adapter;
    # until then the CLI cache remains a clearly labeled fallback.
    return _model_result(_claude_cache_models(), source="cli-cache", status=DISCOVERY_FALLBACK)


def _signal_process_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass


def _terminate_process(process, grace=2.0):
    """Stop a discovery child and its process group, then reap it without reading its pipes."""
    if process.stdin is not None:
        try:
            process.stdin.close()
        except (OSError, ValueError):
            pass
    _signal_process_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except Exception:
        pass
    # Kill descendants too, even when the direct child already exited on SIGTERM.
    _signal_process_group(process, signal.SIGKILL)
    try:
        process.wait(timeout=grace)
    except Exception:
        pass
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


def _run_discovery_process(argv, *, cwd=None, timeout, max_bytes, combine_stderr=False, label="discovery"):
    """Run a discovery command in its own process group with bounded output and time.

    Returns (returncode, stdout_bytes, stderr_bytes). Output is limited while it is read,
    and a timeout terminates the whole process group without waiting for inherited pipes.
    """
    try:
        process = subprocess.Popen(
            argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if combine_stderr else subprocess.PIPE,
            start_new_session=True, bufsize=0)
    except OSError as error:
        raise _DiscoveryError(_safe_diagnostic(error)) from error
    try:
        return _collect_discovery_output(process, timeout, max_bytes, label)
    finally:
        _terminate_process(process)


def _collect_discovery_output(process, timeout, max_bytes, label):
    streams = {}
    for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
        if stream is None:
            continue
        fd = stream.fileno()
        try:
            os.set_blocking(fd, False)
        except (OSError, ValueError):
            pass
        streams[fd] = name
    selector = selectors.DefaultSelector()
    for fd in streams:
        selector.register(fd, selectors.EVENT_READ)
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    total = 0
    deadline = time.monotonic() + timeout
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _DiscoveryTimeout(f"{label} timed out")
            finished = process.poll() is not None
            events = selector.select(0 if finished else min(remaining, 0.05))
            if not events:
                if finished:
                    break
                continue
            for key, _ in events:
                fd = key.fd
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    try:
                        selector.unregister(fd)
                    except KeyError:
                        pass
                    continue
                if not chunk:
                    try:
                        selector.unregister(fd)
                    except KeyError:
                        pass
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise _DiscoveryOverflow(f"{label} output exceeded the size limit")
                buffers[streams[fd]].extend(chunk)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _DiscoveryTimeout(f"{label} timed out")
        try:
            returncode = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as error:
            raise _DiscoveryTimeout(f"{label} timed out") from error
        return returncode, bytes(buffers["stdout"]), bytes(buffers["stderr"])
    finally:
        selector.close()


def _codex_protocol(project=None):
    cwd = str(project) if project is not None else None
    try:
        process = subprocess.Popen(["codex", "app-server", "--stdio"], cwd=cwd,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=True, bufsize=0)
    except OSError as error:
        raise _DiscoveryError(_safe_diagnostic(error)) from error
    lines = queue.Queue()
    overflow = threading.Event()

    def pump():
        total = 0
        pending = bytearray()
        try:
            stream = process.stdout
            if stream is None:
                return
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", "replace")
                total += len(chunk)
                if total > MAX_DISCOVERY_BYTES:
                    overflow.set()
                    break
                pending.extend(chunk)
                while True:
                    newline = pending.find(b"\n")
                    if newline < 0:
                        break
                    line = bytes(pending[:newline + 1])
                    del pending[:newline + 1]
                    lines.put(line.decode("utf-8", "replace"))
            if pending and not overflow.is_set():
                lines.put(bytes(pending).decode("utf-8", "replace"))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        finally:
            lines.put(None)

    threading.Thread(target=pump, name="codex-model-discovery", daemon=True).start()
    deadline = time.monotonic() + CODEX_DISCOVERY_TIMEOUT

    def send(message):
        if process.stdin is None:
            raise _DiscoveryError("Codex app-server has no input stream")
        try:
            process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            process.stdin.flush()
        except (OSError, ValueError, AttributeError) as error:
            raise _DiscoveryError(_safe_diagnostic(error)) from error

    def receive():
        while True:
            if overflow.is_set():
                raise _DiscoveryError("Codex app-server output exceeded the size limit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _DiscoveryError("Codex app-server timed out")
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty as error:
                raise _DiscoveryError("Codex app-server timed out") from error
            if line is None:
                if overflow.is_set():
                    raise _DiscoveryError("Codex app-server output exceeded the size limit")
                raise _DiscoveryError("Codex app-server closed its output")
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError as error:
                raise _DiscoveryError("Codex app-server returned malformed JSON") from error
            if not isinstance(message, dict):
                raise _DiscoveryError("Codex app-server returned a malformed message")
            return message

    def request(request_id, method, params):
        send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while True:
            message = receive()
            if message.get("id") != request_id:
                continue
            if "error" in message:
                detail = message.get("error")
                if isinstance(detail, dict):
                    detail = detail.get("message") or detail.get("code") or "protocol error"
                raise _DiscoveryError(f"Codex app-server {method} failed: {_safe_diagnostic(detail)}")
            if "result" not in message:
                raise _DiscoveryError(f"Codex app-server {method} returned a malformed response")
            return message["result"]

    try:
        initialized = request(1, "initialize", {"clientInfo": {"name": "agenthandler", "version": "0.1"}})
        if not isinstance(initialized, dict):
            raise _DiscoveryError("Codex app-server initialize returned a malformed result")
        send({"jsonrpc": "2.0", "method": "initialized"})
        ids, metadata, seen = [], {}, set()
        seen_cursors, cursor = set(), None
        request_id, pages = 2, 0
        while True:
            pages += 1
            if pages > CODEX_MAX_PAGES:
                raise _DiscoveryError("Codex model/list pagination exceeded the page limit")
            params = {"limit": CODEX_PAGE_LIMIT, "includeHidden": False}
            if cursor is not None:
                params["cursor"] = cursor
            result = request(request_id, "model/list", params)
            request_id += 1
            if not isinstance(result, dict) or not isinstance(result.get("data"), list):
                raise _DiscoveryError("Codex model/list returned a malformed response")
            data = result["data"]
            if len(ids) + len(data) > MAX_DISCOVERY_MODELS:
                raise _DiscoveryError("Codex model/list returned too many models")
            for entry in data:
                if not isinstance(entry, dict):
                    raise _DiscoveryError("Codex model/list returned a malformed model entry")
                if entry.get("hidden") is True or entry.get("visibility") == "hide":
                    continue
                model = entry.get("model")
                if not _valid_model_id(model):
                    raise _DiscoveryError("Codex model/list returned a malformed model id")
                if model in seen:
                    continue
                seen.add(model)
                ids.append(model)
                metadata[model] = {name: entry[name] for name in (
                    "displayName", "description", "hidden", "isDefault", "defaultReasoningEffort",
                    "supportedReasoningEfforts", "inputModalities", "modelSpecialty") if name in entry}
            next_cursor = result.get("nextCursor")
            if next_cursor is None or next_cursor == "":
                break
            if not isinstance(next_cursor, str):
                raise _DiscoveryError("Codex model/list returned a malformed cursor")
            if next_cursor in seen_cursors:
                raise _DiscoveryError("Codex model/list repeated a pagination cursor")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return ids, metadata
    finally:
        _terminate_process(process)


def _codex_discovery(project=None):
    try:
        ids, metadata = _codex_protocol(project)
    except Exception as error:
        message = error if isinstance(error, _DiscoveryError) else _safe_diagnostic(error)
        return _model_result(_codex_cache_models(), source="cli-cache", status=DISCOVERY_FALLBACK,
                             error=_safe_diagnostic(str(message)))
    return _model_result(ids, metadata, source="provider-protocol", status=DISCOVERY_SUCCESS,
                         upstream_freshness="unknown")


def _opencode_supports_refresh(project=None):
    exe = shutil.which("opencode")
    if not exe:
        return False
    try:
        stat = os.stat(exe)
        signature = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        signature = None
    key = (exe, signature, id(subprocess.Popen))
    if signature is not None and key in _OPENCODE_CAPABILITY_CACHE:
        return _OPENCODE_CAPABILITY_CACHE[key]
    cwd = str(project) if project is not None else None
    try:
        returncode, stdout, _ = _run_discovery_process(
            ["opencode", "--standalone", "models", "--help"], cwd=cwd,
            timeout=OPENCODE_HELP_TIMEOUT, max_bytes=MAX_DISCOVERY_BYTES,
            combine_stderr=True, label="opencode models --help")
        output = _strip_ansi(stdout.decode("utf-8", "replace"))
        supported = (returncode == 0
                     and re.search(r"(?<![\w-])--refresh(?![\w-])", output) is not None)
    except (_DiscoveryError, ValueError):
        supported = False
    if signature is not None:
        if len(_OPENCODE_CAPABILITY_CACHE) >= 64:
            _OPENCODE_CAPABILITY_CACHE.clear()
        _OPENCODE_CAPABILITY_CACHE[key] = supported
    return supported


def _parse_opencode_models(output):
    ids, seen = [], set()
    for raw in _strip_ansi(output or "").splitlines():
        line = raw.strip()
        if not line or any(char.isspace() for char in line):
            continue
        if "/" not in line:
            continue
        if not _valid_opencode_model_id(line):
            raise _DiscoveryError("opencode models returned a malformed model id")
        if line in seen:
            continue
        seen.add(line)
        ids.append(line)
        if len(ids) > MAX_DISCOVERY_MODELS:
            raise _DiscoveryError("opencode models returned too many models")
    return ids


def _opencode_discovery(project=None):
    if not shutil.which("opencode"):
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error="opencode CLI is not installed")
    refresh = _opencode_supports_refresh(project)
    args = ["opencode", "--standalone", "models"]
    if refresh:
        args.append("--refresh")
    cwd = str(project) if project is not None else None
    try:
        returncode, stdout, _ = _run_discovery_process(
            args, cwd=cwd, timeout=OPENCODE_MODELS_TIMEOUT, max_bytes=MAX_DISCOVERY_BYTES,
            label="opencode models")
    except _DiscoveryError as error:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_safe_diagnostic(str(error)))
    if returncode != 0:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=f"opencode models exited with status {returncode}")
    try:
        ids = _parse_opencode_models(stdout.decode("utf-8", "replace"))
    except _DiscoveryError as error:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_safe_diagnostic(str(error)))
    return _model_result(ids, source="provider-protocol", status=DISCOVERY_SUCCESS,
                         upstream_freshness="fresh" if refresh else "unknown")


def discover_models(provider, endpoint=None, project=None):
    """Structured, read-only model catalog discovery for PROVIDER.

    Returns IDs, metadata, source, status, error and upstream freshness. A successful empty
    catalog has status 'success' and ids [], distinct from an error or labeled fallback.
    """
    try:
        if provider == "ollama":
            return _ollama_discovery_result(project, endpoint)
        if provider == "deepseek":
            return _deepseek_discovery(endpoint)
        if provider == "claude":
            return _claude_discovery()
        if provider == "codex":
            return _codex_discovery(project)
        if provider == "opencode":
            return _opencode_discovery(project)
    except Exception as error:
        return _model_result([], source="provider-protocol", status=DISCOVERY_ERROR,
                             error=_safe_diagnostic(error))
    return _model_result([], source="", status=DISCOVERY_ERROR,
                         error=f"Unsupported provider {provider!r} for model discovery")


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
        return _claude_cache_models()
    if provider == "codex":
        return _codex_cache_models()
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


def command(provider, model, session, prompt, access="project", endpoint=None, attachments=None):
    attachments = tuple(Path(path) for path in (attachments or ()))
    if attachments and not accepts_images(provider):
        raise ValueError(image_support_error(provider))
    if provider == "demo":
        return [sys.executable, "-u", "-c", DEMO], prompt
    model_args = ["--model", model] if model else []
    access_args = ACCESS_ARGS[provider][access]
    if provider == "codex":
        # Codex exposes -i/--image on both `exec` and `exec resume`; repeat it for each image.
        image_args = [arg for path in attachments for arg in ("--image", str(path))]
        args = ["codex", "exec", *access_args]
        if session:
            args += ["resume", session, *image_args]
        else:
            args += image_args
        return args + ["--json", "--skip-git-repo-check", *model_args, "-"], prompt
    if provider == "claude":
        args = ["claude", "-p", "--verbose", "--output-format", "stream-json", *access_args]
        if session:
            args += ["--resume", session]
        if attachments:  # base64 image blocks over stream-json stdin: no file access for the model
            content = []
            for path in attachments:
                data, _, kind = clipboard.load_image(path)
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": clipboard.SUPPORTED_IMAGES[kind],
                    "data": base64.b64encode(data).decode()}})
            content.append({"type": "text", "text": prompt})
            message = {"type": "user", "message": {"role": "user", "content": content}}
            return args + ["--input-format", "stream-json", *model_args], json.dumps(message) + "\n"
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


def retry_line(event):
    """One readable line for opencode's retry event, with its reason and wait when reported."""
    part = event.get("part") if isinstance(event.get("part"), dict) else {}
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    error = event.get("error") or part.get("error") or data.get("error") or event.get("message")
    detail = error if isinstance(error, dict) else {}
    message = error.get("message") if isinstance(error, dict) else error
    if not message:
        message = detail.get("type") or ""
    message = " ".join(str(message).split())
    status = detail.get("status") or detail.get("statusCode")
    if status and str(status) not in message:
        message = f"{message} (HTTP {status})" if message else f"HTTP {status}"
    milliseconds = event.get("retryAfterMs") or detail.get("retryAfterMs")
    seconds = event.get("retryAfter") or event.get("retry_after") or detail.get("retryAfter")
    if not isinstance(milliseconds, (int, float)) and not isinstance(seconds, (int, float)):
        next_at = event.get("nextRetryAt") or event.get("at")
        if isinstance(next_at, (int, float)):
            seconds = next_at / 1000 - time.time()
    delay = milliseconds / 1000 if isinstance(milliseconds, (int, float)) else seconds
    limited = str(status) == "429" or re.search(r"rate.?limit", f"{detail.get('type')} {message}", re.I)
    label = "rate limited" if limited else "retrying"
    line = f"{label} — {message}" if message else label
    if isinstance(delay, (int, float)):
        total = int(max(0, delay))
        wait = (f"{total // 3600}h{(total % 3600) // 60:02d}m" if total >= 3600
                else f"{total // 60}m{total % 60:02d}s" if total >= 60 else f"{total}s")
        line += f" (retries in {wait})"
    return line[:200]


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
    elif kind == "retry":
        yield "activity", retry_line(event)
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
