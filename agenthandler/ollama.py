"""Standalone local Ollama chat provider: prints Claude-shaped JSON lines for AgentHandler.

Run by AgentHandler as: python -I -u ollama.py [--model TAG] [--session ID]
[--endpoint URL], prompt on stdin, cwd = the agent's directory.

Chat-only: no file, shell or tool access. Talks to loopback Ollama by default
(http://127.0.0.1:11434), with no API key and no cloud fallback.

This module is also imported by providers and commands for the shared endpoint
validation and resolver, so it stays import-safe: the endpoint and state directory
are only resolved inside ``main``, never at import time.
"""

import argparse
import http.client
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
INVALID_ENDPOINT = "Invalid Ollama endpoint."


def _valid_hostname(host):
    """True for a plain hostname, an IPv4 literal or an IPv6 literal."""
    if not host or len(host) > 253:
        return False
    if ":" in host:  # IPv6; urlsplit already stripped the brackets
        try:
            socket.inet_pton(socket.AF_INET6, host)
            return True
        except (OSError, ValueError):
            return False
    return all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label, re.IGNORECASE | re.ASCII)
               for label in host.removesuffix(".").split("."))


def resolve_ollama_url(raw, *, allow_bare=False):
    """Validate and normalize a configured Ollama endpoint.

    Returns ``(url, error)``: ``url`` is the normalized http(s) endpoint (scheme
    lowercased, trailing slashes stripped, any reverse-proxy path prefix kept) or
    ``None``, and ``error`` is a value-free diagnostic or ``""``. The raw value is
    never echoed back, so a value that carries a secret cannot leak through it.

    An explicit URL must be http/https with a valid hostname and port and no
    userinfo, query delimiters, fragments, controls or whitespace. With
    ``allow_bare`` a bare ``host:port`` is accepted instead (``OLLAMA_HOST`` only).
    """
    value = raw or ""
    if any(char.isspace() or not char.isprintable() or char in "?#\\" for char in value):
        return None, INVALID_ENDPOINT
    if "://" not in value:
        if not allow_bare:
            return None, INVALID_ENDPOINT
        value = "http://" + value
    try:
        parsed = urllib.parse.urlsplit(value)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return None, INVALID_ENDPOINT
    if parsed.scheme.lower() not in ("http", "https"):
        return None, INVALID_ENDPOINT
    if parsed.username is not None or parsed.password is not None:
        return None, INVALID_ENDPOINT
    if not _valid_hostname(host):
        return None, INVALID_ENDPOINT
    if port == 0:
        return None, INVALID_ENDPOINT
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    path = parsed.path.rstrip("/")
    # Users often paste the API base (``.../v1`` or ``.../api``) as the endpoint.
    # Normalize it away so providers/models and the chat request append their own path once.
    while path.endswith("/v1") or path.endswith("/api"):
        path = path[:-3] if path.endswith("/v1") else path[:-4]
    return f"{parsed.scheme.lower()}://{authority}{path}", ""


def sanitized_endpoint(url):
    """``scheme://authority`` of a validated endpoint, without its path prefix."""
    parsed = urllib.parse.urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def configured_endpoint(saved=""):
    """``(url, error)`` for the endpoint this process should use.

    ``OLLAMA_BASE_URL`` is the explicit configured URL; ``OLLAMA_HOST`` still
    accepts a bare ``host:port``. An invalid explicit URL is never replaced by a
    fallback.
    """
    explicit = os.environ.get("OLLAMA_BASE_URL") or saved
    if explicit:
        return resolve_ollama_url(explicit, allow_bare=False)
    host = os.environ.get("OLLAMA_HOST")
    if host:
        return resolve_ollama_url(host, allow_bare=True)
    return DEFAULT_BASE_URL, ""


def emit(event):
    print(json.dumps(event), flush=True)


def fail(message):
    emit({"type": "error", "error": message})
    sys.exit(1)


def state_dir():
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    directory = base / "agenthandler" / "ollama"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


def opener():
    """An opener that talks to the endpoint directly, ignoring any HTTP proxy."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ApiError(Exception):
    """An in-band Ollama error or an incomplete/invalid reply."""


def error_message(error):
    """Human-readable text from an Ollama error payload."""
    if isinstance(error, dict):
        value = error.get("message") or error.get("error") or error
        if isinstance(value, dict):
            return str(value.get("message") or value)
        return str(value)
    return str(error)


def call_api(messages, base_url, model):
    """One streaming OpenAI-compatible chat completion; returns (text, prompt_tokens)."""
    payload = json.dumps({"model": model, "messages": messages, "stream": True,
                          "stream_options": {"include_usage": True}}).encode("utf-8")
    request = urllib.request.Request(base_url + "/v1/chat/completions", data=payload, method="POST",
                                     headers={"Content-Type": "application/json"})
    text_parts, prompt_tokens, finish_reason = [], None, None
    done = False
    saw_reasoning = False
    with opener().open(request, timeout=300) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or line.startswith("event:"):
                continue
            if line.startswith("data:"):
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    chunk = json.loads(data)
                except ValueError as error:
                    raise ApiError("Ollama API: invalid JSON in response stream.") from error
            elif line.startswith("{"):
                try:
                    chunk = json.loads(line)
                except ValueError as error:
                    raise ApiError("Ollama API: unexpected non-stream response.") from error
            else:
                continue
            if not isinstance(chunk, dict):
                raise ApiError("Ollama API: invalid response chunk.")
            if chunk.get("error") is not None:
                raise ApiError(f"Ollama API: {error_message(chunk['error'])}")
            usage = chunk.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), (int, float)):
                prompt_tokens = usage["prompt_tokens"]
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            if delta.get("reasoning_content") or delta.get("reasoning"):
                saw_reasoning = True
            if isinstance(delta.get("content"), str) and delta["content"]:
                text_parts.append(delta["content"])
    if not done:
        raise ApiError("Ollama API: stream ended before completion ([DONE] missing).")
    if finish_reason == "length":
        raise ApiError("Ollama API: reply was cut off at the token limit (finish_reason=length). "
                       "Raise the model context or num_predict, or shorten the prompt.")
    if finish_reason in ("content_filter", "error"):
        raise ApiError(f"Ollama API: reply stopped before completion (finish_reason={finish_reason}).")
    text = "".join(text_parts)
    if not text.strip():
        if saw_reasoning:
            raise ApiError("Ollama API: empty reply (reasoning only, no message content). "
                           "Pick a non-reasoning tag with /model or raise num_predict.")
        raise ApiError("Ollama API: returned an empty reply (no message content). "
                       "Retry or pick another tag with /model.")
    return text, prompt_tokens


def load_messages(session_id, directory):
    path = directory / f"{session_id}.json"
    if path.is_file():
        try:
            messages = json.loads(path.read_text())
            if isinstance(messages, list):
                return messages
        except (OSError, ValueError):
            pass
    return []


def save_messages(session_id, messages, directory):
    path = directory / f"{session_id}.json"
    tmp = directory / f"{session_id}.json.tmp"
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(messages, stream)
    os.replace(tmp, path)


def system_message(cwd):
    return {"role": "system", "content": (
        f"You are a local Ollama chat model working in {cwd} through AgentHandler. "
        "This provider is chat-only: you have no tools, cannot read or write files, and cannot run "
        "commands. Answer from the conversation and context you are given. When you are done, reply "
        "with a short report."
    )}


def http_error_detail(error):
    try:
        with error:
            body = error.read(2048).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return ""
    try:
        info = json.loads(body).get("error")
        if isinstance(info, dict):
            return str(info.get("message") or info)
        if info:
            return str(info)
    except (ValueError, AttributeError):
        pass
    return body[:200].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="")
    parser.add_argument("--session")
    parser.add_argument("--endpoint")
    args = parser.parse_args()
    model, session = args.model.strip(), args.session

    if args.endpoint:
        base_url, error = resolve_ollama_url(args.endpoint)
    else:
        base_url, error = configured_endpoint()
    if error:
        fail(error)

    if not model:
        fail("No Ollama model selected. Pick an installed tag with /model.")
    if session and not re.fullmatch(r"[0-9a-f]{32}", session):
        fail("Invalid session id; expected 32 hex characters.")
    prompt = sys.stdin.read()
    session_id = session or uuid.uuid4().hex
    emit({"type": "system", "subtype": "init", "session_id": session_id})
    directory = state_dir()
    messages = load_messages(session_id, directory)
    if not messages:
        messages.append(system_message(Path.cwd()))
    messages.append({"role": "user", "content": prompt})

    def safe_detail(text):
        origin = sanitized_endpoint(base_url)
        text = str(text).replace(base_url, origin)
        path = urllib.parse.urlsplit(base_url).path
        if path and path != "/":
            text = text.replace(path, "[endpoint path]")
        return text

    try:
        text, prompt_tokens = call_api(messages, base_url, model)
    except ApiError as error:
        message = safe_detail(error)
        origin = sanitized_endpoint(base_url)
        if message.startswith("Ollama API:") and f" {origin}" not in message:
            message = message.replace("Ollama API:", f"Ollama API at {origin}:", 1)
        fail(message)
    except urllib.error.HTTPError as error:
        detail = safe_detail(http_error_detail(error))
        if error.code >= 500:
            detail = f"{detail} Check the Ollama server logs or try another tag with /model.".strip()
        origin = sanitized_endpoint(base_url)
        fail(f"Ollama API at {origin}: {error.code} {detail}".rstrip())
    except (ValueError, OSError, http.client.HTTPException):
        fail(f"Ollama API unreachable at {sanitized_endpoint(base_url)}. "
             "Check that Ollama is running (ollama serve) and the endpoint is correct.")

    messages.append({"role": "assistant", "content": text})
    save_messages(session_id, messages, directory)
    event = {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}
    if prompt_tokens:
        event["message"]["usage"] = {"input_tokens": prompt_tokens}
    emit(event)


if __name__ == "__main__":
    main()
