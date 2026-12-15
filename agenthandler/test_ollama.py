"""The standalone ollama.py provider and first-class Ollama route, against a loopback fixture.

.venv/bin/python -m unittest agenthandler.test_ollama
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest import mock

from . import commands, providers
from .ollama import configured_endpoint, resolve_ollama_url, sanitized_endpoint
from .providers import command, connection_status, events, models
from .workspace import Workspace

SCRIPT = str(Path(__file__).with_name("ollama.py"))


def text_chunk(content):
    return {"choices": [{"delta": {"content": content}}]}


def usage_chunk(prompt_tokens):
    return {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 2}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.requests.append((self.path, None, dict(self.headers)))
        if self.path != "/api/tags":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"models": [{"name": tag, "model": tag} for tag in self.server.tags]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode())
        self.server.requests.append((self.path, payload, dict(self.headers)))
        if self.server.error:
            status, message = self.server.error
            body = json.dumps({"error": message}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        chunks = self.server.responses.pop(0) if self.server.responses else []
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        body += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FakeOllama:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.tags = []
        self.httpd.responses = []
        self.httpd.requests = []
        self.httpd.error = None
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def tags(self):
        return self.httpd.tags

    @tags.setter
    def tags(self, value):
        self.httpd.tags = value

    @property
    def responses(self):
        return self.httpd.responses

    @responses.setter
    def responses(self, value):
        self.httpd.responses = value

    @property
    def requests(self):
        return self.httpd.requests

    @requests.setter
    def requests(self, value):
        self.httpd.requests = value

    @property
    def error(self):
        return self.httpd.error

    @error.setter
    def error(self, value):
        self.httpd.error = value

    def posts(self):
        return [item for item in self.requests if item[0] == "/v1/chat/completions"]

    def shutdown(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def listed(*ids):
    future = Future()
    future.set_result(list(ids))
    return future


def closed_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


class OllamaTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeOllama()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(self.server.shutdown)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def env(self, **extra):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.tmp),
               "XDG_STATE_HOME": str(self.tmp), "OLLAMA_BASE_URL": self.server.url}
        env.update(extra)
        return env

    def workspace(self, model="qwen4:latest"):
        workspace = Workspace(":memory:")
        self.addCleanup(workspace.close)
        workspace.models = {name: listed() for name in ("codex", "claude", "opencode", "deepseek")}
        workspace.models["ollama"] = listed(model)
        return workspace

    def submit(self, workspace, project, message):
        workspace.submit(project, "coordinator", message)
        deadline = time.monotonic() + 20
        while workspace.active and time.monotonic() < deadline:
            time.sleep(0.02)
            workspace.update()
        self.assertFalse(workspace.active, "provider turn did not finish")

    def test_command_builds_the_argv_without_tools_or_keys(self):
        session = "a" * 32
        argv, stdin = command("ollama", "qwen4:latest", session, "hi", "read")
        self.assertEqual(argv[0], sys.executable)
        self.assertIn("-I", argv)
        self.assertIn("-u", argv)
        self.assertTrue(any(arg.endswith("ollama.py") for arg in argv))
        self.assertEqual(argv[argv.index("--model") + 1], "qwen4:latest")
        self.assertEqual(argv[argv.index("--session") + 1], session)
        self.assertNotIn("--access", argv)
        self.assertEqual(stdin, "hi")
        no_model, _ = command("ollama", "", None, "hi")
        self.assertNotIn("--model", no_model)

    def test_events_text_usage_and_model_error_hint(self):
        reply = json.dumps({"type": "assistant", "message": {
            "content": [{"type": "text", "text": "local reply"}], "usage": {"input_tokens": 42}}})
        self.assertEqual(list(events("ollama", reply)), [("text", "local reply"), ("context", 42)])
        error = json.dumps({"type": "error", "error": "Ollama API: 404 model 'qwen4:latest' not found"})
        self.assertEqual(list(events("ollama", error)),
                         [("error", "Ollama API: 404 model 'qwen4:latest' not found\nPick another with /model.")])

    def test_models_discovers_installed_tags_and_status_uses_loopback_by_default(self):
        self.server.tags = ["qwen4:latest", "qwen4:14b", "llama3:latest", "extra:1"]
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": self.server.url,
                                          "DEEPSEEK_API_KEY": "sk-not-used"}, clear=False):
            self.assertEqual(models("ollama"), self.server.tags)
            status = connection_status("ollama", ".")
            self.assertIn(self.server.url, status)
            self.assertIn("qwen4:latest", status)
            self.assertNotIn("sk-not-used", status)
        gets = [item for item in self.server.requests if item[0] == "/api/tags"]
        self.assertTrue(gets)
        self.assertFalse(any("authorization" in {key.lower() for key in headers} for _, _, headers in gets))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            os.environ.pop("OLLAMA_HOST", None)
            self.assertEqual(providers.ollama_base_url(), "http://127.0.0.1:11434")
        self.server.tags = []
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": self.server.url}, clear=False):
            self.assertIn("no models installed", connection_status("ollama", "."))

    def test_unavailable_endpoint_status_and_models_are_empty(self):
        url = closed_url()
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": url}, clear=False):
            self.assertEqual(models("ollama"), [])
            status = connection_status("ollama", ".")
            self.assertIn("Unavailable", status)
            self.assertIn(url, status)

    def test_provider_test_call_uses_the_loopback_fixture(self):
        self.server.responses = [[text_chunk("OK")]]
        with mock.patch.dict(os.environ, self.env(), clear=False):
            self.assertTrue(providers.test("ollama", "qwen4:latest", str(self.tmp)).startswith("✓ OK in"))
        self.server.responses = []
        with mock.patch.dict(os.environ, self.env(OLLAMA_BASE_URL=closed_url()), clear=False):
            result = providers.test("ollama", "qwen4:latest", str(self.tmp))
            self.assertTrue(result.startswith("✗ "), result)
            self.assertIn("unreachable", result)

    def test_missing_model_tag_fails_clearly(self):
        result = subprocess.run([sys.executable, "-I", "-u", SCRIPT], input="hi", cwd=str(self.tmp),
                                capture_output=True, text=True, timeout=120, env=self.env())
        self.assertEqual(result.returncode, 1)
        found = [item for line in result.stdout.splitlines() for item in events("ollama", line)]
        errors = [value for kind, value in found if kind == "error"]
        self.assertTrue(any("/model" in error for error in errors), errors)

    def test_success_through_workspace_uses_loopback_fixture_without_cloud_fallback(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.server.responses = [[text_chunk("Hello"), text_chunk(" from Ollama!"), usage_chunk(321)]]
        env = self.env(DEEPSEEK_API_KEY="sk-not-used", OPENAI_API_KEY="sk-also-not-used")
        with mock.patch.dict(os.environ, env, clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "hello local")
            self.assertEqual(workspace.history(project, "coordinator"),
                             [("You", "hello local"), ("Coordinator", "Hello from Ollama!")])
            self.assertEqual(workspace.context_tokens(project, "coordinator"), 321)
            row = workspace.db.execute(
                "SELECT session FROM sessions WHERE project=? AND role='coordinator'",
                (str(project),)).fetchone()
            self.assertIsNotNone(row)
            session = row[0]
            self.assertRegex(session, r"^[0-9a-f]{32}$")
        posts = self.server.posts()
        self.assertEqual(len(posts), 1)
        path, payload, headers = posts[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["model"], "qwen4:latest")
        self.assertNotIn("tools", payload)
        self.assertNotIn("authorization", {key.lower() for key in headers})
        self.assertEqual([message["role"] for message in payload["messages"]], ["system", "user"])
        self.assertIn("chat-only", payload["messages"][0]["content"])
        self.assertIn("no tools", payload["messages"][0]["content"])
        saved = self.tmp / "agenthandler" / "ollama" / f"{session}.json"
        self.assertTrue(saved.is_file())
        self.assertFalse((self.tmp / "agenthandler" / "deepseek").exists())

    def test_multi_turn_history_and_session_resume_through_workspace(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.server.responses = [[text_chunk("First reply")], [text_chunk("Second reply")]]
        with mock.patch.dict(os.environ, self.env(), clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "first question")
            self.submit(workspace, project, "second question")
            self.assertEqual(workspace.history(project, "coordinator"), [
                ("You", "first question"), ("Coordinator", "First reply"),
                ("You", "second question"), ("Coordinator", "Second reply"),
            ])
        posts = self.server.posts()
        self.assertEqual(len(posts), 2)
        first = posts[0][1]["messages"]
        second = posts[1][1]["messages"]
        self.assertEqual([message["role"] for message in first], ["system", "user"])
        self.assertEqual([message["role"] for message in second],
                         ["system", "user", "assistant", "user"])
        contents = [message["content"] for message in second]
        self.assertIn("first question", contents[1])
        self.assertEqual(contents[2], "First reply")
        self.assertIn("second question", contents[3])
        self.assertEqual(second[1], first[1])

    def test_unavailable_endpoint_reports_an_error_through_workspace(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        url = closed_url()
        with mock.patch.dict(os.environ, self.env(OLLAMA_BASE_URL=url), clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "hello")
            errors = [body for author, body in workspace.history(project, "coordinator") if author == "Error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("Ollama API unreachable", errors[0])
        self.assertIn(url, errors[0])
        self.assertIn("ollama serve", errors[0])
        self.assertNotIn("DeepSeek", errors[0])

    def test_http_error_reaches_chat_with_model_hint(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.server.error = (404, "model 'qwen4:latest' not found, try pulling it first")
        with mock.patch.dict(os.environ, self.env(), clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "hello")
            errors = [body for author, body in workspace.history(project, "coordinator") if author == "Error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("404", errors[0])
        self.assertIn("not found", errors[0])
        self.assertIn("Pick another with /model", errors[0])

    def test_ollama_url_command_and_chat_only_routes(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = type("FakeApp", (), {"workspace": workspace, "project": project, "role": "coordinator"})()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            os.environ.pop("OLLAMA_HOST", None)
            self.assertIn("http://127.0.0.1:11434", commands.run(app, "/ollama-url"))
            self.assertEqual(commands.run(app, "/ollama-url http://127.0.0.1:11500"),
                             "Ollama endpoint: http://127.0.0.1:11500.")
            self.assertEqual(workspace.setting("", "ollama_url"), "http://127.0.0.1:11500")
            self.assertEqual(os.environ.get("OLLAMA_BASE_URL"), "http://127.0.0.1:11500")
            self.assertIn("http://127.0.0.1:11500", commands.run(app, "/ollama-url"))
            with self.assertRaises(ValueError):
                commands.run(app, "/ollama-url localhost:11434")
            self.assertIn("http://127.0.0.1:11434", commands.run(app, "/ollama-url default"))
            self.assertEqual(workspace.setting("", "ollama_url"), "")
            self.assertNotIn("OLLAMA_BASE_URL", os.environ)
        self.assertIn("ollama", dict(commands.options(app, "provider", [])))
        self.assertNotIn("ollama", dict(commands.options(app, "coder", [])))
        with self.assertRaises(ValueError):
            commands.run(app, "/login ollama")
        with self.assertRaises(ValueError):
            commands.run(app, "/coder ollama qwen4:latest")

    def test_ollama_url_rejects_bad_values_without_saving(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = type("FakeApp", (), {"workspace": workspace, "project": project, "role": "coordinator"})()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            os.environ.pop("OLLAMA_HOST", None)
            for bad in ("http://user:hunter2@127.0.0.1:11434",
                        "http://127.0.0.1:11434/?key=hunter2",
                        "http://127.0.0.1:11434/v1#frag",
                        "http://127.0.0.1:99999",
                        "localhost:11434",
                        "ftp://127.0.0.1:11434"):
                with self.assertRaises(ValueError):
                    commands.run(app, f"/ollama-url {bad}")
            self.assertEqual(workspace.setting("", "ollama_url"), "")
            self.assertNotIn("OLLAMA_BASE_URL", os.environ)

    def test_ollama_url_reports_the_saved_setting_in_demo_mode(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = type("FakeApp", (), {"workspace": workspace, "project": project, "role": "coordinator"})()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            os.environ.pop("OLLAMA_HOST", None)
            workspace.save_setting("", "ollama_url", "http://127.0.0.1:11500")
            self.assertNotIn("OLLAMA_BASE_URL", os.environ)  # demo mode does not load settings into env
            self.assertIn("http://127.0.0.1:11500", commands.run(app, "/ollama-url"))

    def test_ollama_url_default_reports_the_ollama_host_fallback(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = type("FakeApp", (), {"workspace": workspace, "project": project, "role": "coordinator"})()
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:11501"}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            workspace.save_setting("", "ollama_url", "http://127.0.0.1:11500")
            self.assertIn("http://127.0.0.1:11501", commands.run(app, "/ollama-url default"))
            self.assertEqual(workspace.setting("", "ollama_url"), "")
            self.assertNotIn("OLLAMA_BASE_URL", os.environ)

    def test_endpoint_resolver_validates_and_sanitizes(self):
        url, error = resolve_ollama_url("http://proxy.example:8080/ollama/")
        self.assertEqual(error, "")
        self.assertEqual(url, "http://proxy.example:8080/ollama")
        self.assertEqual(sanitized_endpoint(url), "http://proxy.example:8080")
        self.assertEqual(resolve_ollama_url("localhost:11434", allow_bare=True),
                         ("http://localhost:11434", ""))
        self.assertEqual(resolve_ollama_url("localhost:11434"), (None, "Invalid Ollama endpoint."))
        self.assertEqual(resolve_ollama_url("http://127.0.0.1:11434/"), ("http://127.0.0.1:11434", ""))
        for endpoint in ("https://ollama.team.example.test", "http://[::1]:11434"):
            self.assertEqual(resolve_ollama_url(endpoint), (endpoint, ""))
        for endpoint in (" ", "https://example.test?", "https://example.test#", "\thttp://localhost"):
            self.assertEqual(resolve_ollama_url(endpoint), (None, "Invalid Ollama endpoint."))

    def test_invalid_environment_url_is_safe_in_status_and_models(self):
        secret = "http://user:hunter2@127.0.0.1:11434"
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": secret,
                                          "OLLAMA_HOST": self.server.url}, clear=False):
            self.assertEqual(models("ollama"), [])
            status = connection_status("ollama", ".")
            self.assertIn("Invalid", status)
            self.assertNotIn("hunter2", status)
            self.assertNotIn("user", status)
            self.assertNotIn("127.0.0.1", status)
            # No fallback to OLLAMA_HOST or the default when the explicit URL is bad.
            url, error = configured_endpoint()
            self.assertIsNone(url)
            self.assertEqual(error, "Invalid Ollama endpoint.")
        self.assertEqual(self.server.requests, [])  # never touched the network

    def test_subprocess_invalid_environment_url_is_safe(self):
        secret = "http://user:hunter2@127.0.0.1:11434"
        result = subprocess.run([sys.executable, "-I", "-u", SCRIPT, "--model", "qwen4:latest"],
                                input="hi", cwd=str(self.tmp), capture_output=True, text=True,
                                timeout=120, env=self.env(OLLAMA_BASE_URL=secret))
        self.assertEqual(result.returncode, 1)
        errors = [value for line in result.stdout.splitlines()
                  for kind, value in events("ollama", line) if kind == "error"]
        self.assertEqual(errors, ["Invalid Ollama endpoint."])
        self.assertNotIn("hunter2", errors[0])
        self.assertNotIn("127.0.0.1", errors[0])
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
