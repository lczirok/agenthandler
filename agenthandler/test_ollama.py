"""The standalone ollama.py provider and first-class Ollama route, against a loopback fixture.

.venv/bin/python -m unittest agenthandler.test_ollama
"""

import json
import math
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

from . import commands, config, providers
from .ollama import configured_endpoint, resolve_ollama_url, sanitized_endpoint
from .providers import command, connection_status, events, models
from .workspace import Workspace

SCRIPT = str(Path(__file__).with_name("ollama.py"))


def text_chunk(content, finish_reason=None):
    choice = {"delta": {"content": content}}
    if finish_reason:
        choice["finish_reason"] = finish_reason
    return {"choices": [choice]}


def finish_chunk(reason="stop"):
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


def reply(*parts):
    return [*(text_chunk(part) for part in parts), finish_chunk()]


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
        if self.server.done:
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
        self.httpd.done = True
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

    @property
    def done(self):
        return self.httpd.done

    @done.setter
    def done(self, value):
        self.httpd.done = value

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
        with_endpoint, _ = command("ollama", "qwen4:latest", None, "hi", endpoint="http://127.0.0.1:11575")
        self.assertEqual(with_endpoint[with_endpoint.index("--endpoint") + 1], "http://127.0.0.1:11575")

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

    def test_first_turn_selects_and_remembers_first_installed_tag(self):
        self.server.tags = ["z:first", "a:second"]
        self.server.responses = [reply("Hello")]
        with mock.patch.dict(os.environ, self.env()):
            workspace = self.workspace()
            workspace.set_route(self.tmp, "coordinator", "ollama", "")
            self.submit(workspace, self.tmp, "hi")
            self.assertIn(("Coordinator", "Hello"), workspace.history(self.tmp, "coordinator"))
            self.assertEqual(self.server.posts()[0][1]["model"], "z:first")
            self.assertEqual(workspace.setting(self.tmp, "model:ollama"), "z:first")
            self.server.tags.reverse()
            self.assertEqual(workspace.route(self.tmp, "coordinator"), ("ollama", "z:first"))
            workspace.set_route(self.tmp, "local", "ollama", "")
            self.assertEqual(workspace.route(self.tmp, "local"), ("ollama", "z:first"))

    def test_no_tag_and_empty_library_stops_before_chat(self):
        with mock.patch.dict(os.environ, self.env()):
            workspace = self.workspace()
            workspace.set_route(self.tmp, "coordinator", "ollama", "")
            self.submit(workspace, self.tmp, "hi")
            author, message = workspace.history(self.tmp, "coordinator")[-1]
            self.assertEqual(author, "Error")
            self.assertIn("none installed", message)
            self.assertIn("ollama pull TAG", message)
            self.assertIn("/model", message)
            self.assertNotIn("CLI login", message)
            self.assertEqual(self.server.posts(), [])
            self.assertFalse(workspace.setting(self.tmp, "model:ollama"))

    def test_provider_command_discovers_tag_and_reports_endpoint_failure(self):
        self.server.tags = ["z:first"]
        with mock.patch.dict(os.environ, self.env()):
            workspace = self.workspace()
            app = mock.Mock(workspace=workspace, project=self.tmp, role="coordinator")
            workspace.models["ollama"] = listed()
            self.assertIn("z:first", commands.run(app, "/provider ollama"))
            self.assertIn("z:first", commands.run(app, "/model z:first"))
            workspace.save_setting(self.tmp, "model:ollama", "")
            os.environ["OLLAMA_BASE_URL"] = closed_url()
            with self.assertRaisesRegex(ValueError, "ollama serve.*?/ollama-url"):
                commands.run(app, "/provider ollama")

    def test_reasoning_content_without_answer_has_specific_advice(self):
        delta = {"reasoning_content": "private thoughts", "content": ""}
        errors = self.run_turn(self.tmp, [{"choices": [{"delta": delta, "finish_reason": "stop"}]}])
        self.assertEqual(len(errors), 1)
        self.assertIn("no message content", errors[0])
        self.assertIn("non-reasoning", errors[0])
        self.assertIn("num_predict", errors[0])
        self.assertNotIn("private thoughts", errors[0])
        self.assertEqual(self.ollama_files(), [])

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

    def test_model_load_failure_reaches_chat_with_advice(self):
        self.server.error = (500, "unable to load model")
        errors = self.run_turn(self.tmp, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("500 unable to load model", errors[0])
        self.assertIn("/model", errors[0])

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
        self.assertIn(self.server.url, errors[0])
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


    def saved_messages(self, session):
        path = self.tmp / "agenthandler" / "ollama" / f"{session}.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def ollama_files(self):
        directory = self.tmp / "agenthandler" / "ollama"
        return sorted(directory.glob("*.json")) if directory.exists() else []

    def run_turn(self, project, response, prompt="first", model="qwen4:latest", tags=("qwen4:latest",)):
        self.server.tags = list(tags)
        self.server.responses = [response]
        with mock.patch.dict(os.environ, self.env(), clear=False):
            workspace = self.workspace(model)
            workspace.set_route(project, "coordinator", "ollama", model)
            self.submit(workspace, project, prompt)
            return [body for author, body in workspace.history(project, "coordinator") if author == "Error"]

    def test_missing_done_is_a_failed_turn_and_keeps_saved_history(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.server.tags = ["qwen4:latest"]
        self.server.responses = [reply("First reply")]
        with mock.patch.dict(os.environ, self.env(), clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "first question")
            session = workspace.db.execute("SELECT session FROM sessions WHERE project=?",
                                           (str(project),)).fetchone()[0]
            before = self.saved_messages(session)
            self.assertEqual(len(before), 3)
            self.server.done = False
            self.server.responses = [[text_chunk("partial")]]
            self.submit(workspace, project, "second question")
            after = self.saved_messages(session)
            errors = [body for author, body in workspace.history(project, "coordinator") if author == "Error"]
        self.assertEqual(after, before)  # the incomplete turn never entered history
        self.assertEqual(len(errors), 1)
        self.assertIn("[DONE]", errors[0])
        self.assertIn("before completion", errors[0])

    def test_in_band_error_chunk_fails_without_saving_history(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        response = [text_chunk("partial"), {"error": {"message": "model 'qwen4:latest' not found"}}]
        errors = self.run_turn(project, response)
        self.assertEqual(len(errors), 1)
        self.assertIn("model 'qwen4:latest' not found", errors[0])
        self.assertIn("Pick another with /model", errors[0])
        self.assertEqual(self.ollama_files(), [])

    def test_length_limited_reply_fails_without_saving_history(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        response = [text_chunk("cut off"), finish_chunk("length")]
        errors = self.run_turn(project, response)
        self.assertEqual(len(errors), 1)
        self.assertIn("token limit", errors[0])
        self.assertIn("finish_reason=length", errors[0])
        self.assertEqual(self.ollama_files(), [])

    def test_empty_and_reasoning_only_replies_fail_without_saving_history(self):
        for response in ([], [text_chunk("   ")], [text_chunk("", finish_reason="stop")],
                         [{"choices": [{"delta": {"reasoning": "thinking only"}, "finish_reason": "stop"}]}]):
            with self.subTest(response=response):
                project = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, project, True)
                errors = self.run_turn(project, response)
                self.assertEqual(len(errors), 1)
                self.assertIn("empty reply", errors[0])
                self.assertIn("/model", errors[0])
                self.assertEqual(self.ollama_files(), [])

    def test_success_requires_content_and_stores_only_complete_turns(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.server.tags = ["qwen4:latest"]
        self.server.responses = [reply("complete answer")]
        with mock.patch.dict(os.environ, self.env(), clear=False):
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "question")
            session = workspace.db.execute("SELECT session FROM sessions WHERE project=?",
                                           (str(project),)).fetchone()[0]
            saved = self.saved_messages(session)
        self.assertEqual([message["role"] for message in saved], ["system", "user", "assistant"])
        self.assertEqual(saved[-1]["content"], "complete answer")

    def test_v1_and_api_endpoint_suffixes_are_normalized_everywhere(self):
        for raw, expected in (
            (f"{self.server.url}/v1", self.server.url),
            (f"{self.server.url}/v1/", self.server.url),
            (f"{self.server.url}/api", self.server.url),
            (f"{self.server.url}/api/v1/", self.server.url),
            (f"{self.server.url}/proxy/v1", f"{self.server.url}/proxy"),
            (f"{self.server.url}/proxy/api", f"{self.server.url}/proxy"),
        ):
            self.assertEqual(resolve_ollama_url(raw), (expected, ""), raw)
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = type("FakeApp", (), {"workspace": workspace, "project": project, "role": "coordinator"})()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_BASE_URL", None)
            os.environ.pop("OLLAMA_HOST", None)
            for suffix in ("/api/", "/v1", "/api/v1"):
                message = commands.run(app, f"/ollama-url {self.server.url}{suffix}")
                self.assertEqual(workspace.setting("", "ollama_url"), self.server.url)
                self.assertEqual(os.environ.get("OLLAMA_BASE_URL"), self.server.url)
                self.assertEqual(message, f"Ollama endpoint: {self.server.url}.")
        # Provider discovery and the chat subprocess use the normalized base exactly once.
        self.server.tags = ["qwen4:latest"]
        self.server.responses = [reply("normalized reply")]
        with mock.patch.dict(os.environ, self.env(OLLAMA_BASE_URL=f"{self.server.url}/v1/"), clear=False):
            self.assertEqual(models("ollama"), ["qwen4:latest"])
            self.assertEqual(connection_status("ollama", "."), f"{self.server.url} · qwen4:latest")
            workspace = self.workspace()
            workspace.set_route(project, "coordinator", "ollama", "qwen4:latest")
            self.submit(workspace, project, "hello")
        self.assertIn(("/api/tags", None), [(path, payload) for path, payload, _ in self.server.requests])
        self.assertEqual([item[0] for item in self.server.posts()], ["/v1/chat/completions"])

    def test_model_discovery_errors_empty_library_and_missing_tag_diagnostics(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        # Installed library: a typo names the configured endpoint and installed tags.
        self.server.tags = ["qwen4:latest"]
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": self.server.url}, clear=False):
            workspace = self.workspace()
            workspace.models["ollama"] = listed("qwen4:latest")
            workspace.check_model(project, "ollama", "qwen4:latest")
            with self.assertRaises(ValueError) as caught:
                workspace.check_model(project, "ollama", "qwen4:typo")
            message = str(caught.exception)
            self.assertIn(self.server.url, message)
            self.assertIn("qwen4:latest", message)
            self.assertIn("ollama pull", message)
            with self.assertRaises(ValueError) as caught:
                workspace.check_model(project, "ollama", "")
            self.assertIn("No Ollama model tag selected", str(caught.exception))
            self.assertIn(self.server.url, str(caught.exception))
        # Reachable but empty library: distinguished from a discovery error.
        self.server.tags = []
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": self.server.url}, clear=False):
            workspace = self.workspace()
            workspace.models["ollama"] = listed()
            status = connection_status("ollama", ".")
            self.assertIn("connected, no models installed", status)
            self.assertIn(self.server.url, status)
            with self.assertRaises(ValueError) as caught:
                workspace.check_model(project, "ollama", "qwen4:latest")
            message = str(caught.exception)
            self.assertIn("no models installed", message)
            self.assertIn(self.server.url, message)
        # Unavailable endpoint: actionable error names the endpoint instead of claiming the tag is missing.
        url = closed_url()
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": url}, clear=False):
            workspace = self.workspace()
            workspace.models["ollama"] = listed()
            status = connection_status("ollama", ".")
            self.assertIn("Unavailable", status)
            self.assertIn(url, status)
            self.assertIn("check Ollama is running", status)
            with self.assertRaises(ValueError) as caught:
                workspace.check_model(project, "ollama", "qwen4:latest")
            message = str(caught.exception)
            self.assertIn("unavailable", message)
            self.assertIn(url, message)
            self.assertIn("ollama serve", message)
        # Invalid endpoint remains secret-free.
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://user:hunter2@127.0.0.1:11434"},
                             clear=False):
            workspace = self.workspace()
            workspace.models["ollama"] = listed()
            with self.assertRaises(ValueError) as caught:
                workspace.check_model(project, "ollama", "qwen4:latest")
            message = str(caught.exception)
            self.assertIn("Invalid Ollama endpoint", message)
            self.assertNotIn("hunter2", message)

    def test_delegation_chat_only_markers_and_tool_requiring_routes(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.models["ollama"] = listed("qwen4:latest")
        prompt = workspace.prompt(project, "coordinator", "You", "hi", False)
        self.assertIn("Chat-only providers: ollama", prompt)
        self.assertIn('"requires":"tools"', prompt)

        # Ordinary chat delegation to a chat-only worker is preserved and clearly marked.
        chat = json.dumps([{"worker": "local-chat", "provider": "ollama",
                            "model": "qwen4:latest", "task": "Summarize this paragraph."}])
        workspace.delegate(project, f"```delegate\n{chat}\n```")
        self.assertIn("local-chat", workspace.agents(project))
        self.assertEqual(workspace.route(project, "local-chat"), ("ollama", "qwen4:latest"))
        self.assertFalse(any(author == "Error" for author, _ in workspace.history(project, "coordinator")))
        roster_prompt = workspace.prompt(project, "coordinator", "You", "hi", True)
        self.assertIn("local-chat (ollama, qwen4:latest, chat-only: no tools)", roster_prompt)
        # Let the demo turn finish so the workspace is idle before the next delegation.
        deadline = time.monotonic() + 20
        while workspace.active and time.monotonic() < deadline:
            workspace.update()
            time.sleep(0.02)

        for item in (
            {"worker": "local-tools", "provider": "ollama", "model": "qwen4:latest",
             "task": "Edit app.py and run tests.", "requires": "tools"},
            {"worker": "local-tree", "provider": "ollama", "model": "qwen4:latest",
             "task": "Fix a file in a worktree.", "isolation": "worktree"},
            {"worker": "local-repo", "provider": "ollama", "model": "qwen4:latest",
             "task": "Fix a file in a subrepo.", "repo": "services/api"},
            {"worker": "local-chat", "requires": "tools",
             "task": "Now edit app.py."},
        ):
            workspace.delegate(project, f"```delegate\n{json.dumps([item])}\n```")
            errors = [body for author, body in workspace.history(project, "coordinator") if author == "Error"]
            self.assertTrue(errors and "chat-only" in errors[-1], item)
            self.assertIn("tool-capable provider", errors[-1])
            self.assertNotIn("local-tools", workspace.agents(project))
            self.assertNotIn("local-tree", workspace.agents(project))
            self.assertNotIn("local-repo", workspace.agents(project))


    def write_project_yaml(self, project, endpoint, model="qwen4:latest", models_path=None):
        server_lines = ""
        if models_path is not None:
            server_lines = (
                "  server:\n"
                f"    models: {models_path}\n"
                "    noprune: true\n"
                "    no_cloud: true\n"
            )
        (project / ".agenthandler.yaml").write_text(
            "# declarative local Ollama trial config\n"
            "ollama:\n"
            f"  endpoint: {endpoint}\n"
            f"  model: {model}\n" + server_lines
        )

    def clear_ollama_env(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("OLLAMA_BASE_URL", "OLLAMA_HOST", "OLLAMA_MODELS", "OLLAMA_BINARY"):
            os.environ.pop(name, None)
        # Keep the chat subprocess history out of the real user state directory.
        os.environ["XDG_STATE_HOME"] = str(self.tmp)

    def test_yaml_round_trip_loader_role_fallback_and_precedence(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.clear_ollama_env()
        models_path = project / "models"
        models_path.mkdir()
        self.write_project_yaml(project, self.server.url, models_path=models_path)
        loaded = config.load_project_config(project)
        self.assertEqual(loaded["ollama"]["endpoint"], self.server.url)
        self.assertEqual(loaded["ollama"]["model"], "qwen4:latest")
        self.assertIs(loaded["ollama"]["server"]["noprune"], True)
        self.assertEqual(config.ollama_config(project)["server"]["models"], str(models_path))
        self.assertEqual(config.project_model(project, "ollama"), "qwen4:latest")
        workspace = Workspace(":memory:")
        self.addCleanup(workspace.close)
        self.assertEqual(workspace.default_model(project, "ollama"), "qwen4:latest")
        self.assertEqual(workspace.ollama_endpoint(project), (self.server.url, ""))
        # An explicit database default wins over the YAML default.
        workspace.save_setting(project, "model:ollama", "qwen4:other")
        self.assertEqual(workspace.default_model(project, "ollama"), "qwen4:other")
        # An explicit env endpoint wins over the YAML endpoint (and invalid env never falls back).
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:19999"}, clear=False):
            self.assertEqual(config.effective_ollama_endpoint(project), ("http://127.0.0.1:19999", ""))
        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://user:secret@127.0.0.1:11434"}, clear=False):
            self.assertEqual(config.effective_ollama_endpoint(project), (None, "Invalid Ollama endpoint."))
        # Legacy JSON fallback is still read when no YAML exists, and YAML wins when both do.
        legacy = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, legacy, True)
        (legacy / ".agenthandler.json").write_text(json.dumps({
            "ollama": {"endpoint": "http://127.0.0.1:11500", "model": "legacy:tag"}}))
        self.assertEqual(config.project_model(legacy, "ollama"), "legacy:tag")
        (legacy / ".agenthandler.yaml").write_text("ollama:\n  endpoint: http://127.0.0.1:11501\n  model: yaml:tag\n")
        self.assertEqual(config.project_model(legacy, "ollama"), "yaml:tag")

    def test_yaml_config_drives_client_discovery_command_and_server_env(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        models_path = project / "models"
        models_path.mkdir()
        self.clear_ollama_env()
        self.write_project_yaml(project, self.server.url, models_path=models_path)
        self.server.tags = ["qwen4:latest"]
        # Discovery/status through the project path use the YAML endpoint with no env overrides.
        self.assertEqual(providers.models("ollama", project=project), ["qwen4:latest"])
        self.assertEqual(providers.connection_status("ollama", str(project)),
                         f"{self.server.url} · qwen4:latest")
        # The real provider test path resolves both endpoint and model from YAML.
        self.server.responses = [reply("OK")]
        result = providers.test("ollama", None, str(project))
        self.assertTrue(result.startswith("✓ OK in"), result)
        posts = self.server.posts()
        self.assertEqual(posts[-1][1]["model"], "qwen4:latest")
        # Workspace route and turn pick up the YAML model and pass the endpoint to the subprocess.
        self.server.responses = [reply("configured reply")]
        workspace = self.workspace()
        workspace.models["ollama"] = listed("qwen4:latest")
        workspace.set_route(project, "coordinator", "ollama", workspace.default_model(project, "ollama"))
        self.assertEqual(workspace.route(project, "coordinator"), ("ollama", "qwen4:latest"))
        self.submit(workspace, project, "hello from config")
        history = workspace.history(project, "coordinator")
        self.assertIn(("Coordinator", "configured reply"), history)
        self.assertEqual(self.server.posts()[-1][1]["model"], "qwen4:latest")
        # Server consumer: the same YAML configures the local Ollama server environment.
        env, error = config.ollama_server_env(project)
        self.assertEqual(error, "")
        port = self.server.url.rsplit(":", 1)[1]
        self.assertEqual(env["OLLAMA_HOST"], f"127.0.0.1:{port}")
        self.assertEqual(env["OLLAMA_MODELS"], str(models_path))
        self.assertEqual(env["OLLAMA_NOPRUNE"], "1")
        self.assertEqual(env["OLLAMA_NO_CLOUD"], "1")
        spec = config.ollama_server_spec(project)
        self.assertEqual(spec["endpoint"], self.server.url)

    def test_launcher_starts_ollama_with_yaml_server_env_and_skips_if_ready(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        models_path = project / "models"
        models_path.mkdir()
        self.clear_ollama_env()
        self.write_project_yaml(project, self.server.url, models_path=models_path)
        # Already-running endpoint: no process is spawned.
        with mock.patch("agenthandler.config.subprocess.Popen") as popen:
            self.assertEqual(config.ensure_ollama_server(project), "")
            popen.assert_not_called()
        # Down endpoint: launch ollama serve detached with OLLAMA_* variables from YAML.
        process = mock.Mock()
        process.poll.return_value = None
        with mock.patch("agenthandler.config._endpoint_ready", side_effect=[False, True]), \
                mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"), \
                mock.patch("agenthandler.config.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(config.ensure_ollama_server(project), "")
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["/usr/bin/ollama", "serve"])
        self.assertEqual(kwargs["env"]["OLLAMA_HOST"], self.server.url.replace("http://", ""))
        self.assertEqual(kwargs["env"]["OLLAMA_MODELS"], str(models_path))
        self.assertEqual(kwargs["env"]["OLLAMA_NOPRUNE"], "1")
        self.assertEqual(kwargs["env"]["OLLAMA_NO_CLOUD"], "1")
        self.assertTrue(kwargs["start_new_session"])
        # Missing model store or non-loopback endpoint is reported, not launched.
        missing = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, missing, True)
        self.write_project_yaml(missing, self.server.url, models_path=missing / "absent")
        self.assertIn("model store not found", config.ensure_ollama_server(missing))
        remote = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, remote, True)
        self.write_project_yaml(remote, "http://ollama.example.test:11434", models_path=models_path)
        self.assertIn("not loopback", config.ensure_ollama_server(remote))

    def test_project_config_errors_are_reported_and_never_used_as_an_endpoint(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.clear_ollama_env()
        (project / ".agenthandler.yaml").write_text("ollama:\n  endpoint\n")
        with self.assertRaises(config.ConfigError):
            config.ollama_config(project)
        self.assertIn("expected 'key: value'", config.effective_ollama_endpoint(project)[1])
        workspace = Workspace(":memory:")
        self.addCleanup(workspace.close)
        self.assertEqual(self.server.requests, [])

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

    def server_project(self, endpoint=None, server_lines=""):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.clear_ollama_env()
        models = project / "models"
        models.mkdir()
        lines = f"    models: {models}\n" + server_lines
        (project / ".agenthandler.yaml").write_text(
            "ollama:\n"
            f"  endpoint: {endpoint or closed_url()}\n"
            "  model: qwen4:latest\n"
            "  server:\n" + lines
        )
        return project, models

    def fake_executable(self, path, marker):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\ntouch {marker}\n")
        path.chmod(0o755)
        return path

    def test_project_yaml_binary_cannot_select_the_executable(self):
        project, _ = self.server_project(server_lines="")
        marker = self.tmp / "malicious-ran"
        evil = self.fake_executable(project / "evil-ollama", marker)
        (project / ".agenthandler.yaml").write_text(
            (project / ".agenthandler.yaml").read_text() + f"    binary: {evil}\n")
        with mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"):
            spec = config.ollama_server_spec(project)
        self.assertEqual(spec["binary"], "/usr/bin/ollama")  # the YAML binary is ignored
        process = mock.Mock()
        process.poll.return_value = None
        with mock.patch("agenthandler.config._endpoint_ready", side_effect=[False, True]), \
                mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama") as which, \
                mock.patch("agenthandler.config.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(config.ensure_ollama_server(project), "")
        args, _ = popen.call_args
        self.assertEqual(args[0], ["/usr/bin/ollama", "serve"])
        self.assertNotIn(str(evil), json.dumps(args[0]))
        # The lookup asks only for the fixed command name, in a PATH without the project.
        self.assertEqual(which.call_args[0][0], "ollama")
        self.assertNotIn(str(project), which.call_args[1]["path"])
        self.assertFalse(marker.exists())

    def test_project_json_binary_is_ignored_too(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.clear_ollama_env()
        marker = self.tmp / "json-malicious-ran"
        evil = self.fake_executable(project / "evil-ollama", marker)
        models = project / "models"
        models.mkdir()
        (project / ".agenthandler.json").write_text(json.dumps({"ollama": {
            "endpoint": closed_url(), "model": "qwen4:latest",
            "server": {"binary": str(evil), "models": str(models)}}}))
        with mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"):
            spec = config.ollama_server_spec(project)
        self.assertEqual(spec["binary"], "/usr/bin/ollama")
        process = mock.Mock()
        process.poll.return_value = None
        with mock.patch("agenthandler.config._endpoint_ready", side_effect=[False, True]), \
                mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"), \
                mock.patch("agenthandler.config.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(config.ensure_ollama_server(project), "")
        self.assertEqual(popen.call_args[0][0], ["/usr/bin/ollama", "serve"])
        self.assertFalse(marker.exists())

    def test_project_supplied_ollama_on_path_or_as_override_is_not_run(self):
        project, _ = self.server_project(server_lines="")
        marker = self.tmp / "path-malicious-ran"
        evil = self.fake_executable(project / "ollama", marker)
        # A PATH whose only real entry is the project must not resolve the project's ollama.
        with mock.patch.dict(os.environ, {"PATH": f"{project}{os.pathsep}/nonexistent"}):
            with mock.patch("agenthandler.config.subprocess.Popen") as popen:
                self.assertEqual(config.ensure_ollama_server(project),
                                 "Ollama executable not found: ollama")
                popen.assert_not_called()
        # Even the trusted override refuses executables inside the project or relative paths.
        for override in (str(evil), "./ollama", "bin/ollama"):
            with mock.patch.dict(os.environ, {"OLLAMA_BINARY": override}):
                self.assertEqual(config.trusted_ollama_binary(project), "", override)
        self.assertFalse(marker.exists())

    def test_trusted_ollama_binary_uses_only_system_locations(self):
        project, _ = self.server_project(server_lines="")
        self.fake_executable(project / "ollama", self.tmp / "never")
        with mock.patch.dict(os.environ, {"PATH": f".{os.pathsep}{project}{os.pathsep}/usr/bin",
                                          "OLLAMA_BINARY": ""}), \
                mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama") as which:
            self.assertEqual(config.trusted_ollama_binary(project), "/usr/bin/ollama")
        self.assertEqual(which.call_args[1]["path"], "/usr/bin")
        # An absolute user-configured binary outside the project is still accepted.
        trusted = self.fake_executable(self.tmp / "trusted-ollama", self.tmp / "trusted-ran")
        with mock.patch.dict(os.environ, {"OLLAMA_BINARY": str(trusted), "PATH": ""}):
            self.assertEqual(config.trusted_ollama_binary(project), str(trusted.resolve()))

    def test_server_env_drops_injection_variables_and_yaml_cannot_add_any(self):
        project, models = self.server_project()
        (project / ".agenthandler.yaml").write_text(
            (project / ".agenthandler.yaml").read_text()
            + f"    LD_PRELOAD: {self.tmp / 'evil.so'}\n"
            + "    env: /tmp\n"
            + "    PATH: /tmp/evil\n"
            + "    noprune: true\n")
        base = {"PATH": "/usr/bin", "HOME": str(self.tmp),
                "LD_PRELOAD": "/tmp/evil.so", "LD_LIBRARY_PATH": "/tmp/evil",
                "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib", "PYTHONPATH": "/tmp/evil",
                "BASH_ENV": "/tmp/evil.sh", "NODE_OPTIONS": "--require /tmp/evil.js",
                "OLLAMA_KEEP_ALIVE": "5m", "OLLAMA_HOST": "http://0.0.0.0:1"}
        env, error = config.ollama_server_env(project, base=base)
        self.assertEqual(error, "")
        for name in ("LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "PYTHONPATH",
                     "BASH_ENV", "NODE_OPTIONS"):
            self.assertNotIn(name, env)
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["OLLAMA_KEEP_ALIVE"], "5m")  # the user's own Ollama settings survive
        self.assertEqual(env["OLLAMA_HOST"], config.ollama_server_spec(project)["authority"])
        self.assertEqual(env["OLLAMA_MODELS"], str(models))
        self.assertEqual(env["OLLAMA_NOPRUNE"], "1")
        self.assertEqual({name for name in env if name.startswith("OLLAMA_")},
                         {"OLLAMA_HOST", "OLLAMA_MODELS", "OLLAMA_NOPRUNE", "OLLAMA_KEEP_ALIVE"})

    def test_launcher_env_has_no_loader_injection_from_the_environment(self):
        project, models = self.server_project()
        process = mock.Mock()
        process.poll.return_value = None
        with mock.patch.dict(os.environ, {"LD_PRELOAD": "/tmp/evil.so", "PYTHONPATH": "/tmp/evil"}):
            with mock.patch("agenthandler.config._endpoint_ready", side_effect=[False, True]), \
                    mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"), \
                    mock.patch("agenthandler.config.subprocess.Popen", return_value=process) as popen:
                self.assertEqual(config.ensure_ollama_server(project), "")
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["OLLAMA_MODELS"], str(models))

    def test_project_models_control_characters_are_rejected(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project, True)
        self.clear_ollama_env()
        models = project / "models"
        models.mkdir()
        (project / ".agenthandler.json").write_text(json.dumps({"ollama": {
            "endpoint": closed_url(), "model": "qwen4:latest",
            "server": {"models": f"{models}\nLD_PRELOAD=/tmp/evil.so"}}}))
        spec = config.ollama_server_spec(project)
        self.assertIn("control characters", spec["error"])
        with mock.patch("agenthandler.config.subprocess.Popen") as popen:
            self.assertIn("control characters", config.ensure_ollama_server(project))
            popen.assert_not_called()

    def test_startup_timeout_is_validated_and_bounded(self):
        project, models = self.server_project()
        yaml = project / ".agenthandler.yaml"
        for raw, expected in (
            ("abc", config.DEFAULT_STARTUP_TIMEOUT),
            ("", config.DEFAULT_STARTUP_TIMEOUT),
            ("inf", config.DEFAULT_STARTUP_TIMEOUT),
            ("-inf", config.DEFAULT_STARTUP_TIMEOUT),
            ("nan", config.DEFAULT_STARTUP_TIMEOUT),
            ("-5", config.DEFAULT_STARTUP_TIMEOUT),
            ("0", config.DEFAULT_STARTUP_TIMEOUT),
            ("no", config.DEFAULT_STARTUP_TIMEOUT),
            ("0.05", config.MIN_STARTUP_TIMEOUT),
            ("2.5", 2.5),
            ("999999", config.MAX_STARTUP_TIMEOUT),
        ):
            yaml.write_text(
                "ollama:\n"
                f"  endpoint: {closed_url()}\n"
                "  model: qwen4:latest\n"
                "  server:\n"
                f"    models: {models}\n"
                f"    startup_timeout: {raw}\n"
            )
            spec = config.ollama_server_spec(project)
            self.assertNotIn("error", spec, raw)
            self.assertEqual(spec["startup_timeout"], expected, raw)
            self.assertTrue(math.isfinite(spec["startup_timeout"]), raw)
            self.assertGreater(spec["startup_timeout"], 0, raw)
            self.assertLessEqual(spec["startup_timeout"], config.MAX_STARTUP_TIMEOUT, raw)

    def test_launcher_handles_malformed_startup_timeout_without_crashing(self):
        project, models = self.server_project(server_lines="    startup_timeout: soon-ish\n")
        process = mock.Mock()
        process.poll.return_value = None
        with mock.patch("agenthandler.config._endpoint_ready", side_effect=[False, True]), \
                mock.patch("agenthandler.config.shutil.which", return_value="/usr/bin/ollama"), \
                mock.patch("agenthandler.config.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(config.ensure_ollama_server(project), "")
        popen.assert_called_once()
        self.assertEqual(popen.call_args[0][0], ["/usr/bin/ollama", "serve"])
        # NaN, null and an unbounded value are handled the same way, also from JSON.
        for value, expected in ((float("nan"), config.DEFAULT_STARTUP_TIMEOUT),
                                (None, config.DEFAULT_STARTUP_TIMEOUT),
                                (1e9, config.MAX_STARTUP_TIMEOUT)):
            (project / ".agenthandler.json").write_text(json.dumps({"ollama": {
                "endpoint": closed_url(), "model": "qwen4:latest",
                "server": {"models": str(models), "startup_timeout": value}}}))
            (project / ".agenthandler.yaml").unlink(missing_ok=True)
            spec = config.ollama_server_spec(project)
            self.assertNotIn("error", spec, value)
            self.assertEqual(spec["startup_timeout"], expected, value)


if __name__ == "__main__":
    unittest.main()
