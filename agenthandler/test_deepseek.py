"""The standalone deepseek.py provider, against a scripted fake DeepSeek API.

.venv/bin/python -m unittest agenthandler.test_deepseek
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from . import providers
from .providers import command, connection_status, events, models

SCRIPT = str(Path(__file__).with_name("deepseek.py"))


def text_chunk(content):
    return {"choices": [{"delta": {"content": content}}]}


def reasoning_chunk(content):
    return {"choices": [{"delta": {"reasoning_content": content}}]}


def tool_chunk(index, id=None, name=None, arguments=None):
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    call = {"index": index}
    if id is not None:
        call["id"] = id
    if function:
        call["function"] = function
    return {"choices": [{"delta": {"tool_calls": [call]}}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/models":
            body = json.dumps({"data": [{"id": "deepseek-v4-pro"}, {"id": "deepseek-flash"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.server.requests.append((self.path, json.loads(self.rfile.read(length).decode())))
        chunks = self.server.responses.pop(0)
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        body += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FakeServer:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.responses = []
        self.httpd.requests = []
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def responses(self):
        return self.httpd.responses

    @responses.setter
    def responses(self, value):
        self.httpd.responses = value

    @property
    def requests(self):
        return self.httpd.requests

    def shutdown(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class DeepSeekTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(self.server.shutdown)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def env(self, key=True):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.tmp),
               "XDG_STATE_HOME": str(self.tmp), "DEEPSEEK_BASE_URL": self.server.url}
        if key:
            env["DEEPSEEK_API_KEY"] = "test-key"
        return env

    def invoke(self, prompt="hi", session=None, access=None, cwd=None, env=None):
        argv = [sys.executable, "-I", "-u", SCRIPT]
        if session:
            argv += ["--session", session]
        if access:
            argv += ["--access", access]
        result = subprocess.run(argv, input=prompt, cwd=str(cwd or self.tmp),
                                capture_output=True, text=True, timeout=120, env=env or self.env())
        self.assertNotIn("test-key", result.stdout, result.stdout)  # the key is never printed
        return result

    def parse(self, stdout):
        return [item for line in stdout.splitlines() for item in events("deepseek", line)]

    def test_streamed_text_reply_joins_chunks(self):
        self.server.responses = [[text_chunk("Hello"), text_chunk(" world"), text_chunk("!")]]
        result = self.invoke("greet")
        self.assertEqual(result.returncode, 0)
        found = self.parse(result.stdout)
        self.assertEqual([value for kind, value in found if kind == "text"], ["Hello world!"])
        self.assertEqual(len([value for kind, value in found if kind == "session"]), 1)

    def test_tool_call_round_trip_runs_and_feeds_back(self):
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="write_file",
                        arguments='{"path": "out.txt", "content": "he'),
             tool_chunk(0, arguments='llo"}')],
            [text_chunk("done")],
        ]
        result = self.invoke("write hello")
        self.assertEqual(result.returncode, 0)
        self.assertEqual((self.tmp / "out.txt").read_text(), "hello")
        self.assertTrue(any(kind == "activity" for kind, _ in self.parse(result.stdout)))
        messages = self.server.requests[1][1]["messages"]
        tool = [message for message in messages if message.get("role") == "tool"][0]
        self.assertEqual(tool["tool_call_id"], "call_1")
        self.assertIn("wrote", tool["content"])

    def test_usage_becomes_context(self):
        self.server.responses = [[text_chunk("ok"),
                                  {"choices": [], "usage": {"prompt_tokens": 1234, "completion_tokens": 2}}]]
        result = self.invoke()
        self.assertEqual(result.returncode, 0)
        self.assertEqual([value for kind, value in self.parse(result.stdout) if kind == "context"], [1234])

    def test_missing_key_fails_without_leaking_it(self):
        result = self.invoke(env=self.env(key=False))
        self.assertEqual(result.returncode, 1)
        errors = [value for kind, value in self.parse(result.stdout) if kind == "error"]
        self.assertTrue(any("/deepseek-key" in error for error in errors), errors)

    def test_session_resume_strips_reasoning(self):
        self.server.responses = [[reasoning_chunk("secret reasoning"), text_chunk("first reply")]]
        first = self.invoke("first question")
        session_id = [value for kind, value in self.parse(first.stdout) if kind == "session"][0]
        self.server.responses = [[text_chunk("second reply")]]
        self.invoke("second question", session=session_id)
        messages = self.server.requests[1][1]["messages"]
        contents = [message.get("content") for message in messages]
        self.assertIn("first question", contents)
        self.assertIn("first reply", contents)
        self.assertIn("second question", contents)
        self.assertTrue(all("reasoning_content" not in message for message in messages))

    def test_project_access_refuses_outside_writes(self):
        project = self.tmp / "proj"
        project.mkdir()
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="write_file",
                        arguments='{"path": "../outside.txt", "content": "x"}')],
            [text_chunk("tried")],
        ]
        result = self.invoke(cwd=project, access="project")
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.tmp / "outside.txt").exists())

    def test_read_access_refuses_tools_it_did_not_offer(self):
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="bash", arguments='{"command": "touch ran.txt"}')],
            [text_chunk("tried")],
        ]
        result = self.invoke(access="read")
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.tmp / "ran.txt").exists())
        self.assertNotIn("bash", json.dumps(self.server.requests[0][1]["tools"]))

    def test_system_message_lists_project_skills(self):
        skill = self.tmp / ".claude/skills/foo"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: foo\ndescription: Does foo things.\n---\n")
        self.server.responses = [[text_chunk("ok")]]
        result = self.invoke()
        self.assertEqual(result.returncode, 0)
        system = self.server.requests[0][1]["messages"][0]["content"]
        self.assertIn("Skills available.", system)
        self.assertIn(f"- foo: Does foo things. (file: {(skill / 'SKILL.md').resolve()})", system)

    def test_system_message_without_skills_is_unchanged(self):
        self.server.responses = [[text_chunk("ok")]]
        result = self.invoke()
        self.assertEqual(result.returncode, 0)
        system = self.server.requests[0][1]["messages"][0]["content"]
        self.assertEqual(system, f"You are a coding agent working in {self.tmp.resolve()}. Use the tools to "
                                 "read, edit and run code; paths are relative to that directory. When you are "
                                 "done, reply with a short report.")

    def test_command_builds_the_argv(self):
        argv, stdin = command("deepseek", "deepseek-flash", None, "hi", "read")
        self.assertEqual(argv[0], sys.executable)
        self.assertIn("-I", argv)
        self.assertIn("-u", argv)
        self.assertIn("--access", argv)
        self.assertIn("read", argv)
        self.assertIn("--model", argv)
        self.assertIn("deepseek-flash", argv)
        self.assertEqual(stdin, "hi")

    def test_models_and_status_use_the_api(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key",
                                          "DEEPSEEK_BASE_URL": self.server.url}):
            self.assertEqual(models("deepseek"), ["deepseek-v4-pro", "deepseek-flash"])
            status = connection_status("deepseek", ".")
            self.assertIn("…" + "test-key"[-4:], status)
            self.assertNotIn("test-key", status)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DEEPSEEK_API_KEY", None)
            self.assertEqual(models("deepseek"), ["deepseek-v4-pro", "deepseek-flash"])
            self.assertIn("/deepseek-key", connection_status("deepseek", "."))


if __name__ == "__main__":
    unittest.main()
