"""The standalone deepseek.py provider, against a scripted fake DeepSeek API.

.venv/bin/python -m unittest agenthandler.test_deepseek
"""

import importlib.util
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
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
        spec = self.server.responses.pop(0)
        if isinstance(spec, dict) and "status" in spec:
            payload = spec.get("body", {})
            body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
            self.send_response(spec["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        done = True
        if isinstance(spec, dict) and "chunks" in spec:
            chunks, done = spec["chunks"], spec.get("done", True)
        else:
            chunks = spec
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        if done:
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

    def tool_results(self):
        messages = self.server.requests[-1][1]["messages"]
        return [message["content"] for message in messages if message.get("role") == "tool"]

    def test_streamed_text_reply_joins_chunks(self):
        self.server.responses = [[text_chunk("Hello"), text_chunk(" world"), text_chunk("!")]]
        result = self.invoke("greet")
        self.assertEqual(result.returncode, 0)
        found = self.parse(result.stdout)
        self.assertEqual([value for kind, value in found if kind == "text"], ["Hello world!"])
        self.assertEqual(len([value for kind, value in found if kind == "session"]), 1)

    def test_api_connect_timeout_falls_back_to_ipv4_with_long_stream_timeout(self):
        module = self.deepseek_module()
        module.BASE_URL = "https://deepseek.invalid"
        module.KEY = "test-key"
        ipv6_address = ("2001:db8::1", 443, 0, 0)
        ipv4_address = ("192.0.2.1", 443)
        addresses = [
            (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ipv6_address),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ipv4_address),
        ]
        ipv6, ipv4 = mock.Mock(), mock.Mock()
        ipv6.connect.side_effect = socket.timeout("IPv6 connection stalled")
        body = b"data: " + json.dumps(text_chunk("fallback worked")).encode() + b"\n\ndata: [DONE]\n\n"
        response = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        ipv4.makefile.return_value = io.BytesIO(response)
        with mock.patch.object(module.urllib.request, "getproxies", return_value={}), \
                mock.patch.object(socket, "getaddrinfo", return_value=addresses), \
                mock.patch.object(socket, "socket", side_effect=[ipv6, ipv4]), \
                mock.patch.object(ssl.SSLContext, "wrap_socket", return_value=ipv4) as wrap_socket, \
                mock.patch.object(module, "emit"):
            result = module.call_api([], [])

        self.assertEqual(result, ("fallback worked", "", [], None))
        self.assertEqual(ipv6.mock_calls, [
            mock.call.settimeout(3), mock.call.connect(ipv6_address), mock.call.close(),
        ])
        self.assertEqual(ipv4.mock_calls[:3], [
            mock.call.settimeout(3), mock.call.connect(ipv4_address), mock.call.settimeout(300),
        ])
        self.assertEqual(ipv4.settimeout.call_args_list, [mock.call(3), mock.call(300)])
        wrap_socket.assert_called_once_with(ipv4, server_hostname="deepseek.invalid")

    def test_streamed_events_are_emitted_during_the_stream(self):
        module = self.deepseek_module()
        emitted, snapshots = [], []
        lines = [
            b"data: " + json.dumps(text_chunk("Hel")).encode() + b"\n\n",
            b"data: " + json.dumps(text_chunk("lo world")).encode() + b"\n\n",
            b"data: " + json.dumps(tool_chunk(0, id="call_1", name="write_file",
                                              arguments='{"path": "out.txt", "content": "hi"}')).encode() + b"\n\n",
            b"data: " + json.dumps(text_chunk("!")).encode() + b"\n\n",
            b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 42}}).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ]

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                for index, line in enumerate(lines):
                    if index:
                        time.sleep(0.01)
                        snapshots.append((index, [event["message"]["content"] for event in emitted]))
                    yield line

        with mock.patch.object(module, "_open_api_request", return_value=Stream()), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            text, reasoning, calls, prompt_tokens = module.call_api([], [])
        self.assertEqual(snapshots[0][1], [])
        self.assertEqual(snapshots[1][1], [])
        self.assertEqual(snapshots[2][1][0], [{"type": "text", "text": "Hello world"}])
        before_finish = [block for content in snapshots[2][1] for block in content if block["type"] == "tool_use"]
        self.assertEqual(before_finish, [{"type": "tool_use", "id": "call_1", "name": "write_file",
                                          "input": {"path": "out.txt", "content": "hi"}}])
        self.assertEqual(text, "Hello world!")
        self.assertEqual(reasoning, "")
        self.assertEqual([(call["id"], call["name"], call["arguments"]) for call in calls],
                         [("call_1", "write_file", '{"path": "out.txt", "content": "hi"}')])
        self.assertEqual(prompt_tokens, 42)
        self.assertEqual(emitted[-1]["message"], {"content": [], "usage": {"input_tokens": 42}})

    def test_interleaved_arguments_emit_only_complete_tool_calls(self):
        module = self.deepseek_module()
        chunks = [tool_chunk(0, id="a", name="bash", arguments='{"command":"echo '),
                  tool_chunk(1, id="b", name="read_file", arguments='{"path":"file"}'),
                  tool_chunk(0, arguments='hello"}'),
                  tool_chunk(2, id="c", name="bash", arguments='{"command":'),
                  tool_chunk(3, id="d", name="bash")]
        stream = mock.MagicMock()
        stream.__enter__.return_value = ([b"data: " + json.dumps(chunk).encode() for chunk in chunks]
                                         + [b"data: [DONE]\n\n"])
        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=stream), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            module.call_api([], [])
        blocks = [block for event in emitted for block in event["message"]["content"]]
        self.assertCountEqual(blocks, [
            {"type": "tool_use", "id": "a", "name": "bash", "input": {"command": "echo hello"}},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "file"}},
        ])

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

    def test_usage_event_preserves_cache_metrics_zero_and_unknown_fields(self):
        module = self.deepseek_module()
        lines = [
            b"data: " + json.dumps(text_chunk("ok")).encode() + b"\n\n",
            b"data: " + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 1234, "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 1234, "completion_tokens": 0,
                "total_tokens": 1234, "unknown_metric": {"nested": True},
            }}).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ]
        stream = mock.MagicMock()
        stream.__enter__.return_value = lines
        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=stream), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            text, reasoning, calls, prompt_tokens = module.call_api([], [])
        self.assertEqual((text, reasoning, calls, prompt_tokens), ("ok", "", [], 1234))
        usage_events = [event for event in emitted if event.get("type") == "usage"]
        self.assertEqual(len(usage_events), 1)
        event = usage_events[0]
        self.assertTrue(event["request_id"])
        self.assertEqual(event["model"], "deepseek-v4-pro")
        self.assertEqual(event["outcome"], "complete")
        self.assertIs(event["complete"], True)
        self.assertIs(event["usage_complete"], True)
        self.assertEqual(event["usage"], {
            "prompt_tokens": 1234, "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 1234, "completion_tokens": 0,
            "reasoning_tokens": None, "total_tokens": 1234, "unknown_metric": {"nested": True},
        })
        self.assertEqual(emitted[-1]["message"], {"content": [], "usage": {"input_tokens": 1234}})

    def test_each_api_call_emits_one_usage_event_with_unique_request_id(self):
        module = self.deepseek_module()

        def call(usage_chunks):
            lines = [b"data: " + json.dumps(text_chunk("ok")).encode() + b"\n\n"]
            lines += [b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n"
                      for usage in usage_chunks]
            lines.append(b"data: [DONE]\n\n")
            stream = mock.MagicMock()
            stream.__enter__.return_value = lines
            emitted = []
            with mock.patch.object(module, "_open_api_request", return_value=stream), \
                    mock.patch.object(module, "emit", side_effect=emitted.append):
                module.call_api([], [])
            return [event for event in emitted if event.get("type") == "usage"]

        first = call([{"prompt_tokens": 10}, {"prompt_tokens": 20, "completion_tokens": 3}])
        second = call([{"prompt_tokens": 5, "prompt_cache_hit_tokens": 4,
                        "prompt_cache_miss_tokens": 1, "completion_tokens": 0}])
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0]["usage"]["prompt_tokens"], 20)
        self.assertEqual(first[0]["usage"]["completion_tokens"], 3)
        self.assertEqual(second[0]["usage"]["prompt_cache_hit_tokens"], 4)
        self.assertNotEqual(first[0]["request_id"], second[0]["request_id"])
        self.assertTrue(first[0]["request_id"] and second[0]["request_id"])

    def test_missing_usage_emits_no_usage_event(self):
        module = self.deepseek_module()
        stream = mock.MagicMock()
        stream.__enter__.return_value = [
            b"data: " + json.dumps(text_chunk("ok")).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ]
        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=stream), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            _, _, _, prompt_tokens = module.call_api([], [])
        self.assertIsNone(prompt_tokens)
        self.assertEqual([event for event in emitted if event.get("type") == "usage"], [])

    def test_usage_event_reports_outcome_complete_and_reasoning_tokens(self):
        module = self.deepseek_module()

        def call(usage):
            lines = [b"data: " + json.dumps(text_chunk("ok")).encode() + b"\n\n",
                     b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}).encode() + b"\n\n",
                     b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n",
                     b"data: [DONE]\n\n"]
            stream = mock.MagicMock()
            stream.__enter__.return_value = lines
            emitted = []
            with mock.patch.object(module, "_open_api_request", return_value=stream), \
                    mock.patch.object(module, "emit", side_effect=emitted.append):
                module.call_api([], [])
            return [event for event in emitted if event.get("type") == "usage"][0]

        reported = call({"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 80,
                         "prompt_cache_miss_tokens": 20,
                         "completion_tokens_details": {"reasoning_tokens": 12}})
        self.assertEqual(reported["outcome"], "complete")
        self.assertIs(reported["complete"], True)
        self.assertIs(reported["usage_complete"], True)
        self.assertEqual(reported["finish_reason"], "stop")
        self.assertEqual(reported["usage"]["reasoning_tokens"], 12)
        self.assertEqual(reported["usage"]["completion_tokens_details"], {"reasoning_tokens": 12})
        zero = call({"prompt_tokens": 100, "completion_tokens": 20,
                     "completion_tokens_details": {"reasoning_tokens": 0}})
        self.assertEqual(zero["usage"]["reasoning_tokens"], 0)
        self.assertIs(zero["complete"], True)
        self.assertIs(zero["usage_complete"], False)  # stream finished, but cache fields were not reported
        missing = call({"prompt_tokens": 100, "completion_tokens": 20})
        self.assertIs(missing["complete"], True)
        self.assertIs(missing["usage_complete"], False)
        self.assertIsNone(missing["usage"]["reasoning_tokens"])
        self.assertIsNone(missing["usage"]["prompt_cache_hit_tokens"])
        self.assertIsNone(missing["usage"]["prompt_cache_miss_tokens"])

    def test_premature_eof_raises_interrupted_and_emits_received_usage_once(self):
        module = self.deepseek_module()
        lines = [
            b"data: " + json.dumps(text_chunk("partial")).encode() + b"\n\n",
            b"data: " + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 50, "completion_tokens": 0, "prompt_cache_hit_tokens": 40,
                "prompt_cache_miss_tokens": 10}}).encode() + b"\n\n",
        ]
        stream = mock.MagicMock()
        stream.__enter__.return_value = lines
        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=stream), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            with self.assertRaises(module.InterruptedTurn) as caught:
                module.call_api([], [])
        self.assertIn("interrupted", str(caught.exception).lower())
        usage = [event for event in emitted if event.get("type") == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "interrupted")
        self.assertIs(usage[0]["complete"], False)
        self.assertIs(usage[0]["usage_complete"], True)  # all usage fields arrived despite interruption
        self.assertEqual(usage[0]["usage"]["prompt_tokens"], 50)
        self.assertEqual(usage[0]["usage"]["prompt_cache_hit_tokens"], 40)
        self.assertEqual(usage[0]["usage"]["prompt_cache_miss_tokens"], 10)

    def test_usage_is_emitted_once_in_cleanup_even_when_stream_raises(self):
        module = self.deepseek_module()

        class BrokenStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                yield b"data: " + json.dumps(text_chunk("partial")).encode() + b"\n\n"
                yield b"data: " + json.dumps({"choices": [], "usage": {
                    "prompt_tokens": 15, "completion_tokens": 1,
                    "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 15,
                    "completion_tokens_details": {"reasoning_tokens": 0}}}).encode() + b"\n\n"
                raise ConnectionResetError("connection reset")

        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=BrokenStream()), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            with self.assertRaises(ConnectionResetError):
                module.call_api([], [])
        usage = [event for event in emitted if event.get("type") == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "error")
        self.assertIs(usage[0]["complete"], False)
        self.assertIs(usage[0]["usage_complete"], True)
        self.assertEqual(usage[0]["usage"], {
            "prompt_tokens": 15, "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 15, "completion_tokens": 1,
            "completion_tokens_details": {"reasoning_tokens": 0}, "reasoning_tokens": 0,
        })

    def test_premature_eof_reports_interrupted_turn_instead_of_partial_success(self):
        self.server.responses = [{"chunks": [text_chunk("partial answer")], "done": False}]
        result = self.invoke("hi")
        self.assertNotEqual(result.returncode, 0)
        found = self.parse(result.stdout)
        errors = [value for kind, value in found if kind == "error"]
        self.assertTrue(any("interrupted" in error.lower() and "premature" in error.lower()
                            for error in errors), errors)
        self.assertFalse(any(kind == "error" and "No response" in value for kind, value in found))
        session_id = [value for kind, value in found if kind == "session"][0]
        saved = json.loads((self.tmp / "agenthandler/deepseek" / f"{session_id}.json").read_text())
        self.assertFalse(any(message.get("content") == "partial answer" for message in saved))

    def test_finish_reason_length_is_interrupted_and_retains_usage(self):
        module = self.deepseek_module()
        lines = [
            b"data: " + json.dumps(text_chunk("partial answer")).encode() + b"\n\n",
            b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}).encode() + b"\n\n",
            b"data: " + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 70, "completion_tokens": 30, "prompt_cache_hit_tokens": 60,
                "prompt_cache_miss_tokens": 10}}).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ]
        stream = mock.MagicMock()
        stream.__enter__.return_value = lines
        emitted = []
        with mock.patch.object(module, "_open_api_request", return_value=stream), \
                mock.patch.object(module, "emit", side_effect=emitted.append):
            with self.assertRaises(module.InterruptedTurn) as caught:
                module.call_api([], [])
        self.assertIn("length", str(caught.exception))
        self.assertIn("truncated", str(caught.exception).lower())
        usage = [event for event in emitted if event.get("type") == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "interrupted")
        self.assertIs(usage[0]["complete"], False)
        self.assertIs(usage[0]["usage_complete"], True)
        self.assertEqual(usage[0]["finish_reason"], "length")
        self.assertEqual(usage[0]["usage"], {
            "prompt_tokens": 70, "prompt_cache_hit_tokens": 60,
            "prompt_cache_miss_tokens": 10, "completion_tokens": 30,
            "reasoning_tokens": None,
        })

    def test_finish_reason_length_reports_interrupted_and_does_not_save_partial_turn(self):
        self.server.responses = [[
            text_chunk("partial answer"),
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": {
                "prompt_tokens": 70, "completion_tokens": 30,
                "prompt_cache_hit_tokens": 60, "prompt_cache_miss_tokens": 10}},
        ]]
        result = self.invoke("hi")
        self.assertNotEqual(result.returncode, 0)
        found = self.parse(result.stdout)
        errors = [value for kind, value in found if kind == "error"]
        self.assertTrue(any("length" in error and "interrupted" in error.lower()
                            and "partial output was not saved" in error for error in errors), errors)
        usage = [value for kind, value in found if kind == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "interrupted")
        self.assertIs(usage[0]["complete"], False)
        self.assertIs(usage[0]["usage_complete"], True)
        self.assertEqual(usage[0]["finish_reason"], "length")
        self.assertEqual(usage[0]["usage"]["prompt_tokens"], 70)
        self.assertEqual(usage[0]["usage"]["completion_tokens"], 30)
        self.assertEqual(usage[0]["usage"]["prompt_cache_hit_tokens"], 60)
        session_id = [value for kind, value in found if kind == "session"][0]
        saved = json.loads((self.tmp / "agenthandler/deepseek" / f"{session_id}.json").read_text())
        self.assertFalse(any(message.get("content") == "partial answer" for message in saved))
        self.assertFalse(any(message.get("role") == "assistant" for message in saved))

    def test_legacy_session_rejected_for_stripped_reasoning_reports_recovery_and_keeps_file(self):
        session_id = "a" * 32
        history = [
            {"role": "system", "content": "you are a coding agent"},
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old reply"},
        ]
        session_file = self.tmp / "agenthandler/deepseek" / f"{session_id}.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        original = json.dumps(history)
        session_file.write_text(original)
        self.server.responses = [{"status": 400, "body": {"error": {
            "message": "Missing `reasoning_content` field in the assistant message at message index 2"}}}]
        result = self.invoke("new question", session=session_id)
        self.assertEqual(result.returncode, 1)
        errors = [value for kind, value in self.parse(result.stdout) if kind == "error"]
        self.assertTrue(any("reasoning_content" in error and "/clear" in error
                            and "saved history" in error for error in errors), errors)
        self.assertEqual(session_file.read_text(), original)

    def test_missing_key_fails_without_leaking_it(self):
        result = self.invoke(env=self.env(key=False))
        self.assertEqual(result.returncode, 1)
        errors = [value for kind, value in self.parse(result.stdout) if kind == "error"]
        self.assertTrue(any("/deepseek-key" in error for error in errors), errors)

    def test_session_resume_keeps_saved_history_intact(self):
        self.server.responses = [[reasoning_chunk("secret reasoning"), text_chunk("first reply")]]
        first = self.invoke("first question")
        session_id = [value for kind, value in self.parse(first.stdout) if kind == "session"][0]
        history_path = self.tmp / "agenthandler/deepseek" / f"{session_id}.json"
        saved_first = json.loads(history_path.read_text())
        self.assertEqual(saved_first[-1]["reasoning_content"], "secret reasoning")
        self.server.responses = [[text_chunk("second reply")]]
        second = self.invoke("second question", session=session_id)
        self.assertEqual(second.returncode, 0)
        messages = self.server.requests[1][1]["messages"]
        contents = [message.get("content") for message in messages]
        self.assertIn("first question", contents)
        self.assertIn("first reply", contents)
        self.assertIn("second question", contents)
        assistant = next(message for message in messages if message.get("content") == "first reply")
        self.assertEqual(assistant["reasoning_content"], "secret reasoning")
        saved_second = json.loads(history_path.read_text())
        self.assertEqual(saved_second[:len(saved_first)], saved_first)
        self.assertIn("second reply", [message.get("content") for message in saved_second])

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

    def test_project_access_refuses_outside_reads(self):
        project = self.tmp / "proj"
        project.mkdir()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n")
        (project / "inside.txt").write_text("hello\n")
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="read_file", arguments=json.dumps({"path": str(outside)}))],
            [tool_chunk(0, id="call_2", name="read_file", arguments='{"path": "inside.txt"}')],
            [tool_chunk(0, id="call_3", name="grep",
                        arguments=json.dumps({"pattern": "secret", "path": str(self.tmp)}))],
            [tool_chunk(0, id="call_4", name="glob", arguments=json.dumps({"pattern": str(self.tmp) + "/*"}))],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project")
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertIn("refusing to read outside the project", tools[0])
        self.assertNotIn("secret", tools[0])
        self.assertIn("hello", tools[1])
        self.assertIn("refusing to read outside the project", tools[2])
        self.assertIn("refusing to read outside the project", tools[3])

    def test_read_access_refuses_outside_reads(self):
        project = self.tmp / "proj"
        project.mkdir()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n")
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="read_file", arguments=json.dumps({"path": str(outside)}))],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="read")
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertIn("refusing to read outside the project", tools[0])
        self.assertNotIn("secret", tools[0])

    def test_full_access_reads_outside_project(self):
        project = self.tmp / "proj"
        project.mkdir()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n")
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="read_file", arguments=json.dumps({"path": str(outside)}))],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="full")
        self.assertEqual(result.returncode, 0)
        self.assertIn("secret", self.tool_results()[0])

    def deepseek_module(self):
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(self.tmp)}):
            spec = importlib.util.spec_from_file_location("deepseek_under_test", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module

    def test_symlinks_cannot_escape_the_project(self):
        project = self.tmp / "proj"
        project.mkdir()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret\n")
        (project / "leak.txt").symlink_to(outside)
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="read_file", arguments='{"path": "leak.txt"}')],
            [tool_chunk(0, id="call_2", name="glob", arguments='{"pattern": "leak*"}')],
            [tool_chunk(0, id="call_3", name="write_file",
                        arguments='{"path": "leak.txt", "content": "overwritten"}')],
            [tool_chunk(0, id="call_4", name="edit_file",
                        arguments='{"path": "leak.txt", "old_string": "secret", "new_string": "x"}')],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project")
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        for index in range(4):
            self.assertIn("refusing to", tools[index], tools[index])
            self.assertNotIn("secret", tools[index])
        self.assertEqual(outside.read_text(), "secret\n")

    def test_grep_validates_every_candidate_including_symlinks(self):
        project = self.tmp / "proj"
        project.mkdir()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret token\n")
        (project / "inside.txt").write_text("hello world\n")
        (project / "leak.txt").symlink_to(outside)
        (project / "alias.txt").symlink_to(project / "inside.txt")
        (project / "dirlink").symlink_to(self.tmp)
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="grep", arguments='{"pattern": "secret"}')],
            [tool_chunk(0, id="call_2", name="grep", arguments='{"pattern": "hello"}')],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project")
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertEqual(tools[0], "(no matches)")
        self.assertIn("inside.txt", tools[1])
        self.assertIn("alias.txt", tools[1])

    def test_shell_argv_wraps_bash_in_bwrap_for_project_mode(self):
        module = self.deepseek_module()
        module.BWRAP_PROBE = (True, "/usr/bin/bwrap")  # the probe is cached; no need to run it
        project = self.tmp / "proj"
        argv = module.shell_argv("echo hi", "project", project, project)
        self.assertEqual(argv[0], "bwrap")
        index = argv.index("--bind")
        self.assertEqual(argv[index + 1:index + 3], [str(project), str(project)])
        self.assertEqual(argv[-3:], ["bash", "-c", "echo hi"])
        self.assertNotIn("--unshare-net", argv)
        self.assertEqual(argv.count("--bind"), 1)  # a plain project gets nothing else writable

    def git_run(self, *args, cwd, home=None):
        """Run real Git against a throwaway config so the host's Git settings never leak in."""
        home = home or (self.tmp / "githome")
        home.mkdir(parents=True, exist_ok=True)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home),
               "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, env=env)

    def make_repo(self, base, name="repo", branch="main"):
        repo = base / name
        repo.mkdir(parents=True)
        self.assertEqual(self.git_run("init", "-q", "-b", branch, cwd=repo).returncode, 0)
        (repo / "a.txt").write_text("a\n")
        self.assertEqual(self.git_run("add", "-A", cwd=repo).returncode, 0)
        done = self.git_run("commit", "-qm", "init", cwd=repo)
        self.assertEqual(done.returncode, 0, done.stderr)
        return repo

    def make_worktree(self, base, name="repo-wt-t", branch="ah/t", repo=None):
        """A real linked Git worktree (tmp/repo-wt-NAME next to tmp/repo)."""
        repo = repo or self.make_repo(base)
        worktree = base / name
        done = self.git_run("worktree", "add", "-q", str(worktree), "-b", branch, cwd=repo)
        self.assertEqual(done.returncode, 0, done.stderr)
        return repo, worktree

    def test_shell_argv_binds_only_minimal_verified_worktree_metadata(self):
        module = self.deepseek_module()
        module.BWRAP_PROBE = (True, "/usr/bin/bwrap")
        repo, project = self.make_worktree(self.tmp)
        common = repo / ".git"
        gitdir = common / "worktrees" / project.name
        argv = module.shell_argv("git status", "project", project, project)
        binds = [tuple(argv[i + 1:i + 3]) for i, part in enumerate(argv)
                 if part == "--bind" and argv[i + 1] != str(project)]
        self.assertEqual(binds, [(str(path), str(path)) for path in (
            gitdir, common / "objects")])
        self.assertIn(str(common / "refs/heads/ah/t"), argv)
        # Never the shared Git directory, the main checkout, or shared config/hooks.
        for forbidden in (common, common / "config", common / "hooks", repo, common / "refs" / "heads"):
            self.assertNotIn((str(forbidden), str(forbidden)), binds)

    def test_shell_argv_is_plain_bash_without_bwrap(self):
        module = self.deepseek_module()
        module.BWRAP_PROBE = (False, "bwrap not installed")
        project = self.tmp / "proj"
        self.assertEqual(module.shell_argv("echo hi", "project", project, project),
                         ["/bin/bash", "-c", "echo hi"])

    def test_shell_argv_is_plain_bash_when_bwrap_is_unusable(self):
        module = self.deepseek_module()
        module.BWRAP_PROBE = (False, "bwrap unusable: No permissions to creating new namespace")
        project = self.tmp / "proj"
        self.assertEqual(module.shell_argv("echo hi", "project", project, project),
                         ["/bin/bash", "-c", "echo hi"])

    def test_shell_argv_is_plain_bash_in_read_and_full_mode(self):
        module = self.deepseek_module()
        module.BWRAP_PROBE = (True, "/usr/bin/bwrap")
        for access in ("read", "full"):
            self.assertEqual(module.shell_argv("echo hi", access, self.tmp, self.tmp),
                             ["/bin/bash", "-c", "echo hi"])

    def test_git_metadata_dirs_accepts_a_real_linked_worktree(self):
        module = self.deepseek_module()
        repo, project = self.make_worktree(self.tmp)
        common = repo / ".git"
        self.assertEqual(module.git_metadata_dirs(project), [
            common / "worktrees" / project.name,
            common / "objects",
            common / "refs/heads/ah/t",
            common / "logs/refs/heads/ah/t",
        ])
        self.assertEqual(module.git_metadata_dirs(repo), [])  # the main checkout is not a worktree
        self.assertEqual(module.git_metadata_dirs(self.tmp / "elsewhere"), [])

    def test_nested_branch_metadata_excludes_siblings_and_rejects_aliases(self):
        module = self.deepseek_module()
        repo, project = self.make_worktree(self.tmp, "repo-wt-team/t", "ah/team/t")
        self.make_worktree(self.tmp, "repo-wt-team/other", "ah/team/other", repo)
        common = repo / ".git"
        paths = module.git_metadata_dirs(project)
        self.assertEqual(paths[2:], [common / "refs/heads/ah/team/t",
                                     common / "logs/refs/heads/ah/team/t"])
        for path in paths[2:]:
            sibling = path.with_name("other")
            self.assertFalse(any(sibling.is_relative_to(bound) for bound in paths))
            for target in (path, path.parent):
                saved = target.with_name("saved")
                target.rename(saved)
                self.assertEqual(module.git_metadata_dirs(project), [])
                target.symlink_to(saved)
                self.assertEqual(module.git_metadata_dirs(project), [])
                target.unlink()
                saved.rename(target)
            saved = path.read_bytes()
            path.unlink()
            path.hardlink_to(sibling)
            self.assertEqual(module.git_metadata_dirs(project), [])
            path.unlink()
            path.write_bytes(saved)
        paths[2].write_text("ref: refs/heads/ah/team/other\n")
        self.assertEqual(module.git_metadata_dirs(project), [])

    def test_redirected_head_cannot_select_another_registered_branch(self):
        module = self.deepseek_module()
        repo, wt = self.make_worktree(self.tmp, "repo-wt-a", "ah/a")
        self.make_worktree(self.tmp, "repo-wt-b", "ah/b", repo)
        gitdir, _, _, _ = module.git_metadata_dirs(wt)
        (gitdir / "HEAD").write_text("ref: refs/heads/ah/b\n")
        self.assertEqual(module.git_metadata_dirs(wt), [])

    def test_private_ref_commit_and_publication_without_namespaces(self):
        # Exercise the host wrapper even when the kernel disables bwrap.
        # Simulate the private ref mount in a disposable copy of the common dir.
        module = self.deepseek_module()
        module.BWRAP_PROBE = (True, "bwrap")
        repo, wt = self.make_worktree(self.tmp)
        self.make_worktree(self.tmp, "repo-wt-other", "ah/other", repo)
        common = repo / ".git"
        sibling = common / "refs/heads/ah/other"
        before = sibling.read_bytes()
        sibling_log = common / "logs/refs/heads/ah/other"
        sibling_history = sibling_log.read_bytes()
        fake = f"""
import os, subprocess, sys, tempfile
from pathlib import Path
args = sys.argv[1:]
common = Path({str(common)!r})
private = Path(args[args.index(str(common / 'refs/heads/ah')) - 1])
assert private != common / 'refs/heads/ah'
logs = Path(args[args.index(str(common / 'logs/refs/heads/ah')) - 1])
assert logs != common / 'logs/refs/heads/ah'
for parent in ('refs/heads/ah', 'logs/refs/heads/ah'):
    sibling = str(common / parent / 'other')
    assert args[args.index(sibling) - 1] == '--ro-bind'
with tempfile.TemporaryDirectory() as tmp:
    shadow = Path(tmp)
    for name in ('objects', 'config', 'HEAD'):
        (shadow / name).symlink_to(common / name)
    (shadow / 'refs/heads').mkdir(parents=True)
    (shadow / 'refs/heads/ah').symlink_to(private)
    (shadow / 'logs/refs/heads').mkdir(parents=True)
    (shadow / 'logs/refs/heads/ah').symlink_to(logs)
    os.environ['GIT_COMMON_DIR'] = str(shadow)
    os.environ['GIT_DIR'] = str(common / 'worktrees' / Path.cwd().name)
    assert subprocess.check_output(['git', 'rev-parse', '--git-common-dir'], text=True).strip() == str(shadow)
    pointer = Path(os.environ['GIT_DIR']) / 'commondir'
    original = pointer.read_bytes()
    try:
        pointer.write_text(str(shadow))
        sys.exit(subprocess.call(args[-3:]))
    finally:
        pointer.write_bytes(original)
"""

        def run(cmd):
            argv = module.shell_argv(cmd, "project", wt, wt)
            index = argv.index("bwrap")
            argv[index:index + 1] = [sys.executable, "-I", "-c", fake]
            return subprocess.run(argv, cwd=wt, env=self.env(), capture_output=True, text=True)

        result = run("echo work > out && git add out && git -c user.email=t@t -c user.name=t commit -qm probe")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git_run("log", "-1", "--format=%s", cwd=wt).stdout.strip(), "probe")
        self.assertEqual(sibling.read_bytes(), before)
        ref = common / "refs/heads/ah/t"
        committed = ref.read_bytes()
        log = common / "logs/refs/heads/ah/t"
        history = log.read_bytes()
        self.assertIn(b"probe", history)
        result = run('echo "ref: refs/heads/ah/other" > "$GIT_COMMON_DIR/refs/heads/ah/t"')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(ref.read_bytes(), committed)
        # A concurrent Git writer owns its lock, even if the worker committed.
        lock = ref.with_name("t.lock")
        lock.write_bytes(before)
        result = run('git -c user.email=t@t -c user.name=t commit --allow-empty -qm rejected')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('t.lock', result.stderr)
        self.assertEqual(ref.read_bytes(), committed)
        self.assertEqual(lock.read_bytes(), before)
        self.assertEqual(log.read_bytes(), history)
        lock.unlink()
        result = run('git update-ref refs/heads/ah/t HEAD~1 && git symbolic-ref HEAD refs/heads/ah/other')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Worktree HEAD changed", result.stderr)
        self.assertEqual(log.read_bytes(), history)
        self.assertEqual(sibling.read_bytes(), before)
        self.assertEqual(sibling_log.read_bytes(), sibling_history)
        self.assertEqual(ref.read_bytes(), committed)

    def test_git_metadata_dirs_requires_the_reciprocal_registration(self):
        module = self.deepseek_module()
        repo, project = self.make_worktree(self.tmp)
        gitdir = repo / ".git" / "worktrees" / project.name
        # Missing backlink: the shared repository never registered this worktree.
        backlink = gitdir / "gitdir"
        saved = backlink.read_text()
        backlink.unlink()
        self.assertEqual(module.git_metadata_dirs(project), [])
        # Mismatched registration: the backlink names a different worktree.
        backlink.write_text(str(self.tmp / "some-other-worktree" / ".git") + "\n")
        self.assertEqual(module.git_metadata_dirs(project), [])
        # A relative or symlinked pointer is refused as well.
        backlink.write_text("wt/.git\n")
        self.assertEqual(module.git_metadata_dirs(project), [])
        backlink.unlink()
        backlink.symlink_to(project / ".git")
        self.assertEqual(module.git_metadata_dirs(project), [])
        backlink.unlink()
        backlink.write_text(saved)
        self.assertTrue(module.git_metadata_dirs(project))  # restored, still valid

    def test_git_metadata_dirs_refuses_unrelated_repositories(self):
        module = self.deepseek_module()
        repo, worktree = self.make_worktree(self.tmp, name="repo-wt-t", branch="ah/t")
        common = repo / ".git"
        gitdir = common / "worktrees" / worktree.name
        # A different project carrying a copy of the worktree's .git pointer: the
        # registration names the real worktree, not this project.
        unrelated = self.tmp / "unrelated"
        unrelated.mkdir()
        (unrelated / ".git").write_text((worktree / ".git").read_text())
        self.assertEqual(module.git_metadata_dirs(unrelated), [])
        # A project pointing straight at the main repository's .git is not a worktree.
        direct = self.tmp / "direct"
        direct.mkdir()
        (direct / ".git").write_text(f"gitdir: {common}\n")
        self.assertEqual(module.git_metadata_dirs(direct), [])
        # commondir rewritten to point at another repository's metadata.
        other = self.make_repo(self.tmp, name="other")
        (gitdir / "commondir").write_text(str(other / ".git") + "\n")
        self.assertEqual(module.git_metadata_dirs(worktree), [])
        (gitdir / "commondir").write_text("../..\n")
        # A plain repository checkout is not a linked worktree.
        self.assertEqual(module.git_metadata_dirs(repo), [])
        # A worktree of a bare repository (no main checkout) is not trusted.
        bare = self.tmp / "bare.git"
        self.assertEqual(self.git_run("clone", "-q", "--bare", str(repo), str(bare),
                                      cwd=self.tmp).returncode, 0)
        bare_wt = self.tmp / "bare-wt"
        done = self.git_run("worktree", "add", "-q", str(bare_wt), "-b", "ah/bare", cwd=bare)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(module.git_metadata_dirs(bare_wt), [])
        self.assertTrue(module.git_metadata_dirs(worktree))

    def test_git_metadata_dirs_fails_closed_on_shape_only_and_broad_branches(self):
        module = self.deepseek_module()
        # Shape alone is not enough: a worktree-looking metadata tree without the
        # repository's reciprocal registration is refused.
        forged = self.tmp / "forged"
        fake = forged / "common" / ".git"
        (fake / "objects").mkdir(parents=True)
        (fake / "refs" / "heads" / "ah").mkdir(parents=True)
        (fake / "logs" / "refs" / "heads" / "ah").mkdir(parents=True)
        (fake / "HEAD").write_text("ref: refs/heads/main\n")
        (forged / "common" / ".git").mkdir(exist_ok=True)
        fake_gitdir = fake / "worktrees" / "w"
        fake_gitdir.mkdir(parents=True)
        (fake_gitdir / "HEAD").write_text("ref: refs/heads/ah/w\n")
        (fake_gitdir / "commondir").write_text("../..\n")
        project = forged / "project"
        project.mkdir()
        (project / ".git").write_text(f"gitdir: {fake_gitdir}\n")
        self.assertEqual(module.git_metadata_dirs(project), [])  # no backlink
        (fake_gitdir / "gitdir").write_text(str(forged / "elsewhere" / ".git") + "\n")
        self.assertEqual(module.git_metadata_dirs(project), [])  # backlink names another path
        # A real worktree on a top-level branch would expose every branch's refs.
        repo = self.make_repo(self.tmp, name="broadrepo")
        top = self.tmp / "broad"
        done = self.git_run("worktree", "add", "-q", str(top), "-b", "feature", cwd=repo)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(module.git_metadata_dirs(top), [])
        # Symlinked metadata is refused rather than followed outside the repository.
        repo2, wt2 = self.make_worktree(self.tmp / "second", name="repo-wt-two", branch="ah/two")
        common = repo2 / ".git"
        moved = self.tmp / "moved-objects"
        common.joinpath("objects").rename(moved)
        common.joinpath("objects").symlink_to(moved)
        self.assertEqual(module.git_metadata_dirs(wt2), [])
        # A detached HEAD has no branch namespace to grant.
        repo3, wt3 = self.make_worktree(self.tmp / "third", name="repo-wt-three", branch="ah/three")
        gitdir = repo3 / ".git" / "worktrees" / wt3.name
        (gitdir / "HEAD").write_text((gitdir / "ORIG_HEAD").read_text())
        self.assertEqual(module.git_metadata_dirs(wt3), [])

    def test_bwrap_probe_reports_missing_bwrap_and_caches_it(self):
        module = self.deepseek_module()
        with mock.patch.object(module.shutil, "which", return_value=None) as which:
            self.assertEqual(module.bwrap_probe(), (False, "bwrap not installed"))
            with mock.patch.object(module.shutil, "which", return_value="/usr/bin/bwrap"):
                self.assertEqual(module.bwrap_probe(), (False, "bwrap not installed"))
            self.assertEqual(which.call_count, 1)

    def test_bwrap_probe_reports_unusable_bwrap_and_caches_it(self):
        module = self.deepseek_module()
        failure = subprocess.CompletedProcess([], 1, stderr=b"bwrap: No permissions to creating new namespace\n")
        with mock.patch.object(module.shutil, "which", return_value="/usr/bin/bwrap"), \
                mock.patch.object(module.subprocess, "run", return_value=failure) as run:
            usable, detail = module.bwrap_probe()
            self.assertFalse(usable)
            self.assertEqual(detail, "bwrap unusable: bwrap: No permissions to creating new namespace")
            self.assertEqual(module.bwrap_probe(), (usable, detail))
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args[0][0][0], "/usr/bin/bwrap")

    def test_bwrap_probe_accepts_working_bwrap(self):
        module = self.deepseek_module()
        success = subprocess.CompletedProcess([], 0, stderr=b"")
        with mock.patch.object(module.shutil, "which", return_value="/usr/bin/bwrap"), \
                mock.patch.object(module.subprocess, "run", return_value=success):
            self.assertEqual(module.bwrap_probe(), (True, "/usr/bin/bwrap"))

    def test_missing_bwrap_note_is_shown_once(self):
        project = self.tmp / "proj"
        project.mkdir()
        env = self.env()
        env["PATH"] = "/nonexistent"
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="bash", arguments='{"command": "echo one"}')],
            [tool_chunk(0, id="call_2", name="bash", arguments='{"command": "echo two"}')],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project", env=env)
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertIn("note: bwrap not installed; shell is not sandboxed", tools[0])
        self.assertNotIn("note: bwrap not installed", tools[1])

    def test_unusable_bwrap_warning_is_accurate_and_shown_once(self):
        project = self.tmp / "proj"
        project.mkdir()
        bindir = self.tmp / "bin"
        bindir.mkdir()
        fake = bindir / "bwrap"
        fake.write_text("#!/bin/sh\necho 'bwrap: No permissions to creating new namespace' >&2\nexit 1\n")
        fake.chmod(0o755)
        env = self.env()
        env["PATH"] = f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="bash", arguments='{"command": "echo one"}')],
            [tool_chunk(0, id="call_2", name="bash", arguments='{"command": "echo two"}')],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project", env=env)
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertIn("note: bwrap unusable: bwrap: No permissions to creating new namespace; "
                      "shell is not sandboxed", tools[0])
        self.assertIn("one", tools[0])
        self.assertNotIn("note:", tools[1])
        self.assertIn("two", tools[1])

    @unittest.skipUnless(shutil.which("bwrap"), "bwrap is not installed")
    def test_project_bash_cannot_write_outside_with_bwrap(self):
        if not os.access("/var/tmp", os.W_OK):
            self.skipTest("/var/tmp is not writable")
        project = self.tmp / "proj"
        project.mkdir()
        home = Path(tempfile.mkdtemp(dir="/var/tmp"))  # outside /tmp, so not a writable tmpfs
        self.addCleanup(shutil.rmtree, home, True)
        env = self.env()
        env["HOME"] = str(home)
        self.server.responses = [
            [tool_chunk(0, id="call_1", name="bash", arguments='{"command": "touch ~/ah_bwrap_probe"}')],
            [text_chunk("done")],
        ]
        result = self.invoke(cwd=project, access="project", env=env)
        self.assertEqual(result.returncode, 0)
        self.assertFalse((home / "ah_bwrap_probe").exists())
        self.assertNotIn("exit code 0", self.tool_results()[0])

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("git"), "needs bwrap and git")
    def test_linked_worktree_git_commit_works_in_project_mode(self):
        if not os.access("/var/tmp", os.W_OK):
            self.skipTest("/var/tmp is not writable")
        base = Path(tempfile.mkdtemp(dir="/var/tmp"))
        self.addCleanup(shutil.rmtree, base, True)
        module = self.deepseek_module()
        usable, detail = module.bwrap_probe()
        if not usable:
            self.skipTest(detail)
        repo, wt = self.make_worktree(base)
        self.make_worktree(base, "repo-wt-other", "ah/other", repo)
        common = repo / ".git"
        siblings = [common / "refs/heads/ah/other", common / "logs/refs/heads/ah/other"]
        before = [path.read_bytes() for path in siblings]
        home = base / "home"
        home.mkdir()
        env = self.env()
        env["HOME"] = str(home)
        commit = ('echo work > out.txt && git add -A && '
                  "git -c user.email=t@t -c user.name=t commit -qm probe && git rev-parse --short HEAD")
        # The sandbox keeps the rest of the shared Git metadata read-only.
        probes = (
            f"touch {common / 'config'}",
            f"touch {common / 'hooks' / 'pre-commit'}",
            "touch ../repo/host_probe",
            "git update-ref refs/heads/main HEAD",
            "git branch outside-namespace",
            "git update-ref refs/heads/ah/other HEAD",
            *(f"echo changed >> {path}" for path in siblings),
        )
        responses = [[tool_chunk(0, id="call_1", name="bash", arguments=json.dumps({"command": commit}))]]
        for index, probe in enumerate(probes, 2):
            responses.append([tool_chunk(0, id=f"call_{index}", name="bash",
                                         arguments=json.dumps({"command": probe}))])
        responses.append([text_chunk("done")])
        self.server.responses = responses
        result = self.invoke(cwd=wt, access="project", env=env)
        self.assertEqual(result.returncode, 0)
        tools = self.tool_results()
        self.assertIn("exit code 0", tools[0], tools[0])
        self.assertNotIn("note:", tools[0])
        for probe, output in zip(probes, tools[1:]):
            self.assertNotIn("exit code 0", output, f"{probe}: {output}")
        self.assertFalse((repo / "host_probe").exists())  # the main checkout stays read-only
        self.assertFalse((common / "hooks" / "pre-commit").exists())
        log = self.git_run("log", "--oneline", "-1", "ah/t", cwd=repo)
        self.assertEqual(log.returncode, 0)
        self.assertIn("probe", log.stdout)
        self.assertNotIn("probe", self.git_run("log", "--oneline", "main", cwd=repo).stdout)
        self.assertEqual((repo / "a.txt").read_text(), "a\n")  # main checkout untouched
        refs = self.git_run("for-each-ref", "--format=%(refname)", cwd=repo).stdout.split()
        self.assertEqual(sorted(refs), ["refs/heads/ah/other", "refs/heads/ah/t", "refs/heads/main"])
        self.assertEqual([path.read_bytes() for path in siblings], before)
        self.assertIn("probe", (common / "logs/refs/heads/ah/t").read_text())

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

    def test_system_message_lists_every_shared_skill_once(self):
        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        def skill(base, name, description="Does it."):
            folder = base / name
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n")
            return folder

        skill(home / ".claude/skills", "claude-native")
        skill(home / ".codex/skills", "codex-native")
        skill(home / ".codex/skills/.system", "codex-only")  # needs Codex-only tools
        skill(home / ".claude/skills/synced/org_x", "cloud-docx")  # needs Claude connectors
        plugin = home / ".claude/plugins/pt/1.0"
        skill(plugin / "skills", "plugin-skill")
        skill(plugin / "skills", "dup", "Plugin copy.")
        (home / ".claude/plugins/installed_plugins.json").write_text(
            json.dumps({"plugins": {"pt@m": [{"installPath": str(plugin)}]}}))
        (home / ".claude/settings.json").write_text(json.dumps({"enabledPlugins": {"pt@m": True}}))
        skill(self.tmp / ".agents/skills", "built-in", "Shipped.")
        skill(self.tmp / ".claude/skills", "dup", "Project copy.")
        self.server.responses = [[text_chunk("ok")]]
        env = self.env()
        env["HOME"] = str(home)
        result = self.invoke(env=env)
        self.assertEqual(result.returncode, 0)
        system = self.server.requests[0][1]["messages"][0]["content"]
        for name in ("claude-native", "codex-native", "plugin-skill", "built-in", "dup"):
            self.assertEqual(system.count(f"\n- {name}: "), 1, name)
        self.assertIn("- dup: Project copy.", system)
        self.assertNotIn("codex-only", system)
        self.assertNotIn("cloud-docx", system)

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
