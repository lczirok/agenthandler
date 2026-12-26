"""Model lists read from the CLIs' caches: .venv/bin/python -m unittest agenthandler.test_providers"""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from concurrent.futures import Future
from unittest import mock

from . import clipboard, providers
from .__main__ import project_label
from .providers import (accepts_images, affordable_agent_model, agent_model_allowed, agent_model_error,
                        cli_children, cli_launches, codex_context, command, discover_models, events,
                        filter_agent_models, image_support_error, input_tokens, models, shell_command,
                        strip_heredocs, tool_line)
from .workspace import Workspace


class ModelListTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {"HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("CLAUDE_CONFIG_DIR", None)
        os.environ.pop("CODEX_HOME", None)

    def test_claude_lists_aliases_then_versions(self):
        (self.home / ".claude.json").write_text(json.dumps({
            "additionalModelCostsCache": {"claude-opus-5": {}, "claude-opus-5-5": {}, "claude-haiku-5-5": {}},
            "additionalModelOptionsCache": [{"value": "claude-fable-5-2[1m]", "label": "Fable"}],
        }))
        self.assertEqual(models("claude"), ["fable", "opus", "sonnet", "haiku", "claude-fable-5-2[1m]",
                                            "claude-opus-5-5", "claude-opus-5", "claude-haiku-5-5"])

    def test_claude_without_cache_still_has_aliases(self):
        self.assertEqual(models("claude"), ["fable", "opus", "sonnet", "haiku"])

    def test_codex_lists_only_visible_models(self):
        (self.home / ".codex").mkdir()
        (self.home / ".codex/models_cache.json").write_text(json.dumps({"models": [
            {"slug": "gpt-a", "visibility": "list"}, {"slug": "gpt-hidden", "visibility": "hide"}]}))
        self.assertEqual(models("codex"), ["gpt-a"])


class FakeHttpResponse:
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount=-1):
        return self.body if amount is None or amount < 0 else self.body[:amount]


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {"HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL",
                     "OLLAMA_BASE_URL", "OLLAMA_HOST"):
            os.environ.pop(name, None)
        providers._OPENCODE_CAPABILITY_CACHE.clear()

    def run_codex(self, responses, project=None):
        script = self.home / "codex_fake.py"
        log = self.home / "codex_requests.jsonl"
        pidfile = self.home / "codex.pid"
        child_pidfile = self.home / "codex.child.pid"
        script.write_text(
            "import json, os, subprocess, sys, time\n"
            f"log = open({str(log)!r}, 'a', encoding='utf-8')\n"
            f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
            f"responses = {responses!r}\n"
            "index = 0\n"
            "for line in sys.stdin:\n"
            "    message = json.loads(line)\n"
            "    log.write(json.dumps(message) + '\\n'); log.flush()\n"
            "    if 'id' not in message:\n"
            "        continue\n"
            "    if index >= len(responses):\n"
            "        break\n"
            "    response = responses[index]; index += 1\n"
            "    if response == 'MALFORMED':\n"
            "        print('not json', flush=True)\n"
            "    elif response == 'HANG':\n"
            "        time.sleep(60)\n"
            "    elif response == 'HANG_DESCENDANT':\n"
            "        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"        open({str(child_pidfile)!r}, 'w').write(str(child.pid))\n"
            "        time.sleep(60)\n"
            "    elif response == 'OVERFLOW':\n"
            "        sys.stdout.write('x' * 4096); sys.stdout.flush()\n"
            "        time.sleep(60)\n"
            "    else:\n"
            "        print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], **response}), flush=True)\n"
        )
        real_popen = subprocess.Popen
        calls = []

        def spawn(argv, **kwargs):
            calls.append((list(argv), dict(kwargs)))
            return real_popen([sys.executable, str(script)], **kwargs)

        with mock.patch.object(providers.subprocess, "Popen", side_effect=spawn):
            result = discover_models("codex", project=project)
        messages = ([json.loads(line) for line in log.read_text().splitlines()]
                    if log.exists() else [])
        pid = int(pidfile.read_text()) if pidfile.exists() else None
        return result, calls, messages, pid

    def test_claude_and_codex_cache_fallbacks_are_labeled_and_models_stays_compatible(self):
        (self.home / ".claude.json").write_text(json.dumps({
            "additionalModelCostsCache": {"claude-opus-5": {}},
            "additionalModelOptionsCache": [{"value": "claude-fable-5-2[1m]"}],
        }))
        claude = discover_models("claude")
        self.assertEqual(claude["source"], "cli-cache")
        self.assertEqual(claude["status"], "fallback")
        self.assertEqual(claude["upstream_freshness"], "unknown")
        self.assertEqual(claude["ids"], ["fable", "opus", "sonnet", "haiku",
                                         "claude-fable-5-2[1m]", "claude-opus-5"])
        self.assertEqual(set(claude["metadata"]), set(claude["ids"]))
        self.assertEqual(models("claude"), claude["ids"])

        (self.home / ".codex").mkdir()
        (self.home / ".codex/models_cache.json").write_text(json.dumps({"models": [
            {"slug": "gpt-a", "visibility": "list"}, {"slug": "gpt-hidden", "visibility": "hide"}]}))
        with mock.patch.object(providers.subprocess, "Popen", side_effect=OSError("no codex CLI")):
            codex = discover_models("codex")
        self.assertEqual(codex["source"], "cli-cache")
        self.assertEqual(codex["status"], "fallback")
        self.assertEqual(codex["ids"], ["gpt-a"])
        self.assertIn("codex", codex["error"])
        self.assertEqual(models("codex"), ["gpt-a"])

    def test_codex_protocol_initializes_paginates_and_extracts_metadata(self):
        project = Path(tempfile.mkdtemp())
        result, calls, messages, _ = self.run_codex([
            {"result": {"userAgent": "fake"}},
            {"result": {"data": [
                {"id": "gpt-a", "model": "gpt-a", "displayName": "GPT A", "hidden": False},
                {"id": "gpt-hidden", "model": "gpt-hidden", "hidden": True},
            ], "nextCursor": "page-2"}},
            {"result": {"data": [
                {"id": "gpt-b", "model": "gpt-b", "displayName": "GPT B", "hidden": False},
            ], "nextCursor": None}},
        ], project=project)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["source"], "provider-protocol")
        self.assertEqual(result["error"], "")
        self.assertEqual(result["upstream_freshness"], "unknown")
        self.assertEqual(result["ids"], ["gpt-a", "gpt-b"])
        self.assertEqual(result["metadata"]["gpt-a"]["displayName"], "GPT A")
        self.assertNotIn("gpt-hidden", result["metadata"])
        self.assertEqual(calls[0][0], ["codex", "app-server", "--stdio"])
        self.assertEqual(calls[0][1]["cwd"], str(project))
        self.assertEqual([m.get("method") for m in messages],
                         ["initialize", "initialized", "model/list", "model/list"])
        self.assertEqual(messages[0]["id"], 1)
        self.assertEqual(messages[1], {"jsonrpc": "2.0", "method": "initialized"})
        self.assertEqual(messages[2]["params"], {"limit": 100, "includeHidden": False})
        self.assertEqual(messages[3]["params"],
                         {"limit": 100, "includeHidden": False, "cursor": "page-2"})

    def test_codex_successful_empty_does_not_use_cache_and_protocol_errors_fall_back(self):
        (self.home / ".codex").mkdir()
        (self.home / ".codex/models_cache.json").write_text(json.dumps({"models": [
            {"slug": "cached", "visibility": "list"}]}))
        empty, _, _, _ = self.run_codex([
            {"result": {}}, {"result": {"data": [], "nextCursor": None}}])
        self.assertEqual((empty["status"], empty["ids"], empty["error"]),
                         ("success", [], ""))

        repeated, _, _, _ = self.run_codex([
            {"result": {}},
            {"result": {"data": [{"model": "a"}], "nextCursor": "same"}},
            {"result": {"data": [{"model": "b"}], "nextCursor": "same"}},
        ])
        self.assertEqual((repeated["status"], repeated["source"], repeated["ids"]),
                         ("fallback", "cli-cache", ["cached"]))
        self.assertIn("repeated", repeated["error"])
        malformed, _, _, _ = self.run_codex(["MALFORMED"])
        self.assertEqual(malformed["status"], "fallback")
        self.assertIn("malformed", malformed["error"])
        rpc_error, _, _, _ = self.run_codex([
            {"result": {}}, {"error": {"code": -32601, "message": "method not found"}}])
        self.assertEqual(rpc_error["status"], "fallback")
        self.assertIn("method not found", rpc_error["error"])

    def test_codex_timeout_terminates_and_reaps_the_child(self):
        with mock.patch.object(providers, "CODEX_DISCOVERY_TIMEOUT", 0.4):
            result, _, _, pid = self.run_codex(["HANG"])
        self.assertEqual(result["status"], "fallback")
        self.assertIn("timed out", result["error"])
        self.assertIsNotNone(pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def assert_pid_gone(self, pid):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.02)
        os.kill(pid, 0)  # fail the test if it is still alive

    def test_codex_timeout_kills_descendants_holding_inherited_stdout_pipe(self):
        with mock.patch.object(providers, "CODEX_DISCOVERY_TIMEOUT", 0.5):
            started = time.monotonic()
            result, calls, _, pid = self.run_codex(["HANG_DESCENDANT"])
            elapsed = time.monotonic() - started
        child_pid = int((self.home / "codex.child.pid").read_text())
        self.assertTrue(calls[0][1].get("start_new_session"))
        self.assertEqual(result["status"], "fallback")
        self.assertIn("timed out", result["error"])
        self.assertLess(elapsed, 3.0)
        self.assert_pid_gone(pid)
        self.assert_pid_gone(child_pid)

    def test_codex_output_limit_is_enforced_while_reading(self):
        with mock.patch.object(providers, "MAX_DISCOVERY_BYTES", 128):
            with mock.patch.object(providers, "CODEX_DISCOVERY_TIMEOUT", 5.0):
                started = time.monotonic()
                result, _, _, pid = self.run_codex(["OVERFLOW"])
                elapsed = time.monotonic() - started
        self.assertEqual(result["status"], "fallback")
        self.assertIn("size limit", result["error"])
        self.assertLess(elapsed, 2.0)
        self.assert_pid_gone(pid)

    def test_deepseek_authenticated_listing_success_empty_and_failures(self):
        bundled = list(providers.DEEPSEEK_MODELS)
        missing = discover_models("deepseek")
        self.assertEqual((missing["status"], missing["source"], missing["ids"]),
                         ("fallback", "bundled", bundled))
        self.assertIn("DEEPSEEK_API_KEY", missing["error"])

        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-secret",
                                          "DEEPSEEK_BASE_URL": "http://api.test/proxy/"}):
            with mock.patch.object(providers.urllib.request, "urlopen",
                                   return_value=FakeHttpResponse({"data": [
                                       {"id": "deepseek-v4-pro", "owned_by": "deepseek"},
                                       {"id": "deepseek-flash"},
                                       {"id": "deepseek-v4-pro"},
                                   ]})) as urlopen:
                found = discover_models("deepseek")
            request = urlopen.call_args[0][0]
            self.assertEqual(request.full_url, "http://api.test/proxy/models")
            self.assertEqual(request.get_header("Authorization"), "Bearer sk-secret")
            self.assertEqual(urlopen.call_args[1]["timeout"], providers.DEEPSEEK_TIMEOUT)
        self.assertEqual(found["status"], "success")
        self.assertEqual(found["source"], "provider-protocol")
        self.assertEqual(found["upstream_freshness"], "fresh")
        self.assertEqual(found["ids"], ["deepseek-v4-pro", "deepseek-flash"])
        self.assertEqual(found["metadata"]["deepseek-v4-pro"]["owned_by"], "deepseek")

        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-secret"}):
            with mock.patch.object(providers.urllib.request, "urlopen",
                                   return_value=FakeHttpResponse({"data": []})):
                empty = discover_models("deepseek")
        self.assertEqual((empty["status"], empty["ids"], empty["error"]), ("success", [], ""))

        error = urllib.error.HTTPError("http://api.test/models", 401, "Unauthorized", {}, None)
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-secret"}):
            with mock.patch.object(providers.urllib.request, "urlopen", side_effect=error):
                denied = discover_models("deepseek")
            with mock.patch.object(providers.urllib.request, "urlopen",
                                   return_value=FakeHttpResponse({"data": "bad"})):
                malformed = discover_models("deepseek")
        self.assertEqual((denied["status"], denied["source"], denied["ids"]),
                         ("error", "provider-protocol", []))
        self.assertEqual(denied["error"], "HTTP 401")
        self.assertNotIn("sk-secret", denied["error"])
        self.assertEqual(malformed["status"], "error")
        self.assertEqual(malformed["ids"], [])
        self.assertIn("malformed", malformed["error"])
        error.close()
        self.assertEqual(models("deepseek"), bundled)  # compatibility fallback still holds

    def test_opencode_refresh_detection_output_validation_and_failures(self):
        seen = []

        def runner(argv, **kwargs):
            seen.append((list(argv), kwargs))
            if "--help" in argv:
                if self.refresh_supported:
                    return 0, b"Usage: opencode models [--refresh]", b""
                return 0, b"Usage: opencode models", b""
            if self.models_result is not None:
                return self.models_result(argv)
            return 0, self.stdout.encode(), b""

        with mock.patch.object(providers.shutil, "which", return_value="/nonexistent/opencode"):
            with mock.patch.object(providers, "_run_discovery_process", side_effect=runner):
                self.refresh_supported = True
                self.stdout = ("\x1b[32mdeepseek/deepseek-flash\x1b[0m\n"
                               "INFO provider/debug line\n"
                               "opencode models with spaces\n"
                               "qwen/qwen4:latest\n"
                               "deepseek/deepseek-flash\n")
                self.models_result = None
                refreshed = discover_models("opencode", project=self.home)
                self.refresh_supported = False
                cached = discover_models("opencode", project=self.home)
                self.models_result = lambda argv: (0, b"", b"")
                empty = discover_models("opencode")
                self.models_result = lambda argv: (0, b"deepseek/\n", b"")
                malformed = discover_models("opencode")
                self.models_result = lambda argv: (2, b"", b"boom")
                failed = discover_models("opencode")
                self.models_result = lambda argv: (_ for _ in ()).throw(
                    providers._DiscoveryTimeout("opencode models timed out"))
                timed_out = discover_models("opencode")

        self.assertEqual(refreshed["status"], "success")
        self.assertEqual(refreshed["source"], "provider-protocol")
        self.assertEqual(refreshed["upstream_freshness"], "fresh")
        self.assertEqual(refreshed["ids"], ["deepseek/deepseek-flash", "qwen/qwen4:latest"])
        self.assertEqual(cached["upstream_freshness"], "unknown")
        self.assertEqual(cached["ids"], refreshed["ids"])
        self.assertEqual(seen[1][1]["cwd"], str(self.home))
        self.assertIn("--standalone", seen[1][0])
        self.assertIn("--refresh", seen[1][0])
        self.assertNotIn("--refresh", seen[3][0])
        self.assertTrue(all(item[1]["timeout"] for item in seen))
        self.assertEqual((empty["status"], empty["ids"], empty["error"]), ("success", [], ""))
        self.assertEqual(malformed["status"], "error")
        self.assertIn("malformed", malformed["error"])
        self.assertEqual(failed["status"], "error")
        self.assertIn("status 2", failed["error"])
        self.assertEqual(timed_out["status"], "error")
        self.assertIn("timed out", timed_out["error"])
        with mock.patch.object(providers.shutil, "which", return_value=None):
            missing = discover_models("opencode")
        self.assertEqual((missing["status"], missing["ids"]), ("error", []))

    def run_fake_opencode(self, script_body):
        script = self.home / "opencode_fake.py"
        script.write_text(script_body)
        real_popen = subprocess.Popen
        calls = []

        def spawn(argv, **kwargs):
            calls.append((list(argv), dict(kwargs)))
            return real_popen([sys.executable, str(script), *argv[1:]], **kwargs)

        providers._OPENCODE_CAPABILITY_CACHE.clear()
        with mock.patch.object(providers.shutil, "which", return_value=str(script)):
            with mock.patch.object(providers.subprocess, "Popen", side_effect=spawn):
                result = discover_models("opencode", project=self.home)
        return result, calls

    def test_opencode_timeout_kills_descendants_and_ignores_inherited_pipes(self):
        child_pidfile = self.home / "opencode.child.pid"
        script = (
            "import subprocess, sys, time\n"
            "if '--help' in sys.argv:\n"
            "    print('Usage: opencode models'); sys.exit(0)\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])\n"
            f"open({str(child_pidfile)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(5)\n"
        )
        with mock.patch.object(providers, "OPENCODE_MODELS_TIMEOUT", 0.5):
            started = time.monotonic()
            result, calls = self.run_fake_opencode(script)
            elapsed = time.monotonic() - started
        child_pid = int(child_pidfile.read_text())
        models_call = calls[-1]
        self.assertTrue(models_call[1].get("start_new_session"))
        self.assertEqual(result["status"], "error")
        self.assertIn("timed out", result["error"])
        self.assertLess(elapsed, 3.0)
        self.assert_pid_gone(child_pid)

    def test_opencode_output_limit_is_enforced_while_reading(self):
        pidfile = self.home / "opencode.pid"
        script = (
            "import os, sys, time\n"
            "if '--help' in sys.argv:\n"
            "    print('Usage: opencode models'); sys.exit(0)\n"
            f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
            "sys.stdout.write('deepseek/' + 'x' * 4096); sys.stdout.flush()\n"
            "time.sleep(5)\n"
        )
        with mock.patch.object(providers, "MAX_DISCOVERY_BYTES", 128):
            started = time.monotonic()
            result, _ = self.run_fake_opencode(script)
            elapsed = time.monotonic() - started
        self.assertEqual(result["status"], "error")
        self.assertIn("size limit", result["error"])
        self.assertLess(elapsed, 2.0)
        if pidfile.exists():
            self.assert_pid_gone(int(pidfile.read_text()))

    def test_ollama_discovery_preserves_validated_endpoint_and_empty_success(self):
        with mock.patch.object(providers, "_ollama_tags", return_value=([], None)) as tags:
            empty = discover_models("ollama", endpoint="http://127.0.0.1:11434/v1")
        tags.assert_called_once_with("http://127.0.0.1:11434")
        self.assertEqual((empty["status"], empty["source"], empty["ids"], empty["error"]),
                         ("success", "provider-protocol", [], ""))
        self.assertEqual(empty["upstream_freshness"], "fresh")

        with mock.patch.object(providers, "_ollama_tags", return_value=(["qwen4:latest"], None)):
            found = discover_models("ollama", endpoint="http://127.0.0.1:11434")
        self.assertEqual((found["status"], found["ids"]), ("success", ["qwen4:latest"]))

        with mock.patch.object(providers, "_ollama_tags",
                               return_value=([], urllib.error.URLError("connection refused"))):
            failed = discover_models("ollama", endpoint="http://127.0.0.1:11434")
        self.assertEqual(failed["status"], "error")
        self.assertIn("connection refused", failed["error"])

        with mock.patch.object(providers, "_ollama_tags") as tags:
            invalid = discover_models("ollama", endpoint="http://user:hunter2@127.0.0.1:11434")
        tags.assert_not_called()
        self.assertEqual(invalid["status"], "error")
        self.assertIn("Invalid Ollama endpoint", invalid["error"])
        self.assertNotIn("hunter2", invalid["error"])

    def test_ollama_malformed_response_is_rejected_but_empty_models_list_succeeds(self):
        class Opener:
            def __init__(self, body):
                self.body = body

            def open(self, url, timeout=None):
                return FakeHttpResponse(self.body)

        with mock.patch.object(providers, "ollama_opener",
                               return_value=Opener({"models": []})):
            empty = discover_models("ollama", endpoint="http://127.0.0.1:11434")
        self.assertEqual((empty["status"], empty["ids"], empty["error"]), ("success", [], ""))

        with mock.patch.object(providers, "ollama_opener",
                               return_value=Opener({"models": [{"name": "qwen4:latest"}]})):
            found = discover_models("ollama", endpoint="http://127.0.0.1:11434")
        self.assertEqual((found["status"], found["ids"]), ("success", ["qwen4:latest"]))

        for body in ({}, {"models": "bad"}, [], {"models": [None]}, {"models": [{}]}):
            with self.subTest(body=body):
                with mock.patch.object(providers, "ollama_opener", return_value=Opener(body)):
                    malformed = discover_models("ollama", endpoint="http://127.0.0.1:11434")
                self.assertEqual((malformed["status"], malformed["ids"]), ("error", []))
                self.assertIn("malformed", malformed["error"])

    def test_unsupported_provider_is_not_a_successful_empty_catalog(self):
        result = discover_models("demo")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["ids"], [])
        self.assertTrue(result["error"])


class AccessTest(unittest.TestCase):
    def test_project_access_lets_agents_edit_and_run(self):
        self.assertIn('sandbox_mode="workspace-write"', command("codex", "", None, "p")[0])
        resumed = command("codex", "", "sess-1", "p")[0]
        self.assertLess(resumed.index('sandbox_mode="workspace-write"'), resumed.index("resume"))
        claude = command("claude", "", "sess-1", "p")[0]
        self.assertIn("acceptEdits", claude)
        self.assertIn("--allowedTools=Bash", claude)
        self.assertIn("--auto", command("opencode", "", None, "p")[0])

    def test_read_access_blocks_changes(self):
        self.assertIn('sandbox_mode="read-only"', command("codex", "", None, "p", "read")[0])
        self.assertIn("plan", command("claude", "", None, "p", "read")[0])
        argv = command("opencode", "", None, "p", "read")[0]
        self.assertEqual(argv[0], "env")
        self.assertIn('"edit": "deny"', argv[1])
        self.assertNotIn("--auto", argv)

    def test_full_access_skips_checks(self):
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", command("codex", "", None, "p", "full")[0])
        self.assertIn("--dangerously-skip-permissions", command("claude", "", None, "p", "full")[0])


class ToolLineTest(unittest.TestCase):
    def test_tool_lines_show_what_ran(self):
        claude = json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q\n  tests"}}]}})
        self.assertEqual(list(events("claude", claude)), [("activity", "Bash  pytest -q tests")])
        opencode = json.dumps({"type": "tool_use", "part": {"tool": "read", "state": {"input": {"path": "a.py"}}}})
        self.assertEqual(list(events("opencode", opencode)), [("activity", "read  a.py")])
        codex = json.dumps({"type": "item.completed", "item": {"type": "command_execution",
                                                                "command": '/bin/bash -lc "ls && cat a"'}})
        self.assertEqual(list(events("codex", codex)), [("activity", "shell  ls && cat a")])
        self.assertEqual(tool_line("TodoWrite", {"todos": []}), "TodoWrite")
        self.assertEqual(shell_command('unbalanced "quote'), 'unbalanced "quote')


UNAVAILABLE = json.dumps({"type": "error", "sessionID": "s", "error": {
    "type": "provider.no-route", "message": "Model unavailable: deepseek/deepseek-chat"}})


def listed(*ids):
    future = Future()
    future.set_result(list(ids))
    return future


# Trimmed from `opencode run --format json -m deepseek/deepseek-flash`: one cost per step, not a running total.
STEPS = [json.dumps({"type": "step_finish", "sessionID": "s", "part": {
    "type": "step-finish", "reason": reason, "cost": cost,
    "tokens": {"input": tokens, "output": 2, "reasoning": 0, "cache": {"read": 7424, "write": 0}}}})
    for reason, cost, tokens in (("tool-calls", 0.000105588, 226), ("stop", 0.000052722, 195))]


class CostTest(unittest.TestCase):
    def test_every_step_cost_reaches_the_project_total(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:")
        self.addCleanup(workspace.close)
        workspace.models = {name: listed() for name in ("codex", "claude", "opencode")}
        script = f"print({STEPS[0]!r}); print({STEPS[1]!r})"
        workspace.save_setting(project, "coordinator", "opencode")
        with mock.patch("agenthandler.providers.command", return_value=([sys.executable, "-c", script], "")):
            workspace.submit(project, "coordinator", "hi")
            deadline = time.monotonic() + 20
            while workspace.active and time.monotonic() < deadline:
                time.sleep(0.02)
                workspace.update()
        self.assertAlmostEqual(workspace.cost(project), 0.00015831)
        self.assertIn("$0.0002", project_label(workspace, project).plain)


class CoordinatorContextTest(unittest.TestCase):
    def test_coordinator_sees_what_the_user_told_workers(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add(project, "docs", "You", "deepseek is not available, use codex " + "x" * 600)
        workspace.add(project, "docs", "Coordinator", "delegated task")
        prompt = workspace.prompt(project, "coordinator", "You", "go", True)
        self.assertIn("to docs: deepseek is not available, use codex", prompt)
        self.assertNotIn("x" * 500, prompt)
        self.assertNotIn("delegated task", prompt)
        self.assertIn("PROJECT_MEMORY.md", prompt)
        self.assertNotIn("Recent messages from the user", workspace.prompt(project, "docs", "You", "go", True))


# Trimmed from real provider output: the input tokens the model saw on one turn.
CLAUDE_RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "ok",
    "usage": {"input_tokens": 2, "cache_read_input_tokens": 12321, "cache_creation_input_tokens": 9991,
              "output_tokens": 4}})
CLAUDE_MESSAGE = json.dumps({"type": "assistant", "parent_tool_use_id": None, "message": {
    "content": [{"type": "text", "text": "ok"}],
    "usage": {"input_tokens": 2, "cache_read_input_tokens": 12321, "cache_creation_input_tokens": 9991,
              "output_tokens": 4}}})
CODEX_RESULT = json.dumps({"type": "turn.completed", "usage": {
    "input_tokens": 18606, "cached_input_tokens": 11264, "cache_write_input_tokens": 0, "output_tokens": 5}})
OPENCODE_RESULT = json.dumps({"type": "step_finish", "sessionID": "s", "part": {
    "type": "step-finish", "reason": "stop", "cost": 0.00085521,
    "tokens": {"input": 5655, "output": 2, "reasoning": 0, "cache": {"read": 1920, "write": 0}}}})


class ContextTest(unittest.TestCase):
    def contexts(self, provider, line):
        return [value for kind, value in events(provider, line) if kind == "context"]

    def test_each_provider_reports_the_last_calls_input(self):
        self.assertEqual(self.contexts("claude", CLAUDE_MESSAGE), [22314])   # 2 + 12321 + 9991
        self.assertEqual(self.contexts("opencode", OPENCODE_RESULT), [7575])  # 5655 + 1920 + 0
        self.assertEqual(input_tokens(json.loads(CLAUDE_MESSAGE)), 22314)
        # Claude's result and Codex's turn.completed sum the whole turn or session: not a context size.
        self.assertEqual(self.contexts("claude", CLAUDE_RESULT), [])
        self.assertEqual(self.contexts("codex", CODEX_RESULT), [])

    def test_codex_context_is_the_last_call_in_its_rollout(self):
        home = Path(tempfile.mkdtemp())
        day = home / "sessions/2026/12/13"
        day.mkdir(parents=True)
        calls = [{"type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"input_tokens": total}, "last_token_usage": {"input_tokens": last}}}}
            for total, last in ((18637, 18637), (37366, 18729))]
        (day / "rollout-2026-12-13T21-38-53-abc.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        with mock.patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            self.assertEqual(codex_context("abc"), 18729)
            self.assertIsNone(codex_context("other"))
            self.assertIsNone(codex_context(None))

    def test_autocompact_never_takes_over_a_queued_message(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.save_setting("", "autocompact", "1000")
        key = project, "coordinator"
        workspace.active[key] = (str(project), "coordinator", "demo", "")
        workspace.context[key] = 5000
        workspace.pending[key].append(("You", "next question"))  # sent while the turn ran
        workspace.live[key].append(("text", "first answer"))
        workspace.finish(project, "coordinator")
        self.assertFalse(workspace.compacting[key])  # the user's turn runs first, as a normal turn
        for _ in range(200):
            workspace.update()
            if not workspace.active and not workspace.pending[key]:
                break
            time.sleep(0.05)
        summary = workspace.setting(project, "summary:coordinator")
        self.assertTrue(summary.startswith("Demo response to: Summarize"), summary)
        self.assertIsNone(workspace.context_tokens(project, "coordinator"))  # fresh session, no old size

    def test_rename_carries_context_and_summary(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("old", "claude", "")])
        workspace.save_setting(project, "context:old", "4000")
        workspace.save_setting(project, "summary:old", "the plan")
        workspace.rename(project, "old", "new")
        self.assertEqual((workspace.context_tokens(project, "new"), workspace.setting(project, "summary:new")),
                         (4000, "the plan"))

    def test_failed_compaction_keeps_the_session(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        key = project, "docs"
        with workspace.db:
            workspace.db.execute("INSERT INTO sessions VALUES (?, 'docs', 'demo', '', 's1')", (str(project),))
        workspace.active[key] = (str(project), "docs", "demo", "")
        workspace.compacting[key] = True
        workspace.problems[key] = "interrupted"
        workspace.finish(project, "docs")
        self.assertEqual(workspace.history(project, "docs")[-1][0], "Error")
        self.assertEqual(workspace.setting(project, "summary:docs"), "")
        self.assertTrue(workspace.db.execute("SELECT 1 FROM sessions WHERE role='docs'").fetchone())
        self.assertEqual(workspace.history(project, "coordinator"), [])  # no worker report

    def test_no_usage_means_no_context(self):
        plain = json.dumps({"type": "assistant", "parent_tool_use_id": None,
                            "message": {"content": [{"type": "text", "text": "ok"}]}})
        self.assertEqual(self.contexts("claude", plain), [])
        self.assertEqual(self.contexts("codex", json.dumps({"type": "turn.started"})), [])
        self.assertEqual(self.contexts("opencode", json.dumps({"type": "text", "text": "ok"})), [])
        subagent = json.dumps({"type": "assistant", "parent_tool_use_id": "toolu_1", "message": {
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 1, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}})
        self.assertEqual(self.contexts("claude", subagent), [])  # a sub-agent's usage is not the agent's

    def test_workspace_keeps_the_latest_context_and_saves_it(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        key = project, "docs"
        workspace.incoming.put((key, "context", 22314))
        workspace.update()
        self.assertEqual(workspace.context_tokens(project, "docs"), 22314)
        self.assertEqual(workspace.setting(project, "context:docs"), "22314")
        workspace.incoming.put((key, "context", 80000))
        workspace.update()
        self.assertEqual(workspace.context_tokens(project, "docs"), 80000)


DEEPSEEK_USAGE = json.dumps({"type": "usage", "request_id": "req-1", "model": "deepseek-v4-pro",
                             "session_id": "sess-1", "outcome": "complete", "complete": True,
                             "finish_reason": "stop", "usage": {
                                 "prompt_tokens": 1234, "prompt_cache_hit_tokens": 0,
                                 "prompt_cache_miss_tokens": 1234, "completion_tokens": 0,
                                 "completion_tokens_details": {"reasoning_tokens": 0},
                                 "total_tokens": 1234, "unknown_metric": {"nested": True}}})


class UsageEventTest(unittest.TestCase):
    def test_deepseek_usage_event_preserves_metrics_zeros_and_unknown_fields(self):
        found = list(events("deepseek", DEEPSEEK_USAGE))
        usage = [value for kind, value in found if kind == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["request_id"], "req-1")
        self.assertEqual(usage[0]["model"], "deepseek-v4-pro")
        self.assertEqual(usage[0]["provider"], "deepseek")
        self.assertEqual(usage[0]["session_id"], "sess-1")
        self.assertEqual(usage[0]["outcome"], "complete")
        self.assertIs(usage[0]["complete"], True)
        self.assertIs(usage[0]["usage_complete"], True)
        self.assertEqual(usage[0]["finish_reason"], "stop")
        self.assertEqual(usage[0]["usage"], {
            "prompt_tokens": 1234, "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 1234, "completion_tokens": 0,
            "completion_tokens_details": {"reasoning_tokens": 0}, "reasoning_tokens": 0,
            "total_tokens": 1234, "unknown_metric": {"nested": True},
        })
        self.assertEqual([value for kind, value in found if kind == "context"], [])

    def test_interrupted_outcome_and_missing_values_are_preserved(self):
        line = json.dumps({"type": "usage", "request_id": "req-2", "model": "deepseek-v4-pro",
                           "outcome": "interrupted", "complete": False, "usage": {
                               "prompt_tokens": 10, "prompt_cache_hit_tokens": 4,
                               "prompt_cache_miss_tokens": 6}})
        usage = [value for kind, value in events("deepseek", line) if kind == "usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "interrupted")
        self.assertIs(usage[0]["complete"], False)
        self.assertIs(usage[0]["usage_complete"], False)  # completion_tokens is missing from this event
        self.assertNotIn("finish_reason", usage[0])
        self.assertNotIn("reasoning_tokens", usage[0]["usage"])
        self.assertNotIn("completion_tokens", usage[0]["usage"])

    def test_reasoning_tokens_are_read_from_completion_details_when_reported(self):
        line = json.dumps({"type": "usage", "request_id": "req-3",
                           "outcome": "complete", "complete": True, "usage": {
                               "prompt_tokens": 10, "completion_tokens": 8,
                               "completion_tokens_details": {"reasoning_tokens": 5}}})
        usage = [value for kind, value in events("deepseek", line) if kind == "usage"][0]
        self.assertEqual(usage["usage"]["reasoning_tokens"], 5)
        self.assertEqual(usage["usage"]["completion_tokens_details"], {"reasoning_tokens": 5})
        self.assertIs(usage["complete"], True)
        self.assertIs(usage["usage_complete"], False)  # cache metrics were not reported

    def test_usage_completeness_and_stream_completion_are_independent(self):
        interrupted = json.dumps({"type": "usage", "request_id": "req-4",
                                  "outcome": "interrupted", "complete": False, "usage": {
                                      "prompt_tokens": 10, "prompt_cache_hit_tokens": 4,
                                      "prompt_cache_miss_tokens": 6, "completion_tokens": 2}})
        complete = json.dumps({"type": "usage", "request_id": "req-5",
                               "outcome": "complete", "complete": True,
                               "usage": {"prompt_tokens": 10}})
        found_interrupted = [value for kind, value in events("deepseek", interrupted) if kind == "usage"][0]
        self.assertIs(found_interrupted["complete"], False)
        self.assertIs(found_interrupted["usage_complete"], True)
        found_complete = [value for kind, value in events("deepseek", complete) if kind == "usage"][0]
        self.assertIs(found_complete["complete"], True)
        self.assertIs(found_complete["usage_complete"], False)

    def test_missing_usage_is_not_a_usage_event(self):
        for line in (json.dumps({"type": "usage", "request_id": "req-1"}),
                     json.dumps({"type": "usage", "request_id": "req-1", "usage": {}}),
                     json.dumps({"type": "usage", "request_id": "req-1", "usage": {},
                                 "outcome": "interrupted", "complete": False}),
                     json.dumps({"choices": [{"delta": {"content": "ok"}}]})):
            self.assertEqual([value for kind, value in events("deepseek", line) if kind == "usage"], [])

    def test_context_still_comes_from_the_assistant_usage_line(self):
        line = json.dumps({"type": "assistant", "message": {"content": [], "usage": {"input_tokens": 1234}}})
        found = list(events("deepseek", line))
        self.assertIn(("context", 1234), found)
        self.assertFalse([value for kind, value in found if kind == "usage"])


class CoordinatorReportsTest(unittest.TestCase):
    def finish_turn(self, workspace, project, role, error=None, reply="ok"):
        """End ROLE's turn the way update() does: a failed turn carries problems, a good one a reply."""
        key = project, role
        workspace.active[key] = (str(project), role, "demo", "")
        if error:
            workspace.problems[key] = error
        elif reply:
            workspace.live[key].append(("text", reply))
        workspace.finish(project, role)

    def test_resumed_coordinator_does_not_repeat_old_reports(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("docs", "claude", "")])
        workspace.add(project, "coordinator", "Worker docs", "report one")
        first = workspace.prompt(project, "coordinator", "You", "go", True)
        self.assertIn("report one", first)
        self.finish_turn(workspace, project, "coordinator")  # the turn succeeded; the report is now seen
        second = workspace.prompt(project, "coordinator", "You", "again", True)
        self.assertNotIn("report one", second)  # already seen, not repeated
        workspace.add(project, "coordinator", "Worker docs", "report two")
        third = workspace.prompt(project, "coordinator", "You", "more", True)
        self.assertIn("report two", third)
        self.assertNotIn("report one", third)

    def test_failed_coordinator_keeps_worker_reports_for_the_retry(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("docs", "claude", "")])
        workspace.add(project, "coordinator", "Worker docs", "report one")
        first = workspace.prompt(project, "coordinator", "You", "go", True)
        self.assertIn("report one", first)
        self.finish_turn(workspace, project, "coordinator", error="CLI could not start")
        retry = workspace.prompt(project, "coordinator", "You", "retry", True)
        self.assertIn("report one", retry)  # never marked seen, so the retry repeats it
        self.assertEqual(workspace.setting(project, "coordinator_seen"), "")


class DefaultProviderTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.workspace = Workspace(":memory:", demo=True)
        self.addCleanup(self.workspace.close)

    def route_with(self, *installed):
        installed = set(installed)
        with mock.patch("shutil.which", side_effect=lambda name: name if name in installed else None):
            return self.workspace.route(self.project, "coordinator")

    def test_fresh_project_picks_the_first_installed_cli(self):
        self.assertEqual(self.route_with("codex", "claude", "opencode"), ("codex", ""))
        self.assertEqual(self.route_with("claude", "opencode"), ("claude", ""))
        self.assertEqual(self.route_with("opencode"), ("opencode", ""))
        self.assertEqual(self.route_with(), ("codex", ""))  # none installed: current behaviour
        with mock.patch("shutil.which", return_value="/bin/x"):  # legacy roles keep their own default
            self.assertEqual(self.workspace.route(self.project, "coder"), ("opencode", ""))

    def test_a_user_set_provider_wins_over_install_detection(self):
        self.workspace.save_setting(self.project, "coordinator", "claude")
        self.assertEqual(self.route_with("codex", "opencode"), ("claude", ""))


# Trimmed from real `claude -p --output-format stream-json` output.
AGENT_USE = {"type": "assistant", "parent_tool_use_id": None, "message": {"content": [{
    "type": "tool_use", "id": "toolu_1", "name": "Agent", "input": {
        "subagent_type": "general-purpose", "description": "say ok", "prompt": "reply with the word ok"}}]}}
AGENT_LAUNCHED = {"type": "user", "parent_tool_use_id": None,
                  "tool_use_result": {"isAsync": True, "status": "async_launched"}, "message": {"content": [{
                      "type": "tool_result", "tool_use_id": "toolu_1", "content": "Async agent launched"}]}}
AGENT_INSIDE = {"type": "assistant", "parent_tool_use_id": "toolu_1",
                "message": {"content": [{"type": "text", "text": "ok"}]}}
AGENT_DONE = {"type": "system", "subtype": "task_notification", "tool_use_id": "toolu_1",
              "status": "completed", "summary": "ok"}


class ChildTest(unittest.TestCase):
    def children(self, provider, *lines):
        return [value for line in lines for kind, value in events(provider, json.dumps(line)) if kind == "child"]

    def test_claude_agent_tool_start_and_end(self):
        start, = self.children("claude", AGENT_USE)
        self.assertEqual((start["label"], start["brief"]), ("Agent: general-purpose", "reply with the word ok"))
        self.assertEqual(self.children("claude", AGENT_LAUNCHED), [])  # launched is not finished
        self.assertEqual(list(events("claude", json.dumps(AGENT_INSIDE))), [])
        done, = self.children("claude", AGENT_DONE)
        self.assertEqual((done["id"], done["status"], done["result"]), ("toolu_1", "ok", "ok"))
        result = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True, "content": "boom"}]}}
        self.assertEqual(self.children("claude", result), [{"id": "toolu_2", "status": "error", "result": "boom"}])

    def test_background_launch_is_not_finished_by_the_shell(self):
        # A worker backgrounds the CLI: the shell returns at once, but the CLI it started is still running.
        launch = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_bg", "name": "Bash", "input": {
                "command": "nohup opencode run --model deepseek/deepseek-v4-pro -- 'review the diff' "
                           "> /tmp/bg.out 2>&1 &"}}]}}
        start, = self.children("claude", launch)
        self.assertEqual((start["id"], start["label"], start["brief"]),
                         ("toolu_bg", "deepseek-v4-pro", "review the diff"))
        self.assertNotIn("status", start)  # launched and visibly running
        shell_exited = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_bg", "content": "[1] 4242"}]}}
        self.assertEqual(self.children("claude", shell_exited), [])  # not its outcome: still unknown
        # A failed launch still reports the failure.
        failed = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_bg_err", "name": "Bash",
            "input": {"command": "opencode run x &"}}]}}
        failed_result = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_bg_err", "is_error": True,
             "content": "bash: syntax error"}]}}
        self.children("claude", failed)
        error, = self.children("claude", failed_result)
        self.assertEqual((error["id"], error["status"]), ("toolu_bg_err", "error"))

    def test_multiline_background_pipeline_events_keep_the_child_running(self):
        # A worker writes a small script: first a backgrounded pipeline, then a foreground command.
        command = ("cd /x\n"
                   "opencode run --model deepseek/deepseek-flash 'review it' 2>&1 | tee /tmp/r.log &\n"
                   "codex exec 'urgent'")
        self.assertEqual(cli_launches(command), [("deepseek-flash", "review it", True), ("codex", "urgent", False)])

        # Claude: the launch opens both rows; the shell's own exit closes neither of the backgrounded ones.
        launch = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_multi", "name": "Bash", "input": {"command": command}}]}}
        first, second = self.children("claude", launch)
        self.assertEqual([first["id"], second["id"]], ["toolu_multi", "toolu_multi#1"])
        self.assertNotIn("status", first)
        self.assertNotIn("status", second)
        shell_exited = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_multi", "content": "urgent ok"}]}}
        self.assertEqual(self.children("claude", shell_exited), [])

        # Codex: the backgrounded pipeline member stays running after item.completed; the awaited one closes.
        item = {"id": "item_multi", "type": "command_execution",
                "command": f'/bin/bash -lc "{command}"', "aggregated_output": "",
                "exit_code": None, "status": "in_progress"}
        started = self.children("codex", {"type": "item.started", "item": item})
        self.assertEqual([kid["label"] for kid in started], ["deepseek-flash", "codex"])
        self.assertTrue(all("status" not in kid for kid in started))
        completed = self.children("codex", {"type": "item.completed",
                                          "item": dict(item, exit_code=0, status="completed")})
        self.assertEqual([(kid["id"], kid.get("status")) for kid in completed],
                         [("item_multi", None), ("item_multi#1", "ok")])

    def test_backgrounded_pipeline_stays_running_in_every_provider(self):
        command = "opencode run --model deepseek/a 'go' | tee /tmp/log &"
        # Claude
        launch = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_pipe", "name": "Bash", "input": {"command": command}}]}}
        started, = self.children("claude", launch)
        self.assertEqual((started["label"], started["brief"]), ("a", "go"))
        self.assertEqual(self.children("claude", {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_pipe", "content": ""}]}}), [])
        # Codex
        item = {"id": "item_pipe", "type": "command_execution", "command": f"/bin/bash -lc '{command}'",
                "aggregated_output": "", "exit_code": 0, "status": "completed"}
        done, = self.children("codex", {"type": "item.completed", "item": item})
        self.assertNotIn("status", done)
        # OpenCode
        shell = {"type": "tool_use", "part": {"tool": "shell", "id": "call_pipe", "state": {
            "status": "completed", "input": {"command": command}, "output": "started",
            "metadata": {"metadata": {"exit": 0}}}}}
        ran, = self.children("opencode", shell)
        self.assertNotIn("status", ran)

    def test_backgrounded_codex_and_opencode_launches_stay_running(self):
        loop = '/bin/bash -lc "cd /x && (timeout 580 codex exec --model gpt-a review > /tmp/o 2>&1) & wait"'
        item = {"id": "item_bg", "type": "command_execution", "command": loop, "aggregated_output": "",
                "exit_code": None, "status": "in_progress"}
        start, = self.children("codex", {"type": "item.started", "item": item})
        self.assertEqual((start["label"], start["brief"]), ("gpt-a", "review"))
        done, = self.children("codex", {"type": "item.completed",
                                        "item": dict(item, exit_code=0, status="completed")})
        self.assertNotIn("status", done)  # the backgrounded shell's exit says nothing about the CLI
        shell = {"type": "tool_use", "part": {"tool": "shell", "id": "call_bg", "state": {
            "status": "completed", "input": {"command": "opencode run --model deepseek/a 'go' &"},
            "output": "", "metadata": {"metadata": {"exit": 0}}}}}
        ran, = self.children("opencode", shell)
        self.assertEqual((ran["id"], ran["label"], ran["brief"]), ("call_bg", "a", "go"))
        self.assertNotIn("status", ran)

    def test_background_agent_closes_on_its_completion_signal(self):
        # Claude reports a background agent twice: the tool result says only that it launched, and the
        # task notification is the real completion signal.
        launch = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_async", "name": "Agent", "input": {
                "subagent_type": "Explore", "prompt": "find it", "run_in_background": True}}]}}
        start, = self.children("claude", launch)
        self.assertEqual((start["label"], start["brief"]), ("Agent: Explore", "find it"))
        self.assertNotIn("status", start)
        launched = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_async", "content": "Async agent launched"}]}}
        self.assertEqual(self.children("claude", launched), [])  # the shell returned, the agent has not
        noted = {"type": "system", "subtype": "task_notification", "tool_use_id": "toolu_async",
                 "status": "completed", "summary": "found it"}
        done, = self.children("claude", noted)
        self.assertEqual((done["id"], done["status"], done["result"]), ("toolu_async", "ok", "found it"))

    def test_foreground_launch_completes_when_the_shell_returns(self):
        launch = {"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "toolu_fg", "name": "Bash",
            "input": {"command": "opencode run --model deepseek/deepseek-flash -- 'fix it'"}}]}}
        start, = self.children("claude", launch)
        self.assertEqual((start["label"], start["brief"]), ("deepseek-flash", "fix it"))
        self.assertNotIn("status", start)
        done = {"type": "user", "tool_use_result": {"content": "fixed"}, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "toolu_fg", "content": "fixed"}]}}
        self.assertEqual(self.children("claude", done), [{"id": "toolu_fg", "status": "ok", "result": "fixed"}])

    def test_shell_commands_that_start_an_agent(self):
        command = ('cd /tmp && timeout 600 opencode --standalone run --auto --model deepseek/deepseek-v4-pro '
                   '-- "Fix the bug; then: run tests"')
        self.assertEqual(cli_children(command), [("deepseek-v4-pro", "Fix the bug; then: run tests")])
        self.assertEqual(cli_children("claude -p --model haiku 'say ok' < /dev/null"), [("haiku", "say ok")])
        self.assertEqual(cli_children("codex exec -s read-only 'review it'"), [("codex", "review it")])
        for other in ('echo "opencode run x"', "opencode models", "claude --version", "grep 'codex exec' a", "x 'y"):
            self.assertEqual(cli_children(other), [], other)
        bash = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": command}}]}}
        self.assertEqual(self.children("claude", bash)[0]["label"], "deepseek-v4-pro")

    def test_heredoc_body_does_not_hide_a_launch(self):
        command = "cat > f <<'EOF'\nit's fine\nEOF\ncodex exec \"do it\""
        self.assertEqual(cli_children(command), [("codex", "do it")])
        self.assertEqual(cli_children("codex exec \"do it\""), [("codex", "do it")])  # a plain launch still works

    def test_help_and_version_calls_are_not_launches(self):
        for other in ("codex exec --help 2>&1 | grep x", "codex exec -h", "claude -p --version",
                      "opencode run -V", "opencode run --help | head -3"):
            self.assertEqual(cli_children(other), [], other)
        # Only the help call is skipped; a real launch in the same command still counts.
        self.assertEqual(cli_children("codex exec --help && codex exec 'do it'"), [("codex", "do it")])

    def test_here_strings_do_not_swallow_later_launches(self):
        # <<< feeds a string to a command: it opens no heredoc body, so a later line still counts.
        self.assertEqual(cli_children("cat <<<EOF\ncodex exec 'do it'"), [("codex", "do it")])
        self.assertEqual(cli_children("cat <<< 'note'\nopencode run --model deepseek/a go"), [("a", "go")])
        self.assertEqual(strip_heredocs("cat <<<EOF\ncodex exec 'do it'"), "cat <<<EOF\ncodex exec 'do it'")
        self.assertEqual(cli_children("cat <<<EOF"), [])

    def test_only_unawaited_commands_are_background(self):
        def backgrounded(command):
            return [flag for _, _, flag in cli_launches(command)]

        for awaited in ("codex exec 'a'", "codex exec 'a' && echo ok", "codex exec 'a' &> /tmp/log",
                        "codex exec 'a' | tee log", "cat > n.md <<'EOF'\nrun opencode run x &\nEOF\ncodex exec 'a'"):
            self.assertEqual(backgrounded(awaited), [False], awaited)  # a & in a heredoc body starts nothing
        for unawaited in ("nohup opencode run --model deepseek/a x >/dev/null 2>&1 &",
                          "(timeout 580 codex exec 'a' > /tmp/o 2>&1; echo done) & wait",
                          "codex exec 'a' & wait"):
            self.assertEqual(backgrounded(unawaited), [True], unawaited)
        self.assertEqual(backgrounded("opencode run x & codex exec 'b'"), [True, False])

    def test_multiline_commands_keep_their_own_background_state(self):
        def backgrounded(command):
            return [flag for _, _, flag in cli_launches(command)]

        # A newline ends the command as surely as a semicolon: a later & does not reach back over it.
        self.assertEqual(backgrounded("codex exec 'first'\ncodex exec 'second' &"), [False, True])
        self.assertEqual(backgrounded("codex exec 'first' &\ncodex exec 'second'"), [True, False])
        self.assertEqual(backgrounded("codex exec 'a' &&\ncodex exec 'b' ;\ncodex exec 'c'"), [False] * 3)
        self.assertEqual(backgrounded("codex exec 'a'\ncodex exec 'b' &\nwait"), [False, True])
        # A newline right after | continues the pipeline, so the & backgrounds its first member too.
        self.assertEqual(backgrounded("opencode run x |\ncodex exec 'b' &"), [True, True])
        self.assertEqual(backgrounded("opencode run x |\ncodex exec 'b'"), [False, False])
        # Quoted newlines stay inside their argument.
        self.assertEqual(backgrounded("codex exec 'line one\nline two' &"), [True])
        self.assertEqual(backgrounded("codex exec 'line one\nline two'"), [False])
        # Heredoc and here-string bodies still do not disturb the real launches around them.
        self.assertEqual(backgrounded("cat > n.md <<'EOF'\nrun opencode run x &\nEOF\ncodex exec 'a' &"), [True])
        self.assertEqual(backgrounded("cat <<< 'note'\ncodex exec 'a'\ncodex exec 'b' &"), [False, True])

    def test_backgrounded_pipeline_runs_every_member_in_the_background(self):
        def backgrounded(command):
            return [flag for _, _, flag in cli_launches(command)]

        # Every member of a pipeline shares its fate: the first one is as backgrounded as the last.
        self.assertEqual(backgrounded("opencode run --model deepseek/a 'fix' | tee /tmp/log &"), [True])
        self.assertEqual(backgrounded("opencode run --model deepseek/a 'fix' 2>&1 | tee /tmp/log &"), [True])
        self.assertEqual(backgrounded("opencode run --model deepseek/a 'fix' > /tmp/o 2>&1 | tee log &"), [True])
        self.assertEqual(backgrounded("sleep 1 | codex exec 'b' &"), [True])
        self.assertEqual(backgrounded("opencode run x | tee log & wait"), [True])
        # A pipeline the shell waits for is foreground, however long it runs.
        self.assertEqual(backgrounded("opencode run x | tee log"), [False])
        self.assertEqual(backgrounded("opencode run x 2>&1 | tee log; wait"), [False])
        self.assertEqual(backgrounded("opencode run x & codex exec 'b' | tee log"), [True, False])

    def test_strip_heredocs(self):
        text = "cat <<-EOF\n\tline one\n\tit's two\n\tEOF\nnext line"
        self.assertEqual(strip_heredocs(text), "cat <<-EOF\nnext line")
        # A tab-indented delimiter closes <<- only; a plain << needs the delimiter exactly.
        self.assertEqual(strip_heredocs("cat <<EOF\nEOF\ncodex exec 'x'"), "cat <<EOF\ncodex exec 'x'")
        self.assertEqual(strip_heredocs("cat <<EOF\n\tEOF\ncodex exec 'x'"), "cat <<EOF")
        self.assertEqual(strip_heredocs("cat > f <<'EOF'\nit's fine\nEOF\ncodex exec 'do it'"),
                         "cat > f <<'EOF'\ncodex exec 'do it'")
        # No closing delimiter: the rest of the command is its body.
        self.assertEqual(strip_heredocs("cat <<EOF\nit's fine\ncodex exec 'do it'"), "cat <<EOF")
        self.assertEqual(strip_heredocs("codex exec 'do it'"), "codex exec 'do it'")

    def test_loop_starts_one_child_per_value(self):
        loop = ('cd /x && for x in A B C D; do (timeout 580 opencode --standalone run --auto '
                '--model deepseek/deepseek-flash -- "$(cat /tmp/ins2/$x.txt)" > /tmp/ins2/$x.out 2>&1; '
                'echo "exit $?" >> /tmp/ins2/$x.out) & done; wait; for x in A B C D; do echo "== $x"; '
                'tail -25 /tmp/ins2/$x.out; done')
        event = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": loop}}]}}
        kids = self.children("claude", event)
        self.assertEqual([kid["id"] for kid in kids], ["t", "t#1", "t#2", "t#3"])
        self.assertEqual([kid["label"] for kid in kids], ["deepseek-flash"] * 4)
        self.assertEqual([kid["brief"] for kid in kids],
                         ["$(cat /tmp/ins2/A.txt)", "$(cat /tmp/ins2/B.txt)",
                          "$(cat /tmp/ins2/C.txt)", "$(cat /tmp/ins2/D.txt)"])

    def test_parallel_tool_use_blocks_keep_their_ids(self):
        event = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a1", "name": "Agent",
             "input": {"subagent_type": "general-purpose", "prompt": "one"}},
            {"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "opencode run x"}},
            {"type": "tool_use", "id": "a2", "name": "Agent",
             "input": {"subagent_type": "explore", "prompt": "two"}},
            {"type": "tool_use", "id": "b2", "name": "Bash", "input": {"command": "opencode run y"}},
        ]}}
        self.assertEqual([kid["id"] for kid in self.children("claude", event)],
                         ["a1", "b1", "a2", "b2"])

    def test_two_opencode_runs_give_two_children(self):
        self.assertEqual(
            cli_children("opencode run --model deepseek/a x & opencode run --model deepseek/b y & wait"),
            [("a", "x"), ("b", "y")])

    def test_codex_and_opencode_shapes(self):
        item = {"id": "item_1", "type": "command_execution", "command": "/bin/bash -lc 'claude -p hi'",
                "aggregated_output": "", "exit_code": None, "status": "in_progress"}
        start, = self.children("codex", {"type": "item.started", "item": item})
        self.assertNotIn("status", start)
        item.update(aggregated_output="yo", exit_code=1, status="completed")
        done, = self.children("codex", {"type": "item.completed", "item": item})
        self.assertEqual((done["status"], done["result"]), ("error", "yo"))
        spawn = {"type": "item.started", "item": {"id": "item_2", "type": "collab_tool_call",
                                                  "tool": "spawn_agent", "prompt": None, "status": "in_progress"}}
        self.assertEqual(self.children("codex", spawn)[0]["label"], "Codex sub-agent")
        shell = {"type": "tool_use", "part": {"tool": "shell", "id": "call_1", "state": {
            "status": "completed", "input": {"command": "opencode run -m a/b 'go'"}, "output": "done",
            "metadata": {"metadata": {"exit": 0}}}}}
        ran, = self.children("opencode", shell)
        self.assertEqual((ran["label"], ran["status"], ran["result"]), ("b", "ok", "done"))


class TaskTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.workspace = Workspace(":memory:", demo=True)
        self.addCleanup(self.workspace.close)

    def reply(self, role, text):
        key = self.project, role
        self.workspace.active[key] = ("x", role, "claude", "sonnet")
        self.workspace.live[key].append(("text", text))
        self.workspace.finish(self.project, role)

    def block(self, *entries):
        return f"```tasks\n{json.dumps(entries)}\n```"

    def rows(self):
        return {row[0]: (row[1], row[2], row[3]) for row in self.workspace.tasks(self.project)}

    def test_add_start_update_done_and_invalid_entries(self):
        self.reply("docs", self.block({"add": "Write docs", "notes": "all of them"}, {"add": "Ship"}))
        self.assertEqual(self.rows(), {1: ("open", "Write docs", "docs"), 2: ("open", "Ship", "docs")})
        self.reply("ops", self.block({"start": 2}, {"update": 1, "title": "Write better docs"}))
        self.assertEqual(self.rows()[2], ("in-progress", "Ship", "ops"))
        self.assertEqual(self.rows()[1], ("open", "Write better docs", "docs"))
        other = Path(tempfile.mkdtemp())
        foreign = self.workspace.add_task(other, "Elsewhere")
        self.reply("ops", self.block(
            {"done": 2, "notes": "released"}, {"done": foreign}, {"done": True}, {"add": ""}, {"add": "x" * 201},
            {"add": "n", "notes": "y" * 2001}, {"start": 1, "status": "done"}, "junk", {"add": 5}))
        self.assertEqual(self.rows()[2][0], "done")
        self.assertEqual(self.workspace.task(self.project, 2)[5], "released")
        self.assertEqual(sorted(self.rows()), [1, 2])
        self.assertEqual(self.rows()[1][0], "open")
        errors = [body for author, body in self.workspace.history(self.project, "ops") if author == "Error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.workspace.task(other, foreign)[1], "open")
        self.reply("ops", "```tasks\nnot json\n```")
        self.assertIn("Invalid task entries", self.workspace.history(self.project, "ops")[-1][1])

    def test_blocks_together_and_the_prompt(self):
        self.assertNotIn("Open tasks", self.workspace.prompt(self.project, "docs", "You", "hi", True))
        delegate = json.dumps([{"worker": "helper", "provider": "codex", "task": "do it"}])
        self.reply("coordinator", f"Plan.\n\n{self.block({'add': 'Big job'})}\n\n```delegate\n{delegate}\n```")
        self.assertIn("helper", self.workspace.agents(self.project))
        prompt = self.workspace.prompt(self.project, "helper", "You", "hi", False)
        self.assertIn("#1 [open] Big job (coordinator)", prompt)
        self.assertIn("agenthandler-tasks", prompt)
        self.workspace.update_task(self.project, 1, status="done")
        self.assertNotIn("Big job", self.workspace.prompt(self.project, "helper", "You", "hi", True))
        self.reply("helper", "Done.\n" + self.block({"add": "Later"}))
        report = self.workspace.history(self.project, "coordinator")[-1]
        self.assertEqual(report, ("Worker helper", "Done."))


class ModelCheckTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.workspace = Workspace(":memory:", demo=True)
        self.addCleanup(self.workspace.close)
        self.workspace.models["opencode"] = listed("deepseek/deepseek-flash", "deepseek/deepseek-v4-pro")

    def delegate(self, **worker):
        worker = {"worker": "docs", "provider": "opencode", "task": "t", **worker}
        self.workspace.delegate(self.project, f"```delegate\n{json.dumps([worker])}\n```")
        return self.workspace.agents(self.project)[1:]

    def test_delegating_an_unknown_model_creates_no_worker(self):
        self.assertEqual(self.delegate(model="deepseek/deepseek-chat"), [])
        author, body = self.workspace.history(self.project, "coordinator")[-1]
        self.assertEqual(author, "Error")
        for text in ("deepseek/deepseek-chat", "deepseek/deepseek-flash"):
            self.assertIn(text, body)
        prompt = self.workspace.prompt(self.project, "coordinator", "You", "hi", False)
        self.assertIn("opencode: deepseek/deepseek-flash, deepseek/deepseek-v4-pro", prompt)
        self.assertNotIn("codex:", prompt)  # unknown list is left out

    def test_long_list_still_offers_every_vendor(self):
        many = [f"claude-agent/m{i}" for i in range(50)]
        self.workspace.models["opencode"] = listed(*many, "deepseek/deepseek-flash", "deepseek/deepseek-v4-pro",
                                                   "openai/gpt")
        picked = self.workspace.preferred_models(self.project, "opencode", 12)
        self.assertEqual(len(picked), 12)
        for model in ("deepseek/deepseek-flash", "deepseek/deepseek-v4-pro", "openai/gpt"):
            self.assertIn(model, picked)
        self.workspace.check_model(self.project, "opencode", "claude-agent/m49")  # beyond the cap
        self.workspace.add_workers(self.project, [("ds", "opencode", "deepseek/deepseek-v4-pro")])
        self.assertEqual(self.workspace.preferred_models(self.project, "opencode", 3),
                         ["deepseek/deepseek-v4-pro", "deepseek/deepseek-flash", "claude-agent/m0"])
        self.assertIn("deepseek/deepseek-flash",
                      self.workspace.prompt(self.project, "coordinator", "You", "hi", False))
        self.workspace.check_model(self.project, "opencode", "deepseek/deepseek-flash")

    def test_known_empty_and_unlisted_providers_pass(self):
        self.assertEqual(self.delegate(model="deepseek/deepseek-flash"), ["docs"])
        self.assertIn("other", self.delegate(worker="other", model=""))
        self.assertEqual(self.workspace.route(self.project, "other"),
                         ("opencode", "deepseek/deepseek-flash"))
        self.assertIn("free", self.delegate(worker="free", provider="codex", model="gpt-6.2-sol"))
        # Unknown cloud models are refused for agent launches even without a cached model list.
        self.assertNotIn("unknown", self.delegate(worker="unknown", provider="codex", model="anything"))
        self.workspace.models["claude"] = listed("fable")
        for model in ("haiku", "claude-opus-9", "fable"):
            self.workspace.check_model(self.project, "claude", model)
        with self.assertRaises(ValueError):
            self.workspace.check_model(self.project, "claude", "gpt-4")


class AgentModelPolicyTest(unittest.TestCase):
    def test_astra_and_frontier_models_are_rejected_case_insensitively(self):
        for provider, model in (
            ("codex", "gpt-6.3-astra"), ("codex", "GPT-6.3-ASTRA"),
            ("opencode", "openai/gpt-6.2-Astra"), ("claude", "opus"),
            ("claude", "claude-opus-5"), ("claude", "FABLE"),
            ("claude", "claude-fable-5-2"),
        ):
            error = agent_model_error(provider, model)
            self.assertIn("frontier", error.lower(), (provider, model))
            self.assertFalse(agent_model_allowed(provider, model), (provider, model))

    def test_allowed_families_unknown_cloud_and_cli_defaults(self):
        for provider, model in (
            ("codex", "gpt-6.2-sol"), ("codex", "gpt-6-luna"), ("codex", "gpt-6.1-terra"),
            ("claude", "sonnet"), ("claude", "haiku"), ("claude", "claude-sonnet-5-5"), ("claude", "claude-sonnet-5-6"),
            ("claude", "claude-haiku-4-5"), ("deepseek", "deepseek-v4-pro"),
            ("deepseek", "deepseek-flash"), ("opencode", "deepseek/deepseek-flash"),
            ("opencode", "openai/gpt-5.6-luna-fast"),
            ("opencode", "claude-agent/claude-haiku-4-5-20251001"),
            ("opencode", "google/gemini-2.5-flash-lite"), ("opencode", "google/gemini-4-hydrogen"),
        ):
            self.assertEqual(agent_model_error(provider, model), "", (provider, model))
        for provider, model in (
            ("codex", "gpt-4o"), ("codex", "gpt-6.2-sol"), ("claude", "claude-unknown"),
            ("deepseek", "other-model"),
            ("opencode", "google/deep-research-preview-04-2026"),
            ("opencode", "opencode/big-pickle"), ("claude", ""), ("codex", ""),
            ("deepseek", ""), ("opencode", ""),
        ):
            supported = ["gpt-6-luna"] if (provider, model) == ("codex", "gpt-6.2-sol") else None
            self.assertNotEqual(agent_model_error(provider, model, supported), "", (provider, model))
        # Ollama and demo routes are exempt from the cloud model policy.
        for provider, model in (("ollama", "qwen4:latest"), ("ollama", ""), ("demo", "anything")):
            self.assertEqual(agent_model_error(provider, model), "")

    def test_affordable_defaults_and_agent_suggestion_filter(self):
        for provider in ("claude", "codex", "deepseek", "opencode"):
            model = affordable_agent_model(provider)
            self.assertTrue(model)
            self.assertTrue(agent_model_allowed(provider, model), (provider, model))
        self.assertEqual(affordable_agent_model("claude", ["fable", "claude-haiku-4-5"]),
                         "claude-haiku-4-5")
        self.assertEqual(filter_agent_models(
            "opencode",
            ["claude-agent/claude-fable-5", "google/gemini-2.5-flash-lite",
             "deepseek/deepseek-flash", "openai/gpt-6.3-astra", "openai/gpt-5.6-luna",
             "evil/deepseek-flash", "openai/deepseek-flash"]),
            ["google/gemini-2.5-flash-lite", "deepseek/deepseek-flash", "openai/gpt-5.6-luna"])

    def test_invented_names_and_spoofed_opencode_vendors_are_rejected(self):
        for provider, model in (
            ("opencode", "evil/deepseek-flash"),
            ("opencode", "openai/deepseek-flash"),
            ("opencode", "claude-agent/claude-haiku-4-5"),
            ("opencode", "deepseek/deepseek-invented"),
            ("opencode", "google/gemini-2.5-flash-lite-spoof"),
            ("opencode", "openai/gpt-6.3-astra-invented"),
            ("codex", "gpt-6.3-astra-invented"),
            ("codex", "gpt-6.2-sol-fake"),
            ("claude", "claude-sonnet-99"),
            ("claude", "sonnet-ultra"),
            ("deepseek", "deepseek-made-up"),
        ):
            error = agent_model_error(provider, model)
            self.assertNotEqual(error, "", (provider, model))
            self.assertFalse(agent_model_allowed(provider, model), (provider, model))
        for provider, model in (
            ("opencode", "openai/gpt-6.3-astra"),
            ("codex", "gpt-6.3-astra"),
            ("claude", "claude-opus-5"),
            ("claude", "fable"),
        ):
            self.assertIn("frontier", agent_model_error(provider, model).lower())


class ErrorTest(unittest.TestCase):
    def errors(self, provider, event):
        return [value for kind, value in events(provider, json.dumps(event)) if kind == "error"]

    def test_error_events_carry_the_message_and_a_model_hint(self):
        self.assertEqual(self.errors("opencode", json.loads(UNAVAILABLE)),
                         ["Model unavailable: deepseek/deepseek-chat\nPick another with /model."])
        # The rest are trimmed from real CLI output.
        invalid = {"type": "error", "sessionID": "",
                   "error": {"type": "unknown", "message": "Invalid model reference: nope"}}
        self.assertIn("/model", self.errors("opencode", invalid)[0])
        unsupported = "The 'nope' model is not supported when using Codex with a ChatGPT account."
        for event in ({"type": "error", "message": unsupported},
                      {"type": "turn.failed", "error": {"message": unsupported}}):
            self.assertEqual(self.errors("codex", event), [unsupported + "\nPick another with /model."])
        warning = {"type": "item.completed", "item": {"type": "error", "message": "Model metadata not found."}}
        self.assertEqual(list(events("codex", json.dumps(warning))), [])  # a warning, not a failed turn
        issue = "There's an issue with the selected model (nope). It may not exist or you may not have access to it."
        reply = {"type": "assistant", "error": "model_not_found", "is_api_error_message": True,
                 "message": {"model": "<synthetic>", "content": [{"type": "text", "text": issue}]}}
        self.assertEqual(list(events("claude", json.dumps(reply))), [])
        result = {"type": "result", "subtype": "success", "is_error": True, "result": issue}
        self.assertEqual(self.errors("claude", result), [issue + "\nPick another with /model."])
        self.assertEqual(self.errors("claude", {"type": "result", "is_error": True, "errors": ["boom"]}), ["boom"])

    def test_cli_error_reaches_the_chat_instead_of_the_exit_status(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:")
        self.addCleanup(workspace.close)
        workspace.models = {name: listed() for name in ("codex", "claude", "opencode")}  # no real CLI calls
        # opencode reports an error event; codex app-server here dies after printing one.
        for provider, output in (("opencode", UNAVAILABLE), ("codex", "Model unavailable: deepseek/deepseek-chat")):
            with self.subTest(provider):
                workspace.add_workers(project, [(provider, provider, "")])
                server = [sys.executable, "-c", f"print({output!r}); raise SystemExit(1)"]
                with mock.patch("agenthandler.providers.command", return_value=(server, "")), \
                        mock.patch("agenthandler.codex_transport.APP_SERVER_COMMAND", server):
                    workspace.submit(project, provider, "hi")
                    deadline = time.monotonic() + 20
                    while (project, provider) in workspace.active and time.monotonic() < deadline:
                        time.sleep(0.02)
                        workspace.update()
                errors = [body for author, body in workspace.history(project, provider) if author == "Error"]
                self.assertEqual(errors, ["Model unavailable: deepseek/deepseek-chat\nPick another with /model."])


class RetryTest(unittest.TestCase):
    def test_opencode_retry_shows_the_rate_limit_reason_and_wait(self):
        retry = {"type": "retry", "sessionID": "s", "attempt": 2,
                 "nextRetryAt": 1_700_000_000_000 + (11 * 3600 + 18 * 60) * 1000,
                 "error": {"type": "APIError", "status": 429,
                           "message": "limit: 20 requests per day on Free Tier"}}
        with mock.patch("agenthandler.providers.time.time", return_value=1_700_000_000):
            self.assertEqual(list(events("opencode", json.dumps(retry))),
                             [("session", "s"), ("activity",
                               "rate limited — limit: 20 requests per day on Free Tier"
                               " (HTTP 429) (retries in 11h18m)")])
        retry.pop("nextRetryAt")
        retry["error"]["retryAfterMs"] = 30000
        self.assertEqual([value for kind, value in events("opencode", json.dumps(retry)) if kind == "activity"],
                         ["rate limited — limit: 20 requests per day on Free Tier (HTTP 429) (retries in 30s)"])

    def test_opencode_retry_without_payload_still_yields_one_short_line(self):
        self.assertEqual(list(events("opencode", json.dumps({"type": "retry", "sessionID": "s"}))),
                         [("session", "s"), ("activity", "retrying")])
        line = next(value for kind, value in events(
            "opencode", json.dumps({"type": "retry", "error": {"message": "x" * 400}})) if kind == "activity")
        self.assertLessEqual(len(line), 200)

    def test_opencode_retry_is_called_rate_limited_only_when_it_is(self):
        for error, expected in (
                ({"type": "provider.rate-limit", "message": "slow down", "retryAfterMs": 5000},
                 "rate limited — slow down (retries in 5s)"),
                ({"type": "APIError", "status": 500, "message": "server error"},
                 "retrying — server error (HTTP 500)")):
            line = json.dumps({"type": "retry", "error": error})
            self.assertEqual([value for kind, value in events("opencode", line) if kind == "activity"], [expected])
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16


class ImageCommandTest(unittest.TestCase):
    def test_codex_attaches_images_to_fresh_and_resumed_turns(self):
        first, second = Path("/tmp/a.png"), Path("/tmp/b.jpg")
        fresh = command("codex", "gpt-x", None, "look", attachments=[first, second])[0]
        flags = [fresh[index + 1] for index, value in enumerate(fresh) if value == "--image"]
        self.assertEqual(flags, [str(first), str(second)])
        self.assertLess(fresh.index("--image"), fresh.index("--json"))
        resumed = command("codex", "", "sess-1", "look", attachments=[first])[0]
        self.assertEqual(resumed[resumed.index("resume") + 1], "sess-1")
        self.assertLess(resumed.index("resume"), resumed.index("--image"))
        self.assertLess(resumed.index("--image"), resumed.index("--json"))
        self.assertEqual(resumed[resumed.index("--image") + 1], str(first))
        # Text-only callers keep the exact old argv, with no image flag.
        self.assertNotIn("--image", command("codex", "", "sess-1", "look")[0])
        self.assertTrue(accepts_images("codex"))
        self.assertFalse(accepts_images("opencode"))

    def test_claude_sends_images_as_base64_stream_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "a.png"
            png.write_bytes(PNG_BYTES)
            for session in (None, "sess-1"):
                args, stdin = command("claude", "haiku", session, "look", attachments=[png])
                self.assertEqual(args[args.index("--input-format") + 1], "stream-json")
                self.assertEqual("--resume" in args, session is not None)
                self.assertNotIn(str(png), args)
                self.assertTrue(stdin.endswith("\n"))
                content = json.loads(stdin)["message"]["content"]
                self.assertEqual(content[0]["source"]["media_type"], "image/png")
                self.assertEqual(base64.b64decode(content[0]["source"]["data"]), PNG_BYTES)
                self.assertEqual(content[1], {"type": "text", "text": "look"})
            self.assertNotIn("--input-format", command("claude", "", None, "look")[0])
            png.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                command("claude", "", None, "look", attachments=[png])

    def test_routes_without_image_support_refuse_with_clear_feedback(self):
        path = Path("/tmp/a.png")
        for provider in ("opencode", "deepseek", "ollama", "demo"):
            with self.assertRaises(ValueError) as caught:
                command(provider, "", None, "look", attachments=[path])
            message = str(caught.exception)
            self.assertIn("cannot attach images", message)
            if provider == "demo":
                self.assertIn("Demo mode", message)
            else:
                self.assertIn(provider, message)
                self.assertIn("codex", message)
            self.assertIn("codex", image_support_error(provider) + ("codex" if provider == "demo" else ""))


class ClipboardImageTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_symlinks_and_fifos_are_not_read_as_images(self):
        real = self.root / "real.png"
        real.write_bytes(PNG_BYTES)
        link = self.root / "link.png"
        link.symlink_to(real)
        fifo = self.root / "pipe.png"
        os.mkfifo(fifo)
        for path in (link, fifo):
            with self.assertRaises(ValueError):
                clipboard.load_image(path)
        self.assertEqual(clipboard.load_image(real)[0], PNG_BYTES)

    def test_malformed_file_uri_is_ignored_not_raised(self):
        self.assertIsNone(clipboard.paths_from_text("file://["))

    def test_paths_from_text_accepts_paths_uris_and_escaped_drops_only(self):
        image = self.root / "shot one.png"
        image.write_bytes(PNG_BYTES)
        self.assertEqual(clipboard.paths_from_text(str(image)), [image])
        self.assertEqual(clipboard.paths_from_text(image.as_uri()), [image])
        self.assertEqual(clipboard.paths_from_text(f"'{image}'"), [image])
        self.assertEqual(clipboard.paths_from_text(str(image).replace(" ", "\\ ")), [image])
        other = self.root / "other.jpg"
        other.write_bytes(JPEG_BYTES)
        self.assertEqual(clipboard.paths_from_text(f"'{image}' '{other}'"), [image, other])
        self.assertIsNone(clipboard.paths_from_text("please look at this"))
        self.assertIsNone(clipboard.paths_from_text(f"see {image}"))

    def test_validation_checks_type_extension_magic_and_size(self):
        png = self.root / "a.png"
        png.write_bytes(PNG_BYTES)
        jpg = self.root / "b.jpeg"
        jpg.write_bytes(JPEG_BYTES)
        self.assertEqual(clipboard.validate_image(png), png.resolve())
        self.assertEqual(clipboard.validate_image(jpg), jpg.resolve())
        gif = self.root / "c.gif"
        gif.write_bytes(b"GIF89a")
        with self.assertRaises(ValueError) as caught:
            clipboard.validate_image(gif)
        self.assertIn("only PNG and JPEG", str(caught.exception))
        fake = self.root / "fake.png"
        fake.write_bytes(JPEG_BYTES)
        with self.assertRaises(ValueError) as caught:
            clipboard.validate_image(fake)
        self.assertIn("not a valid PNG", str(caught.exception))
        with mock.patch.object(clipboard, "MAX_IMAGE_BYTES", len(PNG_BYTES) - 1):
            with self.assertRaises(ValueError) as caught:
                clipboard.validate_image(png)
            self.assertIn("too large", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            clipboard.validate_image(self.root / "missing.png")
        self.assertIn("not found", str(caught.exception))


class AttachmentWorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.workspace = Workspace(":memory:")
        self.addCleanup(self.workspace.close)
        self.workspace.save_setting(self.project, "coordinator", "codex")
        self.workspace.models = {name: listed() for name in ("codex", "claude", "opencode", "deepseek", "ollama")}
        self.key = self.project, "coordinator"
        self.png = self.project / "shot.png"
        self.png.write_bytes(PNG_BYTES)
        self.jpg = self.project / "shot.jpg"
        self.jpg.write_bytes(JPEG_BYTES)

    def test_queued_private_snapshot_survives_until_finish_and_cancel(self):
        launched = []

        def fake_command(provider, model, session, prompt, access="project", endpoint=None, attachments=None):
            launched.append((provider, tuple(attachments or ())))
            return ["fake"], ""

        def fake_transport(emit, stop, prompt, cwd, images=(), **kwargs):
            launched.append(("codex", tuple(images)))
            return mock.Mock()

        def fake_submit(fn, *args, **kwargs):
            future = Future()
            future.set_result(None)
            return future

        with mock.patch("agenthandler.providers.command", side_effect=fake_command), \
                mock.patch("agenthandler.codex_transport.CodexTransport", side_effect=fake_transport), \
                mock.patch.object(self.workspace.pool, "submit", side_effect=fake_submit):
            self.workspace.active[self.key] = (str(self.project), "coordinator", "codex", "")
            self.workspace.submit(self.project, "coordinator", "first", attachments=[self.png])
            self.assertEqual(launched, [])  # waits behind the active turn
            queued = self.workspace.pending[self.key][0]
            self.assertEqual(len(queued), 4)
            snapshot = queued[3][0]
            self.assertTrue(snapshot.exists())
            self.assertEqual(snapshot.read_bytes(), PNG_BYTES)
            self.assertNotEqual(snapshot.resolve(), self.png.resolve())
            self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
            self.assertEqual(snapshot.parent.stat().st_mode & 0o777, 0o700)
            self.png.unlink()  # the snapshot is independent of the original file
            self.assertTrue(snapshot.exists())

            self.workspace.live[self.key].append(("text", "done"))
            self.workspace.finish(self.project, "coordinator")
            self.assertEqual(launched, [("codex", (snapshot,))])
            self.assertTrue(snapshot.exists())  # still there during the active turn
            self.assertEqual(self.workspace.turn_attachments[self.key], (snapshot,))
            self.assertIn("Attached images: shot.png", self.workspace.history(self.project, "coordinator")[0][1])

            self.workspace.live[self.key].append(("text", "done"))
            self.workspace.finish(self.project, "coordinator")
            self.assertFalse(snapshot.exists())
            self.assertNotIn(self.key, self.workspace.turn_attachments)

            # Cancelling a queued turn removes its snapshot too.
            self.workspace.active[self.key] = (str(self.project), "coordinator", "codex", "")
            self.workspace.submit(self.project, "coordinator", "queued", attachments=[self.jpg])
            cancelled = self.workspace.pending[self.key][0][3][0]
            self.assertTrue(cancelled.exists())
            self.workspace.halt(self.project, "coordinator")
            self.assertFalse(self.workspace.pending[self.key])
            self.assertFalse(cancelled.exists())

    def test_image_turn_is_kept_when_the_route_loses_image_support_and_later_turns_run(self):
        launched = []

        def fake_command(provider, model, session, prompt, access="project", endpoint=None, attachments=None):
            launched.append((provider, tuple(attachments or ())))
            return ["fake"], ""

        def fake_transport(emit, stop, prompt, cwd, images=(), **kwargs):
            launched.append(("codex", tuple(images)))
            return mock.Mock()

        future = Future()
        future.set_result(None)
        with mock.patch("agenthandler.providers.command", side_effect=fake_command), \
                mock.patch("agenthandler.codex_transport.CodexTransport", side_effect=fake_transport), \
                mock.patch.object(self.workspace.pool, "submit", return_value=future):
            self.workspace.active[self.key] = (str(self.project), "coordinator", "codex", "")
            self.workspace.submit(self.project, "coordinator", "look", attachments=[self.png])
            snapshot = self.workspace.pending[self.key][0][3][0]
            self.workspace.submit(self.project, "coordinator", "plain")
            self.workspace.save_setting(self.project, "coordinator", "deepseek")
            del self.workspace.active[self.key]
            self.workspace.start(self.project, "coordinator")
            self.assertEqual([provider for provider, _ in launched], ["deepseek"])  # the plain turn ran
            self.assertTrue(snapshot.exists())  # the image turn is parked, not discarded
            self.assertTrue(any(author == "Error" for author, _ in self.workspace.history(self.project, "coordinator")))
            self.workspace.save_setting(self.project, "coordinator", "codex")
            del self.workspace.active[self.key]
            self.workspace.submit(self.project, "coordinator", "again")
            self.assertEqual(launched[-1], ("codex", (snapshot,)))

    def test_unsupported_route_rejects_images_before_queueing(self):
        self.workspace.save_setting(self.project, "coordinator", "deepseek")
        with self.assertRaises(ValueError) as caught:
            self.workspace.submit(self.project, "coordinator", "look", attachments=[self.png])
        self.assertIn("deepseek", str(caught.exception))
        self.assertIn("codex", str(caught.exception))
        self.assertFalse(self.workspace.pending[self.key])
        self.assertEqual(self.workspace.history(self.project, "coordinator"), [])


if __name__ == "__main__":
    unittest.main()
