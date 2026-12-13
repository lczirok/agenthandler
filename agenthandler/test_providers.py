"""Model lists read from the CLIs' caches: .venv/bin/python -m unittest agenthandler.test_providers"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from concurrent.futures import Future
from unittest import mock

from .__main__ import project_label
from .providers import command, events, models, shell_command, tool_line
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
        self.assertIn("free", self.delegate(worker="free", provider="codex", model="anything"))
        self.workspace.models["claude"] = listed("fable")
        for model in ("haiku", "claude-opus-9", "fable"):
            self.workspace.check_model(self.project, "claude", model)
        with self.assertRaises(ValueError):
            self.workspace.check_model(self.project, "claude", "gpt-4")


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
        script = f"print({UNAVAILABLE!r}); raise SystemExit(1)"
        with mock.patch("agenthandler.providers.command", return_value=([sys.executable, "-c", script], "")):
            workspace.submit(project, "coordinator", "hi")
            deadline = time.monotonic() + 20
            while workspace.active and time.monotonic() < deadline:
                time.sleep(0.02)
                workspace.update()
        errors = [body for author, body in workspace.history(project, "coordinator") if author == "Error"]
        self.assertEqual(errors, ["Model unavailable: deepseek/deepseek-chat\nPick another with /model."])


if __name__ == "__main__":
    unittest.main()
