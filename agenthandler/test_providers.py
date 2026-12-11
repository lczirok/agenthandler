"""Model lists read from the CLIs' caches: .venv/bin/python -m unittest agenthandler.test_providers"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from .providers import command, models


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


if __name__ == "__main__":
    unittest.main()
