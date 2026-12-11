"""Model lists read from the CLIs' caches: .venv/bin/python -m unittest agenthandler.test_providers"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from .providers import models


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


if __name__ == "__main__":
    unittest.main()
