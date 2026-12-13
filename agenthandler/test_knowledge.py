"""Skill load/offload: .venv/bin/python -m unittest agenthandler.test_knowledge"""

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from . import knowledge


class SkillsTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.project = Path(tempfile.mkdtemp())
        (self.project / ".git" / "info").mkdir(parents=True)
        for root, name in [(".local/share/agenthandler/skills", "lib-skill"), (".claude/skills", "cc-skill")]:
            folder = self.home / root / name
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Does {name}.\n---\n")
        repo_skill = self.project / ".claude/skills/repo-skill"
        repo_skill.mkdir(parents=True)
        (repo_skill / "SKILL.md").write_text("---\ndescription: Committed.\n---\n")
        patcher = mock.patch.dict(os.environ, {"HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def states(self):
        return {skill["name"]: skill["state"] for skill in knowledge.skills(self.project)}

    def test_load_offload_round_trip(self):
        self.assertEqual(self.states(), {"lib-skill": "off", "cc-skill": "global", "repo-skill": "in repo",
                                         "agenthandler-tasks": "off"})  # shipped, not linked here yet
        where = {s["name"]: s["where"] for s in knowledge.skills(self.project)}
        self.assertEqual(where["cc-skill"], "claude")
        skill = next(s for s in knowledge.skills(self.project) if s["name"] == "lib-skill")
        self.assertEqual(skill["description"], "Does lib-skill.")

        knowledge.load(self.project, skill)
        knowledge.load(self.project, skill)  # idempotent
        self.assertEqual(self.states()["lib-skill"], "loaded")
        for folder in knowledge.PROJECT_DIRS:
            self.assertTrue((self.project / folder / "lib-skill" / "SKILL.md").is_file())
        exclude = (self.project / ".git/info/exclude").read_text().splitlines()
        self.assertEqual(exclude, ["/.claude/skills/lib-skill", "/.agents/skills/lib-skill"])

        knowledge.offload(self.project, skill)
        self.assertEqual(self.states()["lib-skill"], "off")
        self.assertTrue((self.home / ".local/share/agenthandler/skills/lib-skill/SKILL.md").is_file())

    def test_finds_synced_builtin_and_enabled_plugin_skills(self):
        import json
        for rel in [".claude/skills/synced/org_x/docx", ".codex/skills/.system/imagegen",
                    "plugins/pt/1.0/skills/pt-audit", "plugins/off/1.0/skills/off-skill"]:
            base = self.home / ".claude" if rel.startswith("plugins") else self.home
            (base / rel).mkdir(parents=True)
            (base / rel / "SKILL.md").write_text("---\ndescription: x\n---\n")
        claude = self.home / ".claude"
        (claude / "plugins/installed_plugins.json").write_text(json.dumps({"plugins": {
            "pt@m": [{"installPath": str(claude / "plugins/pt/1.0")}],
            "off@m": [{"installPath": str(claude / "plugins/off/1.0")}]}}))
        (claude / "settings.json").write_text(json.dumps({"enabledPlugins": {"pt@m": True, "off@m": False}}))
        where = {s["name"]: s["where"] for s in knowledge.skills(self.project)}
        self.assertEqual(where["docx"], "claude · synced")
        self.assertEqual(where["imagegen"], "codex · built-in")
        self.assertEqual(where["pt-audit"], "claude · plugin pt")
        self.assertNotIn("off-skill", where)

    def test_offload_never_deletes_a_real_folder(self):
        repo_skill = next(s for s in knowledge.skills(self.project) if s["name"] == "repo-skill")
        knowledge.offload(self.project, repo_skill)
        self.assertTrue((self.project / ".claude/skills/repo-skill/SKILL.md").is_file())


if __name__ == "__main__":
    unittest.main()
