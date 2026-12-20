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
        states = self.states()
        self.assertEqual({k: v for k, v in states.items() if k in ("lib-skill", "cc-skill", "repo-skill")},
                         {"lib-skill": "off", "cc-skill": "global", "repo-skill": "in repo"})
        shipped = {m.parent.name for m in knowledge.BUILTIN.glob("*/SKILL.md")}  # not linked here yet
        self.assertIn("agenthandler-tasks", shipped)
        self.assertEqual({k: v for k, v in states.items() if k not in ("lib-skill", "cc-skill", "repo-skill")},
                         {name: "off" for name in shipped})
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

    def linked(self, name):
        return {f for f in knowledge.PROJECT_DIRS if (self.project / f / name).is_symlink()}

    def make(self, rel, base=None):
        folder = (base or self.home) / rel
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text("---\ndescription: x\n---\n")
        return folder

    def enable_plugin(self, name):
        import json
        plugin = self.home / ".claude/plugins/pt/1.0"
        self.make(f"skills/{name}", plugin)
        (self.home / ".claude/plugins/installed_plugins.json").write_text(
            json.dumps({"plugins": {"pt@m": [{"installPath": str(plugin)}]}}))
        (self.home / ".claude/settings.json").write_text(json.dumps({"enabledPlugins": {"pt@m": True}}))
        return plugin / "skills" / name

    def test_cli_owned_skills_go_only_where_that_cli_does_not_read_them(self):
        for rel in [".claude/skills/synced/org_x/docx", ".codex/skills/openai-x", ".codex/skills/.system/imagegen"]:
            self.make(rel)
        found = {s["name"]: s for s in knowledge.skills(self.project)}
        for name in ("imagegen", "openai-x", "docx"):
            knowledge.load(self.project, found[name], knowledge.folders_for(found[name]))
        self.assertEqual(self.linked("openai-x"), {".claude/skills"})  # Codex loads it itself
        self.assertEqual(self.linked("docx"), {".agents/skills"})  # Claude loads it itself
        self.assertEqual(self.linked("imagegen"), set())  # Codex-only tools: nowhere

    def test_skill_loaded_natively_by_both_clis_is_not_linked(self):
        self.make(".claude/skills/both")
        self.make(".codex/skills/both")
        entry = next(s for s in knowledge.skills(self.project) if s["name"] == "both")
        self.assertEqual(knowledge.folders_for(entry), ())

    def test_builtin_provided_by_an_enabled_plugin_is_not_linked_for_claude(self):
        name = "ponytail"
        self.assertTrue((knowledge.BUILTIN / name / "SKILL.md").is_file())
        self.enable_plugin(name)
        knowledge.load_builtins(self.project, lambda skill: False)
        self.assertEqual(self.linked(name), {".agents/skills"})
        self.assertEqual(self.linked("delegation-briefs"), set(knowledge.PROJECT_DIRS))

    def test_load_builtins_removes_links_the_rule_forbids_and_keeps_the_rest(self):
        plugin_skill = self.enable_plugin("ponytail")
        codex = self.make(".codex/skills/openai-x")
        system = self.make(".codex/skills/.system/imagegen")
        elsewhere = self.make("elsewhere/mine", self.project)
        claude, agents = (self.project / folder for folder in knowledge.PROJECT_DIRS)
        agents.mkdir(parents=True, exist_ok=True)
        (claude / "ponytail").symlink_to(knowledge.BUILTIN / "ponytail")  # B2: plugin got enabled later
        (claude / "plugin-copy").symlink_to(plugin_skill)  # plugin skill belongs to Claude already
        (agents / "openai-x").symlink_to(codex)
        (claude / "imagegen").symlink_to(system)
        (claude / "cc-skill").symlink_to(self.home / ".claude/skills/cc-skill")
        (claude / "foreign").symlink_to(elsewhere)  # not a skill source of ours
        (agents / "repo-dir").mkdir()  # a real folder
        (claude / "note.txt").write_text("x")  # a real file
        knowledge.load_builtins(self.project, lambda skill: False)
        self.assertFalse((claude / "ponytail").is_symlink())
        self.assertFalse((claude / "plugin-copy").is_symlink())
        self.assertFalse((agents / "openai-x").is_symlink())
        self.assertFalse((claude / "imagegen").is_symlink())
        self.assertFalse((claude / "cc-skill").is_symlink())
        self.assertTrue((claude / "foreign").is_symlink())
        self.assertTrue((agents / "repo-dir").is_dir())
        self.assertTrue((claude / "note.txt").is_file())
        self.assertTrue((claude / "repo-skill").is_dir())
        self.assertEqual(self.linked("ponytail"), {".agents/skills"})

    def test_describe_reads_block_scalar_descriptions(self):
        for marker, indent in [(">", "  "), ("|", "    ")]:
            folder = Path(tempfile.mkdtemp())
            (folder / "SKILL.md").write_text(
                f"---\nname: block\ndescription: {marker}\n{indent}First part of the\n{indent}description.\n\n"
                f"{indent}Second paragraph.\nother: x\n---\n")
            self.assertEqual(knowledge.describe(folder), "First part of the description. Second paragraph.")

    def test_exclude_writes_to_a_worktrees_own_exclude_file(self):
        import subprocess
        project = Path(tempfile.mkdtemp()) / "proj"
        project.mkdir()
        for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@example.com"],
                     ["config", "user.name", "T"], ["config", "commit.gpgsign", "false"]):
            subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True)
        (project / "a.txt").write_text("one\n")
        subprocess.run(["git", "-C", str(project), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(project), "commit", "-q", "-m", "start"], check=True, capture_output=True)
        worktree = project.parent / "proj-wt-fix"
        subprocess.run(["git", "-C", str(project), "worktree", "add", "-b", "ah/fix", str(worktree)],
                       check=True, capture_output=True)
        self.assertTrue((worktree / ".git").is_file())
        folder = worktree / ".claude/skills/foo"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text("---\ndescription: x\n---\n")
        knowledge.exclude(worktree, "/.claude/skills/foo")
        knowledge.exclude(worktree, "/.claude/skills/foo")  # written once
        location = subprocess.run(["git", "-C", str(worktree), "rev-parse", "--git-path", "info/exclude"],
                                  check=True, capture_output=True, text=True).stdout.strip()
        exclude = Path(location) if Path(location).is_absolute() else worktree / location
        lines = exclude.read_text().splitlines()
        self.assertEqual(lines.count("/.claude/skills/foo"), 1)
        status = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain"],
                                check=True, capture_output=True, text=True).stdout
        self.assertNotIn(".claude", status)
        self.assertEqual(status, "")

    def test_exclude_does_nothing_outside_a_repository_root(self):
        plain = Path(tempfile.mkdtemp())
        with mock.patch.object(knowledge.subprocess, "run") as run:
            knowledge.exclude(plain, "/.claude/skills/foo")
        run.assert_not_called()
        self.assertFalse((plain / ".git").exists())

    def test_exclude_in_a_subfolder_never_touches_the_parent_repository(self):
        import subprocess
        project = Path(tempfile.mkdtemp()) / "proj"
        project.mkdir()
        for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@example.com"],
                     ["config", "user.name", "T"], ["config", "commit.gpgsign", "false"]):
            subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True)
        exclude = project / ".git/info/exclude"
        before = exclude.read_text()
        subfolder = project / "packages/app"
        subfolder.mkdir(parents=True)
        knowledge.exclude(subfolder, "/.claude/skills/foo")
        self.assertEqual(exclude.read_text(), before)
        self.assertFalse((subfolder / ".git").exists())

    def test_offload_never_deletes_a_real_folder(self):
        repo_skill = next(s for s in knowledge.skills(self.project) if s["name"] == "repo-skill")
        knowledge.offload(self.project, repo_skill)
        self.assertTrue((self.project / ".claude/skills/repo-skill/SKILL.md").is_file())


if __name__ == "__main__":
    unittest.main()
