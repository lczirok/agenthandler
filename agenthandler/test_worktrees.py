"""Worktree workers on a temp git repo: .venv/bin/python -m unittest agenthandler.test_worktrees"""

import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from . import workspace as workspace_module
from .__main__ import AgentHandler, Confirm, MessageBox
from .test_app import settle
from .workspace import Workspace, git


def repo():
    project = Path(tempfile.mkdtemp()) / "proj"
    project.mkdir()
    for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@example.com"],
                 ["config", "user.name", "T"], ["config", "commit.gpgsign", "false"]):
        git(project, *args)
    (project / "a.txt").write_text("one\n")
    git(project, "add", "-A")
    git(project, "commit", "-q", "-m", "start")
    return project


def delegation(*items):
    return "```delegate\n" + json.dumps(list(items)) + "\n```"


def wait(workspace):
    for _ in range(200):
        workspace.update()
        if not workspace.active:
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


class WorktreeTest(unittest.TestCase):
    def setUp(self):
        self.workspace = Workspace(":memory:", demo=True)
        self.addCleanup(self.workspace.close)

    def delegate_isolated(self, project, name="fix", **options):
        cwds = []
        real = subprocess.Popen

        def popen(*args, **kwargs):
            if args[0][0] != "git":
                cwds.append(kwargs["cwd"])
            return real(*args, **kwargs)
        with mock.patch.object(workspace_module.subprocess, "Popen", popen):
            self.workspace.delegate(project, delegation(
                {"worker": name, "provider": "claude", "task": "Edit a.txt", "isolation": "worktree", **options}))
            wait(self.workspace)
        return cwds

    def test_isolated_worker_runs_in_its_own_worktree_and_reports_the_branch(self):
        project = repo()
        cwds = self.delegate_isolated(project)
        path = project.parent / "proj-wt-fix"
        self.assertEqual(cwds, [str(path)])
        self.assertEqual(git(path, "branch", "--show-current").stdout.strip(), "ah/fix")
        report = self.workspace.history(project, "coordinator")[-1]
        self.assertEqual(report[0], "Worker fix")
        self.assertIn("branch ah/fix", report[1])
        self.assertIn("/merge fix", report[1])
        self.assertEqual(self.delegate_isolated(project), [str(path)])  # reused on the next task

    def test_worktree_gets_the_builtin_skills_without_dirtying_it(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        self.assertTrue((path / ".claude/skills/delegation-briefs/SKILL.md").is_file())  # ponytail is skipped when the plugin is on
        self.assertTrue((path / ".agents/skills/systematic-debugging/SKILL.md").is_file())
        self.assertEqual(git(path, "status", "--porcelain").stdout, "")

    def test_auto_selects_one_direct_repo_even_for_a_second_worker(self):
        source = repo()
        project = source.parent
        (project / "docs").mkdir()
        (project / "external").symlink_to(repo())
        for name in ("fix", "docs"):
            path = project / f"proj-wt-{name}"
            self.assertEqual(self.delegate_isolated(project, name), [str(path)])
            self.assertEqual(git(path, "branch", "--show-current").stdout.strip(), f"ah/{name}")

    def test_ambiguous_repos_then_explicit_selection_merge_and_removal(self):
        source = repo()
        project = source.parent
        other = repo().rename(project / "other")
        self.assertEqual(self.delegate_isolated(project), [])
        error = self.workspace.history(project, "coordinator")[-1][1]
        for word in ('"repo"', "other", "proj"):
            self.assertIn(word, error)
        path = project / "proj-wt-fix"
        self.assertEqual(self.delegate_isolated(project, repo="proj"), [str(path)])
        self.assertEqual(self.delegate_isolated(project), [str(path)])
        self.assertEqual(self.delegate_isolated(project, repo="other"), [])
        (path / "a.txt").write_text("changed")
        self.workspace.commit_worktree(path, "fix")
        self.assertIn("1 unmerged", self.workspace.unmerged(project, "fix"))
        self.assertIn("1 commit(s)", self.workspace.worktree_report(project, "fix"))
        self.workspace.merge(project, "fix")
        self.assertEqual((source / "a.txt").read_text(), "changed")
        self.assertEqual((other / "a.txt").read_text(), "one\n")
        self.workspace.remove_worktree(project, "fix")
        self.assertFalse(path.exists())

    def test_plain_worker_keeps_nested_repo_on_follow_up_and_rename(self):
        source = repo()
        project = source.parent
        (project / "services").mkdir()
        source = source.rename(project / "services" / "api")
        self.assertEqual(self.delegate_isolated(project), [])
        with mock.patch.object(self.workspace.pool, "submit") as submit:
            self.workspace.delegate(project, delegation(
                {"worker": "api", "provider": "claude", "task": "x", "repo": "services/api"}))
            self.assertEqual(Path(submit.call_args.args[-1]), source)
            self.workspace.active.clear()
            self.workspace.rename(project, "api", "server")
            self.workspace.delegate(project, delegation({"worker": "server", "task": "y"}))
            self.assertEqual(submit.call_count, 2)
            self.assertEqual(Path(submit.call_args.args[-1]), source)
            self.workspace.active.clear()

    def test_reopened_workspace_reuses_repo_and_rejects_replaced_symlink(self):
        source = repo()
        project = source.parent
        database = project / "state.db"
        first = Workspace(database, demo=True)
        try:
            path = Path(first.make_worktree(project, "fix"))
        finally:
            first.close()
        repo().rename(project / "second")
        reopened = Workspace(database, demo=True)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.make_worktree(project, "fix"), str(path))
        (path / "a.txt").write_text("merged")
        reopened.merge(project, "fix")
        self.assertEqual((source / "a.txt").read_text(), "merged")
        source.rename(project / "moved")
        source.symlink_to(repo())
        with self.assertRaisesRegex(ValueError, "inside the project"):
            reopened.merge(project, "fix")

    def test_invalid_repo_does_not_start_or_bind_worker(self):
        outside = repo()
        project = outside.parent / "container"
        project.mkdir()
        (project / "escape").symlink_to(outside)
        (project / "plain").mkdir()
        inside = repo().rename(project / "inside")
        (inside / "subdir").mkdir()
        for value in ("../proj", "escape", str(inside), "plain", "missing", "inside/subdir", "", None, 3):
            with self.subTest(repo=value):
                self.assertEqual(self.delegate_isolated(project, repo=value), [])
                self.assertNotIn("fix", self.workspace.agents(project))
                self.assertFalse(self.workspace.setting(project, "repo:fix"))

    def test_one_reply_with_tasks_and_an_isolated_delegation(self):
        project = repo()
        reply = ("On it.\n```tasks\n" + json.dumps([{"add": "Edit a.txt"}]) + "\n```\n"
                 + delegation({"worker": "fix", "provider": "claude", "task": "Edit a.txt", "isolation": "worktree"}))
        key = project, "coordinator"
        self.workspace.active[key] = (str(project), "coordinator", "demo", "")
        self.workspace.live[key].append(("text", reply))
        self.workspace.finish(project, "coordinator")
        self.assertEqual([task[2] for task in self.workspace.tasks(project, include_done=False)], ["Edit a.txt"])
        self.assertTrue(self.workspace.worktree(project, "fix"))
        wait(self.workspace)
        self.assertIn("branch ah/fix", self.workspace.history(project, "coordinator")[-1][1])

    def test_non_git_project_errors_and_starts_nothing(self):
        project = Path(tempfile.mkdtemp())
        self.workspace.delegate(project, delegation(
            {"worker": "fix", "provider": "claude", "task": "x", "isolation": "worktree"},
            {"worker": "plain", "provider": "claude", "task": "y"}))
        author, body = self.workspace.history(project, "coordinator")[0]
        self.assertEqual(author, "Error")
        self.assertIn("fix not started", body)
        self.assertNotIn("fix", self.workspace.agents(project))
        self.assertIn("plain", self.workspace.agents(project))  # the other worker still runs
        wait(self.workspace)

    def test_merge_commits_leftovers_and_merges(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        (path / "b.txt").write_text("new\n")
        self.assertEqual(self.workspace.unmerged(project, "fix"), "uncommitted changes")
        self.assertIn("Merged ah/fix", self.workspace.merge(project, "fix"))
        self.assertEqual((project / "b.txt").read_text(), "new\n")
        self.assertIn("Work from fix", git(project, "log", "--oneline", "-3").stdout)
        self.assertEqual(self.workspace.unmerged(project, "fix"), "")

    def test_conflict_aborts_and_lists_files(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        (path / "a.txt").write_text("theirs\n")
        (project / "a.txt").write_text("ours\n")
        git(project, "commit", "-qam", "ours")
        with self.assertRaisesRegex(ValueError, "conflicts in a.txt; merge aborted"):
            self.workspace.merge(project, "fix")
        self.assertNotEqual(git(project, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode, 0)
        self.assertEqual(git(project, "status", "--porcelain").stdout, "")
        self.assertEqual((project / "a.txt").read_text(), "ours\n")

    def test_remove_refuses_unmerged_work_unless_confirmed(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        (path / "b.txt").write_text("new\n")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            self.workspace.remove_worktree(project, "fix")
        self.workspace.remove_worktree(project, "fix", confirmed=True)
        self.assertFalse(path.exists())
        self.assertIn("b.txt", git(project, "show", "--stat", "ah/fix").stdout)  # work kept on the branch
        # A later isolated task picks the kept branch back up.
        self.assertTrue((Path(self.workspace.make_worktree(project, "fix")) / "b.txt").is_file())


class CloseOffersRemoval(unittest.IsolatedAsyncioTestCase):
    async def test_close_asks_to_remove_the_worktree(self):
        project = repo()
        workspace = Workspace(":memory:", demo=True)
        path = Path(workspace.make_worktree(project, "fix"))
        workspace.add_workers(project, [("fix", "claude", "")])
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                self.assertIn("⑂", str(app.nodes[project, "fix"].label))
                field = app.query_one("#message", MessageBox)
                field.value = "/close fix"
                await pilot.press("enter")
                await settle(app, pilot, lambda: isinstance(app.screen, Confirm))
                self.assertIn(str(path), app.screen.question)
                await pilot.press("y")
                await settle(app, pilot, lambda: not path.exists())
                self.assertEqual(workspace.worktree(project, "fix"), "")
        finally:
            workspace.close()


if __name__ == "__main__":
    unittest.main()
