"""Worktree workers on a temp git repo: .venv/bin/python -m unittest agenthandler.test_worktrees"""

import json
import shutil
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from . import workspace as workspace_module
from .__main__ import AgentHandler, Confirm, MessageBox, agent_label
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

    def test_sidebar_star_marks_uncommitted_worktree_changes(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        self.workspace.add_workers(project, [("fix", "claude", "")])
        clean = agent_label(self.workspace, project, "fix").plain
        self.assertIn("⑂", clean)
        self.assertNotIn("*", clean)
        (path / "new.txt").write_text("dirty\n")
        self.workspace.dirty_cache.clear()
        self.assertIn("*⑂", agent_label(self.workspace, project, "fix").plain)

    def test_sidebar_arrow_marks_unmerged_worktree_commits(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        self.workspace.add_workers(project, [("fix", "claude", "")])
        (path / "a.txt").write_text("changed\n")
        git(path, "commit", "-qam", "branch work")
        self.workspace.dirty_cache.clear()
        self.assertIn("↑1⑂", agent_label(self.workspace, project, "fix").plain)
        self.workspace.merge(project, "fix")
        self.workspace.dirty_cache.clear()
        self.assertNotIn("↑", agent_label(self.workspace, project, "fix").plain)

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

    def test_leftover_worktrees_lists_only_closed_workers(self):
        project = repo()
        self.workspace.make_worktree(project, "fix")
        self.workspace.make_worktree(project, "other")
        self.workspace.add_workers(project, [("fix", "claude", ""), ("other", "claude", "")])
        self.assertEqual(self.workspace.leftover_worktrees(project), [])
        self.workspace.close_agent(project, "fix")
        self.assertEqual(self.workspace.leftover_worktrees(project), ["fix"])

    def test_discard_removes_worktree_branch_and_setting(self):
        project = repo()
        path = Path(self.workspace.make_worktree(project, "fix"))
        (path / "a.txt").write_text("committed\n")
        git(path, "commit", "-qam", "branch work")
        (path / "b.txt").write_text("uncommitted\n")
        self.assertIn("uncommitted", self.workspace.unmerged(project, "fix"))
        summary = self.workspace.discard_summary(project, "fix")
        self.assertIn("1 commit(s) not in HEAD", summary[0])
        self.workspace.discard_worktree(project, "fix", str(path), summary)
        self.assertFalse(path.exists())
        self.assertNotEqual(git(project, "rev-parse", "--verify", "--quiet", "refs/heads/ah/fix").returncode, 0)
        self.assertEqual(self.workspace.worktree(project, "fix"), "")

    def closed(self, project, name="fix"):
        path = self.workspace.make_worktree(project, name)
        self.workspace.add_workers(project, [(name, "claude", "")])
        self.workspace.close_agent(project, name)
        return path

    def test_worktree_removed_outside_the_app_drops_from_count_and_mark(self):
        project = repo()
        path = self.closed(project)
        self.workspace.make_worktree(project, "live")
        self.workspace.add_workers(project, [("live", "claude", "")])
        live = Path(self.workspace.worktree(project, "live"))
        shutil.rmtree(path)  # folder missing but branch ah/fix still exists: stays listed
        self.assertEqual(self.workspace.leftover_worktrees(project), ["fix"])
        git(project, "worktree", "prune")
        git(project, "branch", "-D", "ah/fix")
        self.assertEqual(self.workspace.leftover_worktrees(project), [])
        self.assertTrue(self.workspace.has_worktree(project, "live"))
        git(project, "worktree", "remove", "--force", str(live))
        self.assertTrue(self.workspace.has_worktree(project, "live"))  # cached for 5 s
        self.workspace.gone_cache.clear()
        self.assertTrue(self.workspace.has_worktree(project, "live"))  # branch still there
        git(project, "branch", "-D", "ah/live")
        self.workspace.gone_cache.clear()
        self.assertFalse(self.workspace.has_worktree(project, "live"))
        self.assertEqual(self.workspace.worktree(project, "fix"), path)  # settings untouched

    def test_discard_refuses_shared_path_reopened_or_queued(self):
        project, other = repo(), repo()
        path = self.closed(project)
        summary = self.workspace.discard_summary(project, "fix")
        self.workspace.save_setting(other, "worktree:twin", path)
        with self.assertRaisesRegex(ValueError, "same worktree"):
            self.workspace.discard_worktree(project, "fix", path, summary)
        self.workspace.db.execute("DELETE FROM settings WHERE name='worktree:twin'")
        self.workspace.pending[project, "fix"].append("x")
        with self.assertRaisesRegex(ValueError, "queued"):
            self.workspace.discard_worktree(project, "fix", path, summary)
        self.workspace.pending[project, "fix"].clear()
        with mock.patch.object(self.workspace, "agents", return_value=["fix"]):  # the name is open again
            with self.assertRaisesRegex(ValueError, "leftover"):
                self.workspace.discard_worktree(project, "fix", path, summary)
        self.assertTrue(Path(path).is_dir())

    def test_discard_refuses_when_contents_changed_after_summary(self):
        project = repo()
        path = self.closed(project)
        summary = self.workspace.discard_summary(project, "fix")
        (Path(path) / "late.txt").write_text("new\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.workspace.discard_worktree(project, "fix", path, summary)
        self.assertTrue((Path(path) / "late.txt").is_file())

    def test_summary_ignores_skill_links_and_pycache_but_reports_real_ignored_files(self):
        project = repo()
        (project / ".gitignore").write_text("__pycache__/\n.claude/settings.local.json\n")
        git(project, "add", "-A")
        git(project, "commit", "-q", "-m", "ignore build files")
        path = Path(self.closed(project))
        self.assertTrue((path / ".claude/skills/delegation-briefs/SKILL.md").is_file())
        (path / "__pycache__").mkdir()
        (path / "__pycache__/x.pyc").write_bytes(b"\0")
        self.assertEqual(self.workspace.discard_summary(project, "fix")[0], "nothing unmerged")
        (path / ".claude/settings.local.json").write_text("{}\n")
        self.assertIn(".claude/settings.local.json", self.workspace.discard_summary(project, "fix")[0])

    def test_summary_lists_ignored_files_and_refuses_other_head(self):
        project = repo()
        path = Path(self.closed(project))
        (path / ".gitignore").write_text("secret.env\n")
        (path / "secret.env").write_text("keep me\n")
        self.assertIn("secret.env", self.workspace.discard_summary(project, "fix")[0])
        git(path, "checkout", "-q", "--detach")
        with self.assertRaisesRegex(ValueError, "HEAD"):
            self.workspace.discard_summary(project, "fix")

    def test_failed_branch_delete_keeps_setting(self):
        project = repo()
        path = self.closed(project)
        summary = self.workspace.discard_summary(project, "fix")
        fake = subprocess.CompletedProcess([], 1, "", "boom")
        real = workspace_module.git
        with mock.patch.object(workspace_module, "git",
                                        lambda cwd, *a: fake if a[:2] == ("branch", "-D") else real(cwd, *a)):
            with self.assertRaisesRegex(ValueError, "branch -D failed"):
                self.workspace.discard_worktree(project, "fix", path, summary)
        self.assertEqual(self.workspace.worktree(project, "fix"), path)

    def test_missing_folder_stays_listed_and_cleanable(self):
        project = repo()
        path = self.closed(project)
        shutil.rmtree(path)
        self.assertEqual(self.workspace.leftover_worktrees(project), ["fix"])
        summary = self.workspace.discard_summary(project, "fix")
        self.assertIn("folder already removed", summary[0])
        self.workspace.discard_worktree(project, "fix", path, summary)
        self.assertEqual(self.workspace.worktree(project, "fix"), "")
        self.assertNotEqual(git(project, "rev-parse", "--verify", "--quiet", "refs/heads/ah/fix").returncode, 0)

    def test_discard_detects_edit_of_already_listed_file(self):
        project = repo()
        path = Path(self.closed(project))
        (path / ".gitignore").write_text("secret.env\n")
        (path / "secret.env").write_text("v1\n")
        summary = self.workspace.discard_summary(project, "fix")
        (path / "secret.env").write_text("v2\n")  # same status line, different content
        self.assertEqual(self.workspace.discard_summary(project, "fix")[0], summary[0])
        with self.assertRaisesRegex(ValueError, "changed"):
            self.workspace.discard_worktree(project, "fix", str(path), summary)
        self.assertEqual((path / "secret.env").read_text(), "v2\n")

    def test_discard_of_missing_folder_keeps_other_missing_worktree_records(self):
        project = repo()
        path = self.closed(project)
        other = Path(self.workspace.make_worktree(project, "other"))
        shutil.rmtree(other)
        shutil.rmtree(path)
        self.workspace.discard_worktree(project, "fix", path, self.workspace.discard_summary(project, "fix"))
        self.assertTrue((project / ".git" / "worktrees" / other.name).is_dir())

    def test_discard_refuses_symlink_alias_of_shared_path(self):
        project, other = repo(), repo()
        path = self.closed(project)
        alias = Path(tempfile.mkdtemp()) / "alias"
        alias.symlink_to(path)
        self.workspace.save_setting(other, "worktree:twin", str(alias))
        with self.assertRaisesRegex(ValueError, "same worktree"):
            self.workspace.discard_worktree(project, "fix", path, self.workspace.discard_summary(project, "fix"))
        self.assertTrue(Path(path).is_dir())

    def test_discard_refuses_after_losing_state_db_ownership(self):
        project = repo()
        path = self.closed(project)
        summary = self.workspace.discard_summary(project, "fix")
        self.workspace.db.execute("UPDATE owner SET token='newer-instance' WHERE id=1")
        with self.assertRaisesRegex(ValueError, "owns"):
            self.workspace.discard_worktree(project, "fix", path, summary)
        self.assertTrue(Path(path).is_dir())
        self.assertEqual(self.workspace.worktree(project, "fix"), path)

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


class CleanupRemovesLeftovers(unittest.IsolatedAsyncioTestCase):
    async def clean(self, app, pilot):
        field = app.query_one("#message", MessageBox)
        field.focus()
        field.value = "/clean stopped-agents"
        await pilot.press("enter")
        await settle(app, pilot, lambda: isinstance(app.screen, Confirm))

    async def test_n_changes_nothing_and_y_closes_and_deletes(self):
        project = repo()
        workspace = Workspace(":memory:", demo=True)
        try:
            path = Path(workspace.make_worktree(project, "fix"))
            (path / "b.txt").write_text("lost\n")
            old = Path(workspace.make_worktree(project, "old"))
            workspace.add_workers(project, [("fix", "claude", ""), ("old", "claude", "")])
            workspace.add(project, "fix", "Fix", "finished")
            workspace.close_agent(project, "old")
            task = workspace.add_task(project, "Done task")
            workspace.update_task(project, task, status="done")
            app = AgentHandler(workspace, [project])
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.3)
                await self.clean(app, pilot)
                self.assertIn(str(path), app.screen.details)
                self.assertIn("b.txt", app.screen.details)
                self.assertIn("close fix", app.screen.details)
                self.assertIn(str(old), app.screen.details)
                await pilot.press("n")
                await settle(app, pilot, lambda: not isinstance(app.screen, Confirm))
                self.assertIn("fix", workspace.agents(project))
                self.assertIsNotNone(workspace.task(project, task))
                self.assertTrue(path.is_dir() and old.is_dir())
                self.assertEqual(workspace.worktree(project, "fix"), str(path))
                self.assertEqual(git(project, "rev-parse", "--verify", "--quiet", "refs/heads/ah/fix").returncode, 0)

                await self.clean(app, pilot)
                await pilot.press("y")
                await settle(app, pilot, lambda: not path.exists())
                self.assertFalse(path.exists() or old.exists())
                self.assertNotIn("fix", workspace.agents(project))
                self.assertIsNone(workspace.task(project, task))
                self.assertEqual((workspace.worktree(project, "fix"), workspace.worktree(project, "old")), ("", ""))
                self.assertNotEqual(git(project, "rev-parse", "--verify", "--quiet", "refs/heads/ah/fix").returncode, 0)
        finally:
            workspace.close()

    async def test_stopped_worker_with_gone_worktree_closes_without_popup(self):
        project = repo()
        workspace = Workspace(":memory:", demo=True)
        try:
            missing = project.parent / "proj-wt-gone"
            workspace.save_setting(project, "worktree:gone", str(missing))
            workspace.add_workers(project, [("gone", "claude", "")])
            workspace.add(project, "gone", "Gone", "finished")
            app = AgentHandler(workspace, [project])
            notified = []
            app.notify = lambda message, **kwargs: notified.append(str(message))
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.3)
                field = app.query_one("#message", MessageBox)
                field.focus()
                field.value = "/clean stopped-agents"
                await pilot.press("enter")
                await settle(app, pilot, lambda: "gone" not in workspace.agents(project))
                self.assertNotIsInstance(app.screen, Confirm)
                self.assertNotIn("gone", workspace.agents(project))
                self.assertTrue(any("closed 1 worker(s)" in message for message in notified), notified)
                self.assertFalse(any("worktree" in message.lower() for message in notified), notified)
        finally:
            workspace.close()

    async def test_worker_with_unsafe_worktree_stays_open(self):
        project = repo()
        workspace = Workspace(":memory:", demo=True)
        try:
            path = Path(workspace.make_worktree(project, "fix"))
            git(path, "checkout", "-q", "--detach")  # discard_summary refuses a detached HEAD
            workspace.add_workers(project, [("fix", "claude", "")])
            workspace.add(project, "fix", "Fix", "finished")
            app = AgentHandler(workspace, [project])
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.3)
                await self.clean(app, pilot)
                self.assertIn("fix stays open", app.screen.details)
                await pilot.press("y")
                await settle(app, pilot, lambda: not isinstance(app.screen, Confirm))
                self.assertIn("fix", workspace.agents(project))
                self.assertTrue(path.is_dir())
        finally:
            workspace.close()

    async def test_worktree_mark_is_visible_in_narrow_and_wide_sidebar(self):
        project = repo()
        workspace = Workspace(":memory:", demo=True)
        try:
            workspace.make_worktree(project, "gone")
            workspace.make_worktree(project, "live")
            workspace.add_workers(project, [("gone", "claude", ""), ("live", "claude", "")])
            workspace.close_agent(project, "gone")
            for width in (80, 120):
                app = AgentHandler(workspace, [project])
                async with app.run_test(size=(width, 30)) as pilot:
                    await pilot.pause(0.5)
                    svg = app.export_screenshot()
                    self.assertIn("⑂1", svg, width)  # leftover count on the coordinator row
                    self.assertIn("⑂", svg.replace("⑂1", ""), width)  # the live worker's own mark
        finally:
            workspace.close()


class ConfirmFits(unittest.IsolatedAsyncioTestCase):
    async def test_long_details_scroll_and_keep_question_visible(self):
        app = AgentHandler(Workspace(":memory:", demo=True), [repo()])
        async with app.run_test(size=(80, 24)) as pilot:
            app.ask("Delete? (y/n)", lambda: None, "\n".join(f"- w{i}: /very/long/path/{'x' * 90}" for i in range(9)))
            await pilot.pause(0.3)
            box = app.screen.query_one("#box")
            self.assertLessEqual(box.region.bottom, 24)
            self.assertTrue(app.screen.query_one("Footer").region.height)
            self.assertGreater(app.screen.query_one("#details").virtual_size.height,
                               app.screen.query_one("#details").size.height)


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
