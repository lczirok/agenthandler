"""Demo-mode walk through the UI: .venv/bin/python -m unittest agenthandler.test_app"""

import asyncio
from concurrent.futures import Future
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from textual.widgets import Input, Markdown, Tree

from . import commands
from .__main__ import AgentHandler, Chat, Confirm, ContextMenu, FolderPicker, MessageBox, ProjectPicker, ProjectScreen, Settings
from .workspace import Workspace


async def settle(app, pilot, done):
    for _ in range(100):
        await pilot.pause(0.1)
        if done():
            return
    raise AssertionError("timed out")


class DemoFlow(unittest.IsolatedAsyncioTestCase):
    async def test_long_chat_paging_switching_and_retention(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        for _ in range(120):
            workspace.add(project, "coordinator", "You", "Repeated message")
        workspace.add(project, "review", "You", "Review request")
        app = AgentHandler(workspace, [project])

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.chats[project, "coordinator"]
            original = list(chat.query(Markdown))
            self.assertEqual(len(original), Chat.TAIL)
            self.assertEqual(chat.scroll_y, chat.max_scroll_y)

            chat.scroll_home(animate=False)
            await pilot.pause()
            await pilot.press("pageup")
            await pilot.pause()
            self.assertEqual(len(chat.query(Markdown)), Chat.TAIL * 2)
            self.assertEqual(chat.hidden, 80)
            await pilot.click(chat.earlier)
            self.assertEqual(len(chat.query(Markdown)), Chat.TAIL * 3)

            chat.scroll_to(y=12, animate=False, immediate=True)
            await pilot.pause()
            tree = app.query_one(Tree)
            await pilot.click(tree, offset=(6, app.nodes[project, "review"].line - tree.scroll_offset.y))
            self.assertEqual(app.role, "review")
            await pilot.press("shift+tab")
            self.assertIs(app.chats[project, "coordinator"], chat)
            self.assertEqual(chat.scroll_y, 12)

            workspace.add(project, "coordinator", "You", "Repeated message")
            app.tick()
            await pilot.pause()
            self.assertEqual(chat.hidden, 59)
            self.assertIs(list(chat.query(Markdown))[-2], original[-1])
            self.assertEqual(chat.scroll_y, 12)

            chat.scroll_end(animate=False)
            await settle(app, pilot, lambda: chat.scroll_y == chat.max_scroll_y)
            workspace.add(project, "coordinator", "You", "Latest message")
            app.tick()
            await settle(app, pilot, lambda: chat.scroll_y == chat.max_scroll_y)
            self.assertEqual(chat.scroll_y, chat.max_scroll_y)
            self.assertEqual(chat.query(Markdown).last()._markdown, "Latest message")

            while chat.hidden:
                chat.show_earlier()
            await pilot.pause()
            chat.scroll_to(y=20, animate=False, immediate=True)
            await pilot.pause()
            first, second, *_ = chat.query(Markdown)
            second_y = second.region.y
            workspace.add(project, "coordinator", "You", "One more message")
            app.tick()
            await settle(app, pilot, lambda: first not in chat.children and second.region.y == second_y)
            self.assertEqual(len(chat.query(Markdown)), 120)
            self.assertIs(chat.query(Markdown).first(), second)
            self.assertNotIn(first, chat.children)
            self.assertEqual(second.region.y, second_y)

    async def test_delegate_follow_up_and_settings(self):
        project, home = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {"HOME": str(home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                # Long prompts wrap and grow the box; Shift+Enter adds a line instead of sending.
                box = app.query_one("#message", MessageBox)
                box.value = "word " * 60
                await pilot.press("shift+enter")
                await pilot.pause(0.1)
                self.assertTrue(box.value.endswith("\n"))
                self.assertGreater(box.size.height, 3)
                app.query_one("#message", MessageBox).value = "demo delegate 3"
                await pilot.press("enter")
                await settle(app, pilot, lambda: len(workspace.agents(project)) == 4 and not workspace.active)
                labels = [str(node.label) for node in app.nodes.values()]
                self.assertTrue(any("review-1" in label and "claude" in label for label in labels), labels)

                await pilot.press("tab")
                self.assertEqual(app.role, "review-1")
                # A message sent mid-turn waits; the working line says so and shows the elapsed time.
                # Freeze update() so the first turn cannot finish while the second message is sent.
                with mock.patch.object(workspace, "update"):
                    app.query_one("#message", MessageBox).value = "also check tests"
                    await pilot.press("enter")
                    app.query_one("#message", MessageBox).value = "and the docs"
                    await pilot.press("enter")
                    await pilot.pause(0.3)
                    working = str(app.query_one("#working").render())
                    self.assertIn("1 queued", working)
                    self.assertRegex(working, r"working \d+m \d\ds")
                await settle(app, pilot, lambda: not workspace.active)
                reports = [body for author, body in workspace.history(project, "coordinator")
                           if author == "Worker review-1"]
                self.assertTrue(any("also check tests" in report for report in reports), reports)
                self.assertIn("and the docs", reports[-1])  # the queued message ran after

                # Replies render as Markdown; new messages are appended, not re-rendered.
                chat = app.chats[project, "review-1"]
                self.assertTrue(chat.query(Markdown))
                first = chat.query(Markdown).first()
                workspace.add(project, "review-1", "Review-1", "## Notes\n\n- **one**\n- [docs](https://example.com)")
                await pilot.pause(0.4)
                self.assertIs(chat.query(Markdown).first(), first)
                self.assertEqual(chat.query(Markdown).last()._markdown.split("\n")[0], "## Notes")

                # Drag-select chat text, then Ctrl+C copies it.
                copied = []
                app.copy_to_clipboard = copied.append
                await pilot.mouse_down(chat, offset=(1, 1))
                await pilot.hover(chat, offset=(40, 3))
                await pilot.mouse_up(chat, offset=(40, 3))
                await pilot.press("ctrl+c")
                self.assertTrue(copied and copied[0].strip(), copied)

                await pilot.press("shift+tab")
                self.assertEqual(app.role, "coordinator")
                app.save_screenshot("demo.svg", str(project))
                await pilot.press("f3")
                self.assertIsInstance(app.screen, Settings)
                await pilot.press("escape")

                (project / "AGENTS.md").write_text("# Rules\nUse tabs.")
                skill = home / ".local/share/agenthandler/skills/demo-skill"
                skill.mkdir(parents=True)
                (skill / "SKILL.md").write_text("---\ndescription: Demo skill.\n---\n")
                await pilot.press("f4")
                self.assertIsInstance(app.screen, ProjectScreen)
                await pilot.pause(0.2)
                await pilot.press("space")
                await pilot.pause(0.2)
                self.assertTrue((project / ".agents/skills/demo-skill").is_symlink())
                screen = app.screen
                self.assertIn("demo-skill/SKILL.md", str(screen.query_one("#skill-path").render()))

                outside = home / "elsewhere/packs/review-kit"
                outside.mkdir(parents=True)
                (outside / "SKILL.md").write_text("---\ndescription: Review kit.\n---\n# Review kit\n")
                await pilot.press("a")
                self.assertIsInstance(app.screen, FolderPicker)
                app.screen.query_one("#path", Input).value = str(home / "elsewhere")
                app.screen.query_one("#path", Input).focus()
                await pilot.press("enter")
                await settle(app, pilot, lambda: (project / ".claude/skills/review-kit").is_symlink())
                await pilot.pause(0.2)
                await pilot.press("slash")
                for key in "review":
                    await pilot.press(key)
                await pilot.pause(0.2)
                self.assertEqual([skill["name"] for skill in screen.listed], ["review-kit"])
                await pilot.press("enter")  # back to the list
                app.save_screenshot("project.svg", str(project))
                await pilot.press("escape")
                await pilot.pause(0.2)
                sidebar = str(app.query_one("#knowledge").render())
                self.assertIn("demo-skill", sidebar)
                self.assertIn("AGENTS.md", sidebar)
                app.save_screenshot("main.svg", str(project))
        finally:
            workspace.close()
        print("screenshot:", project / "demo.svg")


    async def test_slash_commands(self):
        project, home = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {"HOME": str(home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        source = home / "downloads/pkg/skills/lint-rules"
        source.mkdir(parents=True)
        (source / "SKILL.md").write_text("---\ndescription: Lint rules.\n---\n")
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def command(text):
                    field.value = text
                    await pilot.press("enter")
                    await pilot.pause(0.3)

                field.value = "/"
                await pilot.pause(0.1)
                self.assertTrue(app.query_one("#hints").display)
                self.assertEqual(len(app.completions), len(commands.COMMANDS))
                field.value = "/mo"
                await pilot.pause(0.1)
                await pilot.press("tab")
                self.assertEqual(field.value, "/model ")
                field.value = "/skill l"
                await pilot.pause(0.1)
                await pilot.press("tab")
                self.assertEqual(field.value, "/skill load ")
                app.save_screenshot("hints.svg", str(project))

                # Arrow + Enter picks from the list; Enter runs once nothing more is needed.
                field.value = "/provider"
                await pilot.pause(0.1)
                await pilot.press("down", "enter")
                self.assertEqual(field.value, "/provider claude ")  # list order: codex, claude, opencode
                await pilot.pause(0.1)
                await pilot.press("enter")  # "default" is highlighted and completes the command
                await pilot.pause(0.3)
                self.assertEqual(field.value, "")
                self.assertEqual(workspace.route(project, "coordinator"), ("claude", ""))
                field.value = "/skill"
                await pilot.pause(0.1)
                await pilot.press("down", "down", "down", "enter")  # /skills, load, off, add
                self.assertEqual(field.value, "/skill add ")  # needs a path, so it waits

                await command("/provider claude sonnet")
                self.assertEqual(workspace.route(project, "coordinator"), ("claude", "sonnet"))
                await command("/model default")
                self.assertEqual(workspace.route(project, "coordinator"), ("claude", ""))
                known = Future()
                known.set_result(["haiku"])
                workspace.models["claude"] = known
                for bad in ("/model nope", "/provider claude nope", "/new x claude nope"):
                    await command(bad)
                    self.assertEqual(field.value, bad)  # refused, kept to fix
                self.assertEqual(workspace.route(project, "coordinator"), ("claude", ""))
                self.assertNotIn("x", workspace.agents(project))
                del workspace.models["claude"]
                field.value = ""
                await command("/default opencode deepseek/deepseek-flash")
                self.assertEqual(workspace.setting(project, "model:opencode"), "deepseek/deepseek-flash")

                # Global coder route: sets where implementation work goes.
                known = Future()
                known.set_result(["deepseek/deepseek-v4-pro"])
                workspace.models["opencode"] = known
                await command("/coder opencode nope")
                self.assertEqual(field.value, "/coder opencode nope")  # refused, kept to fix
                self.assertEqual(workspace.setting("", "coder"), "")
                await command("/coder opencode deepseek/deepseek-v4-pro")
                self.assertEqual(workspace.setting("", "coder"), "opencode deepseek/deepseek-v4-pro")
                prompt = workspace.prompt(project, "coordinator", "You", "x", False)
                self.assertIn("Coding route:", prompt)
                await command("/coder off")
                self.assertEqual(workspace.setting("", "coder"), "")
                self.assertNotIn("Coding route:", workspace.prompt(project, "coordinator", "You", "x", False))

                await command(f"/skill add {home / 'downloads/pkg'}")
                await settle(app, pilot, lambda: (project / ".claude/skills/lint-rules").is_symlink())
                field.value = "/skill off l"
                await pilot.pause(0.1)
                await pilot.press("tab")
                self.assertEqual(field.value, "/skill off lint-rules ")
                await pilot.press("enter")
                await pilot.pause(0.3)
                self.assertFalse((project / ".claude/skills/lint-rules").exists())

                await command("/permissions read")
                self.assertEqual(workspace.setting(project, "permissions"), "read")
                await command("/permissions project")
                self.assertEqual(workspace.setting(project, "permissions"), "project")
                await command("/permissions everything")
                self.assertEqual(field.value, "/permissions everything")  # rejected, kept to fix

                await command("/remember API v2 is frozen")
                self.assertIn("API v2 is frozen", (project / "PROJECT_MEMORY.md").read_text())

                await command("/nope")
                self.assertEqual(field.value, "/nope")  # kept so it can be fixed

                await command("/new reviewer codex gpt-x")
                self.assertEqual(app.role, "reviewer")
                self.assertEqual(workspace.route(project, "reviewer"), ("codex", "gpt-x"))
                await command("/new reviewer")
                self.assertEqual(field.value, "/new reviewer")  # duplicate, kept to fix
                await command("/new Bad_Name")
                self.assertEqual(field.value, "/new Bad_Name")
                await command("/new coordinator")
                self.assertEqual(field.value, "/new coordinator")
                await pilot.press("f5")
                self.assertEqual(field.value, "/new ")
                await command("hi reviewer")
                await settle(app, pilot, lambda: not workspace.active)
                self.assertIn("hi reviewer", workspace.prompt(project, "reviewer", "You", "x", False))
                app.select(project, "coordinator")

                # After a switch the new session gets the earlier transcript.
                await command("hello there")
                await settle(app, pilot, lambda: not workspace.active)
                await command("/provider codex")
                prompt = workspace.prompt(project, "coordinator", "You", "next", False)
                self.assertIn("hello there", prompt)
        finally:
            workspace.close()


    async def test_close_and_menu(self):
        first, second = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [first])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def command(text):
                    field.value = text
                    await pilot.press("enter")
                    await pilot.pause(0.3)

                await command("/new helper")
                await command("hello helper")
                await settle(app, pilot, lambda: not workspace.active)
                await command("/close")
                self.assertEqual((app.role, workspace.agents(first)), ("coordinator", ["coordinator"]))
                self.assertNotIn((first, "helper"), app.nodes)
                self.assertTrue(workspace.history(first, "helper"))  # chat kept
                await command("/close")
                self.assertEqual(field.value, "/close")  # coordinator cannot be closed

                # Right click: line 0 is the project, line 1 its coordinator.
                await command("/new again")
                await pilot.click("#agents", offset=(5, 0), button=3)
                await pilot.pause(0.2)
                self.assertIsInstance(app.screen, ContextMenu)
                self.assertEqual((app.project, app.role), (first, "coordinator"))
                self.assertEqual(len(app.screen.items), 3)  # New agent, Close all workers, Close project
                await pilot.press("escape")
                await pilot.pause(0.2)
                await pilot.click("#agents", offset=(5, 2), button=3)
                await pilot.pause(0.2)
                self.assertEqual(app.role, "again")
                self.assertEqual([action for _, action in app.screen.items], ["new", "rename", "agent"])
                await pilot.press("down", "down", "enter")  # Close agent
                await pilot.pause(0.3)
                self.assertEqual((app.role, workspace.agents(first)), ("coordinator", ["coordinator"]))
                await pilot.press("f6")
                await pilot.pause(0.2)
                await pilot.press("enter")  # New agent
                await pilot.pause(0.2)
                self.assertEqual(field.value, "/new ")

                # The last open project cannot be closed; with two, closing persists.
                app.close_project(first)
                self.assertEqual(app.projects, [first])
                app.open_project(second)
                app.close_project(first)
                await pilot.pause(0.2)
                self.assertEqual((app.projects, app.project), ([second], second))
                self.assertEqual(workspace.setting("", f"closed:{first}"), "1")
                self.assertEqual(workspace.setting("", f"project:{first}"), "")
        finally:
            workspace.close()

    async def test_rename(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def command(text):
                    field.value = text
                    await pilot.press("enter")
                    await pilot.pause(0.3)

                await command("/new draft codex gpt-x")
                await command("/new other")
                app.select(project, "draft")
                await command("hello draft")
                await settle(app, pilot, lambda: not workspace.active)
                before = workspace.history(project, "draft")
                await command("/rename final")
                self.assertEqual((app.role, app.query_one("#agents").cursor_node.data), ("final", (project, "final")))
                self.assertEqual(workspace.agents(project), ["coordinator", "final", "other"])
                self.assertEqual(workspace.route(project, "final"), ("codex", "gpt-x"))
                self.assertEqual([body for _, body in workspace.history(project, "final")], [b for _, b in before])
                self.assertEqual(workspace.history(project, "draft"), [])
                for bad in ("/rename final other", "/rename Bad_Name", "/rename coordinator"):
                    await command(bad)
                    self.assertEqual(field.value, bad)  # rejected, kept to fix
                    field.value = ""
                await command("/rename other another")  # a named one
                self.assertIn("another", workspace.agents(project))
                await command("/rename coordinator zed")
                self.assertEqual(workspace.agents(project)[0], "coordinator")
                self.assertEqual(field.value, "/rename coordinator zed")
                field.value = ""

                workspace.active[project, "final"] = ("x",)  # pretend a turn is running
                with self.assertRaisesRegex(ValueError, "F8"):
                    workspace.rename(project, "final", "nope")
                del workspace.active[project, "final"]

                await command("hello again")  # runs under the new name
                await settle(app, pilot, lambda: not workspace.active)
                self.assertIn("hello again", [body for _, body in workspace.history(project, "final")])

                await pilot.click("#agents", offset=(5, 2), button=3)  # final
                await pilot.pause(0.2)
                self.assertEqual([action for _, action in app.screen.items], ["new", "rename", "agent"])
                await pilot.press("down", "enter")
                await pilot.pause(0.2)
                self.assertEqual(field.value, "/rename final ")
        finally:
            workspace.close()

    async def test_close_keys(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def press(*keys):
                    await pilot.press(*keys)
                    await pilot.pause(0.2)

                async def command(text):
                    field.value = text
                    await press("enter")

                def workers():
                    return workspace.agents(project)[1:]

                for name in ("one", "two", "three"):
                    await command(f"/new {name}")

                # F9 on the selected worker always asks; "n" keeps it. The message box has focus.
                app.select(project, "one")
                await press("f9")
                self.assertIsInstance(app.screen, Confirm)
                self.assertIn("one", app.screen.question)
                await press("f9")  # no second dialog on top
                await press("n")
                self.assertNotIsInstance(app.screen, Confirm)
                self.assertEqual(workers(), ["one", "three", "two"])
                await press("f9", "y")
                self.assertEqual((workers(), app.role), (["three", "two"], "coordinator"))

                await press("ctrl+t")  # the coordinator is never marked
                self.assertEqual(app.marks, set())
                await command("/new four")
                for name in ("two", "four"):
                    app.select(project, name)
                    await press("ctrl+t")
                self.assertTrue(str(app.nodes[project, "two"].label).startswith("◆ "))
                await press("escape")
                self.assertEqual(app.marks, set())
                await press("ctrl+t")  # four
                app.select(project, "two")
                await press("ctrl+t")
                app.select(project, "coordinator")
                await press("f9")
                self.assertIn("four, two", app.screen.question)
                await press("y")
                self.assertEqual((workers(), app.marks), (["three"], set()))

                await command("/new five")
                app.select(project, "coordinator")
                await press("f9")
                self.assertIn("all 2 workers", app.screen.question)
                await press("y")
                self.assertEqual(workspace.agents(project), ["coordinator"])
                await press("f9")  # nothing left: only a notice
                self.assertNotIsInstance(app.screen, Confirm)

                await command("/new six")
                await command("/close all")
                await press("y")
                self.assertEqual(workspace.agents(project), ["coordinator"])

                field.focus()
                await press("f6")  # also works while typing
                self.assertIsInstance(app.screen, ContextMenu)
        finally:
            workspace.close()

    async def test_links(self):
        project = Path(tempfile.mkdtemp())
        source = project / "a b.py"
        source.write_text("x")
        launcher = project / "x.desktop"
        launcher.write_text("x")
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        target = str(source).replace(" ", "%20")
        body = f"[web](https://example.com)\n\n[src]({target}:12)\n\n[url](file://{target}#L3)"
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                workspace.add_workers(project, [("other", "codex", "")])
                workspace.add(project, "coordinator", "Coordinator", body)
                with mock.patch.object(app, "open_url") as web, \
                        mock.patch("agenthandler.__main__.subprocess.Popen") as opener:
                    for visit in ("fresh", "cached"):
                        app.select(project, "coordinator")
                        await pilot.pause(0.5)
                        chat = app.chats[project, "coordinator"]
                        for block in chat.query_one(Markdown).children:
                            await pilot.click(block, offset=(1, 0))
                            await pilot.pause(0.1)
                        web.assert_called_once_with("https://example.com")
                        self.assertEqual([c.args[0] for c in opener.call_args_list],
                                         [["xdg-open", str(source)]] * 2, visit)
                        web.reset_mock()
                        opener.reset_mock()
                        app.select(project, "other")
                        await pilot.pause(0.2)
                    for bad in ("relative.py", "/no/such/file", "javascript:alert(1)", "mailto:a@b.c", str(launcher)):
                        app.open_link(bad)
                    web.assert_not_called()
                    opener.assert_not_called()
        finally:
            workspace.close()

    async def test_project_picker(self):
        first, second, base = (Path(tempfile.mkdtemp()) for _ in range(3))
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [first, second])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.press("f2")
                self.assertIsInstance(app.screen, ProjectPicker)
                app.screen.query_one("#open").focus()
                await pilot.press("down", "enter")
                await pilot.pause(0.2)
                self.assertEqual(app.project, second)

                await pilot.press("f2")
                field = app.screen.query_one("#path", Input)
                field.value = str(base / "brand-new")
                field.focus()
                await pilot.press("enter")
                self.assertFalse((base / "brand-new").exists())  # first Enter only asks
                await pilot.press("enter")
                await pilot.pause(0.2)
                self.assertTrue((base / "brand-new").is_dir())
                self.assertEqual(app.project, base / "brand-new")
                self.assertIn((base / "brand-new", "coordinator"), app.nodes)

                app.query_one("#message", MessageBox).value = f"/project {base / 'other'}"
                await pilot.pause(0.1)
                await pilot.press("enter")
                await pilot.pause(0.2)
                self.assertEqual(app.project, base / "other")
                self.assertEqual(workspace.setting("", f"project:{base / 'other'}"), str(base / "other"))
        finally:
            workspace.close()


class MarkdownTest(unittest.TestCase):
    def test_only_real_urls_become_links(self):
        from .__main__ import markdown_parser
        html = markdown_parser().render("edit app.py, see https://example.com")
        self.assertIn('<a href="https://example.com">', html)
        self.assertNotIn('href="http://app.py"', html)


if __name__ == "__main__":
    asyncio.run(unittest.main())
