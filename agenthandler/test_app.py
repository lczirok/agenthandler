"""Demo-mode walk through the UI: .venv/bin/python -m unittest agenthandler.test_app"""

import asyncio
from concurrent.futures import Future
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

from textual import events as textual_events
from textual.containers import Horizontal
from textual.widgets import Input, Markdown, Tree

from . import commands, knowledge
from .__main__ import (AgentHandler, Chat, Confirm, ContextMenu, FolderPicker, MessageBox, ProjectPicker,
                       ProjectScreen, Settings, TasksScreen, child_label, context_label)
from .providers import events
from .workspace import Workspace


_env_patcher = None


def setUpModule():
    global _env_patcher
    _env_patcher = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tempfile.mkdtemp()})
    _env_patcher.start()
    _env_patcher.network = [mock.patch("agenthandler.providers.fetch_price_catalog", side_effect=OSError("offline")),
                            mock.patch("agenthandler.providers.probe_claude_model", return_value=False)]
    for patcher in _env_patcher.network:
        patcher.start()


def tearDownModule():
    for patcher in _env_patcher.network:
        patcher.stop()
    _env_patcher.stop()


async def settle(app, pilot, done):
    for _ in range(100):
        await pilot.pause(0.1)
        if done():
            return
    raise AssertionError("timed out")


def tree_nodes(node):
    yield node
    for child in node.children:
        yield from tree_nodes(child)


class DemoFlow(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_settings_key(self):
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [Path.cwd()])
        with mock.patch.dict(os.environ, DEEPSEEK_API_KEY="previous"):
            async with app.run_test(size=(120, 35)) as pilot:
                await pilot.press("f3", "down", "down", "down", "l")
                field = app.screen.query_one(Input)
                self.assertTrue(field.password)
                self.assertEqual(field.value, "")
                await pilot.press("escape")
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "previous")
                await pilot.press("l", *"sk-test1234", "enter")
                self.assertIsInstance(app.screen, Settings)
                self.assertEqual(workspace.setting("", "deepseek_key"), "sk-test1234")
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "sk-test1234")
                await pilot.press("l", "o", "f", "f", "enter")
                self.assertEqual(workspace.setting("", "deepseek_key"), "")
                self.assertNotIn("DEEPSEEK_API_KEY", os.environ)

    async def test_ollama_settings_endpoint(self):
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [Path.cwd()])
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in ("OLLAMA_BASE_URL", "OLLAMA_HOST"):
                os.environ.pop(key, None)
            async with app.run_test(size=(120, 35)) as pilot:
                await pilot.press("f3", "down", "down", "down", "down", "l")
                field = app.screen.query_one(Input)
                self.assertFalse(field.password)
                self.assertEqual(field.value, "")
                await pilot.press("escape")
                await pilot.press("l", *"http://127.0.0.1:19999", "enter")
                self.assertIsInstance(app.screen, Settings)
                self.assertEqual(workspace.setting("", "ollama_url"), "http://127.0.0.1:19999")
                self.assertEqual(os.environ.get("OLLAMA_BASE_URL"), "http://127.0.0.1:19999")
                await pilot.press("l", *"default", "enter")
                self.assertEqual(workspace.setting("", "ollama_url"), "")
                self.assertNotIn("OLLAMA_BASE_URL", os.environ)

    async def test_settings_route_picker_preserves_same_provider_session(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.set_route(project, "coordinator", "claude", "sonnet")
        workspace.save_session(project, "coordinator", "claude", "sonnet", "sess-1")
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("f3")
            self.assertIsInstance(app.screen, Settings)
            await pilot.press("down")  # provider table order: codex, claude, opencode, deepseek, ollama
            await pilot.press("m")
            field = app.screen.query_one(Input)
            field.value = "opus"
            await pilot.press("enter")
            await pilot.pause(0.1)
            await pilot.press("c")
            await pilot.pause(0.1)
            self.assertEqual(workspace.route(project, "coordinator"), ("claude", "opus"))
            self.assertEqual(workspace.session_for(project, "coordinator", "claude", "opus"), "sess-1")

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

    async def test_long_stream_keeps_only_the_newest_messages_mounted(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        for i in range(30):
            workspace.add(project, "coordinator", "You", f"message {i}")
        app = AgentHandler(workspace, [project])

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.3)
            chat = app.chats[project, "coordinator"]
            for i in range(100):  # a long streaming turn, the view at the bottom the whole time
                chat.scroll_end(animate=False, immediate=True)
                workspace.add(project, "coordinator", "You", f"new message {i}")
                app.tick()
                await pilot.pause(0)
                self.assertLessEqual(len(chat.message_groups), Chat.MAX_MOUNTED)
            self.assertEqual(len(chat.query(Markdown)), Chat.MAX_MOUNTED)
            self.assertEqual(chat.message_groups[-1][1]._markdown, "new message 99")
            self.assertEqual(chat.hidden, len(chat.items) - Chat.MAX_MOUNTED)
            self.assertIn(f"▲ {chat.hidden} earlier messages", str(chat.earlier.render()))

            # PageUp at the top mounts the trimmed messages again from the stored list.
            await pilot.pause(0.3)  # the last follow-to-bottom settles first
            dropped = chat.message_groups[0][1]._markdown
            earlier = len(chat.items) - Chat.MAX_MOUNTED - Chat.TAIL
            for _ in range(20):  # a late follow-to-bottom can swallow one press; PageUp again until it lands
                chat.scroll_home(animate=False, immediate=True)
                await pilot.pause()
                if chat.scroll_y:
                    continue
                await pilot.press("pageup")
                await pilot.pause()
                if chat.hidden == earlier:  # show_earlier() ran; the new widgets mount asynchronously
                    break
            else:
                self.fail(f"PageUp never showed earlier messages (hidden={chat.hidden}, earlier={earlier})")
            await settle(app, pilot, lambda: len(chat.query(Markdown)) == Chat.MAX_MOUNTED + Chat.TAIL)
            self.assertEqual(len(chat.query(Markdown)), Chat.MAX_MOUNTED + Chat.TAIL)
            self.assertEqual(chat.hidden, len(chat.items) - Chat.MAX_MOUNTED - Chat.TAIL)
            self.assertNotEqual(chat.message_groups[0][1]._markdown, dropped)
            self.assertEqual(chat.message_groups[-1][1]._markdown, "new message 99")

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
                for key in "kit":
                    await pilot.press(key)
                await pilot.pause(0.2)
                self.assertEqual([skill["name"] for skill in screen.listed], ["review-kit"])
                await pilot.press("enter")  # back to the list
                app.save_screenshot("project.svg", str(project))
                await pilot.press("escape")
                await pilot.pause(0.2)
                await pilot.press("ctrl+k")  # unfold the compact knowledge line
                await pilot.pause(0.2)
                sidebar = str(app.query_one("#knowledge").render())
                self.assertIn("demo-skill", sidebar)
                self.assertIn("AGENTS.md", sidebar)
                app.save_screenshot("main.svg", str(project))
        finally:
            workspace.close()
        print("screenshot:", project / "demo.svg")


    async def test_usage_command_filters_completion_and_execution(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        now = time.time()
        rows = [
            ("today", "deepseek", "deepseek-v4-pro", 100, 80, 20, 10, 1, now),
            ("week", "claude", "sonnet", None, None, None, 5, 0, now - 2 * 86400),
            ("old", "codex", "gpt-6.2-sol", 50, 10, 40, 1, 1, now - 10 * 86400),
        ]
        with workspace.db:
            for request_id, provider, model, prompt, hit, miss, output, complete, created in rows:
                workspace.db.execute(
                    "INSERT INTO usage(request_id, project, role, provider, model, session, turn, "
                    "prompt_tokens, prompt_cache_hit_tokens, prompt_cache_miss_tokens, completion_tokens, "
                    "reasoning_tokens, outcome, complete, usage_complete, created) "
                    "VALUES (?, ?, 'coordinator', ?, ?, '', '', ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)",
                    (request_id, str(project), provider, model,
                     prompt, hit, miss, output, complete, created))
        async with app.run_test(size=(120, 35)) as pilot:
            self.assertIn("usage", commands.COMMANDS)
            self.assertIn("today", commands.COMMANDS["usage"][0])
            self.assertEqual([text for text, _ in commands.candidates(app, "/usage ")],
                             ["/usage today ", "/usage 7d ", "/usage all "])
            self.assertTrue(commands.ready("/usage"))
            self.assertTrue(commands.ready("/usage 7d"))
            self.assertFalse(commands.ready("/usage month"))

            today = commands.run(app, "/usage")
            self.assertIn("Usage today", today)
            self.assertIn("deepseek/deepseek-v4-pro", today)
            self.assertIn("1 calls", today)
            self.assertIn("input 100", today)
            self.assertIn("cache hit 80", today)
            self.assertIn("cache miss 20", today)
            self.assertIn("output 10", today)
            self.assertIn("cache hit rate 80.0%", today)
            self.assertIn("incomplete usage 0", today)
            self.assertIn("range ", today)
            self.assertNotIn("claude/sonnet", today)
            self.assertNotIn("codex/gpt-6.2-sol", today)

            week = commands.run(app, "/usage 7d")
            self.assertIn("deepseek/deepseek-v4-pro", week)
            self.assertIn("claude/sonnet", week)
            self.assertIn("unknown", week)
            self.assertIn("incomplete usage 1", week)
            self.assertNotIn("codex/gpt-6.2-sol", week)

            everything = commands.run(app, "/usage all")
            for label in ("deepseek/deepseek-v4-pro", "claude/sonnet", "codex/gpt-6.2-sol"):
                self.assertIn(label, everything)
            self.assertIn("3 calls", everything)
            self.assertIn("incomplete usage 1", everything)
            with self.assertRaisesRegex(ValueError, r"Usage: /usage \[today\|7d\|all\]"):
                commands.run(app, "/usage month")

            notified = []
            app.notify = lambda message, **kwargs: notified.append(message)
            field = app.query_one("#message", MessageBox)
            field.value = "/usage all"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertTrue(any("Usage all recorded calls" in message for message in notified), notified)
            self.assertEqual(field.value, "")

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
                self.assertEqual(commands.run(app, "/coder"), "Coder route: opencode deepseek/deepseek-v4-pro")
                prompt = workspace.prompt(project, "coordinator", "You", "x", False)
                self.assertIn("Coding route:", prompt)
                self.assertNotIn("haiku for mechanical", prompt)
                await command("/coder off")
                self.assertEqual(workspace.setting("", "coder"), "")
                self.assertEqual(commands.run(app, "/coder"), "Coder route off.")
                self.assertNotIn("Coding route:", workspace.prompt(project, "coordinator", "You", "x", False))
                self.assertIn("haiku for mechanical", workspace.prompt(project, "coordinator", "You", "x", False))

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

                await command("/remember --global Keep it short")
                self.assertIn("Keep it short", knowledge.global_memory().read_text())
                self.assertNotIn("Keep it short", (project / "PROJECT_MEMORY.md").read_text())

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


    async def test_frontier_commands_approval_rejection_queued_route_change_and_manual_routes(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        launched = []

        def listed(*ids):
            future = Future()
            future.set_result(list(ids))
            return future

        workspace.models["claude"] = listed("sonnet", "haiku", "opus", "claude-opus-5")
        workspace.models["codex"] = listed("gpt-6.2-sol", "gpt-6.3-astra")
        workspace.models["opencode"] = listed("deepseek/deepseek-flash", "google/gemini-2.5-flash-lite")
        real_submit = workspace.pool.submit

        def submit(fn, *args, **kwargs):
            if getattr(fn, "__name__", "") == "run":
                key = args[0]
                launched.append(key)
                workspace.active.pop(key, None)
                future = Future()
                future.set_result(None)
                return future
            return real_submit(fn, *args, **kwargs)

        def delegation(*items):
            return "```delegate\n" + json.dumps(list(items)) + "\n```"

        try:
            with mock.patch.object(workspace.pool, "submit", side_effect=submit):
                async with app.run_test(size=(140, 40)) as pilot:
                    field = app.query_one("#message", MessageBox)

                    async def command(text):
                        field.value = text
                        await pilot.press("enter")
                        await pilot.pause(0.3)

                    # Help/completion exposes the user-only /frontier command.
                    self.assertIn("approve|reject ID", commands.COMMANDS["frontier"][0])
                    self.assertIn("frontier", commands.COMMANDS)
                    field.value = "/fro"
                    await pilot.pause(0.1)
                    self.assertTrue(any(value.startswith("/frontier ") for value, _ in app.completions))
                    field.value = ""
                    await pilot.pause(0.1)

                    # Manual selection of a frontier model still works for the user's own turn.
                    self.assertIn("claude-opus-5",
                                  commands.run(app, "/provider claude claude-opus-5"))
                    self.assertEqual(workspace.configured_route(project, "coordinator"),
                                     ("claude", "claude-opus-5"))
                    await command("manual coordinator turn")
                    self.assertEqual(launched, [(project, "coordinator")])

                    # Coordinator request is stored and displayed, never started.
                    workspace.delegate(project, delegation({
                        "worker": "astro", "provider": "codex", "model": "gpt-6.3-astra",
                        "reason": "deep reasoning needed", "task": "hard task"}))
                    first = workspace.frontier_requests(project)[-1]
                    shown = workspace.history(project, "coordinator")[-1][1]
                    for text in (f"#{first['id']}", "gpt-6.3-astra", "hard task",
                                 "deep reasoning needed", "/frontier approve", "/frontier reject"):
                        self.assertIn(text, shown)
                    await command(f"/frontier reject {first['id']}")
                    self.assertEqual(workspace.frontier_requests(project)[-1]["status"], "rejected")
                    self.assertNotIn("astro", workspace.agents(project))
                    with self.assertRaises(ValueError):
                        commands.run(app, f"/frontier reject {first['id']}")

                    workspace.delegate(project, delegation({
                        "worker": "astro2", "provider": "codex", "model": "gpt-6.3-astra",
                        "reason": "deep reasoning needed", "task": "approved task"}))
                    second = workspace.frontier_requests(project)[-1]
                    await command(f"/frontier approve {second['id']}")
                    self.assertEqual(workspace.frontier_requests(project)[-1]["status"], "consumed")
                    self.assertEqual(workspace.route(project, "astro2"), ("codex", "gpt-6.3-astra"))
                    self.assertEqual(launched, [(project, "coordinator"), (project, "astro2")])
                    self.assertIn(("Coordinator", "approved task"), workspace.history(project, "astro2"))
                    # Replaying approval launches nothing.
                    with self.assertRaises(ValueError):
                        commands.run(app, f"/frontier approve {second['id']}")
                    self.assertEqual(launched, [(project, "coordinator"), (project, "astro2")])

                    # Approval queued behind an active turn is invalidated if the route changes first.
                    workspace.active[(project, "astro2")] = (str(project), "astro2", "demo", "")
                    workspace.delegate(project, delegation({
                        "worker": "astro2", "reason": "again", "task": "queued follow-up"}))
                    third = workspace.frontier_requests(project)[-1]
                    await command(f"/frontier approve {third['id']}")
                    self.assertEqual(workspace.frontier_requests(project)[-1]["status"], "approved")
                    self.assertEqual(len(launched), 2)
                    with workspace.db:
                        workspace.db.execute(
                            "UPDATE workers SET model='sonnet' WHERE project=? AND name='astro2'",
                            (str(project),))
                    workspace.active.pop((project, "astro2"), None)
                    workspace.start(project, "astro2")
                    self.assertEqual(workspace.frontier_requests(project)[-1]["status"], "invalidated")
                    self.assertEqual(len(launched), 2)
                    self.assertIn("route", workspace.history(project, "astro2")[-1][1])

                    # A manually selected worker route still accepts plain user turns.
                    workspace.add_workers(project, [("manual", "claude", "opus")])
                    workspace.submit(project, "manual", "user turn", "You")
                    self.assertEqual(len(launched), 3)
                    self.assertEqual(launched[-1], (project, "manual"))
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
                await settle(app, pilot, lambda: not workspace.active)  # a running agent makes close ask y/n instead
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

    async def test_sidebar_arrow_keys(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        workspace.add_workers(project, [("w1", "claude", ""), ("w2", "claude", "")])
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                tree = app.query_one(Tree)
                await pilot.click("#agents", offset=(5, 2))  # line 0 project, 1 coordinator, 2 w1
                await pilot.pause(0.2)
                self.assertIs(app.focused, tree)  # a click leaves the arrows in the list
                self.assertEqual((tree.cursor_line, app.role), (2, "w1"))
                await pilot.press("down")
                self.assertEqual(tree.cursor_line, 3)
                await pilot.press("up", "up")
                self.assertEqual(tree.cursor_line, 1)
                await pilot.press("left")  # on an agent: to its project
                self.assertEqual(tree.cursor_line, 0)
                await pilot.press("left")  # on an open project: collapse
                self.assertFalse(app.nodes[project, None].is_expanded)
                await pilot.press("right")
                self.assertTrue(app.nodes[project, None].is_expanded)
                await pilot.press("down", "down", "down", "enter")  # Enter picks w2 and goes to the message box
                await pilot.pause(0.2)
                self.assertEqual(app.role, "w2")
                self.assertIsInstance(app.focused, MessageBox)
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

    async def test_new_skill_version_and_footer(self):
        project, home = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                async with app.run_test(size=(140, 40)) as pilot:
                    await pilot.pause(0.3)
                    badge = app.query_one("#version")
                    self.assertRegex(str(badge.render()), r"^v\d+\.\d+\.\d+$")
                    self.assertEqual((badge.region.y, badge.region.right), (0, 140))
                    for _ in range(50):  # slow CI runners compose the footer late
                        keys = app.query("TwoLineFooter FooterKey")
                        if keys and all(key.region.right for key in keys):
                            break
                        await pilot.pause(0.1)
                    self.assertEqual(len({key.region.y for key in keys}), 2)
                    self.assertTrue(all(0 < key.region.right <= 140 for key in keys))

                    await pilot.press("f4")
                    await pilot.pause(0.3)
                    with mock.patch.object(app, "edit_file") as editor:
                        await pilot.press("n")
                        await pilot.press(*"my-skill", "enter")
                        await pilot.pause(0.3)
                    path = editor.call_args.args[0]
                    self.assertEqual((path.name, path.parent.name), ("SKILL.md", "my-skill"))
                    self.assertTrue((project / ".claude/skills/my-skill").is_symlink())
                    self.assertIn("my-skill", [skill["name"] for skill in app.screen.listed])
        finally:
            workspace.close()

    async def test_sub_agents_in_sidebar(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        key = project, "helper"

        def feed(event):
            for kind, value in events("claude", json.dumps(event)):
                workspace.incoming.put((key, kind, value))

        try:
            async with app.run_test(size=(140, 40)) as pilot:
                workspace.add_workers(project, [("helper", "claude", "")])
                feed({"type": "assistant", "message": {"content": [{
                    "type": "tool_use", "id": "toolu_1", "name": "Agent",
                    "input": {"subagent_type": "Explore", "prompt": "find the bug"}}]}})
                await pilot.pause(0.5)
                leaf, = app.nodes[key].children
                self.assertRegex(leaf.label.plain, r"^↳ Agent: Explore ● 0m \d\ds$")
                tree = app.query_one("#agents")
                tree.select_node(leaf)
                await pilot.pause(0.5)
                self.assertEqual((app.role, app.child, tree.cursor_node), ("helper", leaf.data[2], leaf))
                chat = app.chats[app.shown]
                self.assertEqual(chat.items[0][1:], ("Brief", "find the bug"))
                await pilot.press("f9")
                self.assertNotIsInstance(app.screen, Confirm)
                with self.assertRaises(ValueError):
                    commands.run(app, "/close")

                feed({"type": "system", "subtype": "task_notification", "tool_use_id": "toolu_1",
                      "status": "failed", "summary": "it broke"})
                await pilot.pause(0.5)
                self.assertEqual(leaf.label.plain, "↳ Agent: Explore ✗")
                self.assertEqual(chat.items[1][1:], ("Error", "it broke"))
                for number in range(6):
                    workspace.child(project, "helper", {"id": str(number), "label": f"n{number}", "brief": "",
                                                        "status": "ok", "result": ""})
                await pilot.pause(0.5)
                self.assertEqual([node.label.plain.split()[1] for node in app.nodes[key].children],
                                 [f"n{number}" for number in range(1, 6)])
                self.assertIsNone(app.child)  # the selected one aged out
                workspace.rename(project, "helper", "renamed")
                app.renamed(project, "helper", "renamed")
                self.assertEqual(len(app.nodes[project, "renamed"].children), 5)
                self.assertEqual(app.nodes[project, "renamed"].children[0].data[1], "renamed")
        finally:
            workspace.close()

    async def test_hierarchical_sidebar_rendering_siblings_and_selection(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("worker", "claude", ""), ("sib", "codex", ""),
                                        ("sub", "deepseek", ""), ("sub2", "deepseek", ""),
                                        ("deep", "claude", "")])
        parents = {"worker": "coordinator", "sib": "coordinator", "sub": "worker",
                   "sub2": "worker", "deep": "sub"}
        # One-argument hooks match the planned parallel backend shape; the app tolerates both forms.
        workspace.parent_of = lambda name: parents.get(name)
        workspace.branch_owner = lambda name: "coordinator"
        workspace.delegation_requests = lambda: []
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            coordinator = app.nodes[project, "coordinator"]
            self.assertEqual(list(app.nodes[project, None].children), [coordinator])
            self.assertEqual([node.data for node in coordinator.children],
                             [(project, "sib"), (project, "worker")])
            worker = app.nodes[project, "worker"]
            self.assertEqual([node.data for node in worker.children],
                             [(project, "sub"), (project, "sub2")])
            sub = app.nodes[project, "sub"]
            self.assertEqual([node.data for node in sub.children], [(project, "deep")])
            self.assertIn("deep", str(app.nodes[project, "deep"].label))
            self.assertIn("claude", str(app.nodes[project, "deep"].label))
            self.assertGreater(app.nodes[project, "deep"].line, worker.line)
            self.assertGreater(worker.line, coordinator.line)
            self.assertLess(app.nodes[project, "sib"].line, worker.line)

            tree = app.query_one(Tree)
            tree.select_node(app.nodes[project, "deep"])
            await pilot.pause(0.3)
            self.assertEqual((app.role, app.child, app.shown), ("deep", None, (project, "deep")))
            self.assertIn("deep", str(app.query_one("#header").render()))
            self.assertIn((project, "deep"), app.chats)

            tree.select_node(app.nodes[project, "sub2"])
            await pilot.pause(0.3)
            self.assertEqual((app.role, app.child), ("sub2", None))

    async def test_delegation_request_rows_are_read_only_and_track_status(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("worker", "claude", "")])
        requests = [
            {"id": 1, "requester": "worker", "owner": "worker", "worker": "pending-kid",
             "status": "pending", "task": "Check parser", "provider": "deepseek",
             "model": "deepseek-v4-pro"},
            {"id": 2, "requester": "worker", "owner": "worker", "worker": "denied-kid",
             "status": "rejected", "task": "Run deploy", "provider": "claude", "model": ""},
            {"id": 3, "requester": "coordinator", "owner": "worker", "worker": "root-kid",
             "status": "pending", "task": "Root task", "provider": "codex", "model": "gpt-x"},
            {"id": 4, "requester": "worker", "owner": "worker", "worker": "approved-kid",
             "status": "approved", "task": "Already running", "provider": "codex", "model": ""},
        ]
        workspace.parent_of = lambda name: "coordinator"
        workspace.branch_owner = lambda name: name
        workspace.delegation_requests = lambda: requests
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            tree = app.query_one(Tree)
            requests_nodes = {node.data[3]: node for node in tree_nodes(tree.root)
                              if isinstance(node.data, tuple) and len(node.data) >= 4
                              and node.data[2] == "request"}
            self.assertEqual(set(requests_nodes), {1, 2, 3})
            self.assertNotIn("pending-kid", workspace.agents(project))
            self.assertEqual(requests_nodes[1].parent, app.nodes[project, "worker"])
            self.assertEqual(requests_nodes[2].parent, app.nodes[project, "worker"])
            self.assertEqual(requests_nodes[3].parent, app.nodes[project, "coordinator"])
            pending = str(requests_nodes[1].label)
            rejected = str(requests_nodes[2].label)
            self.assertIn("pending-kid", pending)
            self.assertIn("pending", pending)
            self.assertIn("deepseek / deepseek-v4-pro", pending)
            self.assertIn("Check parser", pending)
            self.assertIn("denied-kid", rejected)
            self.assertIn("rejected", rejected)
            self.assertIn("claude / default", rejected)

            tree.select_node(requests_nodes[1])
            await pilot.pause(0.3)
            self.assertEqual((app.role, app.child, app.shown), ("worker", None, (project, "worker")))
            self.assertNotIn((project, "pending-kid"), app.chats)
            self.assertNotIn((project, "denied-kid"), app.chats)
            self.assertEqual(workspace.history(project, "pending-kid"), [])

            requests[1]["status"] = "approved"  # approved requests leave the pending/rejected rows
            requests[0]["status"] = "rejected"
            app.tick()
            await pilot.pause(0.3)
            labels = {node.data[3]: str(node.label) for node in tree_nodes(tree.root)
                      if isinstance(node.data, tuple) and len(node.data) >= 4 and node.data[2] == "request"}
            self.assertNotIn(2, labels)
            self.assertIn("rejected", labels[1])
            self.assertIn("pending-kid", labels[1])

    async def test_hierarchy_guards_cycles_and_missing_parents(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("a", "codex", ""), ("b", "codex", ""),
                                        ("orphan", "codex", ""), ("wanted", "codex", "")])
        workspace.parent_of = lambda name: {"a": "b", "b": "a", "orphan": "ghost"}.get(name)
        workspace.branch_owner = lambda name: "wanted" if name == "orphan" else name
        workspace.delegation_requests = lambda: []
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            tree = app.query_one(Tree)
            managed = [node.data for node in tree_nodes(tree.root)
                       if isinstance(node.data, tuple) and len(node.data) == 2 and node.data[1] is not None]
            self.assertEqual(sorted(managed), sorted((project, name) for name in workspace.agents(project)))
            self.assertEqual(len(managed), len(set(managed)))
            self.assertEqual(app.nodes[project, "orphan"].parent, app.nodes[project, "wanted"])
            self.assertNotIn((project, "ghost"), app.nodes)
            self.assertEqual(app.nodes[project, "coordinator"].parent, app.nodes[project, None])

    async def test_clean_stopped_agents_mixed_states_and_project_isolation(self):
        project, other = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [
            ("done-worker", "claude", ""), ("failed-worker", "codex", ""),
            ("runner", "claude", ""), ("queued", "codex", ""), ("ready", "claude", ""),
            ("parent", "claude", ""), ("active-child", "codex", ""),
            ("nest-parent", "claude", ""), ("nest-kid", "codex", ""),
            ("approver", "claude", ""),
        ])
        workspace.add(project, "done-worker", "Done-worker", "finished")
        workspace.add(project, "failed-worker", "Error", "failed turn")
        workspace.add(project, "queued", "Queued", "finished")
        workspace.pending[project, "queued"].append(("You", "queued message"))
        workspace.add(project, "parent", "Parent", "finished")
        workspace.active[project, "runner"] = ("demo", "")
        workspace.active[project, "active-child"] = ("demo", "")
        workspace.add(project, "nest-parent", "Nest-parent", "finished")
        workspace.add(project, "nest-kid", "Nest-kid", "finished")
        workspace.add(project, "approver", "Approver", "finished")
        workspace._set_parent(project, "active-child", "parent")
        workspace._set_parent(project, "nest-parent", "coordinator")
        workspace._set_parent(project, "nest-kid", "nest-parent")
        with workspace.db:
            workspace.db.execute(
                "INSERT INTO approvals(project, requester, owner, worker, status, task, provider, model, created) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                (str(project), "approver", "approver", "approval-kid", "needs approval",
                 "deepseek", "deepseek-v4-pro", 1.0))

        done_task = workspace.add_task(project, "Done task")
        workspace.update_task(project, done_task, status="done")
        workspace.add_task(project, "Open task")
        active_task = workspace.add_task(project, "Active task")
        workspace.update_task(project, active_task, status="in-progress")

        for role, call_id, status in (
            ("done-worker", "j-ok", "ok"), ("done-worker", "j-err", "error"),
            ("done-worker", "j-unknown", "unknown"), ("runner", "j-run-ok", "ok"),
        ):
            workspace.child(project, role, {"id": call_id, "label": call_id, "brief": ""})
            workspace.child(project, role, {"id": call_id, "status": status, "result": ""})
        workspace.child(project, "runner", {"id": "j-run", "label": "j-run", "brief": ""})

        # Another project's matching state must stay untouched.
        workspace.add_workers(other, [("keep-done", "claude", "")])
        workspace.add(other, "keep-done", "Keep-done", "finished")
        other_task = workspace.add_task(other, "Other done")
        workspace.update_task(other, other_task, status="done")
        workspace.child(other, "keep-done", {"id": "keep-job", "label": "keep", "brief": ""})
        workspace.child(other, "keep-done", {"id": "keep-job", "status": "ok", "result": ""})

        app = AgentHandler(workspace, [project, other])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.4)
            self.assertIn("/clean stopped-agents ", [text for text, _ in commands.candidates(app, "/clean")])
            self.assertTrue(commands.ready("/clean stopped-agents"))
            self.assertFalse(commands.ready("/clean"))
            self.assertFalse(commands.ready("/clean s"))
            self.assertFalse(commands.ready("/clean x"))
            self.assertTrue(commands.ready("/interrupt"))
            self.assertTrue(commands.ready("/agents"))
            self.assertEqual(commands.options(app, "clean", []),
                             [("stopped-agents", "close stopped workers and clear finished tasks and jobs")])

            app.select(project, "done-worker")
            await pilot.pause(0.2)
            before_agents = workspace.agents(project)
            before_tasks = [row[1:] for row in workspace.tasks(project)]
            for bad in ("/clean", "/clean nope", "/clean stopped-agents extra"):
                with self.assertRaises(ValueError):
                    commands.run(app, bad)
                self.assertEqual((workspace.agents(project), app.role), (before_agents, "done-worker"))
                self.assertEqual([row[1:] for row in workspace.tasks(project)], before_tasks)

            result = commands.run(app, "/clean stopped-agents")
            await pilot.pause(0.4)
            self.assertIn("closed 4 worker(s)", result)
            self.assertIn("cleared 1 done task(s)", result)
            self.assertIn("removed 3 finished job(s)", result)
            self.assertEqual(app.role, "coordinator")  # selected removed worker returns to coordinator
            self.assertEqual(app.project, project)
            agents = workspace.agents(project)
            for closed in ("done-worker", "failed-worker", "nest-parent", "nest-kid"):
                self.assertNotIn(closed, agents)
                self.assertNotIn((project, closed), app.nodes)
            for kept in ("coordinator", "runner", "queued", "ready", "parent",
                         "active-child", "approver"):
                self.assertIn(kept, agents)
            self.assertEqual(workspace.pending[project, "queued"][0], ("You", "queued message"))
            self.assertIn((project, "runner"), workspace.active)
            self.assertIn((project, "active-child"), workspace.active)
            self.assertEqual(workspace.history(project, "done-worker"), [("Done-worker", "finished")])
            self.assertEqual(workspace.history(project, "nest-kid"), [("Nest-kid", "finished")])

            tasks = {row[2]: row[1] for row in workspace.tasks(project)}
            self.assertEqual(tasks, {"Open task": "open", "Active task": "in-progress"})
            children = {row[0] for row in workspace.db.execute(
                "SELECT call_id FROM children WHERE project=?", (str(project),))}
            self.assertEqual(children, {"j-unknown", "j-run"})
            approval = workspace.db.execute(
                "SELECT status FROM approvals WHERE project=? AND requester='approver'", (str(project),)).fetchone()
            self.assertEqual(approval[0], "pending")

            self.assertEqual(workspace.agents(other), ["coordinator", "keep-done"])
            self.assertEqual([(row[1], row[2]) for row in workspace.tasks(other)], [("done", "Other done")])
            self.assertEqual({row[0] for row in workspace.db.execute(
                "SELECT call_id FROM children WHERE project=?", (str(other),))}, {"keep-job"})

            tree = app.query_one(Tree)
            node_keys = {node.data for node in tree_nodes(tree.root) if isinstance(node.data, tuple)}
            self.assertNotIn((project, "done-worker"), node_keys)
            self.assertIn((project, "coordinator"), node_keys)

            again = commands.run(app, "/clean stopped-agents")
            await pilot.pause(0.2)
            self.assertIn("closed 0 worker(s)", again)
            self.assertIn("cleared 0 done task(s)", again)
            self.assertIn("removed 0 finished job(s)", again)
            self.assertEqual(workspace.agents(project), agents)

            field = app.query_one("#message", MessageBox)
            field.value = "/clean bogus"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertEqual(field.value, "/clean bogus")  # invalid args keep the text and change nothing
            self.assertEqual(workspace.agents(project), agents)

    async def test_incomplete_clean_enter_only_completes(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("done-worker", "claude", "")])
        workspace.add(project, "done-worker", "Done-worker", "finished")
        task = workspace.add_task(project, "Done task")
        workspace.update_task(project, task, status="done")
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.3)
            field = app.query_one("#message", MessageBox)
            with mock.patch.object(app, "clean_stopped_agents", wraps=app.clean_stopped_agents) as clean:
                for partial in ("/clean", "/clean s", "/clean x"):
                    field.value = partial
                    await pilot.pause(0.1)
                    await pilot.press("enter")
                    await pilot.pause(0.2)
                    # Incomplete or inexact commands only complete or stay, never run.
                    self.assertIn(field.value, ("/clean stopped-agents ", partial))
                    clean.assert_not_called()
                    self.assertIn("done-worker", workspace.agents(project))
                    self.assertEqual([(row[1], row[2]) for row in workspace.tasks(project)],
                                     [("done", "Done task")])

                field.value = "/clean stopped-agents"
                await pilot.pause(0.1)
                await pilot.press("enter")  # the exact command runs
                await pilot.pause(0.2)
                clean.assert_called_once_with(project)
                self.assertNotIn("done-worker", workspace.agents(project))
                self.assertEqual(workspace.tasks(project), [])

    async def test_sidebar_selection(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                workspace.add_workers(project, [(name, "codex", "") for name in ("a", "b", "c", "d")])
                await pilot.pause(0.5)
                tree, field = app.query_one("#agents"), app.query_one("#message", MessageBox)
                marked = lambda: sorted(name for _, name in app.marks)

                async def click(line, **keys):  # line 0 is the project, 1 the coordinator, then a..d
                    await pilot.click("#agents", offset=(8, line), **keys)
                    await pilot.pause(0.2)

                await click(1, control=True)
                self.assertEqual(marked(), [])
                await click(2, control=True)
                await click(4, control=True)
                self.assertEqual(marked(), ["a", "c"])
                await click(5, control=True)
                await click(5, control=True)  # toggles off again
                self.assertTrue(tree.has_focus)
                await pilot.press("delete")
                await pilot.pause(0.2)
                self.assertIn("a, c", app.screen.question)
                await pilot.press("y")
                await pilot.pause(0.3)
                self.assertEqual(workspace.agents(project), ["coordinator", "b", "d"])

                # Shift+click: from the last clicked worker to this one; a plain click clears.
                await click(2)
                self.assertEqual(marked(), [])
                await click(3, shift=True)
                self.assertEqual(marked(), ["b", "d"])
                await click(2)
                self.assertEqual(marked(), [])

                workspace.add_workers(project, [("e", "codex", "")])
                await pilot.pause(0.3)
                field.focus()
                field.value = "xy"
                field.move_cursor((0, 0))
                await pilot.pause(0.2)
                self.assertTrue(field.has_focus)
                await pilot.press("delete")
                self.assertEqual(field.value, "y")  # deletes text, closes nothing
                self.assertNotIsInstance(app.screen, Confirm)

                await pilot.press("ctrl+o")
                self.assertTrue(tree.has_focus)
                tree.move_cursor(app.nodes[project, "coordinator"])
                await pilot.press("shift+down", "shift+down", "shift+down")
                self.assertEqual(marked(), ["b", "d", "e"])
                await pilot.press("shift+up")
                self.assertEqual(marked(), ["b", "d"])
                await pilot.press("escape")
                self.assertEqual(marked(), [])
                await pilot.press("up", "up", "up")  # plain arrows only move
                tree.move_cursor(app.nodes[project, "b"])
                await pilot.press("shift+down", "shift+down")
                self.assertEqual(marked(), ["b", "d", "e"])
                self.assertNotIn((project, "coordinator"), app.marks)
                await pilot.press("escape", "backspace")  # nothing selected: the highlighted worker
                await pilot.pause(0.2)
                self.assertIn("Will close: e\n", app.screen.question)
                await pilot.press("n")
        finally:
            workspace.close()

    async def test_tasks_screen_badge_and_builtin_skill(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        links = [project / folder / "agenthandler-tasks" for folder in (".claude/skills", ".agents/skills")]
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.3)
                self.assertTrue(all(link.is_symlink() and (link / "SKILL.md").is_file() for link in links))
                field = app.query_one("#message", MessageBox)
                badge = app.query_one("#badge")
                self.assertFalse(badge.display)
                workspace.add_task(project, "First", owner="docs")
                workspace.add(project, "coordinator", "Coordinator", 'Ok.\n```tasks\n[{"add": "x"}]\n```')
                await pilot.pause(0.5)
                self.assertTrue(badge.display)
                self.assertIn("●1", str(badge.render()))
                self.assertEqual(app.chats[app.shown].items[-1][2], "Ok.")

                await pilot.press("f7")  # while typing
                await pilot.pause(0.3)
                self.assertIsInstance(app.screen, TasksScreen)
                self.assertFalse(badge.display)
                await pilot.press("space")
                self.assertEqual(workspace.task(project, 1)[1], "done")
                await pilot.press("x", "s")
                self.assertEqual(workspace.task(project, 1)[1], "in-progress")
                await pilot.press("a")
                await pilot.press(*"Second", "enter")
                await pilot.pause(0.3)
                self.assertEqual([row[2] for row in app.screen.rows], ["Second", "First"])
                await pilot.press("delete", "y")
                await pilot.pause(0.3)
                self.assertEqual(len(workspace.tasks(project)), 1)
                await pilot.press("escape")
                await pilot.pause(0.5)
                self.assertFalse(badge.display)  # own changes do not flash

                field.value = "/skill off agenthandler-tasks"
                await pilot.press("enter")
                await pilot.pause(0.3)
                self.assertFalse(any(link.is_symlink() for link in links))
                app.load_builtin_skills(project)
                self.assertFalse(any(link.is_symlink() for link in links))
                field.value = "/skill load agenthandler-tasks"
                await pilot.press("enter")
                await pilot.pause(0.3)
                self.assertTrue(all(link.is_symlink() for link in links))
        finally:
            workspace.close()

    async def test_project_picker_new_folder_keys(self):
        base = Path(tempfile.mkdtemp()).resolve()
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [base])
        try:
            with mock.patch.object(Path, "home", return_value=base):
                async with app.run_test(size=(140, 40)) as pilot:
                    await pilot.press("f2")
                    await pilot.pause(0.2)
                    await pilot.press("n")
                    await pilot.pause(0.1)
                    await pilot.press(*"fresh", "enter", "enter")
                    await pilot.pause(0.2)
                    self.assertTrue((base / "fresh").is_dir())
                    self.assertEqual(app.project, base / "fresh")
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

    async def test_context_in_header(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                header = app.query_one("#header")
                self.assertNotIn("ctx", str(header.render()))  # unknown: nothing shown
                workspace.context[(project, "coordinator")] = 85000
                app.tick()
                await pilot.pause()
                self.assertIn("ctx 85k", str(header.render()))
                workspace.context[(project, "coordinator")] = 120000
                app.tick()
                await pilot.pause()
                self.assertIn("ctx 120k", str(header.render()))
        finally:
            workspace.close()

    async def test_idle_ticks_do_not_update_the_header_or_relayout(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        for _ in range(60):
            workspace.add(project, "coordinator", "You", "Repeated message")
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.5)  # settled: the first render is done
            header = app.query_one("#header")
            with mock.patch.object(header, "update", wraps=header.update) as update, \
                    mock.patch.object(app.screen, "_refresh_layout", wraps=app.screen._refresh_layout) as layout:
                for _ in range(5):  # no state change: the tick must not touch the header or lay out the chat
                    app.tick()
                    await pilot.pause(0.25)
                self.assertEqual(update.call_count, 0)
                self.assertEqual(layout.call_count, 0)
                workspace.context[project, "coordinator"] = 85000  # a real change still redraws it
                app.tick()
                await pilot.pause(0.25)
                self.assertEqual(update.call_count, 1)
                self.assertEqual(layout.call_count, 0)  # the header has a fixed height
                self.assertIn("ctx 85k", str(header.render()))

    async def test_idle_tick_skips_unchanged_sidebar_labels(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("w1", "claude", ""), ("w2", "claude", "")])
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            node_type = type(app.nodes[project, None])
            original, calls = node_type.set_label, []

            def counting(node, label):
                calls.append(str(label))
                return original(node, label)

            with mock.patch.object(node_type, "set_label", counting):
                for _ in range(2):  # idle ticks: nothing changed, so no row is rebuilt
                    calls.clear()
                    app.tick()
                    await pilot.pause(0.25)
                    self.assertEqual(calls, [])
                workspace.save_setting(project, "coordinator", "claude")  # a real change still shows
                app.tick()
                await pilot.pause(0.25)
                self.assertEqual(calls, ["○ coordinator  claude / default"])

    async def test_responsive_sidebar_at_80_columns(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                self.assertGreaterEqual(app.query_one("#message", MessageBox).size.width, 40)
                self.assertLess(app.query_one("#side").size.width, 62)  # shrank from the old fixed 62
                # Every footer hint stays within the 80-column width (the footer wraps to more rows).
                keys = app.query("TwoLineFooter FooterKey")
                self.assertTrue(keys)
                self.assertTrue(all(key.region.right <= 80 for key in keys))
        finally:
            workspace.close()

    async def test_header_keeps_ctx_at_120_columns(self):
        base = Path(tempfile.mkdtemp())
        project = base / "webshop"
        project.mkdir()
        workspace = Workspace(":memory:", demo=True)
        # A long route stretches the title past one line so the ellipsis must kick in first.
        workspace.save_setting(project, "coordinator", "opencode")
        workspace.save_setting(project, "coordinator_model:opencode", "deepseek/deepseek-v4-pro")
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                workspace.context[(project, "coordinator")] = 120000
                app.tick()
                await pilot.pause()
                header = app.query_one("#header")
                self.assertIn("ctx 120k", str(header.render()))
                self.assertEqual(header.region.height, 1)  # the title gives way, never the ctx
        finally:
            workspace.close()

    async def test_clear_starts_a_fresh_session(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def command(text):
                    field.value = text
                    await pilot.press("enter")
                    await pilot.pause(0.3)

                with workspace.db:
                    workspace.db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?)",
                                         (str(project), "coordinator", "demo", "", "sess-1"))
                await command("/clear")
                with workspace.db:
                    row = workspace.db.execute("SELECT 1 FROM sessions WHERE project=? AND role=?",
                                               (str(project), "coordinator")).fetchone()
                self.assertIsNone(row)
                self.assertIn(("System", "Context cleared. The next message starts a fresh session."),
                              workspace.history(project, "coordinator"))
                workspace.active[(project, "coordinator")] = ("demo", "")  # pretend a turn is running
                workspace.started[(project, "coordinator")] = 0.0
                await command("/clear")
                self.assertEqual(field.value, "/clear")  # refused, kept to fix
                del workspace.active[(project, "coordinator")]
                del workspace.started[(project, "coordinator")]
        finally:
            workspace.close()

    async def test_compact_summarizes_and_starts_fresh(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                field = app.query_one("#message", MessageBox)

                async def command(text):
                    field.value = text
                    await pilot.press("enter")
                    await pilot.pause(0.3)

                with workspace.db:
                    workspace.db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?)",
                                         (str(project), "coordinator", "demo", "", "sess-1"))
                await command("/compact")
                await settle(app, pilot, lambda: not workspace.active
                             and bool(workspace.setting(project, "summary:coordinator")))
                self.assertTrue(workspace.setting(project, "summary:coordinator"))
                with workspace.db:
                    row = workspace.db.execute("SELECT 1 FROM sessions WHERE project=? AND role=?",
                                               (str(project), "coordinator")).fetchone()
                self.assertIsNone(row)
                self.assertIn(("System", "Compacted: the next message starts a fresh session with the summary."),
                              workspace.history(project, "coordinator"))
                prompt = workspace.prompt(project, "coordinator", "You", "hi", False)
                self.assertIn("Summary of the earlier conversation", prompt)
                self.assertNotIn("Earlier conversation with this agent", prompt)
        finally:
            workspace.close()

    async def test_autocompact_triggers_over_threshold(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        app = AgentHandler(workspace, [project])
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                field = app.query_one("#message", MessageBox)
                workspace.save_setting("", "autocompact", "1000")
                workspace.context[(project, "coordinator")] = 5000
                field.value = "hello"
                await pilot.press("enter")
                await settle(app, pilot, lambda: not workspace.active
                             and bool(workspace.setting(project, "summary:coordinator")))
                history = workspace.history(project, "coordinator")
                self.assertTrue(any(author == "System" and "Auto-compacting" in body for author, body in history))
                self.assertTrue(any(author == "System" and "Compacted:" in body for author, body in history))
        finally:
            workspace.close()

    async def test_project_knowledge_folds_expands_and_remembers(self):
        project, other = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        (project / "AGENTS.md").write_text("# Rules\n")
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project, other])
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.2)
            widget = app.query_one("#knowledge")
            folded = str(widget.render())
            self.assertIn("Project knowledge", folded)
            self.assertNotIn("AGENTS.md", folded)
            self.assertEqual(len(folded.strip().splitlines()), 1)

            await pilot.press("ctrl+k")
            await pilot.pause(0.1)
            self.assertFalse(app.knowledge_folded)
            self.assertEqual(workspace.setting(project, "knowledge_folded"), "0")
            expanded = str(widget.render())
            self.assertIn("AGENTS.md", expanded)
            self.assertIn("Skills:", expanded)
            self.assertGreater(len(expanded.strip().splitlines()), 1)

            await pilot.click("#knowledge")
            await pilot.pause(0.1)
            self.assertTrue(app.knowledge_folded)
            self.assertEqual(workspace.setting(project, "knowledge_folded"), "1")
            self.assertEqual(len(str(widget.render()).strip().splitlines()), 1)

            await pilot.press("ctrl+k")  # remember expanded for this project
            app.select(other, "coordinator")
            await pilot.pause(0.1)
            self.assertTrue(app.knowledge_folded)  # the other project still has the default folded state
            app.select(project, "coordinator")
            await pilot.pause(0.1)
            self.assertFalse(app.knowledge_folded)
            self.assertIn("AGENTS.md", str(widget.render()))

        restarted = AgentHandler(workspace, [project])
        async with restarted.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.2)
            self.assertFalse(restarted.knowledge_folded)
            self.assertIn("AGENTS.md", str(restarted.query_one("#knowledge").render()))
            await pilot.press("ctrl+k")
            await pilot.pause(0.1)
            self.assertTrue(restarted.knowledge_folded)
            self.assertEqual(workspace.setting(project, "knowledge_folded"), "1")
            await pilot.press("f4")
            self.assertIsInstance(restarted.screen, ProjectScreen)
        restarted_again = AgentHandler(workspace, [project])
        async with restarted_again.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.2)
            self.assertTrue(restarted_again.knowledge_folded)
            self.assertEqual(len(str(restarted_again.query_one("#knowledge").render()).strip().splitlines()), 1)


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16


class ScreenshotTest(unittest.IsolatedAsyncioTestCase):
    async def test_clipboard_screenshot_attaches_while_text_paste_stays_intact(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.1)
            field = app.query_one("#message", MessageBox)
            bar = app.query_one("#attachments", Horizontal)
            self.assertFalse(bar.display)
            with mock.patch("agenthandler.clipboard.read_clipboard_image", return_value=(PNG_BYTES, "screenshot.png")):
                await pilot.press("ctrl+v")
                await settle(app, pilot, lambda: len(app.attachments) == 1)
            await pilot.pause(0.1)
            self.assertTrue(bar.display)
            chips = list(bar.query("Static"))
            self.assertEqual(len(chips), 1)
            self.assertIn("screenshot.png", str(chips[0].render()))
            staged = app.attachments[0].path
            self.assertTrue(staged.exists())
            await pilot.click(chips[0])
            await settle(app, pilot, lambda: not app.attachments)
            self.assertFalse(bar.display)
            self.assertFalse(staged.exists())

            app._clipboard = "ordinary text"
            with mock.patch("agenthandler.clipboard.read_clipboard_image", return_value=None):
                await pilot.press("ctrl+v")
                await settle(app, pilot, lambda: field.value == "ordinary text")
            self.assertEqual(field.value, "ordinary text")

    async def test_late_clipboard_capture_is_dropped_after_switching_agent(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.1)

            def slow(*args, **kwargs):
                app.role = "other"  # the user selected another agent while the capture ran
                return PNG_BYTES, "late.png"
            with mock.patch("agenthandler.clipboard.read_clipboard_image", side_effect=slow):
                await pilot.press("ctrl+v")
                await pilot.pause(0.5)
            self.assertEqual(app.attachments, [])

    async def test_attached_file_is_snapshotted_so_later_edits_are_not_sent(self):
        project = Path(tempfile.mkdtemp())
        shot = project / "shot.png"
        shot.write_bytes(PNG_BYTES)
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.1)
            app.attach_paths([shot])
            shot.write_bytes(b"swapped")
            self.assertEqual(app.attachments[0].path.read_bytes(), PNG_BYTES)

    async def test_pasted_and_typed_paths_attach_and_invalid_images_warn(self):
        project = Path(tempfile.mkdtemp())
        image = project / "shot.png"
        image.write_bytes(PNG_BYTES)
        gif = project / "anim.gif"
        gif.write_bytes(b"GIF89a")
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        notified = []
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.1)
            field = app.query_one("#message", MessageBox)
            bar = app.query_one("#attachments", Horizontal)
            await field._on_paste(textual_events.Paste(str(image)))
            await pilot.pause(0.1)
            self.assertEqual([item.name for item in app.attachments], ["shot.png"])
            self.assertEqual(field.value, "")
            app.remove_attachment(0)
            await field._on_paste(textual_events.Paste(image.as_uri()))
            await pilot.pause(0.1)
            self.assertEqual([item.name for item in app.attachments], ["shot.png"])
            app.remove_attachment(0)
            await field._on_paste(textual_events.Paste("not a path"))
            await pilot.pause(0.1)
            self.assertEqual(field.value, "not a path")
            self.assertFalse(app.attachments)

            field.value = str(image)
            await pilot.press("enter")
            await pilot.pause(0.1)
            self.assertEqual([item.name for item in app.attachments], ["shot.png"])
            self.assertEqual(field.value, "")
            self.assertTrue(bar.display)

            # The demo route cannot attach images; feedback is shown and the pending file is kept.
            app.notify = lambda message, **kwargs: notified.append(str(message))
            field.value = "describe this"
            await pilot.press("enter")
            await pilot.pause(0.1)
            self.assertTrue(any("Demo mode cannot attach images" in message for message in notified), notified)
            self.assertEqual(workspace.history(project, "coordinator"), [])
            self.assertEqual(field.value, "describe this")
            self.assertEqual(len(app.attachments), 1)
            field.value = ""
            await pilot.press("backspace")
            await pilot.pause(0.1)
            self.assertFalse(app.attachments)

            field.value = str(gif)
            await pilot.press("enter")
            await pilot.pause(0.1)
            self.assertTrue(any("only PNG and JPEG" in message for message in notified), notified)
            self.assertFalse(app.attachments)

    async def test_codex_turn_receives_a_private_snapshot_then_cleans_it_up(self):
        project = Path(tempfile.mkdtemp())
        image = project / "shot.png"
        image.write_bytes(PNG_BYTES)
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = AgentHandler(workspace, [project])
        captured = []

        class FakeTransport:
            thread_id = None

            def __init__(self, emit, stop, prompt, cwd, images=(), **kwargs):
                self.emit = emit
                captured.append({
                    "attachments": list(images), "prompt": prompt,
                    "exists": [path.exists() for path in images],
                    "modes": [path.stat().st_mode & 0o777 for path in images],
                    "data": [path.read_bytes() for path in images],
                })

            def spawn(self):
                return mock.Mock()

            def run(self):
                self.emit("text", "ok")

        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.1)
            workspace.demo = False
            workspace.save_setting(project, "coordinator", "codex")
            field = app.query_one("#message", MessageBox)
            field.value = str(image)
            await pilot.press("enter")
            await pilot.pause(0.1)
            field.value = "What is in this screenshot?"
            with mock.patch("agenthandler.codex_transport.CodexTransport", FakeTransport):
                await pilot.press("enter")
                await settle(app, pilot, lambda: captured and not workspace.active)
            snapshot = captured[0]["attachments"][0]
            self.assertNotEqual(snapshot, image.resolve())
            self.assertEqual(captured[0]["exists"], [True])
            self.assertEqual(captured[0]["modes"], [0o600])
            self.assertEqual(captured[0]["data"], [PNG_BYTES])
            self.assertIn("What is in this screenshot?", captured[0]["prompt"])
            self.assertFalse(snapshot.exists())  # kept through the turn, removed when it finished
            self.assertFalse(app.attachments)
            self.assertTrue(image.exists())


class MarkdownTest(unittest.TestCase):
    def test_only_real_urls_become_links(self):
        from .__main__ import markdown_parser
        html = markdown_parser().render("edit app.py, see https://example.com")
        self.assertIn('<a href="https://example.com">', html)
        self.assertNotIn('href="http://app.py"', html)


class ContextLabelTest(unittest.TestCase):
    def test_context_label_format_and_warning_levels(self):
        self.assertEqual(context_label(85000), ("ctx 85k", "dim"))
        self.assertEqual(context_label(120000), ("ctx 120k", "yellow"))
        self.assertEqual(context_label(160000), ("ctx 160k", "red"))


class ChildWorkspaceTest(unittest.TestCase):
    def test_one_status_update_closes_loop_siblings(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        for i, letter in enumerate(("A", "B", "C", "D")):
            workspace.child(project, "helper", {"id": "t" if i == 0 else f"t#{i}",
                                                "label": "deepseek-flash",
                                                "brief": f"$(cat /tmp/ins2/{letter}.txt)"})
        workspace.child(project, "helper", {"id": "t", "status": "ok", "result": "r"})
        rows = workspace.children(project, "helper")
        self.assertEqual([row[3] for row in rows], ["ok", "ok", "ok", "ok"])
        self.assertEqual([row[1] for row in rows], ["deepseek-flash"] * 4)

    def test_child_label_displays_unknown_outcome_distinctly(self):
        unknown = child_label((1, "helper", "brief", "unknown", "", 0, 1))
        failed = child_label((1, "helper", "brief", "error", "boom", 0, 1))
        done = child_label((1, "helper", "brief", "ok", "ok", 0, 1))
        self.assertIn("?", unknown.plain)
        self.assertNotIn("✗", unknown.plain)
        self.assertNotIn("✓", unknown.plain)
        self.assertIn("✗", failed.plain)
        self.assertIn("✓", done.plain)


if __name__ == "__main__":
    asyncio.run(unittest.main())


class ModelRefreshCommandTest(unittest.TestCase):
    class FakeApp:
        def __init__(self, workspace, project):
            self.workspace = workspace
            self.project = project
            self.role = "coordinator"
            self.notified = []

        def notify(self, message, **kwargs):
            self.notified.append(message)

    @staticmethod
    def done_result(ids, status="success", source="provider-protocol", error=""):
        future = Future()
        future.set_result({"ids": list(ids), "metadata": {}, "source": source, "status": status,
                           "error": error, "upstream_freshness": "unknown"})
        return future

    def test_command_listing_completion_validation_and_immediate_all_refresh(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=False)
        self.addCleanup(workspace.close)
        workspace.save_setting(project, "coordinator", "claude")
        workspace.save_setting(project, "model:deepseek", "deepseek-flash")
        app = self.FakeApp(workspace, project)

        self.assertIn("refresh-models", commands.COMMANDS)
        self.assertIn("PROVIDER|all", commands.COMMANDS["refresh-models"][0])
        self.assertEqual([text for text, _ in commands.candidates(app, "/refresh-models ")],
                         [f"/refresh-models {name} " for name in
                          ("codex", "claude", "opencode", "deepseek", "ollama", "all")])
        for text in ("/refresh-models", "/refresh-models claude", "/refresh-models all"):
            self.assertTrue(commands.ready(text), text)
        for text in ("/refresh-models nope", "/refresh-models claude extra"):
            self.assertFalse(commands.ready(text), text)
            with self.assertRaisesRegex(ValueError, "Usage: /refresh-models"):
                commands.run(app, text)

        fetch = mock.Mock(side_effect=lambda proj, provider: self.done_result(
            [f"{provider}-model"]))
        with mock.patch.object(workspace, "fetch_models", fetch):
            message = commands.run(app, "/refresh-models")
            self.assertIn("Refreshing claude", message)
            self.assertEqual(fetch.call_count, 1)
            self.assertTrue(any("claude:" in text and "discovery completed" in text and "1 model" in text
                                for text in app.notified), app.notified)
            # Manual force refresh starts again once the previous request finished.
            app.notified.clear()
            self.assertIn("Refreshing claude", commands.run(app, "/refresh-models claude"))
            self.assertEqual(fetch.call_count, 2)

            # "all" refreshes configured providers only and reports skipped ones.
            app.notified.clear()
            message = commands.run(app, "/refresh-models all")
            self.assertIn("refreshing claude, deepseek", message)
            self.assertIn("skipping unconfigured codex, opencode, ollama", message)
            self.assertEqual(fetch.call_count, 4)
            report = [text for text in app.notified if "Model refresh results:" in text]
            self.assertEqual(len(report), 1, app.notified)
            for line in ("claude: discovery completed", "deepseek: discovery completed",
                         "codex: skipped (not configured)", "opencode: skipped (not configured)",
                         "ollama: skipped (not configured)"):
                self.assertIn(line, report[0])

    def test_stale_and_fallback_status_report_age_and_single_provider_states(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=False)
        self.addCleanup(workspace.close)
        app = self.FakeApp(workspace, project)
        with mock.patch.object(workspace, "fetch_models",
                               side_effect=lambda proj, provider: self.done_result(
                                   ["opencode-model"], status="fallback", source="bundled",
                                   error="CLI unavailable")):
            app.notified.clear()
            message = commands.run(app, "/refresh-models opencode")
            self.assertIn("Refreshing opencode", message)
        self.assertTrue(any("cached/bundled fallback" in text and "opencode" in text
                            for text in app.notified), app.notified)
        status = workspace.model_catalog_status(project, "opencode")
        self.assertEqual(status["status"], "fallback")
        self.assertIsNone(status["refreshed_at"])

        # A stale last-good entry displays its last-success age.
        workspace.save_setting(project, "coordinator", "claude")
        with mock.patch.object(workspace, "fetch_models",
                               side_effect=lambda proj, provider: self.done_result(["claude-model"])):
            commands.run(app, "/refresh-models claude")
        scope = workspace.model_scope(project, "claude")
        old = time.time() - 2 * 3600
        with workspace.db:
            workspace.db.execute("UPDATE model_catalogs SET refreshed_at=? WHERE scope=?", (old, scope))
        fresh_summary = commands.model_catalog_summary(workspace, project, "claude")
        self.assertIn("discovery completed", fresh_summary)
        self.assertIn("2h ago", fresh_summary)
        old = time.time() - 25 * 3600
        with workspace.db:
            workspace.db.execute("UPDATE model_catalogs SET refreshed_at=? WHERE scope=?", (old, scope))
        summary = commands.model_catalog_summary(workspace, project, "claude")
        self.assertIn("stale last-good retained", summary)
        self.assertIn("1d ago", summary)
        self.assertIn("1 model", summary)

    def test_demo_refresh_is_skipped_without_provider_discovery(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        app = self.FakeApp(workspace, project)
        with mock.patch.object(workspace, "fetch_models",
                               side_effect=AssertionError("demo mode must not discover")) as fetch:
            self.assertEqual(commands.run(app, "/refresh-models"), "Model refresh skipped in demo mode.")
            self.assertEqual(commands.run(app, "/refresh-models all"), "Model refresh skipped in demo mode.")
            self.assertEqual(workspace.model_list("claude", project=project), [])
            self.assertEqual(fetch.call_count, 0)


class ClosedWorkerNameCommandTest(unittest.TestCase):
    class FakeApp:
        def __init__(self, workspace, project):
            self.workspace = workspace
            self.project = project
            self.role = "coordinator"
            self.selected = []

        def select(self, project, role):
            self.selected.append((project, role))

    def test_new_reuses_a_closed_name_by_assigning_selecting_and_reporting_the_suffix(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        self.addCleanup(workspace.close)
        workspace.add_workers(project, [("helper", "claude", "sonnet")])
        workspace.close_agent(project, "helper")
        app = self.FakeApp(workspace, project)
        message = commands.run(app, "/new helper claude sonnet")
        self.assertIn("helper was closed", message)
        self.assertIn("helper-2", message)
        self.assertEqual(workspace.route(project, "helper-2"), ("claude", "sonnet"))
        self.assertEqual(app.selected, [(project, "helper-2")])
        self.assertNotIn("helper", workspace.agents(project))
        with self.assertRaisesRegex(ValueError, "already exists"):
            commands.run(app, "/new helper-2 claude sonnet")
