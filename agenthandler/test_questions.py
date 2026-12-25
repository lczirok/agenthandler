import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from textual.widgets import Input

from . import questions
from .__main__ import AgentHandler
from .questions_panel import QuestionsPanel
from .test_workspace import reply, setUpModule, tearDownModule  # noqa: F401  (offline module fixtures)
from .workspace import Workspace


def block(*entries):
    return "```questions\n" + json.dumps(list(entries)) + "\n```"


class QuestionsTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.db = self.project / "state.db"
        self.open()

    def open(self):
        self.workspace = Workspace(self.db, demo=True)
        self.addCleanup(self.workspace.close)

    def ask(self, *entries, role="coordinator"):
        reply(self.workspace, self.project, role, "Hm.\n" + block(*entries))

    def listed(self):
        return [row[1] for row in questions.open_questions(self.workspace, self.project)]

    def test_question_is_saved_once_and_listed_in_the_prompt(self):
        self.ask({"ask": "Which port?"}, {"ask": "which  port?"})
        self.assertEqual(self.listed(), ["Which port?"])
        self.assertIn("#1 Which port?", self.workspace.prompt(self.project, "coordinator", "You", "go", True))

    def test_close_withdraws_a_question(self):
        self.ask({"ask": "Which port?"})
        self.ask({"close": 1})
        self.assertEqual(self.listed(), [])

    def hold_turns(self):
        """Start turns without running a CLI; end() finishes one."""
        patcher = mock.patch.object(self.workspace.pool, "submit")
        patcher.start()
        self.addCleanup(patcher.stop)

    def end(self, error=None):
        key = self.project, "coordinator"
        self.workspace.incoming.put((key, "error", error) if error else (key, "text", "ok"))
        self.workspace.incoming.put((key, "done", None))
        self.workspace.update()

    def state(self):
        return [(row[2], row[3]) for row in questions.open_questions(self.workspace, self.project)]

    def test_answer_is_decided_only_when_its_turn_succeeds(self):
        self.ask({"ask": "Which port?"})
        self.hold_turns()
        questions.answer(self.workspace, self.project, 1, "8080")
        author, body = self.workspace.history(self.project, "coordinator")[-1]
        self.assertEqual(author, "You")
        self.assertIn("Which port?", body)
        self.assertIn("8080", body)
        self.assertEqual(self.state(), [("8080", True)])
        with self.assertRaises(ValueError):
            questions.answer(self.workspace, self.project, 1, "8080")
        self.end()
        self.assertEqual(self.listed(), [])
        self.assertEqual(questions.answered(self.workspace, self.project), [(1, "Which port?", "8080")])

    def test_missing_cli_leaves_the_question_open_with_the_answer(self):
        self.ask({"ask": "Which port?"})
        with mock.patch("agenthandler.providers.command", return_value=(["/no/such/cli"], "")):
            questions.answer(self.workspace, self.project, 1, "8080")
            deadline = time.monotonic() + 10
            while self.workspace.active and time.monotonic() < deadline:
                time.sleep(0.02)
                self.workspace.update()
        self.assertEqual(self.state(), [("8080", False)])

    def test_dropped_queued_answer_stays_open_after_reopening(self):
        self.ask({"ask": "Which port?"})
        self.hold_turns()
        self.workspace.submit(self.project, "coordinator", "busy")
        questions.answer(self.workspace, self.project, 1, "8080")
        self.workspace.halt(self.project, "coordinator")
        self.end("Turn interrupted.")
        self.assertEqual(self.state(), [("8080", False)])
        self.workspace.close()
        self.open()
        self.assertEqual(self.state(), [("8080", False)])

    def test_answer_queued_behind_a_turn_that_cannot_start_is_not_stranded(self):
        self.ask({"ask": "Which port?"})
        self.hold_turns()
        self.workspace.submit(self.project, "coordinator", "busy")
        self.workspace.submit(self.project, "coordinator", "ahead")
        questions.answer(self.workspace, self.project, 1, "8080")
        self.workspace.route = mock.Mock(side_effect=ValueError("no route"))
        self.end()
        self.assertEqual(self.state(), [("8080", False)])

    def steer_answer(self):
        self.ask({"ask": "Which port?"})
        self.hold_turns()
        self.workspace.submit(self.project, "coordinator", "busy")
        transport = mock.Mock(**{"steer.return_value": "r1"})
        self.workspace.transports[self.project, "coordinator"] = transport
        questions.answer(self.workspace, self.project, 1, "8080")

    def test_confirmed_steered_answer_is_decided(self):
        self.steer_answer()
        self.workspace.incoming.put(((self.project, "coordinator"), "steer", ("r1", None)))
        self.end()
        self.assertEqual(self.listed(), [])

    def test_unconfirmed_steered_answer_stays_open_after_a_halt(self):
        self.steer_answer()
        self.workspace.halt(self.project, "coordinator")  # closing the project; the turn still succeeds
        self.end()
        self.assertEqual(self.state(), [("8080", False)])

    def test_turn_that_cannot_start_raises_and_keeps_the_answer(self):
        self.ask({"ask": "Which port?"})
        self.workspace.route = mock.Mock(side_effect=ValueError("no route"))
        with self.assertRaises(ValueError):
            questions.answer(self.workspace, self.project, 1, "8080")
        self.assertEqual(self.state(), [("8080", False)])

    def test_invalid_block_changes_nothing_and_is_reported(self):
        self.ask({"ask": "Keep me?"})
        self.ask({"close": 1}, {"ask": 5})
        self.assertEqual(self.listed(), ["Keep me?"])
        self.assertTrue(any("Invalid questions block" in body
                            for _, body in self.workspace.history(self.project, "coordinator")))

    def test_worker_block_is_ignored(self):
        self.ask({"ask": "From a worker?"}, role="lead")
        self.assertEqual(self.listed(), [])

    def test_questions_survive_reopening(self):
        self.ask({"ask": "Which port?"})
        self.workspace.close()
        self.open()
        self.assertEqual(self.listed(), ["Which port?"])


class PanelTest(unittest.IsolatedAsyncioTestCase):
    async def app_with(self, *asks):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        capture = mock.patch.object(workspace.pool, "submit")
        capture.start()
        self.addCleanup(capture.stop)
        app = AgentHandler(workspace, [project])
        questions.apply(workspace, project, "coordinator", [json.dumps([{"ask": ask} for ask in asks])])
        return app, workspace, project

    async def test_arrows_choose_another_question_from_the_answer_field(self):
        app, _, _ = await self.app_with("One?", "Two?")
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            await pilot.press("ctrl+g")
            await pilot.pause(0.3)
            field = app.query_one("#question-answer", Input)
            await pilot.press("down")
            await pilot.pause(0.2)
            self.assertEqual(field.target[1], 2)
            self.assertIs(app.focused, field)
            await pilot.press("up")
            await pilot.pause(0.2)
            self.assertEqual(field.target[1], 1)

    async def test_answer_target_moves_together_with_the_highlight(self):
        app, _, _ = await self.app_with("One?", "Two?", "Three?")
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            panel = app.query_one(QuestionsPanel)
            panel.action_move(1)  # no pause: Enter may arrive before any message is handled
            self.assertEqual(panel.field.target[1], 2)
            panel.list.action_cursor_down()
            self.assertEqual(panel.field.target[1], 3)

    async def test_answer_goes_to_the_question_it_was_typed_for(self):
        app, workspace, project = await self.app_with("One?", "Two?")
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            panel = app.query_one(QuestionsPanel)
            panel.field.value = "first"
            await panel.field.action_submit()
            await panel.field.action_submit()
            panel.select(2)  # the selection moves before the submits are handled
            await pilot.pause(0.5)
            self.assertEqual([row[2] for row in questions.open_questions(workspace, project)], ["first", None])

    async def test_panel_counts_without_stealing_focus_and_sends_the_typed_answer(self):
        project = Path(tempfile.mkdtemp())
        workspace = Workspace(":memory:", demo=True)
        capture = mock.patch.object(workspace.pool, "submit")
        capture.start()
        self.addCleanup(capture.stop)
        app = AgentHandler(workspace, [project])
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.3)
            focused, panel = app.focused, app.query_one(QuestionsPanel)
            questions.apply(workspace, project, "coordinator", ['[{"ask": "Which [port]?"}]'])
            await pilot.pause(0.5)
            self.assertEqual(panel.title, "Questions · 1 open")
            self.assertTrue(panel.collapsed)
            self.assertIs(app.focused, focused)
            await pilot.press("ctrl+g")
            await pilot.pause(0.3)
            self.assertIs(app.focused, app.query_one("#question-answer", Input))
            await pilot.press(*"8080", "enter")
            await pilot.pause(0.5)
            self.assertTrue(panel.field.disabled)  # on its way
            key = project, "coordinator"
            workspace.incoming.put((key, "text", "ok"))
            workspace.incoming.put((key, "done", None))
            await pilot.pause(0.5)
            self.assertEqual(panel.title, "Questions · 0 open")
            self.assertEqual(questions.answered(workspace, project)[0][2], "8080")


if __name__ == "__main__":
    unittest.main()
