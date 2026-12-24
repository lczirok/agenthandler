import tempfile
import unittest
from pathlib import Path

from .test_workspace import reply, setUpModule, tearDownModule  # noqa: F401  (offline module fixtures)
from .workspace import Workspace

GOAL = '```goal\n{"goal": "Ship it", "items": [{"text": "write the parser", "done": false}]}\n```'


class GoalTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        self.db = self.project / "state.db"
        self.open()

    def open(self):
        self.workspace = Workspace(self.db, demo=True)
        self.addCleanup(self.workspace.close)

    def prompt(self, resumed=True):
        return self.workspace.prompt(self.project, "coordinator", "You", "go", resumed)

    def test_saved_goal_reaches_the_next_prompt_after_reopening(self):
        reply(self.workspace, self.project, "coordinator", "Plan.\n" + GOAL)
        self.workspace.close()
        self.open()
        for resumed in (False, True):
            self.assertIn("[ ] write the parser", self.prompt(resumed))

    def test_invalid_block_keeps_the_old_checklist_and_is_reported(self):
        reply(self.workspace, self.project, "coordinator", GOAL)
        reply(self.workspace, self.project, "coordinator", '```goal\n{"goal": "x", "items": [{"done": 1}]}\n```')
        self.assertIn("write the parser", self.prompt())
        self.assertTrue(any(author == "Error" and "Invalid goal block" in body
                            for author, body in self.workspace.history(self.project, "coordinator")))

    def test_empty_items_clear_the_checklist(self):
        reply(self.workspace, self.project, "coordinator", GOAL)
        reply(self.workspace, self.project, "coordinator", '```goal\n{"goal": "", "items": []}\n```')
        self.assertNotIn("write the parser", self.prompt(False).split("Earlier conversation")[0])

    def test_worker_goal_block_has_no_effect(self):
        reply(self.workspace, self.project, "lead", "Done.\n" + GOAL)
        self.assertEqual(self.workspace.setting(self.project, "goal"), "")
        self.assertNotIn("```goal\n{", self.prompt())

    def test_quoted_block_inside_another_fence_is_not_applied(self):
        reply(self.workspace, self.project, "coordinator", GOAL)
        clear = '```goal\n{"items": []}\n```'
        for fence in ("````", "~~~"):
            reply(self.workspace, self.project, "coordinator", f"{fence}markdown\n{clear}\n{fence}")
        self.assertIn("write the parser", self.prompt())

    def test_unencodable_text_is_rejected(self):
        for bad in ("\\u0000", "\\ud800"):
            reply(self.workspace, self.project, "coordinator",
                  '```goal\n{"goal": "a%s", "items": [{"text": "b"}]}\n```' % bad)
            self.assertEqual(self.workspace.setting(self.project, "goal"), "")

    def test_one_bad_block_leaves_the_checklist_untouched(self):
        reply(self.workspace, self.project, "coordinator", GOAL)
        clear = '```goal\n{"items": []}\n```'
        bad = '```goal\n{"goal": 123, "items": []}\n```'
        reply(self.workspace, self.project, "coordinator", bad)
        reply(self.workspace, self.project, "coordinator", clear + "\n" + bad)
        self.assertIn("write the parser", self.prompt())

    def test_resumed_prompt_says_the_goal_is_gone(self):
        reply(self.workspace, self.project, "coordinator", GOAL)
        reply(self.workspace, self.project, "coordinator", '```goal\n{"items": []}\n```')
        self.assertIn("No saved goal.", self.prompt())


if __name__ == "__main__":
    unittest.main()
