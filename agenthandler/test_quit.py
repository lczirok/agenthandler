"""Quitting terminates running agent subprocesses: python -m unittest agenthandler.test_quit"""

from pathlib import Path
import tempfile
import time
import unittest

from .workspace import Workspace


def wait_for_process(workspace, key):
    deadline = time.monotonic() + 10
    while key not in workspace.processes and time.monotonic() < deadline:
        time.sleep(0.01)
    return workspace.processes.get(key)


class QuitTest(unittest.TestCase):
    def setUp(self):
        self.workspace = Workspace(":memory:", demo=True)
        self.addCleanup(self.workspace.close)

    def start(self, command):
        """Run COMMAND through the same spawn path a real agent turn uses; return the process."""
        project = Path(tempfile.mkdtemp())
        key = project, "coordinator"
        self.workspace.active[key] = (str(project), "coordinator", "demo", "")
        self.workspace.pool.submit(self.workspace.run, key, "demo", command, "", str(project))
        process = wait_for_process(self.workspace, key)
        self.assertIsNotNone(process)
        return process

    def test_quit_terminates_a_long_running_agent(self):
        process = self.start(["sleep", "60"])
        self.assertIsNone(process.poll())
        start = time.monotonic()
        self.workspace.close()
        self.assertLess(time.monotonic() - start, 3.0)
        self.assertIsNotNone(process.poll())  # killed, not left running

    def test_quit_returns_even_when_a_descendant_holds_stdout(self):
        # A detached descendant (its own session) keeps the stdout pipe open after the
        # parent is killed; a reader that only stops on EOF would hang the quit.
        process = self.start(["sh", "-c", "setsid sleep 30 & echo started; sleep 30"])
        self.assertIsNone(process.poll())
        start = time.monotonic()
        self.workspace.close()
        self.assertLess(time.monotonic() - start, 3.0)
        self.assertIsNotNone(process.poll())


if __name__ == "__main__":
    unittest.main()
