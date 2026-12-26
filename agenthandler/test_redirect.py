import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from . import redirect
from .test_deepseek import SCRIPT, DeepSeekTest, text_chunk
from .test_workspace import delegate, setUpModule, tearDownModule  # noqa: F401  (offline module fixtures)
from .workspace import Workspace

# A stand-in CLI. It logs what it was given; NEW in its task makes it answer at once.
FAKE = r'''
import json, sys, time
log, mode = sys.argv[1], sys.argv[2]
def note(text):
    open(log, "a").write(json.dumps(text) + "\n")
def say(event):
    print(json.dumps(event), flush=True)
first = sys.stdin.readline() if mode != "plain" else sys.stdin.read()
note(first)
say({"type": "system", "session_id": "s1"})
if "NEW" not in first:
    if mode == "echo":  # takes the follow-up, as Claude does with --replay-user-messages
        second = json.loads(sys.stdin.readline())
        note(second["message"]["content"][0]["text"])
        say({"type": "user", "isReplay": True, "uuid": second["uuid"], "message": second["message"]})
    elif mode == "stale":  # answers its old task before reading the follow-up
        say({"type": "assistant", "message": {"content": [{"type": "text", "text":
             'outdated\n```tasks\n[{"add": "outdated"}]\n```'}]}})
        second = json.loads(sys.stdin.readline())
        say({"type": "user", "isReplay": True, "uuid": second["uuid"], "message": second["message"]})
    elif mode == "deaf":  # ends without ever confirming it
        sys.stdin.readline()
    else:
        time.sleep(60)
say({"type": "assistant", "message": {"content": [{"type": "text", "text": "finished"}]}})
say({"type": "result", "subtype": "success"})
'''


class RedirectTest(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp())
        offline = mock.patch("agenthandler.providers.discover_models", side_effect=OSError("offline"))
        offline.start()
        self.addCleanup(offline.stop)
        self.workspace = Workspace(self.project / "state.db")
        self.addCleanup(self.workspace.close)
        self.log = self.project / "log"

    def start(self, provider, mode):
        def command(provider_, model, session, prompt, access="project", **_):
            return [sys.executable, "-u", "-c", FAKE, str(self.log), mode], prompt
        patcher = mock.patch("agenthandler.providers.command", side_effect=command)
        patcher.start()
        self.addCleanup(patcher.stop)
        model = {"claude": "sonnet", "opencode": "deepseek/deepseek-flash"}[provider]
        delegate(self.workspace, self.project, {"worker": "w", "provider": provider, "model": model,
                                                "task": "OLD job"})
        self.until(lambda: self.given())

    def given(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def until(self, condition):
        deadline = time.monotonic() + 20
        while not condition():
            self.assertLess(time.monotonic(), deadline, self.workspace.history(self.project, "w"))
            time.sleep(0.02)
            self.workspace.update()

    def idle(self):
        key = self.project, "w"
        self.until(lambda: key not in self.workspace.active and not self.workspace.pending[key])

    def reports(self):
        return [body for author, body in self.workspace.history(self.project, "coordinator") if author == "Worker w"]

    def test_redirect_reaches_the_running_claude_turn_once(self):
        self.start("claude", "echo")
        delegate(self.workspace, self.project, {"worker": "w", "task": "NEW part"})
        self.idle()
        self.assertEqual(len(self.given()), 2)  # one process: its task, then the follow-up
        self.assertIn("NEW part", self.given()[1])
        self.assertEqual(len(self.reports()), 1)
        self.assertIn("finished", self.reports()[0])

    def test_unconfirmed_instruction_runs_after_the_turn(self):
        self.start("claude", "deaf")
        delegate(self.workspace, self.project, {"worker": "w", "task": "NEW part"})
        self.idle()
        self.assertEqual(len(self.given()), 2)  # the old turn, then one turn for the instruction
        self.assertIn("NEW part", self.given()[1])
        self.assertTrue(self.reports()[0].startswith(redirect.EARLIER))

    def test_redirect_interrupts_and_resumes_a_cli_without_follow_ups(self):
        self.start("opencode", "plain")
        delegate(self.workspace, self.project, {"worker": "w", "task": "NEW part"})
        self.idle()
        self.assertEqual(len(self.given()), 2)
        self.assertIn("OLD job", self.given()[1])
        self.assertIn("NEW part", self.given()[1])
        self.assertEqual(self.reports()[0], redirect.INTERRUPTED)
        self.assertIn("finished", self.reports()[1])
        self.assertNotIn("Error", [author for author, _ in self.workspace.history(self.project, "w")])

    def test_stop_cancels_the_turn_and_its_queue_without_a_failure_wake(self):
        self.start("opencode", "plain")
        self.workspace.pending[self.project, "w"].append(("Coordinator", "later", None, ()))
        delegate(self.workspace, self.project, {"worker": "w", "stop": True})
        self.idle()
        self.assertEqual(len(self.given()), 1)
        self.assertEqual(self.reports(), [redirect.STOPPED])
        self.assertEqual((self.workspace.wake_at, self.workspace.fail_count), ({}, {}))

    def test_codex_steer_is_not_repeated_once_accepted_and_runs_later_when_rejected(self):
        key = self.project, "w"
        for error, expected in ((None, 0), ("turn ended", 1)):
            self.workspace.pending[key].clear()
            self.workspace.active[key] = (str(self.project), "w", "codex", "")
            transport = self.workspace.transports[key] = mock.Mock(**{"steer.return_value": 7})
            redirect.send(self.workspace, self.project, "w", "NEW part")
            self.assertIn("NEW part", transport.steer.call_args.args[0])
            self.workspace.incoming.put((key, "steer", (7, error)))
            self.workspace.incoming.put((key, "done", None))
            with mock.patch.object(self.workspace, "start"):
                self.workspace.update()
            self.assertEqual(len(self.workspace.pending[key]), expected)

    def test_output_from_before_a_delivered_redirect_is_ignored(self):
        self.start("claude", "stale")
        delegate(self.workspace, self.project, {"worker": "w", "task": "NEW part"})
        self.idle()
        self.assertNotIn("outdated", self.reports()[0])
        self.assertEqual(self.workspace.tasks(self.project), [])

    def running(self, model="sonnet", provider="codex"):
        key = self.project, "w"
        self.workspace.add_workers(self.project, [("w", provider, model)])
        self.workspace.active[key] = (str(self.project), "w", provider, model)
        self.workspace.transports[key] = mock.Mock(**{"steer.return_value": 7})
        return key

    def test_frontier_turn_is_not_redirected(self):
        key = self.running("opus", "claude")
        redirect.supervise(self.workspace, *key, {"redirect": "w", "message": "NEW part"})
        with self.assertRaises(ValueError):
            redirect.check_unchanged(self.workspace, *key, {})
        self.workspace.transports[key].steer.assert_not_called()
        self.assertFalse(self.workspace.pending[key])

    def test_quoted_delegate_example_does_nothing(self):
        key = self.running()
        example = '````text\n```delegate\n[{"worker": "w", "stop": true}]\n```\n````'
        with mock.patch.object(redirect, "stop") as stop:
            self.workspace.delegate(self.project, example)
        stop.assert_not_called()

    def test_redirect_passes_a_queued_user_message(self):
        key = self.running()
        self.workspace.pending[key].append(("You", "later", None, ()))
        redirect.send(self.workspace, *key, "NEW part")
        self.workspace.transports[key].steer.assert_called_once()
        self.assertEqual([entry[1] for entry in self.workspace.pending[key]], ["later"])

    def test_unconfirmed_codex_instruction_is_reported_not_resent(self):
        key = self.running()
        redirect.send(self.workspace, *key, "NEW part")
        self.workspace.incoming.put((key, "done", None))
        with mock.patch.object(self.workspace, "start"):
            self.workspace.update()
        self.assertFalse(self.workspace.pending[key])
        self.assertIn("Delivery unconfirmed", self.reports()[0])
        self.assertTrue(self.workspace.wake_at)

    def test_indented_fence_is_acted_on(self):
        self.running()
        with mock.patch.object(redirect, "stop") as stop:
            self.workspace.delegate(self.project, '  ```delegate\n  [{"worker": "w", "stop": true}]\n  ```')
        stop.assert_called_once()

    def test_late_codex_acknowledgment_keeps_the_answer(self):
        key = self.running()
        redirect.send(self.workspace, *key, "NEW part")
        for kind, value in (("text", "the answer"), ("steer", (7, None)), ("done", None)):
            self.workspace.incoming.put((key, kind, value))
        with mock.patch.object(self.workspace, "start"):
            self.workspace.update()
        self.assertIn("the answer", self.reports()[0])

    def test_blank_model_is_redirectable_only_once_known_to_be_affordable(self):
        key = self.running("", "claude")
        del self.workspace.transports[key]
        pipe = self.workspace.pipes[key] = redirect.Pipe("")
        for model, allowed in (("", False), ("claude-opus-5-5[1m]", False), ("claude-sonnet-5-6", True)):
            pipe.read(json.dumps({"type": "system", "subtype": "init", "model": model}))
            if allowed:
                redirect.check_redirectable(self.workspace, *key)
            else:
                with self.assertRaises(ValueError):
                    redirect.check_redirectable(self.workspace, *key)


class DeepSeekFollowUpTest(DeepSeekTest):
    def test_follow_up_is_injected_before_the_next_model_call_and_confirmed(self):
        command, pipe = redirect.Pipe.open("deepseek", [sys.executable, "-I", "-u", SCRIPT], "OLD job")
        self.server.responses = [[text_chunk("first")], [text_chunk("second")]]
        request_id = pipe.steer("NEW part")
        lines = [pipe.lines.get(), pipe.lines.get()]
        result = subprocess.run(command, input="".join(lines), cwd=str(self.tmp), capture_output=True,
                                text=True, timeout=60, env=self.env())
        confirmed = [found for line in result.stdout.splitlines() if (found := pipe.read(line))]
        self.assertEqual(confirmed, [request_id], result.stdout)
        sent = [body["messages"][-1]["content"] for _, body in self.server.requests]
        self.assertEqual(sent[-1], "NEW part")


# Only the follow-up test belongs here; test_deepseek runs the inherited ones.
for _name in dir(DeepSeekTest):
    if _name.startswith("test_"):
        setattr(DeepSeekFollowUpTest, _name, None)
del DeepSeekTest

if __name__ == "__main__":
    unittest.main()
