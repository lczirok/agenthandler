"""The foldable panel where the user answers the coordinator's questions."""

import sqlite3

from rich.text import Text
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Collapsible, Input, OptionList, Static
from textual.widgets.option_list import Option

from . import questions


class AnswerField(Input):
    target = None  # (project, question id) this field is answering

    class Answer(Message):
        def __init__(self, target, text):
            super().__init__()
            self.target, self.text = target, text

    async def action_submit(self):
        # Bound at the key press: a second quick Enter must not reach the next question.
        self.post_message(self.Answer(self.target, self.value.strip()))


class QuestionList(OptionList):
    def __init__(self, on_move, **kwargs):
        super().__init__(**kwargs)
        self.on_move = on_move

    def watch_highlighted(self, highlighted):
        # Not through OptionHighlighted: a quick Enter could overtake that message.
        super().watch_highlighted(highlighted)
        if highlighted is not None:
            self.on_move(highlighted)


class QuestionsPanel(Collapsible):
    DEFAULT_CSS = """
    QuestionsPanel { padding: 0; border-top: solid $primary-darken-2; background: transparent; }
    QuestionsPanel Contents { padding: 0 1; }
    QuestionsPanel OptionList { height: auto; max-height: 6; border: none; }
    QuestionsPanel #question-history { height: auto; max-height: 8; }
    """
    BINDINGS = [Binding("escape", "app.questions", "Close", show=False),
                Binding("up", "move(-1)", show=False), Binding("down", "move(1)", show=False)]

    def __init__(self):
        self.list = QuestionList(lambda index: self.select(self.shown[1][index][0]), id="question-list")
        self.full = Static(id="question-full")
        self.field = AnswerField(id="question-answer", placeholder="Type the answer and press Enter")
        self.history = Static()
        super().__init__(self.list, self.full, self.field,
                         VerticalScroll(self.history, id="question-history", can_focus=False),
                         title="Questions · 0 open", id="questions")
        self.project, self.shown = None, None
        self.drafts = {}  # (project, question id) -> unsent text, so an answer never moves to another question

    def sync(self, workspace, project):
        """Show PROJECT's questions; never moves the focus."""
        opened, done = questions.open_questions(workspace, project), questions.answered(workspace, project)
        if self.shown == (project, opened, done):
            return
        self.shown, self.project = (project, opened, done), project
        self.title = f"Questions · {len(opened)} open"
        ids = [row[0] for row in opened]
        self.list.clear_options()
        self.list.add_options([Option(Text(f"#{question_id} {'(sending) ' if sending else ''}{ask}",
                                           no_wrap=True, overflow="ellipsis"))
                               for question_id, ask, _, sending in opened])
        old = self.field.target
        keep = old[1] if old and old[0] == project and old[1] in ids else (ids[0] if ids else None)
        self.list.highlighted = ids.index(keep) if keep is not None else None
        self.select(keep)
        history = "\n".join(f"#{question_id} {ask}\n  → {text}" for question_id, ask, text in done)
        self.history.update(Text(f"Answered:\n{history}" if done else "", "dim"))

    def select(self, question_id):
        key = None if question_id is None else (self.project, question_id)
        row = next((row for row in self.shown[1] if row[0] == question_id), None) if self.shown else None
        _, asked, saved, sending = row or (None, None, None, False)
        if key != self.field.target:
            # A withdrawn question's half-typed answer stays in drafts instead of going to the next one.
            if self.field.target:
                self.drafts[self.field.target] = self.field.value
            self.field.target = key
            self.field.value = self.drafts.get(key, saved or "")
        self.field.disabled = key is None or sending
        self.full.update(Text.assemble(asked or "No open questions.",
                                       ("\n↑/↓ other question · Enter send · Esc fold" if asked else "", "dim")))

    def action_move(self, step):
        if self.shown and self.shown[1]:
            self.list.highlighted = ((self.list.highlighted or 0) + step) % len(self.shown[1])

    def on_option_list_option_highlighted(self, event):
        event.stop()

    def on_option_list_option_selected(self, event):
        event.stop()  # the app's handler is for the command hints
        self.field.focus()

    def on_answer_field_answer(self, event):
        event.stop()
        if not event.target or not event.text:
            return
        try:
            questions.answer(self.app.workspace, *event.target, event.text)
        except (OSError, ValueError, AttributeError, sqlite3.Error) as error:
            return self.app.notify(str(error), severity="error", timeout=8, markup=False)
        self.drafts.pop(event.target, None)  # the saved answer is the draft now
        self.sync(self.app.workspace, event.target[0])
        self.list.focus()
