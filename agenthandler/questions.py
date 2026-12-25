"""Questions the coordinator has for the user, open and answered, per project."""

import json
import re

BLOCK = re.compile(r"```questions\s*\n(.*?)\n```", re.DOTALL)
MAX_ENTRIES, MAX_OPEN, MAX_ASK = 20, 20, 500
SCHEMA = """
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, ask TEXT, answer TEXT, delivered INTEGER DEFAULT 0
    );
"""
HINT = ('Put every question or decision you need from the user in a ```questions block '
        '([{"ask":"..."},{"close":ID}]) and keep working on what does not depend on it.')


def parse(block):
    """[("ask", text) | ("close", id)], or ValueError. The block is model output."""
    data = json.loads(block)
    if not isinstance(data, list) or len(data) > MAX_ENTRIES:
        raise ValueError(f"Expected a list of at most {MAX_ENTRIES} entries")
    entries = []
    for entry in data:
        if not isinstance(entry, dict) or set(entry) not in ({"ask"}, {"close"}):
            raise ValueError('An entry is {"ask": "..."} or {"close": id}')
        if "close" in entry:
            if type(entry["close"]) is not int or not 0 < entry["close"] < 2 ** 62:
                raise ValueError("close takes a question id")
            entries.append(("close", entry["close"]))
            continue
        ask = entry["ask"]
        if not isinstance(ask, str) or not 1 <= len(ask.strip()) <= MAX_ASK:
            raise ValueError(f"A question is 1-{MAX_ASK} characters")
        if "\0" in ask:
            raise ValueError("NUL is not allowed")
        ask.encode()  # a lone surrogate raises UnicodeEncodeError, a ValueError
        entries.append(("ask", " ".join(ask.split())))
    return entries


def message(question_id, ask, answer):
    return f'Answer to your question #{question_id} "{ask}":\n{answer}'


def in_flight(workspace, project):
    """The coordinator's messages that are still on their way: queued, steered or in the running turn."""
    key = project, "coordinator"
    return [*(entry[1] for entry in workspace.pending.get(key, ())),
            *(text for text, _ in workspace.steering.get(key, {}).values()),
            *(workspace.carried.get(key, ()) if key in workspace.active else ())]


def open_questions(workspace, project):
    """[(id, ask, answer, sending)], oldest first; answer is set while sending or after a failed delivery."""
    rows = workspace.db.execute("SELECT id, ask, answer FROM questions WHERE project=? AND delivered=0 ORDER BY id",
                                (str(project),)).fetchall()
    travelling = set(in_flight(workspace, project))
    return [(*row, row[2] is not None and message(*row) in travelling) for row in rows]


def answered(workspace, project, limit=20):
    """[(id, ask, answer)], newest first."""
    return workspace.db.execute(
        "SELECT id, ask, answer FROM questions WHERE project=? AND delivered=1 ORDER BY id DESC LIMIT ?",
        (str(project), limit)).fetchall()


def delivered(workspace, project, messages):
    """A coordinator turn that carried MESSAGES succeeded: their questions are now decisions."""
    for question_id, ask, answer, _ in open_questions(workspace, project):
        if answer is not None and message(question_id, ask, answer) in messages:
            with workspace.db:
                workspace.db.execute("UPDATE questions SET delivered=1 WHERE id=?", (question_id,))


def apply(workspace, project, role, blocks):
    """Apply a coordinator reply's standalone ```questions blocks: all of them or none."""
    if role != "coordinator" or not blocks:
        return
    try:
        entries = [entry for block in blocks for entry in parse(block)]
        with workspace.db:  # raising rolls the whole reply back
            for verb, value in entries:
                opened = open_questions(workspace, project)
                if verb == "close":  # not while its answer is on the way; answered ones are the history
                    if any(row[0] == value and not row[3] for row in opened):
                        workspace.db.execute("DELETE FROM questions WHERE id=?", (value,))
                elif value.casefold() not in {row[1].casefold() for row in opened}:
                    workspace.db.execute("INSERT INTO questions(project, ask) VALUES (?, ?)", (str(project), value))
            if len(open_questions(workspace, project)) > MAX_OPEN:
                raise ValueError(f"At most {MAX_OPEN} open questions; close some first")
    except (ValueError, RecursionError) as error:
        workspace.add(project, role, "Error", f"Invalid questions block: {str(error)[:600]}")


def answer(workspace, project, question_id, text):
    """Send the answer as a user message. The question stays open until a turn carrying it succeeds."""
    row = next((row for row in open_questions(workspace, project) if row[0] == question_id), None)
    if row is None:
        raise ValueError(f"Question #{question_id} is no longer open.")
    if row[3]:
        raise ValueError(f"The answer to #{question_id} is already on its way.")
    with workspace.db:  # saved first, so a failed or dropped send keeps it
        workspace.db.execute("UPDATE questions SET answer=? WHERE id=?", (text, question_id))
    sent = message(question_id, row[1], text)
    workspace.submit(project, "coordinator", sent)
    # submit() reports a turn that could not start in the chat instead of raising.
    if sent not in in_flight(workspace, project):
        raise ValueError("The message could not be sent; see the coordinator chat.")


def prompt(workspace, project, current):
    listed = "; ".join(f"#{question_id} {ask[:80]}"
                       for question_id, ask, text, sending in open_questions(workspace, project)
                       if not sending and (text is None or message(question_id, ask, text) != current))
    return HINT + (f"\nOpen questions: {listed}" if listed else "")
