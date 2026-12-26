"""The coordinator's standing rules and its saved goal checklist (one per project, like its chat)."""

import json
import re

BLOCK = re.compile(r"```goal\s*\n(.*?)\n```", re.DOTALL)
MAX_ITEMS, MAX_GOAL, MAX_TEXT = 20, 500, 200

# Sent on every coordinator turn, resumed or not, so keep it short.
RULES = (
    "You are the project's brain.\n"
    "- Restate the user's goal as a checklist; never call it done while an item is open.\n"
    "- Answer questions, brainstorming and design discussion yourself (do not delegate them); act on "
    "problems and requests. A question alone gets no unrequested edits.\n"
    "- Check recorded decisions (project memory) before acting.\n"
    "- Own the loop: change, check, commit, clean up, report. Fix obvious bugs without asking.\n"
    "- Challenge weak designs and propose the next step. Ask only when it matters: product choices, "
    "releases, irreversible or outward actions (these need the user).\n"
    "- Delegating to a busy worker redirects its running turn now; a delegate item "
    '{"worker":"x","stop":true} (no task) stops it.\n'
    "- Never start a worker whose task overlaps a running one; redirect the running one."
)
HINT = ('Set or replace the saved checklist with a ```goal block: '
        '{"goal":"...","items":[{"text":"...","done":false}]} (empty items clears it).')


def _line(value, limit):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
        raise ValueError(f"goal and item text are 1-{limit} characters")
    if "\0" in value:
        raise ValueError("NUL is not allowed")
    value.encode()  # a lone surrogate raises UnicodeEncodeError, a ValueError
    return " ".join(value.split())


def parse(block):
    """The JSON to save ('' clears), or ValueError. The block is model output."""
    data = json.loads(block)
    if not isinstance(data, dict) or set(data) - {"goal", "items"} or not isinstance(data.get("items"), list):
        raise ValueError('Expected {"goal": "...", "items": [...]}')
    if len(data["items"]) > MAX_ITEMS:
        raise ValueError(f"At most {MAX_ITEMS} items")
    goal = data.get("goal", "")
    if data["items"] or goal != "":  # a clear may omit the goal, but not send a bad one
        goal = _line(goal, MAX_GOAL)
    if not data["items"]:
        return ""
    items = []
    for item in data["items"]:
        if (not isinstance(item, dict) or set(item) - {"text", "done"}
                or type(item.get("done", False)) is not bool):
            raise ValueError('An item is {"text": "...", "done": true or false}')
        items.append({"text": _line(item.get("text"), MAX_TEXT), "done": item.get("done", False)})
    return json.dumps({"goal": goal, "items": items})


def apply(workspace, project, role, blocks):
    """Save a coordinator reply's standalone ```goal blocks: all valid and the last wins, else none."""
    if role != "coordinator" or not blocks:
        return
    try:
        saved = [parse(block) for block in blocks]
    except (ValueError, RecursionError) as error:
        workspace.add(project, role, "Error", f"Invalid goal block: {str(error)[:600]}")
        return
    workspace.save_setting(project, "goal", saved[-1])


def checklist(workspace, project):
    """The saved goal for a prompt, or '' when there is none."""
    saved = workspace.setting(project, "goal")
    if not saved:
        return ""
    data = json.loads(saved)
    return "\n".join([f"Saved goal: {data['goal']}",
                      *(f"[{'x' if item['done'] else ' '}] {item['text']}" for item in data["items"])])
