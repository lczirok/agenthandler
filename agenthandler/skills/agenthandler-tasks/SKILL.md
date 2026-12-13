---
name: agenthandler-tasks
description: Use on every turn when running inside AgentHandler (the prompt starts with "Role:"). Register, start and close project tasks with a ```tasks block so the user can follow the work.
---

# Project tasks in AgentHandler

The user watches this list. Your prompt shows the open tasks as `#id [status] title (owner)`.

- Register a task when you start multi-step work, or when you find follow-up work you will not do now.
  Single-step answers need no task.
- One task per deliverable. Do not add one that is already listed.
- Mark it in-progress when you start it.
- Close it, with a short note of what was done, only once you have verified it is done.
- Never close or change another agent's task unless asked.
- The coordinator adds, assigns and closes the tasks for work it delegates. A worker given
  such a task by number marks it in-progress and reports back.

## Syntax

Put one fenced block in your reply. It is applied when your turn ends and hidden from the chat.

```tasks
[{"add": "Fix the login redirect", "notes": "optional detail"},
 {"start": 3},
 {"done": 3, "notes": "fixed in auth.py, tests pass"},
 {"update": 4, "title": "New title", "notes": "New notes"}]
```

Ids are the numbers from your prompt. A new task's id appears in your next prompt, so add it now
and start or close it on a later turn. Titles are 1-200 characters, notes up to 2000.
