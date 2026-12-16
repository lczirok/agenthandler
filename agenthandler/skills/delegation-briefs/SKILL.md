---
name: delegation-briefs
description: Use when writing a brief for a worker or subagent, especially to a weak model such as DeepSeek.
---

# Delegation briefs

Workers never see the chat, the task list or your reasoning. Every brief must stand alone, so
the worker can finish the job without asking you anything.

## Sections every brief needs

- **Goal** - one or two sentences on the change and why it matters.
- **Context** - the bug, the decision, or the related files the worker needs to understand.
- **Files** - exact paths, functions and classes to change, and the interfaces to keep (signatures,
  JSON shapes, CLI flags, exports). List files that must not change if that is easy to get wrong.
- **Steps** - numbered, exact actions. For each edit say which file and function. Give exact
  commands to run.
- **Acceptance criteria** - what the finished diff does, in checkable terms.
- **Verification** - the exact test command(s) to run and the expected result.
- **Constraints** - no commit or push unless the brief asks for it, plus anything to leave alone.

## Rules

- For weak models such as DeepSeek, spell out every step and every file path. They do not infer
  missing work; if you leave a file or test out of the brief, it will not be done.
- If a task is vague or investigative (exploring code, tracing a bug, choosing an approach),
  assign it to a stronger model (Claude/Codex) instead, or design the change first and then
  hand a concrete brief to the weak model.
- Include the project folder path and state whether the worker uses a worktree (and its branch).
- For a follow-up, reuse the existing worker name and say what to change from its previous
  report: quote the part that was wrong and the exact fix wanted.
- End the brief with "no commit or push" when the coordinator will review the diff first.
