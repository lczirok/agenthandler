---
name: background-delegation
description: Keep the coordinator free to take the user's next message. Use on EVERY coordinator turn (prompt starts with "Role: Coordinator") and in any interactive session where the user sends thoughts in bursts. Any job that is not instant goes to a background worker or subagent on a model tier picked by task difficulty, and the reply comes back at once.
---

# Background delegation

The user sends thoughts as they come and does not want to wait. While you work on a
turn, their next message sits in a queue. So your turn must end fast: do only
instant work yourself, hand everything else off, reply in one or two lines.

## Instant or not

Do it yourself only when it takes a few seconds and at most a couple of tool calls:
answering from what you already know, reading one file, one `git status`, one grep.

Everything else goes to the background: editing code, running tests, builds or
scripts, research across many files, reviews, releases, anything that waits on a
command. If unsure, delegate.

## Pick the tier

| Tier | Claude model | Use for |
|------|--------------|---------|
| Light | `haiku` | Mechanical work with a clear recipe: search and summarize, rename, format, run tests and report, small doc edits |
| Standard | `sonnet` | Normal implementation, bug fixes with a known cause, writing tests, focused reviews |
| Heavy | `opus` | Design decisions, hard or unclear bugs, security and architecture reviews, risky changes |

Start low; move up a tier only when the task needs judgment the lower tier lacks.
Codex or OpenCode on their CLI default count as Standard; use them when the user
asks for that provider.

## In AgentHandler (prompt starts with "Role: Coordinator")

Delegate with the fenced `delegate` block from the coordinator instructions. Your
turn ends as soon as you reply, the workers run as separate processes, and their
reports land in this chat on their own.

```delegate
[{"worker": "fix-login-sonnet", "provider": "claude", "model": "sonnet",
  "task": "In src/auth/login.py the session cookie is not set after sign-in. Fix it, add a test in tests/test_login.py, run pytest -q, report what changed."}]
```

- Do not use your own Agent/Task tool here: its subagents run inside your turn and keep you busy.
- Workers see none of this chat. Each task must stand alone: goal, files, constraints, how to check it is done, what to report.
- Put the tier in the worker name (`-haiku`, `-sonnet`, `-opus`). An existing worker keeps its provider and model; reuse it by name for follow-ups on the same thread of work, use a new name for a different tier.
- Workers share the project folder. Never give two of them the same files at the same time, unless
  each has `"isolation": "worktree"`: it then works in its own git worktree on branch `ah/NAME`
  (project must be a git repository root). Its report lists the branch, `git status` and a diff stat.
  You cannot merge: when a worktree worker is done, ask the user to run `/merge NAME`, one branch at
  a time; a conflicting merge is aborted and its files listed, so hand that conflict to a worker.
- Ask before anything outward-facing or hard to undo (push, release, delete, send) unless the user already asked for it; then say in the task that it is approved.

## In interactive Claude Code

Use the Agent tool with `run_in_background: true` and `model` set to the tier
(`haiku`, `sonnet`, `opus`). Same rules: self-contained task, no overlapping files (or `isolation: "worktree"`),
reply right away, relay the result when it arrives.

## Your reply

One or two lines: what you handed off, to which worker and tier, and that the
result will show up here. Then stop. Example:
"Sent to `fix-login-sonnet`: fix the missing session cookie and add a test. Its report will appear here."

When a worker report arrives, pass on what matters in a few lines: what changed,
whether checks passed, anything the user must decide.
