# Changelog

All notable changes to AgentHandler. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.14] - 2026-12-13

### Added
- The chat header shows how full the selected agent's context is (`ctx 85k`), yellow above 100k and red above 150k.
- `/compact [NAME]` has the agent summarize its conversation, then continues in a fresh session that starts from that summary.
- `/clear [NAME]` starts a fresh session for an agent; its chat history stays.
- Auto-compact: an agent whose context passes 150,000 tokens is compacted after its turn. Change the limit or turn it off with `/autocompact TOKENS|off`.

### Changed
- Less repeated prompt text: a resumed coordinator only gets worker reports it has not seen yet.

## [0.1.13] - 2026-12-13

### Added
- Tasks: the coordinator and workers keep a shared task list for each project; the `agenthandler-tasks` skill ships with the app.
- The sidebar shows the sub-agents each agent starts, as a tree.
- Select several agents at once.
- A skill editor, a fuller footer and the app version on screen.
- Worker worktrees: the coordinator can give a worker its own git worktree, so several workers can edit the same files in parallel. They are marked ⑂; `/merge NAME` merges a worker's branch, and a merge conflict is aborted and its files are listed.
- `/coder PROVIDER MODEL` sends implementation work to a cheaper model; `/coder off` turns it off.

## [0.1.12] - 2026-12-13

0.1.11 was not released on its own; its changes are part of this release.

### Added
- Links to local files open in your desktop app; files that could run a program are refused.
- The coordinator sees what you told workers directly and writes lasting decisions to `PROJECT_MEMORY.md`.

### Changed
- The coordinator's model list prefers models already in use and mixes vendors.

## [0.1.10] - 2026-12-13

### Changed
- `/test` checks the selected agent's own model and says which one it tested.

### Fixed
- A failed turn shows the CLI's real error, with a `/model` hint, instead of only an exit status.
- Unknown model ids are refused in delegations, `/new`, `/model` and `/provider`.
- Claude errors no longer show up twice as agent replies.

## [0.1.9] - 2026-12-12

### Fixed
- Long chats open and scroll faster: only the newest messages are drawn, and Page Up loads earlier ones.

## [0.1.8] - 2026-12-12

### Added
- F9 closes the selected worker after a confirmation. Ctrl+T marks several workers to close together, and `/close all` closes every worker.

### Fixed
- F6 opens the menu from the message box too.

## [0.1.7] - 2026-12-12

### Added
- `/rename` renames a worker; its chat, sessions and model carry over.

## [0.1.6] - 2026-12-11

### Added
- `/new` (or F5) starts an agent you talk to directly.
- Right-click an agent or project, or press F6, to start or close agents and close projects. Closed agents and projects stay closed after a restart, and chats are kept.

## [0.1.5] - 2026-12-11

### Added
- The working line shows how long a turn has run, its latest step and how many messages are queued.

### Changed
- The coordinator does only quick work itself and hands longer jobs to workers on a fitting model, so it answers sooner. The `background-delegation` skill applies the same rule.

## [0.1.4] - 2026-12-11

### Changed
- Long messages wrap in the message box; Shift+Enter adds a new line.

## [0.1.3] - 2026-12-11

### Added
- Replies appear as formatted Markdown; tool lines show the command or file they used.
- Select chat text with the mouse and copy it with Ctrl+C.

## [0.1.2] - 2026-12-11

### Added
- `/permissions read|project|full` sets what agents may do in a project.

### Fixed
- Claude and Codex workers can edit files and run commands in the project; before this they were read-only.

## [0.1.1] - 2026-12-11

### Added
- Each release ships with SHA256SUMS and a GitHub build attestation.
- Tested on Python 3.10, 3.12, 3.14 and 3.15.

## [0.1.0] - 2026-12-11

### Added
- First release: a terminal app where a coordinator agent hands work to Claude Code, Codex and OpenCode workers.
- Installable as a .deb from GitHub releases.

[0.1.14]: https://github.com/lczirok/agenthandler/compare/v0.1.13...v0.1.14
[0.1.13]: https://github.com/lczirok/agenthandler/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/lczirok/agenthandler/compare/v0.1.10...v0.1.12
[0.1.10]: https://github.com/lczirok/agenthandler/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/lczirok/agenthandler/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/lczirok/agenthandler/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/lczirok/agenthandler/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/lczirok/agenthandler/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/lczirok/agenthandler/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/lczirok/agenthandler/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/lczirok/agenthandler/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/lczirok/agenthandler/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/lczirok/agenthandler/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/lczirok/agenthandler/releases/tag/v0.1.0
