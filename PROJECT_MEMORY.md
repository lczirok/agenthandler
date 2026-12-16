# Project memory

- 2026-12-13: Coding goes to DeepSeek by default. Claude/Codex workers design, brief, review and verify; the implementation itself runs as a DeepSeek child via the delegate-implementation skill (`opencode --standalone run --auto --model deepseek/deepseek-v4-pro`, `deepseek/deepseek-flash` for mechanical edits). Only skip it for a few-line change, and say so in the report. The coordinator states this in every coding brief.
- 2026-12-13 (coordinator): Release notes come from GitHub --generate-notes; no hand-written CHANGELOG.md (not worth the tokens).
- 2026-12-14 (coordinator): DeepSeek should run through a direct DeepSeek API provider in AgentHandler's settings; OpenCode is only an optional fallback, not the main route.
- 2026-12-15 (coordinator): Superpowers (obra/superpowers, MIT) and ponytail are core global skills of AgentHandler, bundled and enabled by default.
- 2026-12-15 (coordinator): The coordinator is the tree root. Its direct children are workers. Workers may open subagents freely. Each deeper launch requires approval or rejection by the first-level worker owning that branch before it can run.
- 2026-12-16 (coordinator): Worker model-call limit raised from 50 to 100.
- 2026-12-16 (coordinator): Release 0.1.20 held until security/isolation blockers #76, #84, #62 are fixed and the DeepSeek model list is refreshed from the official updates page.
- 2026-12-16 (coordinator): The coordinator's main job is active supervision, not just delegate-and-collect: it should periodically check that workers are on-task, not going rogue or round-tripping tiny things, and step in to assist or stop them.

- 2026-12-16 (coordinator): AgentHandler should accept follow-up messages during active turns, allow model changes within a conversation, and let users paste or drop screenshots into chat.
- 2026-12-16 (coordinator): Gemini (opencode `google/gemini-4-hydrogen`) stays a supported route — the silent incident was a run stopped mid-exploration plus a free-tier 429; hidden opencode `retry` events on rate limits must be surfaced in the UI (task #105).
- 2026-12-16 (coordinator): DeepSeek coding workers are weak at figuring out ambiguous tasks on their own: briefs must spell out exact files/steps/commands, and exploratory or underspecified work should go to Claude/Codex instead of DeepSeek.
