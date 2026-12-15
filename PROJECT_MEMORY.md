# Project memory

- 2026-12-13: Coding goes to DeepSeek by default. Claude/Codex workers design, brief, review and verify; the implementation itself runs as a DeepSeek child via the delegate-implementation skill (`opencode --standalone run --auto --model deepseek/deepseek-v4-pro`, `deepseek/deepseek-flash` for mechanical edits). Only skip it for a few-line change, and say so in the report. The coordinator states this in every coding brief.
- 2026-12-13 (coordinator): Release notes come from GitHub --generate-notes; no hand-written CHANGELOG.md (not worth the tokens).
- 2026-12-14 (coordinator): DeepSeek should run through a direct DeepSeek API provider in AgentHandler's settings; OpenCode is only an optional fallback, not the main route.
- 2026-12-15 (coordinator): Superpowers (obra/superpowers, MIT) and ponytail are core global skills of AgentHandler, bundled and enabled by default.
