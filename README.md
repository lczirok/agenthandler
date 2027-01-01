# AgentHandler

One terminal. Multiple AI coding agents. Your existing subscriptions.
Coordinate Claude Code, Codex, OpenCode, DeepSeek and local Ollama chat: delegate tasks, isolate parallel changes in git worktrees, keep project knowledge and control AI spending. MIT licensed, local-first.

AgentHandler is one terminal app for running a coordinator and named worker agents on
each of your projects, across Claude Code, Codex, OpenCode, DeepSeek and Ollama. You talk to the
coordinator or to any worker directly, and every agent runs through its provider's own
installed CLI (or, for DeepSeek, straight to its API) and your own accounts. It is a
local Linux TUI with no containers and no always-running service.

![AgentHandler: projects and their agents in the sidebar, and a coordinator chat with a worker's report](docs/screenshot.svg)

## Features

- **Delegation with reusable workers.** The coordinator hands jobs to named workers, on
  the provider and model that fit, and calls them again by name. Their reports land in
  its chat, and their sub-agents show in the sidebar.
- **Worktree workers.** A worker can get its own git worktree and branch; `/merge NAME`
  brings the work back.
- **Coder route.** `/coder deepseek deepseek-v4-pro` sends implementation work to
  DeepSeek while the coordinator stays on a stronger model.
- **Automatic wake-ups.** The coordinator is woken when a worker finishes or fails, and
  checks on running workers every 300s (skipped when nothing changed).
- **Tasks window** (F7) that you and the agents both keep up to date.
- **Project memory.** `AGENTS.md` and `PROJECT_MEMORY.md` go to every agent on every turn.
- **Context control.** The header shows each agent's context size; `/compact` summarizes
  it into a fresh session, automatically past 150k.
- **Skills** (F4): browse, load, create and edit them per project. Superpowers, ponytail,
  `delegation-briefs` and others ship built in.

| Tasks (F7) | Skills (F4) |
| --- | --- |
| ![The Tasks window with done, in-progress and open tasks and their owners](docs/tasks.svg) | ![The skills list with a preview of the highlighted SKILL.md](docs/skills.svg) |

## Install

Requires Python 3.10+ and at least one provider CLI on `PATH`.

Debian / Ubuntu, from the
[latest release](https://github.com/lczirok/agenthandler/releases/latest) with the
[GitHub CLI](https://cli.github.com/):

```sh
gh release download --repo lczirok/agenthandler --pattern '*.deb' --pattern SHA256SUMS --dir /tmp/agenthandler
cd /tmp/agenthandler
sha256sum -c SHA256SUMS
sudo apt install ./agenthandler_*_all.deb
```

Without `gh`, download the `.deb` from the release page. Installing it from inside your
home folder may print "Download is performed unsandboxed as root"; the install still works.
With GitHub CLI 2.49 or newer,
`gh attestation verify agenthandler_*_all.deb --repo lczirok/agenthandler` confirms the
package was built by this repository's release workflow.

Anywhere else:

```sh
pipx install git+https://github.com/lczirok/agenthandler
```

To build the `.deb` yourself, run `scripts/build-deb.sh` (needs `dpkg-deb`). Pushing a
`vX.Y.Z` tag that matches `pyproject.toml` builds it in GitHub Actions, installs it on
Ubuntu 22.04 and 24.04, and attaches it to a GitHub release.

## Quick start

Try it without any account:

```sh
agenthandler --demo
```

Send **demo delegate 5** to start five workers, Tab to one and send it a follow-up, then
Tab back to see its report in the coordinator chat. The demo uses simulated subprocesses
and keeps history and settings in memory.

With real agents:

```sh
agenthandler /path/to/project /path/to/another-project
```

Press **F3**, select a provider, then:

- **L** opens a masked API key field for DeepSeek, an endpoint field for Ollama, or signs in with the other providers.
- **R** refreshes the sign-in status (account, plan, stored keys).
- **T** sends one tiny real prompt. This is the check that access actually works.
- **M** picks the default model from the shared cached catalog: Claude aliases, any model your
  OpenCode lists, or a typed Codex model ID. "CLI default" lets the provider choose. The Models
  column shows whether the catalog is fresh, stale with last-good data retained, or a labeled
  cached/bundled fallback.
- **C** makes the provider the project coordinator.
  Changing a coordinator's or worker's model later (same provider) keeps its conversation: the
  saved session carries over, and a running turn finishes on its old model first.
- **P** opens a project folder and remembers it for later launches.
- **D** switches parallel delegation (all projects, on by default): the coordinator and workers start
  independent tasks all at once, one agent each.
- **B** switches working through the backlog (all projects, on by default): the coordinator starts every
  open task and goal item that does not need you, and stops only when the rest do.

Then ask the coordinator for something, for example "Have Claude review the architecture
and have two DeepSeek workers check the frontend and tests independently."

## DeepSeek

DeepSeek is built in directly: AgentHandler talks to the DeepSeek API itself, so it
needs no OpenCode CLI. Press **F3**, select **deepseek**, press **L**, paste your key
and press **Enter**. This saves the key for all projects. Press **T** to test it.
To remove the key, enter `off` in the same field. The following commands also work.

```sh
/deepseek-key sk-...         # or export DEEPSEEK_API_KEY
/deepseek-url https://your-proxy   # only when you go through a proxy
```

The provider offers the `deepseek-v4-pro` and `deepseek-flash` models; `/coder deepseek
deepseek-v4-pro` routes implementation work to DeepSeek while the coordinator stays on a
stronger model. `/deepseek-key` with no argument shows the masked key, and `/deepseek-key
off` clears it. Running DeepSeek through OpenCode (`opencode` with `deepseek/...` models) is an optional
alternative route. A direct DeepSeek worker stops after 50 model calls in one turn.

## Ollama (local chat)

Ollama is available as a first-class local chat provider. It is **chat-only**: it has no
file, shell or tool access, so it cannot edit code or run commands. It talks to
`http://127.0.0.1:11434` by default with no API key and no cloud fallback. Press **F3**,
select **ollama**, press **L** to change the endpoint if needed, press **M** to pick an
installed tag (discovered from Ollama's `/api/tags`, e.g. the exact Qwen 4 tag), and press
**T** to test it.

```sh
/ollama-url http://127.0.0.1:11434   # or export OLLAMA_BASE_URL
/ollama-url http://proxy:8080/ollama # a reverse proxy may add a path prefix
/ollama-url default                 # back to loopback (or $OLLAMA_HOST if set)
/provider ollama qwen4:latest        # switch the selected agent to an exact tag
/default ollama qwen4:latest         # default model for new ollama workers
/new chat ollama qwen4:latest        # start a direct chat on Ollama
```

Use an `http://` or `https://` endpoint with a hostname, an optional port, and an
optional reverse proxy path prefix. AgentHandler rejects credentials, query strings,
and fragments and shows the scheme, host, and port in endpoint status. `OLLAMA_HOST`
also accepts a bare `host:port`. A pasted endpoint ending in `/v1` or `/api` is
normalized to its base so chat and model discovery do not double the API path.

Ollama workers are chat-only and are marked that way in the coordinator prompt. Ordinary
chat delegation works; delegation items that explicitly require tools (for example
`"requires": "tools"`, `"isolation"`, or `"repo"`) are refused for chat-only providers
with a message to use a tool-capable provider. A missing tag, an empty model library,
and an unreachable endpoint get separate diagnostics that name the configured endpoint.

Local Ollama history is kept separately from DeepSeek state under
`$XDG_STATE_HOME/agenthandler/ollama/`.

### Project configuration (`.agenthandler.yaml`)

The declarative project config lives in the project root, hidden like the legacy
`.agenthandler.json` file. `.agenthandler.yaml` takes precedence over
`.agenthandler.json` (still read as a fallback when no YAML exists). It is a
defaults layer: explicit database settings from coordinator/coder choices, `/default`,
`/provider`, `/model` and `/ollama-url` still win.

```yaml
# /path/to/project/.agenthandler.yaml
ollama:
  endpoint: http://127.0.0.1:11575
  model: qwen4:latest
  server:
    models: /run/media/laci/Small-disk/CityLife/adult-game-ai/ollama-models
    noprune: true
    no_cloud: true
```

- **Client settings:** `ollama.endpoint` drives model discovery (`/api/tags`),
  connection status, `/test` and the chat subprocess, which also receives the
  configured model and endpoint explicitly so no shell export is needed.
  `ollama.model` is the project default for Ollama routes when no database model
  override is set. Explicit `OLLAMA_BASE_URL` or the saved global `/ollama-url`
  setting overrides the YAML endpoint; `OLLAMA_HOST` is used only when neither is
  present.
- **Server settings:** when `ollama.server` is present for a loopback endpoint,
  launching AgentHandler with the project (or opening it later) checks the endpoint
  and, if it is not reachable, starts `ollama serve` detached with `OLLAMA_HOST`
  from `endpoint`, `OLLAMA_MODELS` from `server.models`, and optional
  `OLLAMA_NOPRUNE=1` / `OLLAMA_NO_CLOUD=1`. An existing listener is reused, not
  restarted, and non-loopback endpoints are never launched locally.
- Optional server keys include `binary`, `startup_timeout`, `noprune` and
  `no_cloud`. Role defaults such as a `coordinator:` mapping remain supported in
  the same YAML file as in the legacy JSON schema.

The YAML reader is a small built-in subset (nested mappings, simple lists,
scalars, comments) so AgentHandler keeps Textual as its only runtime dependency.

## Working with agents

- **Coordinator tree.** The coordinator is the root and its direct children are workers.
  Workers may start their own subagents freely; each deeper launch needs approval from
  the first-level worker that owns the branch, which decides pending requests with a
  fenced `approvals` block.
- **Prices and new models.** At most once a day (and on a manual model refresh) a background thread
  downloads the public price catalog `https://models.dev/api.json` (20 MB cap, 30s timeout, no user or
  project data sent) and keeps a small extract of the Sol, Luna, Terra, Sonnet, Haiku, DeepSeek,
  Astra, Opus and Fable families; on any failure the last good extract (or the built-in lists) stays in use. A plain versioned
  Astra, Opus or Fable model in the catalog is treated as frontier (agents need your `/frontier approve`,
  whatever its price; one approval covers that worker on that model, follow-ups included, until it is
  closed or renamed, its model changes or AgentHandler restarts, and `/frontier reject ID` revokes it). A plain versioned model of the other families (never variants) is allowed for agents when its input,
  cached and output prices are each no higher than the newest built-in model of the same family. When an agent
  omits the model and you saved no default, the newest such model that is discovered (for Claude: proven
  by a one-time background `claude -p` probe) becomes the default if it costs no more than today's default.
  A dearer newer model is only announced once in the coordinator chat. Agent prompts list ids with their
  USD prices per 1M tokens as `($input/$cached/$output)`.
- **Delegation.** Workers appear when the coordinator submits its delegation. They use the
  default models unless it names one, keep their provider and model, and are reused by
  name. A model the provider's CLI does not list is refused (anything is allowed while the
  list is unknown, except for Ollama tags, which must resolve to an installed tag or a clear
  endpoint diagnostic). Chat-only workers are marked in the roster and reject tool-requiring
  routes. The coordinator answers questions and design discussion itself and hands edits, tests
  and long reads to workers. It keeps the project's goal as a checklist: a fenced `goal` block in
  its reply (`{"goal": "...", "items": [{"text": "...", "done": false}]}`, empty items clears it)
  is saved per project, hidden from the chat and shown to it on every turn. When a worker finishes or fails, the coordinator is woken
  to collect the result. Failure wakes are at least 30s apart and pause for a worker
  after 3 failures in a row. `skills/background-delegation` is the same rule as a skill for plain Claude Code
  or Codex sessions: link it into `~/.claude/skills` or `~/.codex/skills`.
- **Direct chats.** F5 or `/new NAME` starts an agent you talk to yourself. Messages to a
  busy agent queue in order; the working line shows the run time, latest step and queue
  length. F8 interrupts the current turn and queued messages still run.
- **Worktrees.** Workers share the checkout, so give parallel edits different files, or have
  the coordinator give a worker `"isolation": "worktree"`. Set `"repo": "services/api"` to run a worker
  in a Git repository relative to the project. AgentHandler remembers that choice for later
  tasks and merges. Isolation defaults to the project repository or, if the project is not
  a Git root, its only direct repository subfolder. With several candidates, specify `repo`.
  The worktree sits beside the chosen repository as `REPO-wt-NAME` on branch `ah/NAME`.
  The sidebar marks the worker with ⑂, prefixed by `*` when the worktree has uncommitted or
  untracked changes and by `↑N` when the branch has N commits not yet merged; its reports list the branch,
  `git status` and a diff stat. `/merge NAME` commits leftover changes there and merges with
  `--no-ff`; a conflict aborts the merge and lists the files. Closing the worker offers to
  remove the worktree. Leftover worktrees of closed workers are counted in the sidebar as `⑂N` before the
  coordinator's name. `/clean stopped-agents` shows one popup first, listing the workers to close and
  the worktrees to delete with what would be lost; `n` changes nothing, and a worker whose worktree
  cannot be deleted safely stays open.
- **Closing.** Right-click an agent or project (or press F6) for **New agent**, **Rename
  agent**, **Close agent**, **Close all workers** or **Close project**. F9 closes the
  selected worker, or all of them with the coordinator selected. Closing asks first if
  something is running and never touches files; a closed project stays closed.
- **Multi-select.** Ctrl+click or Ctrl+T marks a worker (◆), Shift+click selects a range,
  and F9 closes every marked one. Many terminals keep Shift+click for their own selection.
- **Projects.** F2 or `/project` switches projects, browses folders from your home
  directory, or takes a typed path; a missing folder is created after a second Enter.
- **Sub-agents.** When an agent starts its own (Claude's Agent tool, Codex's `spawn_agent`,
  OpenCode's subagent tool, or `opencode run`, `claude -p` or `codex exec` in its shell),
  the sidebar lists it underneath, keeping the last five. Select one to read its brief and
  result; what you type still goes to the parent. OpenCode reports a tool only once it has
  ended, and Codex gives no brief or end time for `spawn_agent`.
- **Screenshots.** Paste (Ctrl+V) a clipboard image or drop an image file into the message box;
  it shows as a chip above the input (click it or Backspace on an empty box to remove it).
  Only PNG and JPEG up to 10 MiB are accepted, copied to a private temp snapshot, and passed
  to the agent as a file argument, never through a shell. Codex (`--image`) and Claude (base64 over stream-json input) accept images;
  other routes refuse the send with a message instead of dropping the image.
- **Reading and copying.** Replies render as Markdown. Drag to select and press Ctrl+C;
  the text also goes to `wl-copy`, `xclip` or `xsel` when installed, since GNOME Terminal
  and other VTE terminals ignore the terminal clipboard sequence. Shift+drag uses your
  terminal's own selection. Click a link to open it (web links, existing absolute paths and
  `file://` URLs).

## Tasks

**F7** opens the project's task list. A **Tasks ●N** badge at the top right shows that
agents changed something, until you open the list. Agents manage tasks with a fenced
`tasks` block in their reply, applied when the turn ends and hidden from the chat; every
agent's prompt lists the open ones. The rules are in the built-in `agenthandler-tasks`
skill, linked into each project you open (kept out of git). Open tasks are listed to
agents only when they change, capped at the 10 newest plus a count of older ones. Turn it off per project in F4 or with `/skill off agenthandler-tasks`.

## Questions

The coordinator puts what it needs from you in a fenced `questions` block (hidden from the
chat). The **Questions · N open** panel above the message box keeps them: **Ctrl+G** unfolds it,
pick one, type the answer and press Enter. The answer is sent to the coordinator as your
message. The question counts as answered, listed under *Answered*, once the coordinator's turn with it
succeeds; if that fails it stays open with your text. **↑/↓** move between open questions.

## Skills and project memory

**F4** (or `/skills`) lists every skill the CLIs load: `~/.claude/skills` (including skills
synced from claude.ai), enabled Claude plugins, `~/.codex/skills`, `~/.agents/skills` and
the AgentHandler library `~/.local/share/agenthandler/skills`. Each row shows its state
(*loaded* here, *global*, *in repo* or *off*) and source, with a preview of `SKILL.md`.
Skills are shared by Claude, Codex and DeepSeek, and each CLI sees each skill once.
Loading symlinks the skill only into the folder of a CLI that does not already load it
natively (`.claude/skills` for Claude, `.agents/skills` for Codex; OpenCode reads both) and adds those paths to
`.git/info/exclude`; offloading only removes the symlinks. Built-in skills (Superpowers,
ponytail, Anthropic's `frontend-design`, Vercel's `web-design-guidelines`, `delegation-briefs`, `agenthandler-tasks`,
`coordinator-supervision`) are on
by default; turn one off with `/skill off NAME`. DeepSeek does not get skills synced from
claude.ai, which need Claude's connectors.

The other two tabs show `AGENTS.md` (instructions) and `PROJECT_MEMORY.md` (shared notes);
`/remember TEXT` appends to the notes. `/remember --global TEXT` appends to the global rules
file `~/.config/agenthandler/GLOBAL_MEMORY.md` (`$XDG_CONFIG_HOME/agenthandler/GLOBAL_MEMORY.md`),
which AgentHandler sends to every provider in every project on their next turn or session.
Claude and Codex users can also symlink `~/.claude/CLAUDE.md` and `~/.codex/AGENTS.md` to it
so those CLIs load the same rules even outside AgentHandler.

## Context and compacting

`ctx 85k` in the header means about 85,000 input tokens, as last reported by the provider
CLI; it turns yellow past 100k and red past 150k. A resumed session keeps the whole
conversation, so this grows every turn. `/compact` has the agent summarize it and starts a
fresh session with the summary; `/clear` just drops the session. To save tokens, resumed
turns resend the static rules, provider list, project memory and open tasks only when they
changed or were never delivered; `scripts/token_usage.py` measures token usage from
Claude Code transcripts. Agents are compacted
automatically past 150000 tokens; change that with `/autocompact TOKENS` or
`/autocompact off`. In a narrow terminal the header may cut the `ctx` label off.

## Permissions

Agent turns run headless, so nobody can approve an action mid-turn. Each project has one
level, set with `/permissions`:

- `project` (default): edit files and run commands in the project. Codex runs in its
  `workspace-write` sandbox with network access; Claude auto-accepts edits and may use Bash; OpenCode
  auto-approves; DeepSeek's file tools write only inside the project, but its shell is not sandboxed.
- `read`: read and advise only. Edits and commands are refused for all four.
- `full`: no permission checks or sandbox (`--dangerously-skip-permissions`,
  `--dangerously-bypass-approvals-and-sandbox`). Only in a disposable environment.

## Follow-ups and approvals while an agent works

A message sent while a Codex turn is running is passed into that turn. Otherwise (other
providers, images, a changed model, a compaction or supervision turn) it is queued for the next one.
If Codex may have received it but never confirmed, it is not resent: the chat shows the text so you
can resend it.

The coordinator can also change course: delegating to a busy direct worker reaches its running turn
(Codex, Claude and DeepSeek take it live; others are interrupted and resumed), and
`{"worker":"name","stop":true}` stops one. A supervision check may stop or redirect, never start.
A worker running on a frontier or unknown default model cannot be redirected, only stopped. If Codex never confirms a
redirect, the coordinator is told instead of it being resent.

In `project` mode Codex may ask to go beyond its sandbox. The chat shows the command, paths,
patch, working directory and requested scope; reply `allow ID` or `deny ID`. Requests that cannot
be shown in full are denied, and so are all requests from workers' delegated turns (noted in their chat).

## Slash commands

Type `/` in the message box for a list of every command: **↑/↓** move, **Enter** picks,
**Tab** fills in without running. Commands act on the selected agent and project.

| Command | Does |
| --- | --- |
| `/new NAME [PROVIDER] [MODEL]` | Start a new agent in this project that you talk to directly; provider defaults to claude |
| `/rename [OLD] NEW` | Rename a worker (default: the selected one); chat, sessions and route carry over. Refused while it is running or has queued messages |
| `/merge NAME` | Merge worktree worker NAME's branch `ah/NAME` into the selected repository's current branch |
| `/close [NAME\|all]` | Close a worker (default: the selected one) or every worker; chat history is kept |
| `/model ID` | Switch the selected agent's model (`default` = CLI default) |
| `/provider NAME [MODEL]` | Switch the selected agent to claude, codex, opencode, deepseek or ollama; it gets the recent conversation |
| `/default PROVIDER [MODEL]` | Model new workers get for that provider |
| `/coder [PROVIDER MODEL\|off]` | Route implementation work in all projects to a cheaper model; `off` clears it |
| `/deepseek-key [KEY\|off]` | Set the DeepSeek API key (stored, shown masked); `off` clears it |
| `/deepseek-url [URL\|default]` | DeepSeek API base URL for a proxy; `default` resets it |
| `/ollama-url [URL\|default]` | Ollama endpoint URL (default `http://127.0.0.1:11434`); `default` resets it |
| `/clear [NAME]` | Start a fresh session for the selected agent (or NAME); chat history is kept |
| `/compact [NAME]` | Summarize the conversation, then start a fresh session with the summary |
| `/autocompact TOKENS\|off` | Auto-compact when an agent's context passes TOKENS (default 150000) |
| `/login PROVIDER [TARGET]` | Sign in, then run a test call. DeepSeek uses `/deepseek-key` and Ollama needs no login |
| `/test [PROVIDER] [MODEL]` | Send one tiny real prompt to check access (default: the selected agent's model) |
| `/refresh-models [PROVIDER\|all]` | Refresh the model catalog now (default: selected agent's provider; `all` = configured providers); cached last-good entries survive failures |
| `/permissions read\|project\|full` | What agents may do in this project without asking |
| `/skill add PATH-OR-GIT-URL` | Copy every skill found there into the library and load it here |
| `/skill new NAME` | Create a skill in the library, open it in `$EDITOR`, load it |
| `/skill load NAME`, `/skill off NAME` | Load or offload a skill for this project |
| `/skills`, `/agents`, `/memory` | Open the skills list, `AGENTS.md` or `PROJECT_MEMORY.md` |
| `/remember [--global] TEXT` | Append a dated note to `PROJECT_MEMORY.md`, or with `--global` to `GLOBAL_MEMORY.md` for all projects |
| `/project [PATH]` | Project picker, or open/create PATH directly |
| `/settings`, `/interrupt` | Same as F3 and F8 |

## Keys

| Key | Does |
| --- | --- |
| Enter, Shift+Enter / Ctrl+J | Send, new line |
| Tab, Shift+Tab | Next, previous agent |
| F2, F3, F4 | Projects, settings, skills and memory |
| F5, F6 | New agent, menu |
| F7, F8, F9 | Tasks, interrupt, close agent |
| Ctrl+G | Open or fold the coordinator's questions |
| Ctrl+T, Escape | Mark a worker, clear marks |
| Ctrl+O | Move between the message box and the sidebar |
| Page Up, Page Down | Scroll the chat |
| Ctrl+Q, F10 | Quit |

| Where | Keys |
| --- | --- |
| Sidebar | **Shift+↑/↓** extend selection, **Delete**/Backspace close, **←/→** collapse/expand, **Enter** go to the message box |
| Settings (F3) | **L** sign in, **R** check, **T** test call, **M** model, **C** coordinator, **P** add project, **D** parallel delegation, **B** work through backlog |
| Skills (F4) | **Space** load/offload, **n** new skill, **a** add folder, **e** edit, **/** filter |
| Tasks (F7) | **a** add, **e** edit, **Space**/**x** done/reopen, **s** in progress, **Delete** remove, **f** open/all, **Ctrl+S** save in the editor |
| Project picker (F2) | **o** open highlighted folder, **n** new folder in it |

## Data and limits

Transcripts, session IDs, settings and last-good model catalogs are in SQLite under
`$XDG_STATE_HOME/agenthandler/` (default `~/.local/state/agenthandler/`). Model catalogs are
cached per provider/endpoint/project/account scope: startup prefetch and a 60-second due check
refresh stale entries after 24 hours, failed attempts back off at 5/15/60 minutes, and
`/refresh-models` forces a refresh while joining any in-flight discovery. A listed model is only
a catalog entry, not proof of subscription entitlement or that a paid inference call will succeed;
`/test` remains the explicit paid-inference check. Per-project `.agenthandler.yaml` (or the older
`.agenthandler.json` fallback) supplies declarative route and local Ollama client/server
defaults; explicit SQLite settings keep precedence. The spend report currently works only with OpenCode;
per-integration spend reporting (Claude, Codex, DeepSeek, Ollama) is planned. Billing reconciliation and subscription quota meters are not done yet.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m unittest discover -t . -s agenthandler -p 'test_*.py'
```

`-t .` is needed because the tests use relative imports. Use the venv's Python: the system
`python3` usually lacks Textual.

## License

MIT. See [LICENSE](LICENSE). Provider subscriptions and API usage are billed to your own accounts.
