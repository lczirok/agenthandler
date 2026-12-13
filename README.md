# AgentHandler

![AgentHandler with three projects: each coordinator's workers on Claude Code, Codex and OpenCode with their models and status, and a running worker's live conversation](docs/screenshot.png)

A local Linux TUI for project coordinators and their workers. Each provider runs
through its own installed CLI (Claude Code, Codex, OpenCode) and your own accounts. No
containers or always-running app service.

## Install

Requires Python 3.10+ and at least one provider CLI on `PATH`.

Debian / Ubuntu: download the `.deb` from the
[latest release](https://github.com/lczirok/agenthandler/releases/latest)
(what changed: [CHANGELOG.md](CHANGELOG.md)), then

```sh
sudo apt install ./agenthandler_*_all.deb
```

If apt prints "Download is performed unsandboxed as root … couldn't be accessed by
user '_apt'", the install still worked: apt could not read the file inside your private
home folder with its restricted user and read it as root instead. Install from `/tmp`
to avoid the notice.

To check the download first: `sha256sum -c SHA256SUMS` (both files from the release),
and, with GitHub CLI 2.49 or newer, `gh attestation verify agenthandler_*_all.deb --repo lczirok/agenthandler`
to confirm it was built by this repository's release workflow.

Anywhere else:

```sh
pipx install git+https://github.com/lczirok/agenthandler
```

To build the `.deb` yourself: `scripts/build-deb.sh` (needs `dpkg-deb`). Pushing a
`vX.Y.Z` tag that matches `pyproject.toml` builds it in GitHub Actions, installs it
on Ubuntu 22.04 and 24.04, and attaches it to a GitHub release.

## Try it

```sh
agenthandler --demo
```

The project starts with the coordinator alone. Send **demo delegate 5** to start
five worker chats. Tab to a worker and send a follow-up directly. Tab back to see
its report in the coordinator chat. **F3** opens the provider settings. The demo
uses simulated subprocesses and keeps its history and settings in memory.

## Set up real agents

```sh
agenthandler /path/to/project /path/to/another-project
```

From **F3 Settings**, select a provider, then:

- **L** opens the provider's own sign-in flow and returns to AgentHandler afterward.
  For DeepSeek, select OpenCode and connect DeepSeek in its sign-in flow.
- **R** refreshes local CLI authentication status (account, plan, stored keys).
- **T** sends the selected provider one tiny real prompt with its default model and
  shows whether it replied. This is the check that access actually works.
- **M** picks the project's default model: Claude aliases, or every model your
  OpenCode installation lists (for DeepSeek, e.g. `deepseek/deepseek-flash`).
  Codex takes a typed model ID. "CLI default" lets the provider choose.
- **C** makes the selected provider the project coordinator.
- **P** opens an existing project directory and remembers it for future launches
  without command-line project arguments.

New workers use the defaults unless the coordinator specifies a model. The coordinator is told
which model IDs exist, and a delegation, `/new`, `/model` or `/provider` naming one
the provider's CLI does not list is refused (anything is allowed while the list is unknown). Each worker
retains its provider and model. Existing coordinator conversations resume when the
coordinator returns to the same provider and model. Chat transcripts remain visible
when switching routes.

## Tasks

**F7** opens the project's task list. **a** adds, **e** edits the title and notes, **Space** or **x**
marks done or reopens, **s** marks in progress, **Delete** removes (after a confirmation) and **f**
switches between all and open tasks. When agents change tasks, a **Tasks ●N** badge blinks at the
top right and stays lit until you open the list.

Agents manage tasks with a fenced `tasks` block in their reply, which is applied when the turn ends
and hidden from the chat; every agent's prompt lists the open ones. The rules are in the built-in
`agenthandler-tasks` skill, which is linked into each project you open (`.claude/skills` and
`.agents/skills`, kept out of git). Turn it off in F4 or with `/skill off agenthandler-tasks`; that
choice is remembered per project.

## Sub-agents

When an agent starts its own sub-agent (Claude's Agent tool, Codex's `spawn_agent`,
OpenCode's subagent tool, or `opencode run`, `claude -p` or `codex exec` in its shell), the
sidebar shows it under that agent with its status; the last five are kept. Select one to read
its brief and result. It is read-only: what you type goes to the parent agent. OpenCode
reports a tool only once it has ended, and Codex gives no brief or end time for `spawn_agent`.

## Reading and copying

Agent replies render as Markdown (headings, bullets, **bold**, `code`, syntax-highlighted
code blocks, links in orange). Tool calls show what ran, e.g. `Bash  pytest -q` or
`Read  src/app.py`. Drag with the mouse to select text and press **Ctrl+C** to copy;
AgentHandler also hands the text to `wl-copy`, `xclip` or `xsel` when installed, since
GNOME Terminal and other VTE terminals ignore the terminal clipboard sequence. Your
terminal's own selection still works with **Shift**+drag. Click a link to open it:
web links open in the browser, and links to an existing absolute path or `file://` URL
open with your desktop's default app (a `:line` or `#L12` suffix is ignored).

## Permissions

Agent turns run headless, so nobody can approve an action mid-turn. Each project has
one level, set with `/permissions`:

- `project` (default): edit files and run commands in the project. Codex runs in its
  `workspace-write` sandbox; Claude auto-accepts edits and may use Bash; OpenCode
  auto-approves.
- `read`: read and advise only. Edits and commands are refused for all three.
- `full`: no permission checks or sandbox (`--dangerously-skip-permissions`,
  `--dangerously-bypass-approvals-and-sandbox`). Only in a disposable environment.

## Slash commands

Type `/` in the message box to see every command. The list below the box is
selectable: **↑/↓** move, **Enter** picks (and runs the command once nothing else is
needed), **Tab** fills in without running, and a click works too. Typing filters it.
Commands act on the selected agent and project.

| Command | Does |
| --- | --- |
| `/new NAME [PROVIDER] [MODEL]` | Start a new agent in this project that you talk to directly (F5); provider defaults to claude |
| `/rename [OLD] NEW` | Rename a worker (default: the selected one); chat, sessions and route carry over. Refused while it is running or has queued messages |
| `/merge NAME` | Merge worktree worker NAME's branch `ah/NAME` into the project's current branch; aborts and lists files on conflict |
| `/close [NAME\|all]` | Close a worker (default: the selected one) or every worker; chat history is kept |
| `/model ID` | Switch the selected agent's model (`default` = CLI default) |
| `/provider NAME [MODEL]` | Switch the selected agent to claude, codex or opencode |
| `/default PROVIDER [MODEL]` | Model new workers get for that provider |
| `/coder [PROVIDER MODEL\|off]` | Route implementation work to a cheap model (e.g. `opencode deepseek/deepseek-v4-pro`); `off` clears it |
| `/clear [NAME]` | Start a fresh session for the selected agent (or NAME); chat history is kept |
| `/compact [NAME]` | Summarize the conversation, then start a fresh session with the summary |
| `/autocompact TOKENS\|off` | Auto-compact when an agent's context passes TOKENS (default 150000; `off` disables) |
| `/login PROVIDER [TARGET]` | Run the provider's sign-in in this terminal, then a test call. `/login opencode deepseek` goes straight to the DeepSeek key |
| `/permissions read\|project\|full` | What agents may do in this project without asking (default `project`) |
| `/test [PROVIDER] [MODEL]` | Send one tiny real prompt to check access; without MODEL it tests the selected agent's model (or the provider default) and says which |
| `/skill add PATH-OR-GIT-URL` | Copy every skill found there into the library and load it here |
| `/skill new NAME` | Create a skill in the library, open it in `$EDITOR`, load it |
| `/skill load NAME`, `/skill off NAME` | Load or offload a skill for this project |
| `/skills`, `/agents`, `/memory` | Open the skills list, AGENTS.md or PROJECT_MEMORY.md |
| `/remember TEXT` | Append a dated note to PROJECT_MEMORY.md for every agent |
| `/project [PATH]` | Project picker, or open/create PATH directly |
| `/settings`, `/interrupt` | Same as F3 and F8 |

A switched agent keeps its local transcript; its next turn starts (or resumes) the
session for the new provider and model and receives the recent conversation.

## Context and compacting

The header shows each agent's context size (`ctx 85k` = about 85,000 input tokens;
it turns yellow past 100k and red past 150k). The provider CLIs report the input
tokens they saw on each turn, and AgentHandler keeps the latest count per agent.
A resumed session keeps the whole conversation, so context grows every turn:
`/compact NAME` asks the agent to summarize it and starts a fresh session with
that summary, and `/clear NAME` just drops the session so the next turn starts
over. `/autocompact TOKENS` compacts any agent automatically once its context
passes the limit (`/autocompact off` disables it; the default is 150000).

## Work with agents

Ask the coordinator to delegate, optionally specifying providers and roles, for
example "Have Claude review the architecture and have two DeepSeek workers check
the frontend and tests independently." Workers appear when the coordinator submits
its delegation. They can be reused by name. To skip the coordinator, press F5 (or
type `/new NAME`) to start an agent yourself; it is selected, and your next message goes to it.
Right-click an agent or project in the sidebar (or press F6 on the highlighted one)
for a menu: **New agent**, **Rename agent**, **Close agent**, **Close all workers** (workers) or **Close project**. Closing
asks first if something is running, never touches files, and a closed project stays
closed on the next start.
**F9** closes the selected worker after a confirmation; with the coordinator selected
it offers to close all workers. **Ctrl+T** marks or unmarks a worker (◆) so F9 closes
every marked one at once; **Escape** clears the marks.
The marks work like a file manager's selection: **Ctrl+click** toggles a worker,
**Shift+click** selects a range, a plain click clears it. **Ctrl+O** moves focus between
the message box and the sidebar; there **Shift+Up/Down** extend the selection and
**Delete** (or Backspace) closes the selected workers, or the highlighted one, after the
same confirmation. Many terminals keep Shift+click for their own text selection. Tab and Shift+Tab select an agent,
F2 (or `/project`) opens the project picker: switch between open projects, browse
folders from your home directory (**o** opens the highlighted one, **n** makes a new folder
in it), or type any path; a missing folder is created after a second Enter. Page Up and Page Down scroll. Enter sends a message; Shift+Enter (or Ctrl+J) starts a new line, and long messages wrap as you type.
Messages sent to a busy agent queue in order; the working line shows how long the
turn has run, its latest step and how many messages wait. To keep that wait short,
the coordinator does only instant work itself and hands longer jobs to workers on a
model that fits the task (e.g. haiku, sonnet or opus). `skills/background-delegation`
holds the same rule as a skill for plain Claude Code or Codex sessions: link it into
`~/.claude/skills` or `~/.codex/skills`. **F8** interrupts the current
subprocess; queued follow-ups still run. Worker replies appear in the coordinator
transcript and are included on its next turn. **F10** or **Ctrl+Q** quits.

Workers share the checkout, so delegate parallel edits to different files, or let
the coordinator give a worker `"isolation": "worktree"` (git projects only): it then
works in `../PROJECT-wt-NAME` on branch `ah/NAME`, is marked ⑂ in the sidebar, and its
reports list the branch, `git status` and a diff stat. `/merge NAME` commits leftover
changes in that worktree and merges the branch with `--no-ff`; a conflict aborts the
merge and lists the files. Closing such a worker offers to remove its worktree. Keep
common instructions in `AGENTS.md` and shared notes in `PROJECT_MEMORY.md` if you
want project-wide memory. AgentHandler includes the notes on each turn. The
provider CLIs resume their own sessions when they return a session ID. Local
transcripts, session IDs, and settings are stored in SQLite under
`$XDG_STATE_HOME/agenthandler/` (default `~/.local/state/agenthandler/`).
Existing per-project `.agenthandler.json` routes serve as fallback defaults for
the coordinator and earlier worker threads.

## Skills and project knowledge

**F4** (or `/skills`) opens the project screen. The Skills tab lists every skill the
CLIs load: `~/.claude/skills` including skills synced from claude.ai, enabled Claude
plugins, `~/.codex/skills` including Codex's built-in ones, `~/.agents/skills`, and the
AgentHandler library `~/.local/share/agenthandler/skills`. Each row shows its state
(*loaded* here, *global* for a CLI everywhere, *in repo*, or *off*) and where it comes
from; the right pane previews the highlighted `SKILL.md`. **/** filters, **Space** loads
or offloads, **n** creates a new skill (name it, then it opens in `$EDITOR` and is loaded here),
**a** browses to a folder and adds every skill in it, **e** edits.
Loading symlinks the skill into the project's `.claude/skills` (Claude, OpenCode) and
`.agents/skills` (Codex, OpenCode) and adds those paths to `.git/info/exclude`.
Offloading only removes those symlinks. The AGENTS.md and PROJECT_MEMORY.md tabs show
the files; **e** opens one in `$EDITOR`.

Settings shows costs reported by OpenCode. Billing reconciliation and subscription
quota meters are pending.

## License

MIT. See [LICENSE](LICENSE). Provider subscriptions and API usage are billed to your own accounts.
