"""Run the AgentHandler terminal app."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from markdown_it import MarkdownIt
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (DataTable, DirectoryTree, Footer, Input, Markdown, OptionList, Static,
                             TabbedContent, TabPane, TextArea, Tree)

from . import clipboard, commands, config, goal, knowledge, questions
from .providers import AUTH_COMMANDS, OLLAMA_BASE_URL, connection_status, models, test
from .questions_panel import QuestionsPanel
from .workspace import DELEGATION, TASKS, PROVIDERS, Workspace

STATES = {"running": ("●", "yellow"), "done": ("✓", "green"), "failed": ("✗", "red"),
          "unknown": ("?", "dim"), "ready": ("○", "dim")}
AUTHORS = {"You": "bold cyan", "Coordinator": "bold magenta", "Error": "bold red", "Delegated": "bold blue"}


def app_version():
    """The checkout's version when run from source, else the installed package's."""
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    if pyproject.is_file():
        return re.search(r'^version = "(.+)"', pyproject.read_text(), re.MULTILINE).group(1)
    return version("agenthandler")


class TwoLineFooter(Footer):
    """The key hints in as many rows as the terminal width allows, so they never run off the edge."""

    DEFAULT_CSS = """
    TwoLineFooter {
        layout: grid;
        height: auto;
        grid-columns: auto;
        grid-rows: auto;
    }
    """

    def compose(self) -> ComposeResult:
        self._keys, self._palette = [], None
        for widget in super().compose():
            if widget.has_class("-command-palette"):
                self._palette = widget
            else:
                self._keys.append(widget)
            yield widget
        self._layout_keys()

    def on_resize(self, _event):
        if getattr(self, "_keys", None):
            self._layout_keys()

    @staticmethod
    def _key_width(key):
        width = len(key.key_display)
        if key.description:
            width += len(key.description) + 3
        return width

    @staticmethod
    def _fits(widths, columns, available):
        rows = [widths[i:i + columns] for i in range(0, len(widths), columns)]
        return sum(max((row[c] for row in rows if c < len(row)), default=0)
                   for c in range(columns)) <= available

    def _layout_keys(self):
        if not self._keys:
            return
        widths = [self._key_width(key) for key in self._keys]
        available = self.size.width - (self._key_width(self._palette) if self._palette else 0)
        columns = 1
        for rows in range(2, len(self._keys) + 1):  # keep at least two rows, like the old footer
            candidate = math.ceil(len(self._keys) / rows)
            if self._fits(widths, candidate, available):
                columns = candidate
                break
        self.styles.grid_size_columns = max(1, columns)


class NamePrompt(ModalScreen):
    """Ask for one line of text; dismisses with it, or None."""
    BINDINGS = [("escape", "dismiss", "Cancel")]
    CSS = """
    NamePrompt { align: center middle; }
    #box { width: 70; height: auto; border: round $accent; padding: 1 2; background: $surface; }
    """

    def __init__(self, title, *, password=False):
        super().__init__()
        self.title_text = title
        self.password = password

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(self.title_text)
            yield Input(password=self.password, placeholder=(
                "Enter saves · Esc cancels" if self.password else "lowercase-with-hyphens · Enter opens the editor"))

    def on_input_submitted(self, event):
        event.stop()
        self.dismiss(event.value.strip() or None)


@dataclass
class PendingImage:
    name: str
    path: Path
    temporary: bool = False


class MessageBox(TextArea):
    """Prompt box that wraps and grows with the text. Enter sends; Shift+Enter or Ctrl+J adds a line."""

    @property
    def value(self):
        return self.text

    @value.setter
    def value(self, text):
        self.text = text
        self.move_cursor(self.document.end)

    def action_paste(self):
        self.app.paste_from_clipboard(self)

    def paste_text(self):
        super().action_paste()

    async def _on_paste(self, event):
        paths = clipboard.paths_from_text(event.text, base=getattr(self.app, "project", None))
        if paths:
            event.stop()
            self.app.attach_paths(paths)
            return
        await super()._on_paste(event)

    async def _on_key(self, event):
        if event.key == "enter":
            event.stop(), event.prevent_default()
            self.app.send(self)
        elif event.key in ("shift+enter", "ctrl+j"):
            event.stop(), event.prevent_default()
            self.insert("\n")
        elif event.key == "backspace" and not self.text and self.app.attachments:
            event.stop(), event.prevent_default()
            self.app.remove_attachment(-1)
        elif event.key in ("up", "down") and self.app.completions:
            event.stop(), event.prevent_default()  # arrows walk the / command list while it is open
            self.app.action_hint(1 if event.key == "down" else -1)
        else:
            await super()._on_key(event)


def markdown_parser():
    """GitHub-style Markdown, but only real URLs become links: fuzzy linking turns app.py into a link."""
    parser = MarkdownIt("gfm-like")
    parser.linkify.set({"fuzzy_link": False})
    # The default also drops file: links, which open_link handles.
    parser.validateLink = lambda url: not url.strip().lower().startswith(("javascript:", "vbscript:", "data:"))
    return parser


def message_widgets(author, body):
    """An author line plus a Markdown body; tool calls are one highlighted line."""
    if author == "Tool":
        name, _, detail = body.partition("  ")
        return [Static(Text.assemble(("▸ ", "dim"), (name, "bold yellow"), (f"  {detail}" if detail else "", "cyan")),
                       classes="tool")]
    style = AUTHORS.get(author, "bold green" if author.startswith("Worker") else "bold")
    if author in ("Error", "Approval"):  # verbatim: markup must not hide part of what is asked
        return [Static(Text(author, style), classes="author"),
                Static(Text(body, "red" if author == "Error" else "magenta"))]
    return [Static(Text(author, style), classes="author"), Markdown(body, parser_factory=markdown_parser, open_links=False)]


LINE_SUFFIX = re.compile(r"(#L\d+(-L?\d+)?|(:\d+)+)$")
RUNS_WHEN_OPENED = {".appimage", ".desktop", ".exe", ".jar", ".msi"}


def local_path(href):
    """The existing file or folder an absolute path or file: URL points to, without its line number; else None."""
    if href.startswith("file://"):
        href = href[len("file://"):].removeprefix("localhost")
    if not href.startswith("/"):
        return None
    return next((path for path in (Path(href), Path(LINE_SUFFIX.sub("", href))) if path.exists()), None)


class Chat(VerticalScroll):
    """Cache one agent's chat and initially mount only its most recent messages."""

    TAIL = 20
    MAX_MOUNTED = 60

    def __init__(self, items):
        self.items = items
        self.hidden = max(0, len(items) - self.TAIL)
        self.earlier = Static(classes="earlier", markup=False)
        self.empty = Static(Text("Type a message to start.", "dim"))
        self.message_groups = [message_widgets(author, body) for _, author, body in items[self.hidden:]]
        super().__init__(self.earlier, self.empty, *(widget for group in self.message_groups for widget in group))
        self.update_earlier()
        self.empty.display = not items

    def update_earlier(self):
        self.earlier.display = bool(self.hidden)
        self.earlier.update(f"▲ {self.hidden} earlier messages · click or PageUp at the top to show")

    def update_messages(self, items):
        if items == self.items:
            return

        # Find the retained rows by SQLite ID so identical messages can slide out independently.
        dropped = len(self.items)
        if items:
            dropped = next((index for index, row in enumerate(self.items) if row[0] == items[0][0]), dropped)
        shared = 0
        for old, new in zip(self.items[dropped:], items):
            # A live item can acquire its ID when the turn finishes without changing its text.
            if old != new and (old[0] is not None or old[1:] != new[1:]):
                break
            shared += 1

        if shared:
            hidden = min(shared, max(0, self.hidden - dropped))
        else:
            hidden = max(0, len(items) - self.TAIL)
        follow = self.scroll_y >= self.max_scroll_y - 2
        retained_start = max(0, dropped - self.hidden)
        retained_end = max(0, dropped + shared - self.hidden)
        retained = self.message_groups[retained_start:retained_end]
        top_changed = retained_start or bool(self.hidden) != bool(hidden)
        retained_widget = retained[0][0] if retained and top_changed and not follow else None
        old_y = retained_widget.virtual_region.y if retained_widget is not None else 0
        old_scroll = self.scroll_y
        # While following the bottom, keep only the newest MAX_MOUNTED messages mounted: a long streaming
        # turn would otherwise grow the Markdown tree without limit. The rest go back to the paging pool.
        # Only new messages may trigger the trim, so a re-render of what is already shown never takes away
        # the earlier messages PageUp just brought back.
        added_items = items[max(shared, hidden):]
        trimmed = []
        excess = len(retained) + len(added_items) - self.MAX_MOUNTED
        if follow and added_items and excess > 0:
            trim = min(excess, len(retained))
            trimmed, retained = retained[:trim], retained[trim:]
            added_items = added_items[excess - trim:]
            hidden += excess

        expired = self.message_groups[:retained_start] + self.message_groups[retained_end:] + trimmed
        removed = None
        if expired:
            removed = self.remove_children(widget for group in expired for widget in group)

        added = [message_widgets(author, body) for _, author, body in added_items]
        mounted = self.mount_all(widget for group in added for widget in group)
        self.items, self.message_groups = items, retained + added
        if self.hidden != hidden:
            self.hidden = hidden
            self.update_earlier()
        self.empty.display = not items
        if follow:
            self.call_next(self.follow_messages, mounted, removed)
        elif retained_widget is not None:
            self.call_next(self.restore_reading_position, removed, retained_widget, old_y, old_scroll)

    async def follow_messages(self, mounted, removed):
        # Markdown mounts its blocks asynchronously, after the message widget is registered.
        await mounted
        if removed is not None:
            await removed
        self.call_after_refresh(self.scroll_end, animate=False)

    async def restore_reading_position(self, removed, widget, old_y, old_scroll):
        if removed is not None:
            await removed
        self.call_after_refresh(
            lambda: self.scroll_to(y=old_scroll + widget.virtual_region.y - old_y, animate=False, immediate=True)
        )

    def show_earlier(self):
        start = max(0, self.hidden - self.TAIL)
        earlier = [message_widgets(author, body) for _, author, body in self.items[start:self.hidden]]
        self.mount_all((widget for group in earlier for widget in group), after=self.earlier)
        self.message_groups[:0] = earlier
        self.hidden = start
        self.update_earlier()

    def on_click(self, event):
        if event.widget is self.earlier:
            self.show_earlier()


def route_label(workspace, project, role):
    try:
        provider, model = workspace.route(project, role)
        return f"{provider} / {model or 'default'}"
    except (OSError, ValueError, AttributeError):
        return "config error"


def context_label(n):
    """'ctx 85k' with a style that warns as the context grows."""
    style = "red" if n > 150000 else "yellow" if n > 100000 else "dim"
    return f"ctx {n // 1000}k", style


def agent_label(workspace, project, role, marked=False):
    icon, style = STATES[workspace.status(project, role)]
    queued = workspace.queued(project, role)
    # The mark sits before the name: the sidebar clips the long route label, never the start of the row.
    leftover = workspace.leftover_count(project) if role == "coordinator" else 0
    if role == "coordinator":
        dirty, ahead = workspace.leftover_dirty(project), workspace.leftover_ahead(project)
        up = "↑" if ahead else ""
    else:
        dirty, ahead = workspace.worktree_dirty(project, role), workspace.worktree_ahead(project, role)
        up = f"↑{ahead}" if ahead else ""
    mark = f"⑂{leftover} " if leftover else "⑂ " if role != "coordinator" and workspace.has_worktree(project, role) else ""
    star = [("*", "bold yellow")] if dirty else []
    arrow = [(up, "bold yellow")] if up else []
    return Text.assemble(("◆ " if marked else "", "bold magenta"), (f"{icon} ", style),
                         *star, *arrow, (mark, "cyan"),
                         (role, "reverse bold" if marked else "bold" if role == "coordinator" else ""),
                         (f"  {route_label(workspace, project, role)}", "dim"),
                         (f"  +{queued} queued" if queued else "", "yellow"))


def child_label(row):
    _, label, _, status, _, started, ended = row
    state = {"running": "running", "ok": "done", "error": "failed"}.get(status, "unknown")
    icon, style = STATES[state]
    elapsed = int(time.time() - started)
    return Text.assemble(("↳ ", "dim"), label, (f" {icon}", style),
                         (f" {elapsed // 60}m {elapsed % 60:02d}s" if status == "running" else "", "yellow"))


REQUEST_MARKER = "request"
TERMINAL_CHILD_STATUSES = {"ok", "error", "failed", "done", "success", "completed", "cancelled", "canceled"}


def is_managed_agent(data):
    """A real agent row: (project, role). The project row has role None."""
    return isinstance(data, tuple) and len(data) == 2 and data[1] is not None


def is_external_child(data):
    """An observed CLI sub-agent row: (project, parent_role, child_id)."""
    return isinstance(data, tuple) and len(data) == 3


def is_request(data):
    """A pending or rejected delegation request row."""
    return isinstance(data, tuple) and len(data) >= 4 and data[2] == REQUEST_MARKER


def request_label(request):
    """One pending or rejected delegation request, shown read-only under its requester."""
    status = str(request.get("status") or "pending").strip().lower()
    pending = status.startswith("pending")
    icon, style = ("…", "yellow") if pending else ("✗", "red")
    worker = str(request.get("worker") or "?")
    provider = str(request.get("provider") or "")
    model = str(request.get("model") or "")
    route = f"{provider} / {model or 'default'}" if provider else ""
    task = " ".join(str(request.get("task") or "").split())
    if len(task) > 48:
        task = task[:47] + "…"
    return Text.assemble((f"{icon} ", style), (worker, "bold"), (f"  {status}", style),
                         (f"  {route}" if route else "", "dim"), (f"  {task}" if task else "", "dim"))


def workspace_call(workspace, method, calls, default=None):
    """Call a workspace hook if this checkout has it, trying both project-style signatures."""
    function = getattr(workspace, method, None)
    if not callable(function):
        return default
    for args in calls:
        try:
            return function(*args)
        except TypeError:
            continue  # a parallel unit test may supply the one-argument form
        except (KeyError, ValueError, AttributeError, OSError):
            return default
    return default


def project_label(workspace, project):
    cost = workspace.cost(project)
    running = sum((project, role) in workspace.active for role in workspace.agents(project))
    return Text.assemble((project.name, "bold"), (f"  {running} running" if running else "", "yellow"),
                         (f"  ${cost:.4f}" if cost is not None else "", "green"))


class Settings(ModalScreen):
    BINDINGS = [("escape,f3", "dismiss", "Close"), ("m", "model", "Model"), ("c", "coordinator", "Coordinator"),
                ("l", "sign_in", "Sign in / API key"), ("r", "check", "Check"), ("t", "test", "Test call"),
                ("p", "add_project", "Add project"), ("d", "parallel", "Parallel delegation"),
                ("b", "backlog", "Work through backlog")]
    CSS = """
    Settings { align: center middle; }
    #box { width: 124; height: auto; border: round $accent; padding: 1 2; background: $surface; }
    #edit, #models { display: none; }
    #models { max-height: 12; }
    """

    def __init__(self, project):
        super().__init__()
        self.project, self.editing, self.checks, self.tests, self.models = project, None, {}, {}, {}

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(f"[b]Settings[/b] · {self.project.name}")
            yield DataTable(cursor_type="row", id="providers")
            yield Static(id="summary")
            yield Input(id="edit")
            yield OptionList(id="models")
            yield Footer()

    def on_mount(self):
        self.query_one(DataTable).add_columns("Provider", "Default model", "Connection", "Models", "Test call")
        self.action_check()
        if not self.workspace.demo:
            for name in PROVIDERS:
                self.workspace.model_list(name, self.models_changed, self.project)
        self.render_rows()
        self.set_interval(0.5, self.render_rows)

    def models_changed(self, _future=None):
        if threading.current_thread() is threading.main_thread():
            try:
                self.render_rows()
            except Exception:
                pass
        elif getattr(self.app, "is_running", False):
            self.app.call_from_thread(self.models_changed)

    @property
    def workspace(self):
        return self.app.workspace

    @property
    def provider(self):
        return PROVIDERS[self.query_one(DataTable).cursor_row]

    def render_rows(self):
        table = self.query_one(DataTable)
        row = table.cursor_row
        table.clear()
        for name in PROVIDERS:
            check = self.checks.get(name)
            status = ("Demo · offline" if self.workspace.demo else "Unchecked" if check is None
                      else check.result() if check.done() else "Checking…")
            if name == "deepseek" and not self.workspace.demo and not os.environ.get("DEEPSEEK_API_KEY"):
                status = "No key · L to add API key"
            tested = self.tests.get(name)
            result = "T to test" if tested is None else tested.result() if tested.done() else "Testing…"
            default = self.workspace.default_model(self.project, name)
            if name == "ollama" and not default:
                default = "Select tag (M)"
            if self.workspace.demo:
                model_status = "Demo · fixtures"
            else:
                try:
                    model_status = commands.model_catalog_summary(self.workspace, self.project, name)
                except (OSError, ValueError):
                    model_status = "unavailable"
            table.add_row(name, default or "CLI default", status,
                          Text(model_status, "dim"),
                          Text(result, "green" if result.startswith("✓") else "red" if result.startswith("✗") else "dim"))
        table.move_cursor(row=row)
        cost = self.workspace.cost(self.project)
        spend = f"${cost:.4f} reported by OpenCode" if cost is not None else "no OpenCode spend reported"
        self.query_one("#summary", Static).update(
            f"Coordinator: [b]{route_label(self.workspace, self.project, 'coordinator')}[/b]\n"
            f"Usage: {spend} · subscription quotas unavailable\n"
            f"Parallel delegation: [b]{self.workspace.setting('', 'parallel', 'on')}[/b] (D to switch)\n"
            f"Work through backlog: [b]{self.workspace.setting('', 'backlog', 'on')}[/b] (B to switch)")

    def action_parallel(self):
        value = "off" if self.workspace.setting("", "parallel", "on") != "off" else "on"
        self.workspace.save_setting("", "parallel", value)
        self.render_rows()

    def action_backlog(self):
        value = "off" if self.workspace.setting("", "backlog", "on") != "off" else "on"
        self.workspace.save_setting("", "backlog", value)
        self.render_rows()

    def action_check(self):
        if not self.workspace.demo:
            self.checks = {name: self.workspace.pool.submit(connection_status, name, self.project)
                           for name in PROVIDERS}

    def action_test(self):
        if self.workspace.demo:
            return self.notify("Start without --demo to test providers.")
        name = self.provider
        self.tests[name] = self.workspace.pool.submit(
            test, name, self.workspace.default_model(self.project, name), self.project)

    def edit(self, kind, value, placeholder):
        self.editing = kind
        field = self.query_one("#edit", Input)
        field.value, field.placeholder, field.display = value, placeholder, True
        field.focus()

    def action_model(self):
        known = self.workspace.model_list(self.provider, self.models_changed, self.project)
        if known:
            picker = self.query_one(OptionList)
            picker.clear_options()
            choices = [*known, "Custom…"] if self.provider == "ollama" else ["CLI default", *known, "Custom…"]
            picker.add_options(choices)
            picker.display = True
            return picker.focus()
        placeholder = ("Ollama model tag (e.g. qwen4:latest)" if self.provider == "ollama"
                       else f"Default {self.provider} model (blank = CLI default)")
        self.edit("model", self.workspace.default_model(self.project, self.provider), placeholder)

    def action_add_project(self):
        self.edit("project", "", "Project folder path")

    def on_option_list_option_selected(self, event):
        event.option_list.display = False
        choice = str(event.option.prompt)
        if choice == "Custom…":
            placeholder = "Ollama model tag" if self.provider == "ollama" else f"{self.provider} model ID"
            return self.edit("model", "", placeholder)
        self.workspace.set_default_model(self.project, self.provider, "" if choice == "CLI default" else choice)
        self.notify(f"{self.provider} default: {choice}. Press T to test it.")
        self.query_one(DataTable).focus()
        self.render_rows()

    def on_input_submitted(self, event):
        event.stop()
        field = self.query_one("#edit", Input)
        if self.editing == "project":
            path = Path(event.value.strip()).expanduser().resolve()
            if not event.value.strip() or not path.is_dir():
                return self.notify("Enter an existing project directory.", severity="error")
            self.app.open_project(path)
        else:
            self.workspace.set_default_model(self.project, self.provider, event.value.strip())
            self.notify("Default saved for new sessions.")
        self.editing, field.display = None, False
        self.query_one(DataTable).focus()
        self.render_rows()

    def action_coordinator(self):
        model = self.workspace.default_model(self.project, self.provider)
        if self.provider == "ollama" and not model:
            return self.notify("Pick an Ollama model tag first (M).", severity="warning")
        busy = (self.project, "coordinator") in self.workspace.active
        try:
            self.workspace.set_route(self.project, "coordinator", self.provider, model)
        except ValueError as error:
            return self.notify(str(error), severity="warning")
        self.notify(f"Coordinator now uses {self.provider} / {model or 'default'}."
                    + (" It starts on the next turn." if busy else ""))
        self.render_rows()

    def action_sign_in(self):
        if self.provider == "deepseek":
            prompt = NamePrompt("DeepSeek API key for all projects · type off to clear", password=True)
            self.app.push_screen(prompt, self.save_deepseek_key)
            return
        if self.provider == "ollama":
            prompt = NamePrompt(f"Ollama endpoint for all projects · type default for {OLLAMA_BASE_URL}")
            self.app.push_screen(prompt, self.save_ollama_url)
            return
        self.app.run_login(self.provider, AUTH_COMMANDS[self.provider][1])
        self.action_check()

    def save_ollama_url(self, url):
        if not url:
            return
        try:
            message = commands.run(self.app, f"/ollama-url {url}")
        except ValueError as error:
            return self.notify(str(error), severity="error")
        self.tests.pop("ollama", None)
        if not self.workspace.demo:
            self.checks["ollama"] = self.workspace.pool.submit(connection_status, "ollama", self.project)
        self.render_rows()
        self.notify(message)

    def save_deepseek_key(self, key):
        if not key:
            return
        if len(key.split()) != 1:
            return self.notify("Enter a single API key.", severity="error")
        commands.run(self.app, f"/deepseek-key {key}")
        self.tests.pop("deepseek", None)
        if not self.workspace.demo:
            self.checks["deepseek"] = self.workspace.pool.submit(connection_status, "deepseek", self.project)
        self.render_rows()
        self.notify("DeepSeek key cleared." if key == "off" else "DeepSeek key saved. Press T to test.")


class ProjectScreen(ModalScreen):
    """Browse skills (load, offload, add, edit) and the shared AGENTS.md / PROJECT_MEMORY.md."""
    BINDINGS = [("escape,f4", "dismiss", "Close"), ("space", "toggle", "Load/offload"),
                ("n", "new", "New skill"),
                ("a", "add", "Add skill folder"), ("e", "edit", "Edit"), ("slash", "filter", "Filter")]
    CSS = """
    ProjectScreen { align: center middle; }
    #box { width: 96%; height: 92%; border: round $accent; padding: 0 1; background: $surface; }
    Markdown { height: 1fr; }
    #skill-table { width: 1fr; height: 1fr; }
    #preview { width: 1fr; height: 1fr; border-left: solid $primary-darken-2; padding: 0 1; }
    #skill-path { height: auto; color: $text-muted; }
    """

    def __init__(self, project, tab="skills"):
        super().__init__()
        self.project, self.skills, self.listed, self.tab = project, [], [], tab

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(f"[b]Project[/b] · {self.project}")
            with TabbedContent(initial=self.tab):
                with TabPane("Skills", id="skills"):
                    yield Input(id="filter", placeholder="Filter by name, source or description")
                    with Horizontal():
                        yield DataTable(cursor_type="row", id="skill-table")
                        with Vertical(id="preview"):
                            yield Static(id="skill-path")
                            yield Markdown(id="skill-preview")
                for name in knowledge.FILES:
                    with TabPane(name, id=name.replace(".", "-")):
                        yield Markdown(id=f"view-{name.replace('.', '-')}")
            yield Footer()

    def on_mount(self):
        self.query_one(DataTable).add_columns("State", "Skill", "Where")
        self.refresh_view()
        self.query_one(DataTable).focus()

    def refresh_view(self):
        self.skills = knowledge.skills(self.project)
        self.render_table()
        for name in knowledge.FILES:
            path = self.project / name
            text = (path.read_text(errors="replace") if path.is_file()
                    else f"*{name} does not exist yet. Press E to create it.*")
            self.query_one(f"#view-{name.replace('.', '-')}", Markdown).update(text)

    def render_table(self):
        table = self.query_one(DataTable)
        row = table.cursor_row
        words = self.query_one("#filter", Input).value.lower().split()
        self.listed = [skill for skill in self.skills
                        if all(w in f"{skill['name']} {skill['where']} {skill['description']}".lower() for w in words)]
        table.clear()
        colors = {"loaded": "green", "in repo": "cyan", "global": "yellow", "off": "dim"}
        for skill in self.listed:
            table.add_row(Text(skill["state"], colors[skill["state"]]), skill["name"], Text(skill["where"], "dim"))
        table.move_cursor(row=min(row, max(0, len(self.listed) - 1)))
        self.show_preview()

    def current(self):
        row = self.query_one(DataTable).cursor_row
        return self.listed[row] if 0 <= row < len(self.listed) else None

    def show_preview(self):
        skill = self.current()
        path = skill["path"] / "SKILL.md" if skill else None
        self.query_one("#skill-path", Static).update(str(path) if path else "No skill matches the filter.")
        try:
            text = path.read_text(errors="replace")[:20000] if path else ""
        except OSError as error:
            text = f"*{error}*"
        if text.startswith("---\n") and "\n---" in text[4:]:  # YAML front matter would render as a heading
            header, _, body = text[4:].partition("\n---")
            text = f"```yaml\n{header}\n```\n{body.lstrip('-').lstrip()}"
        self.query_one("#skill-preview", Markdown).update(text)

    def on_data_table_row_highlighted(self, _event):
        self.show_preview()

    def on_input_changed(self, event):
        if event.input.id == "filter":
            self.render_table()

    def on_input_submitted(self, event):
        event.stop()
        self.query_one(DataTable).focus()

    def action_filter(self):
        self.query_one(TabbedContent).active = "skills"
        self.query_one("#filter", Input).focus()

    def action_toggle(self):
        skill = self.current()
        if self.query_one(TabbedContent).active != "skills" or not skill:
            return
        if skill["state"] == "in repo":
            return self.notify("This skill is committed in the repo. Remove it there.", severity="warning")
        try:
            if skill["state"] == "loaded":
                self.app.set_skill(self.project, skill, False)
                self.notify(f"Offloaded {skill['name']}. New agent turns no longer see it.")
            else:
                self.app.set_skill(self.project, skill, True)
                self.notify(f"Loaded {skill['name']} for Claude, Codex and OpenCode in this project.")
        except OSError as error:
            self.notify(str(error), severity="error")
        self.refresh_view()

    def action_new(self):
        def chosen(name):
            if not name:
                return
            try:  # create, open in $EDITOR, load into this project: what /skill new does
                self.notify(commands.skill(self.app, ["new", name]))
            except (ValueError, OSError) as error:
                self.notify(str(error), severity="error")
            self.refresh_view()
        self.app.push_screen(NamePrompt("Name of the new skill"), chosen)

    def action_add(self):
        def chosen(path):
            if path:
                self.app.run_skill_add(str(path), done=self.refresh_view)
        self.app.push_screen(FolderPicker("Choose a skill folder (or a folder of skills)"), chosen)

    def action_edit(self):
        tab = self.query_one(TabbedContent).active
        if tab == "skills":
            skill = self.current()
            if not skill:
                return
            if skill["state"] == "global" and "·" in skill["where"]:
                self.notify("Synced, built-in and plugin skills are rewritten by their CLI; edits may not last.",
                            severity="warning")
            self.app.edit_file(skill["path"] / "SKILL.md")
        else:
            name = next(name for name in knowledge.FILES if name.replace(".", "-") == tab)
            self.app.edit_file(self.project / name)
        self.refresh_view()


class FolderPicker(ModalScreen):
    """Browse folders from home; returns the chosen Path (or None)."""
    BINDINGS = [("escape", "dismiss", "Cancel"), ("o", "choose", "Choose highlighted")]
    CSS = """
    FolderPicker { align: center middle; }
    #box { width: 100; height: 32; border: round $accent; padding: 0 1; background: $surface; }
    Folders { height: 1fr; }
    """

    def __init__(self, title):
        super().__init__()
        self.title_text = title

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(f"[b]{self.title_text}[/b]")
            yield Input(str(Path.home()), id="path", placeholder="Folder path · Enter chooses it")
            yield Folders(Path.home())
            yield Footer()

    def on_mount(self):
        self.query_one(Folders).focus()

    def on_tree_node_highlighted(self, event):
        if event.node.data is not None:
            self.query_one("#path", Input).value = str(event.node.data.path)

    def on_input_submitted(self, event):
        event.stop()
        self.action_choose()

    def action_choose(self):
        path = Path(self.query_one("#path", Input).value.strip()).expanduser()
        if not path.is_dir():
            return self.notify("Choose an existing folder.", severity="error")
        self.dismiss(path)


class Folders(DirectoryTree):
    def filter_paths(self, paths):
        return [path for path in paths if path.is_dir() and not path.name.startswith(".")]


class ProjectPicker(ModalScreen):
    """Switch between open projects, browse folders, or create a new project folder."""
    BINDINGS = [("escape,f2", "dismiss", "Close"), ("o", "open", "Open highlighted"),
                ("n", "new", "New folder in highlighted")]
    CSS = """
    ProjectPicker { align: center middle; }
    #box { width: 110; height: 36; border: round $accent; padding: 0 1; background: $surface; }
    #open { height: auto; max-height: 8; }
    #path { margin: 1 0 0 0; }
    Folders { height: 1fr; }
    """

    def __init__(self, projects, current):
        super().__init__()
        self.projects, self.current, self.confirm = projects, current, None

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static("[b]Projects[/b]  open ones below · Enter switches")
            yield OptionList(*(Text.assemble(("● " if p == self.current else "  ", "green"), (p.name, "bold"),
                                             (f"  {p.parent}", "dim")) for p in self.projects), id="open")
            # select_on_focus would let the name typed after `n` replace the whole path
            yield Input(str(self.current.parent) + "/", id="path", select_on_focus=False,
                        placeholder="Folder path · Enter opens it · a missing folder is created after a second Enter")
            yield Folders(Path.home())
            yield Footer()

    def on_mount(self):
        self.query_one("#open", OptionList).highlighted = self.projects.index(self.current)
        self.query_one(Folders).focus()

    def on_option_list_option_selected(self, event):
        event.stop()
        self.app.select(self.projects[event.option_index], "coordinator")
        self.dismiss()

    def on_tree_node_highlighted(self, event):
        if event.node.data is not None:
            self.query_one("#path", Input).value = str(event.node.data.path)

    def action_open(self):
        self.choose(self.query_one("#path", Input).value)

    def action_new(self):
        field = self.query_one("#path", Input)
        field.value = field.value.rstrip("/") + "/"
        field.focus()
        field.cursor_position = len(field.value)
        self.notify("Type the new folder name, then press Enter twice.")

    def on_input_submitted(self, event):
        event.stop()
        self.choose(event.value)

    def choose(self, text):
        if not text.strip():
            return
        path = Path(text.strip()).expanduser().resolve()
        if path.is_file():
            return self.notify("That is a file. Choose a folder.", severity="error")
        if not path.exists():
            if self.confirm != path:
                self.confirm = path
                return self.notify(f"{path} does not exist. Press Enter again to create it.", severity="warning")
            try:
                path.mkdir(parents=True)
            except OSError as error:
                return self.notify(str(error), severity="error")
            self.notify(f"Created {path}")
        self.app.open_project(path)
        self.dismiss()


class TaskEdit(ModalScreen):
    """Title and notes of one task; dismisses with (title, notes) or None."""
    BINDINGS = [("escape", "dismiss", "Cancel"), Binding("ctrl+s", "save", "Save", priority=True)]
    CSS = """
    TaskEdit { align: center middle; }
    #box { width: 90; height: 22; border: round $accent; padding: 0 1; background: $surface; }
    #notes { height: 1fr; }
    """

    def __init__(self, title="", notes=""):
        super().__init__()
        self.title_text, self.notes = title, notes

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static("[b]Task[/b] · title, then notes")
            yield Input(self.title_text, placeholder="Title", max_length=200, id="title")
            yield TextArea(self.notes, id="notes")
            yield Footer()

    def on_input_submitted(self, event):
        event.stop()
        self.action_save()

    def action_save(self):
        title, notes = self.query_one("#title", Input).value.strip(), self.query_one("#notes", TextArea).text
        if not title or len(notes) > 2000:
            return self.notify("A task needs a title; notes are at most 2000 characters.", severity="error")
        self.dismiss((title, notes))


class TasksScreen(ModalScreen):
    """The project's tasks: what the agents registered and what you add."""
    BINDINGS = [("escape,f7", "dismiss", "Close"), ("a", "add", "Add"), ("e", "edit", "Edit"),
                ("space,x", "done", "Done/reopen"), ("s", "start", "In progress"), ("delete", "delete", "Delete"),
                ("f", "filter", "Open/all")]
    CSS = """
    TasksScreen { align: center middle; }
    #box { width: 96%; height: 92%; border: round $accent; padding: 0 1; background: $surface; }
    DataTable { height: 1fr; }
    #notes { height: auto; max-height: 8; color: $text-muted; }
    """

    def __init__(self, project):
        super().__init__()
        self.project, self.include_done, self.rows, self.seen = project, True, [], None

    @property
    def workspace(self):
        return self.app.workspace

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(id="heading")
            yield DataTable(cursor_type="row")
            yield Static(id="notes", markup=False)
            yield Footer()

    def on_mount(self):
        self.query_one(DataTable).add_columns("#", "Status", "Task", "Owner", "Updated")
        self.render_table()
        self.query_one(DataTable).focus()
        self.set_interval(0.5, self.render_table)  # agents change tasks while this is open

    def render_table(self):
        if self.seen == (changes := self.workspace.task_changes[self.project], self.include_done):
            return
        self.seen = changes, self.include_done
        table, current = self.query_one(DataTable), self.current()
        self.rows = self.workspace.tasks(self.project, self.include_done)
        table.clear()
        for task_id, status, title, owner, updated, _ in self.rows:
            style = "dim" if status == "done" else "yellow" if status == "in-progress" else ""
            table.add_row(*(Text(str(cell), style) for cell in (
                task_id, status, title, owner, time.strftime("%m-%d %H:%M", time.localtime(updated)))))
        ids = [row[0] for row in self.rows]
        if current and current[0] in ids:
            table.move_cursor(row=ids.index(current[0]))
        self.query_one("#heading", Static).update(Text.assemble(
            ("Tasks", "bold"), f" · {self.project.name} · {'all' if self.include_done else 'open only'}",
            ("" if self.rows else " · none yet, press a to add one", "dim")))
        self.show_notes()

    def current(self):
        row = self.query_one(DataTable).cursor_row
        return self.rows[row] if 0 <= row < len(self.rows) else None

    def show_notes(self):
        task = self.current()
        self.query_one("#notes", Static).update(task[5] if task else "")

    def on_data_table_row_highlighted(self, _event):
        self.show_notes()

    def change(self, method, *args, **kwargs):
        try:
            method(self.project, *args, **kwargs)
        except ValueError as error:
            self.notify(str(error), severity="error", markup=False)
        self.render_table()

    def action_add(self):
        def chosen(result):
            if result:
                self.change(self.workspace.add_task, *result)
        self.app.push_screen(TaskEdit(), chosen)

    def action_edit(self):
        if not (task := self.current()):
            return

        def chosen(result):
            if result:
                self.change(self.workspace.update_task, task[0], *result)
        self.app.push_screen(TaskEdit(task[2], task[5]), chosen)

    def action_done(self):
        if task := self.current():
            self.change(self.workspace.update_task, task[0], status="open" if task[1] == "done" else "done")

    def action_start(self):
        if task := self.current():
            self.change(self.workspace.update_task, task[0], status="in-progress")

    def action_delete(self):
        if task := self.current():
            self.app.ask(f"Delete task #{task[0]} '{task[2]}'? (y/n)",
                         lambda: self.change(self.workspace.delete_task, task[0]))

    def action_filter(self):
        self.include_done = not self.include_done
        self.render_table()


class AgentTree(Tree):
    BINDINGS = [Binding("shift+up", "app.extend(-1)", show=False), Binding("shift+down", "app.extend(1)", show=False),
                Binding("delete,backspace", "app.delete_marked", show=False),
                Binding("left", "collapse_or_parent", show=False), Binding("right", "expand", show=False),
                Binding("enter", "pick", show=False)]

    def action_pick(self):
        self.action_select_cursor()
        self.app.query_one("#message").focus()  # Enter picks the agent to talk to; a click keeps the arrows here

    def action_collapse_or_parent(self):
        node = self.cursor_node
        # Coordinator is the agent-tree root under its project row; Left goes to the project (as before)
        # instead of folding the whole tree away.
        coordinator = (node is not None and isinstance(node.data, tuple)
                       and len(node.data) == 2 and node.data[1] == "coordinator")
        if node is not None and node.is_expanded and node.children and not coordinator:
            node.collapse()
        else:
            self.action_cursor_parent()

    def action_expand(self):
        if (node := self.cursor_node) is not None and node.allow_expand:
            node.expand()

    def on_click(self, event):
        if event.button == 3 or event.ctrl or event.shift:
            event.prevent_default()  # the app handles these; they must not also expand or open


class ContextMenu(ModalScreen):
    """Small popup list near AT (x, y), or centered; dismisses with the chosen key."""
    BINDINGS = [("escape", "dismiss", "Close")]
    CSS = """
    ContextMenu { align: center middle; }
    #menu { width: 24; height: auto; border: round $accent; background: $surface; }
    """

    def __init__(self, items, at=None):
        super().__init__()
        self.items, self.at = items, at

    def compose(self) -> ComposeResult:
        yield OptionList(*(label for label, _ in self.items), id="menu")

    def on_mount(self):
        menu = self.query_one("#menu", OptionList)
        if self.at:
            self.styles.align = "left", "top"
            x, y = self.at
            menu.styles.offset = (max(0, min(x, self.app.size.width - 26)),
                                  max(0, min(y, self.app.size.height - len(self.items) - 2)))
        menu.focus()

    def on_option_list_option_selected(self, event):
        event.stop()
        self.dismiss(self.items[event.option_index][1])

    def on_click(self, event):
        if event.widget is self:
            self.dismiss(None)


class Confirm(ModalScreen):
    BINDINGS = [("y", "answer(True)", "Yes"), ("n,escape", "answer(False)", "No")]
    CSS = """
    Confirm { align: center middle; }
    #box { width: 70; height: auto; max-height: 100%; border: round $accent; padding: 1 2; background: $surface; }
    #details { height: auto; max-height: 10; margin-bottom: 1; }
    """

    def __init__(self, question, details=""):
        super().__init__()
        self.question = question
        self.details = details  # long list shown in a scrollable area; the question and y/n stay visible

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(Text(self.question))
            if self.details:
                with VerticalScroll(id="details"):
                    yield Static(Text(self.details))
            yield Footer()

    def action_answer(self, yes):
        self.dismiss(yes)


class AgentHandler(App):
    TITLE = "AgentHandler"
    CSS = """
    #side { width: 30%; min-width: 24; max-width: 62; border-right: solid $primary-darken-2; }
    #agents { height: 1fr; scrollbar-size-horizontal: 0; }
    #knowledge { height: auto; padding: 0 1; border-top: solid $primary-darken-2; }
    #topbar { height: 1; background: $boost; }
    #header { width: 1fr; padding: 0 1; }
    #version { width: auto; padding: 0 1; color: $text-muted; }
    #badge { width: auto; padding: 0 1; display: none; text-style: bold; color: $warning; }
    #badge.lit { background: $warning; color: $background; }
    #chats { height: 1fr; }
    Chat { height: 1fr; padding: 0 1; }
    Chat .author { margin: 1 0 0 0; }
    Chat .earlier { color: $text-muted; }
    Chat Markdown { margin: 0; padding: 0; }
    Chat MarkdownBlock { link-color: $accent; link-style: underline; }
    /* Textual's default headings are underlined and colored like links; make them plain bold titles. */
    Chat MarkdownH1, Chat MarkdownH2, Chat MarkdownH3, Chat MarkdownH4 {
        text-style: bold; color: $text; background: transparent; margin: 1 0 0 0; content-align: left top;
    }
    #working { height: 1; padding: 0 1; display: none; }
    #hints { height: auto; max-height: 14; background: $boost; border: none; display: none; }
    #message { height: auto; max-height: 10; }
    #attachments { height: auto; padding: 0 1; display: none; }
    #attachments Static { width: auto; margin: 0 1 0 0; padding: 0 1; background: $boost; }
    #attachments Static:hover { background: $accent; color: $background; }
    """
    BINDINGS = [
        Binding("tab", "agent(1)", "Next agent", priority=True),
        Binding("shift+tab", "agent(-1)", "Prev agent", priority=True),
        Binding("f2", "projects", "Projects"),
        Binding("f3", "settings", "Settings"),
        Binding("f4", "project", "Skills & memory"),
        Binding("f5", "new_agent", "New agent"),
        Binding("f6", "menu", "Menu", priority=True),  # TextArea also uses F6
        Binding("f7", "tasks", "Tasks", priority=True),  # TextArea also uses F7
        Binding("f8", "interrupt", "Interrupt"),
        Binding("f9", "close", "Close agent"),
        Binding("ctrl+t", "mark", "Mark"),
        Binding("ctrl+k", "fold_knowledge", "Fold knowledge", priority=True),
        Binding("ctrl+g", "questions", "Q&A", priority=True),
        Binding("escape", "clear_marks", show=False),
        Binding("ctrl+o", "sidebar", "Sidebar"),
        Binding("up", "hint(-1)", show=False),
        Binding("down", "hint(1)", show=False),
        Binding("pageup", "scroll(-1)", show=False, priority=True),
        Binding("pagedown", "scroll(1)", show=False, priority=True),
        Binding("ctrl+q,f10", "quit", "Quit", priority=True),
    ]

    def __init__(self, workspace, projects):
        super().__init__()
        self.workspace, self.projects = workspace, projects
        self.project, self.role = projects[0], "coordinator"
        self.child, self.shown = None, None  # selected sub-agent row id; key of the chat on screen
        self.nodes, self.request_nodes, self.chats, self.completions = {}, {}, {}, []
        self.marks = set()  # (project, worker) pairs picked for closing together
        self.task_seen, self.task_noticed = {}, {}  # per project: changes looked at; (changes, blink until)
        self.anchor = self.range_end = None  # where a Shift range starts, and where Shift+arrows left it
        self.knowledge_folded = True  # default collapsed; restored from the project setting on mount/select
        self.knowledge_view = None
        self.composer_serial = 0  # bumped per sent message to drop stale clipboard captures
        self.attachments = []  # pending screenshot files for the composer
        self._pending_dir = None

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Vertical(id="side"):
                yield AgentTree("Projects", id="agents")
                yield Static(id="knowledge")
            with Vertical():
                with Horizontal(id="topbar"):
                    yield Static(id="header")
                    yield Static(id="badge")
                    yield Static(f"v{app_version()}", id="version")
                yield Vertical(id="chats")
                yield QuestionsPanel()
                yield Static(Text("● working…", "yellow"), id="working")
                yield OptionList(id="hints")
                yield Horizontal(id="attachments")
                yield MessageBox(id="message", placeholder="Message the selected agent · / for commands · paste a screenshot · Shift+Enter for a new line")
        yield TwoLineFooter()

    def on_mount(self):
        if self.workspace.demo:
            self.sub_title = "demo · simulated agents"
        self.query_one(Tree).show_root = False
        self.query_one("#hints", OptionList).can_focus = False  # typing stays in the message box
        self.set_interval(0.2, self.tick)
        self.set_interval(1, self.workspace.supervise)
        self.set_interval(3, self.refresh_knowledge)
        self.set_interval(3, self.check_owner)
        self.set_interval(60, self.workspace.refresh_due_models)
        for project in self.projects:
            self.load_builtin_skills(project)
        self.select(self.project, self.role)
        self.restore_knowledge_folded(self.project)
        self.refresh_knowledge()
        for provider in PROVIDERS:
            self.model_list(provider)  # prefetch so /model lists models at once
        self.query_one("#message", MessageBox).focus()

    def open_project(self, path):
        if path not in self.projects:
            self.projects.append(path)
            self.workspace.save_setting("", f"project:{path}", str(path))
            with self.workspace.db:
                self.workspace.db.execute("DELETE FROM settings WHERE project='' AND name=?", (f"closed:{path}",))
            self.load_builtin_skills(path)
            if not self.workspace.demo:
                problem = config.ensure_ollama_server(path)
                if problem:
                    self.notify(problem, severity="warning", timeout=10)
        self.select(path, "coordinator")

    def load_builtin_skills(self, project):
        try:
            knowledge.load_builtins(project, lambda name: self.workspace.setting(project, f"skill_off:{name}"))
        except OSError as error:
            self.notify(f"Could not link the built-in skills into {project.name}: {error}", markup=False)

    def set_skill(self, project, skill, on):
        """Load or offload a skill; remember it for the shipped ones so they stay off."""
        (knowledge.load if on else knowledge.offload)(project, skill)
        if skill.get("builtin"):
            self.workspace.save_setting(project, f"skill_off:{skill['name']}", "" if on else "1")

    def action_tasks(self):
        if isinstance(self.screen, ModalScreen):
            return
        project = self.project

        def closed(_):
            self.task_seen[project] = self.workspace.task_changes[project]
        closed(None)
        self.show_badge()
        self.push_screen(TasksScreen(project), closed)

    def show_badge(self):
        """'Tasks ●N' after changes the user has not looked at: blinks for a few seconds, then stays."""
        project, now = self.project, time.monotonic()
        changes = self.workspace.task_changes[project]
        if isinstance(self.screen, TasksScreen):
            self.task_seen[project] = changes
        unseen = changes - self.task_seen.get(project, 0)
        if self.task_noticed.get(project, (0, 0))[0] != changes:
            self.task_noticed[project] = changes, now + 5
        badge = self.query_one("#badge", Static)
        badge.display = unseen > 0
        if unseen > 0:
            badge.update(f"Tasks ●{unseen}")
            until = self.task_noticed[project][1]
            badge.set_class(now >= until or int(now / 0.4) % 2 == 0, "lit")

    def ask(self, question, then, details=""):
        self.push_screen(Confirm(question, details), lambda yes: then() if yes else None)

    def drop_agent(self, project, name):
        self.workspace.close_agent(project, name)
        self.marks.discard((project, name))
        node = self.nodes.pop((project, name), None)
        if chat := self.chats.pop((project, name), None):
            chat.remove()
        if node is not None:
            # A removed parent's managed descendants are re-parented by tick(); only prune a leaf subtree now.
            if not any(is_managed_agent(child.data) for child in node.children):
                doomed = self.subtree_ids(node)
                for key in [key for key, request in self.request_nodes.items() if id(request) in doomed]:
                    del self.request_nodes[key]
                node.remove()
        if path := self.workspace.worktree(project, name):
            self.offer_worktree_removal(project, name, path)

    @staticmethod
    def subtree_ids(node):
        found, stack = {id(node)}, list(node.children)
        while stack:
            child = stack.pop()
            found.add(id(child))
            stack.extend(child.children)
        return found

    def offer_worktree_removal(self, project, name, path):
        def remove():
            try:
                self.workspace.remove_worktree(project, name, confirmed=True)
                self.notify(f"Removed {path}.")
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                self.notify(str(error), severity="error")
        lost = self.workspace.unmerged(project, name)
        self.ask(f"Remove {name}'s git worktree {path}?\n\n" + (
            f"It has {lost}. They are committed to branch ah/{name}, which is kept so you can still "
            f"merge it, then the folder is removed. (y/n)" if lost else
            f"Everything on ah/{name} is merged; the branch is deleted too. (y/n)"), remove)

    def close_agent(self, project, name):
        def close():
            self.drop_agent(project, name)
            self.select(project, "coordinator")
            self.notify(f"Closed {name}. Its chat is kept.")
        if (project, name) in self.workspace.active:
            self.ask(f"{name} is running. Stop it and close it? (y/n)", close)
        else:
            close()

    def close_agents(self, project, names, title):
        """Confirm once, naming every agent that will go, then close them all."""
        def close():
            for name in names:
                self.drop_agent(project, name)
            self.select(project, "coordinator")
            self.notify(f"Closed {', '.join(names)}. Chats are kept.")
        running = [name for name in names if (project, name) in self.workspace.active]
        self.ask(f"{title}\n\nWill close: {', '.join(names)}\n"
                 f"Running turns will be stopped{': ' + ', '.join(running) if running else ' (none running now)'}. "
                 "Queued messages are dropped; chats are kept. (y/n)", close)

    def close_all(self, project):
        names = self.workspace.agents(project)[1:]
        if not names:
            return self.notify(f"{project.name} has no workers to close.")
        self.close_agents(project, names, f"Close all {len(names)} workers in {project.name}?")

    def clean_stopped_agents(self, project):
        """Close stopped workers and clear done tasks/finished observed jobs for PROJECT only.

        Active or queued workers, the coordinator, unresolved unknown jobs, open tasks, pending
        approvals and workers with live descendants are left untouched. Chats stay. If worktrees are involved,
        one popup lists everything first and 'n' changes nothing; confirmed worktrees are deleted too.
        """
        workspace = self.workspace

        def pending_approval_names():
            try:
                rows = workspace.db.execute(
                    "SELECT requester, owner, worker FROM approvals WHERE project=? AND status='pending'",
                    (str(project),)).fetchall()
            except Exception:
                return set()
            names = set()
            for row in rows:
                for value in row:
                    if isinstance(value, str) and value:
                        names.add(value)
            return names

        def descendants_of(role, roles):
            child_map = self.hierarchy(project, roles)
            found, stack = set(), list(child_map.get(role, []))
            while stack:
                child = stack.pop()
                if child in found:
                    continue
                found.add(child)
                stack.extend(child_map.get(child, []))
            return found

        def eligible(name, gone=()):
            roles = workspace.agents(project)
            if name == "coordinator" or name not in roles:
                return False
            if (project, name) in workspace.active:
                return False
            if workspace.pending.get((project, name)):
                return False
            if workspace.status(project, name) not in ("done", "failed"):
                return False
            if descendants_of(name, roles) - set(gone):  # PLANNED closures count as gone
                return False
            if name in pending_approval_names():
                return False
            return True

        roles = workspace.agents(project)
        child_map = self.hierarchy(project, roles)
        order, seen = [], set()

        def walk(role):
            if role in seen:
                return
            seen.add(role)
            for child in child_map.get(role, []):
                walk(child)
            order.append(role)

        walk("coordinator")
        for role in roles:
            walk(role)

        def worktree_entry(name):
            """(name, path, summary) for NAME's worktree, None without one; raises ValueError if it cannot be deleted safely."""
            path = workspace.worktree(project, name)
            if not path or workspace.worktree_gone(project, name, path):
                return None
            try:
                return name, path, workspace.discard_summary(project, name)  # summary = (text, fingerprint)
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                raise ValueError(f"{path} ({error})") from error

        # Plan first, change nothing: deepest descendants first, so nested stopped workers go before their parents.
        planned, entries, notes, blocked = [], {}, [], []
        for name in order:
            if name == "coordinator" or not eligible(name, planned):
                continue
            try:
                entry = worktree_entry(name)
            except ValueError as error:
                blocked.append(f"- {name} stays open: worktree {error}")
                continue
            planned.append(name)
            if entry:
                entries[name] = entry
        leftovers = {}
        for name in workspace.leftover_worktrees(project):
            try:
                leftovers[name] = worktree_entry(name)
            except ValueError as error:
                blocked.append(f"- {name}: worktree kept, not deleted: {error}")

        def perform():
            closed, tasks_cleared, jobs_cleared, deleted = [], 0, 0, 0
            for name in planned:
                if not eligible(name):  # the popup may have been open for a while
                    self.notify(f"{name} is no longer stopped; left open.", severity="warning")
                    continue
                if name in entries:
                    try:  # revalidated against exactly what was shown; on failure the worker stays
                        workspace.discard_worktree(project, name, entries[name][1], entries[name][2], closing=True)
                        deleted += 1
                    except (ValueError, OSError, subprocess.SubprocessError) as error:
                        self.notify(f"Kept {name} and its worktree: {error}", severity="error")
                        continue
                workspace.close_agent(project, name)  # existing close semantics: halt, remove from sidebar, keep chat
                closed.append(name)
                self.marks.discard((project, name))
                self.nodes.pop((project, name), None)
                for key in [key for key in self.chats if key[:2] == (project, name)]:
                    chat = self.chats.pop(key)
                    if chat is not None:
                        chat.remove()
            for name, entry in leftovers.items():
                try:
                    workspace.discard_worktree(project, name, entry[1], entry[2])
                    deleted += 1
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    self.notify(f"Kept {name}'s worktree: {error}", severity="error")

            for row in workspace.tasks(project):
                task_id, status = row[0], row[1]
                if status != "done":
                    continue
                current = workspace.task(project, task_id)
                if current is None or current[1] != "done":  # recheck immediately before deleting
                    continue
                workspace.delete_task(project, task_id)
                tasks_cleared += 1

            try:
                child_rows = workspace.db.execute(
                    "SELECT id, status FROM children WHERE project=?", (str(project),)).fetchall()
            except Exception:
                child_rows = []
            for child_id, status in child_rows:
                if status not in TERMINAL_CHILD_STATUSES:
                    continue
                current = workspace.db.execute("SELECT status FROM children WHERE project=? AND id=?",
                                               (str(project), child_id)).fetchone()
                if current is None or current[0] not in TERMINAL_CHILD_STATUSES:
                    continue  # recheck immediately: never delete running or unknown jobs
                with workspace.db:
                    cursor = workspace.db.execute("DELETE FROM children WHERE project=? AND id=? AND status=?",
                                                  (str(project), child_id, current[0]))
                jobs_cleared += max(0, cursor.rowcount)

            if self.project == project and (self.role in closed or self.role not in workspace.agents(project)):
                self.select(project, "coordinator")
            else:
                self.tick()
            return (f"Cleaned {project.name}: closed {len(closed)} worker(s), "
                    f"cleared {tasks_cleared} done task(s), removed {jobs_cleared} finished job(s)"
                    + (f", deleted {deleted} worktree(s)." if deleted else "."))

        if not entries and not leftovers and not blocked:
            return perform()
        lines = [f"- close {name}" + (f": worktree {entries[name][1]} will be DELETED ({entries[name][2][0]})"
                                     if name in entries else "") for name in planned]
        lines += [f"- delete leftover worktree of {name}: {entry[1]} ({entry[2][0]})" for name, entry in leftovers.items()]
        self.ask(f"Clean {project.name}: close the workers listed, clear done tasks and finished jobs, and "
                 "PERMANENTLY DELETE the listed worktrees with their uncommitted work and unmerged commits. "
                 "n or Esc changes nothing. (y/n)", lambda: self.notify(perform()),
                 "\n".join(lines + blocked) or "nothing to close")
        return "Confirm the cleanup popup; n changes nothing."

    def action_close(self):
        if isinstance(self.screen, ModalScreen):
            return
        if self.child:
            return self.notify("Sub-agents are read-only; select the parent agent.")
        project, role = self.project, self.role
        marked = [name for name in self.workspace.agents(project) if (project, name) in self.marks]
        if marked:
            self.close_agents(project, marked, f"Close {len(marked)} marked worker(s)?")
        elif role != "coordinator":
            self.close_agents(project, [role], f"Close {role}?")
        else:
            self.close_all(project)

    def action_mark(self):
        if isinstance(self.screen, ModalScreen):
            return
        if self.child:
            return self.notify("Sub-agents are read-only; select the parent agent.")
        if self.role == "coordinator":
            return self.notify("The coordinator cannot be marked; select a worker.")
        self.marks ^= {(self.project, self.role)}
        self.tick()

    def agent_keys(self, project):
        """(project, role) of its managed agents in sidebar tree order; the coordinator is first."""
        root = self.nodes.get((project, "coordinator")) or self.nodes.get((project, None))
        keys, seen = [], set()

        def visit(node):
            data = node.data
            if is_managed_agent(data) and data[0] == project and data not in seen:
                seen.add(data)
                keys.append(data)
            for child in node.children:
                visit(child)

        if root is not None:
            visit(root)
        return keys

    def mark_range(self, project, start, end):
        """Make the selection in PROJECT the workers from START to END."""
        keys = self.agent_keys(project)
        low, high = sorted((keys.index(start), keys.index(end)))
        self.marks = {key for key in self.marks if key[0] != project}
        self.marks |= {key for key in keys[low:high + 1] if key[1] != "coordinator"}
        self.tick()

    def action_sidebar(self):
        if isinstance(self.screen, ModalScreen):
            return
        tree = self.query_one(Tree)
        self.query_one("#message" if tree.has_focus else "#agents").focus()

    def action_extend(self, step):
        tree = self.query_one(Tree)
        node = tree.cursor_node
        if node is None or node.data is None or node.data[1] is None:
            return tree.action_cursor_down() if step > 0 else tree.action_cursor_up()
        project, role = node.data[:2]  # a sub-agent counts as its parent
        keys, key = self.agent_keys(project), (project, role)
        if key not in keys:
            return
        end = keys[max(0, min(len(keys) - 1, keys.index(key) + step))]
        if key != self.range_end:  # the cursor was moved: a new range starts here
            self.anchor = key
        if self.anchor not in keys or self.anchor[1] == "coordinator":
            self.anchor = end
        self.range_end = end
        self.mark_range(project, self.anchor, end)
        tree.move_cursor(self.nodes[end])

    def action_delete_marked(self):
        node = self.query_one(Tree).cursor_node
        if node is None or node.data is None:
            return
        project, role = node.data[:2]
        names = [name for _, name in self.agent_keys(project) if (project, name) in self.marks]
        if not names and len(node.data) == 2 and role not in (None, "coordinator"):
            names = [role]
        if names:
            self.close_agents(project, names, f"Close {len(names)} selected worker(s)?")

    def click_node(self, node, event):
        """Ctrl toggles a worker in the selection, Shift selects a range, a plain click clears it."""
        if not (event.ctrl or event.shift):
            self.marks.clear()
            return self.tick()
        if len(node.data) != 2 or node.data[1] in (None, "coordinator"):
            return
        key = project, role = node.data
        if event.ctrl:
            self.marks ^= {key}
            self.select(project, role)
        else:
            keys = self.agent_keys(project)
            start = self.anchor if self.anchor in keys and self.anchor[1] != "coordinator" else key
            self.mark_range(project, start, key)
            self.query_one(Tree).move_cursor(node)

    def action_clear_marks(self):
        if not isinstance(self.screen, ModalScreen):
            self.marks.clear()
            self.tick()

    def renamed(self, project, old, new):
        self.nodes[project, new] = self.nodes.pop((project, old))
        self.nodes[project, new].data = (project, new)
        if chat := self.chats.pop((project, old), None):
            self.chats[project, new] = chat
        if (project, old) in self.marks:
            self.marks ^= {(project, old), (project, new)}
        self.select(project, new if self.role == old and self.project == project else self.role)

    def close_project(self, project):
        if len(self.projects) == 1:
            return self.notify("This is the only open project; open another first.", severity="error")

        def close():
            for role in self.workspace.agents(project):
                self.workspace.halt(project, role)
            self.workspace._invalidate_frontier_requests(project)
            self.projects.remove(project)
            self.marks -= {key for key in self.marks if key[0] == project}
            with self.workspace.db:
                self.workspace.db.execute("DELETE FROM settings WHERE project='' AND name=?", (f"project:{project}",))
            self.workspace.save_setting("", f"closed:{project}", "1")  # keeps the default cwd project closed too
            self.nodes.pop((project, None)).remove()  # its agent nodes go with it
            for key in [key for key in self.nodes if key[0] == project]:
                del self.nodes[key]
            for key in [key for key in self.request_nodes if key[0] == project]:
                del self.request_nodes[key]
            for key in [key for key in self.chats if key[0] == project]:
                self.chats.pop(key).remove()
            self.select(self.projects[0], "coordinator")
            self.notify(f"Closed {project.name}. Its files are untouched.")
        if any((project, role) in self.workspace.active for role in self.workspace.agents(project)):
            self.ask(f"Agents in {project.name} are running. Stop them and close the project? (y/n)", close)
        else:
            close()

    def show_menu(self, node, at=None):
        if len(node.data) != 2:  # observed sub-agents and requests are read-only
            return
        project, role = node.data
        self.select(project, role or "coordinator")
        items = [("New agent", "new")]
        if role is None:
            items += [("Close all workers", "all"), ("Close project", "project")]
        elif role != "coordinator":
            items += [("Rename agent", "rename"), ("Close agent", "agent")]

        def chosen(action):
            if action == "new":
                self.action_new_agent()
            elif action == "rename":
                self.prefill(f"/rename {role} ")
            elif action == "agent":
                self.close_agent(project, role)
            elif action == "all":
                self.close_all(project)
            elif action == "project":
                self.close_project(project)
        self.push_screen(ContextMenu(items, at), chosen)

    def action_menu(self):
        node = None if isinstance(self.screen, ModalScreen) else self.query_one(Tree).cursor_node
        if node is not None and node.data is not None:
            self.show_menu(node)

    def on_click(self, event):
        tree = self.query_one(Tree)
        if event.widget is tree and event.button in (1, 3):
            node = tree.get_node_at_line(tree.scroll_offset.y + event.y)
            if node is not None and node.data is not None:
                event.stop()
                if event.button == 1:
                    return self.click_node(node, event)
                self.show_menu(node, (event.screen_x, event.screen_y))
        elif event.widget is not None and event.widget.id == "knowledge" and event.button == 1:
            event.stop()
            self.toggle_knowledge()
        elif event.widget is not None and event.button == 1 and getattr(event.widget, "attachment_index", None) is not None:
            event.stop()
            self.remove_attachment(event.widget.attachment_index)

    def restore_knowledge_folded(self, project):
        self.knowledge_folded = self.workspace.setting(project, "knowledge_folded") != "0"

    def toggle_knowledge(self):
        self.knowledge_folded = not self.knowledge_folded
        self.workspace.save_setting(self.project, "knowledge_folded", "1" if self.knowledge_folded else "0")
        self.refresh_knowledge()

    def action_questions(self):
        if isinstance(self.screen, ModalScreen):
            return
        panel = self.query_one(QuestionsPanel)
        panel.collapsed = not panel.collapsed
        if panel.collapsed:
            self.query_one("#message", MessageBox).focus()
        else:  # after the refresh: hidden widgets cannot take the focus
            self.call_after_refresh((panel.list if panel.field.disabled else panel.field).focus)

    def action_fold_knowledge(self):
        self.toggle_knowledge()

    def refresh_knowledge(self):
        if not self.is_running:
            return
        project = self.project
        files = [Text.assemble((f"{'✓' if (project / name).is_file() else '✗'} ", "green" if (project / name).is_file() else "red"),
                               name, "\n") for name in knowledge.FILES]
        found = knowledge.skills(project)
        loaded = [skill["name"] for skill in found if skill["state"] in ("loaded", "in repo")]
        globals_ = sum(skill["state"].startswith("global") for skill in found)
        self.knowledge_text = Text.assemble(
            ("Project knowledge  ", "bold"), ("F4\n", "dim"), *files,
            f"Skills: {', '.join(loaded) if loaded else 'none loaded'}", (f"  +{globals_} global", "dim"))
        if self.knowledge_folded:
            present = sum((project / name).is_file() for name in knowledge.FILES)
            view = Text.assemble(("▸ ", "dim"), ("Project knowledge", "bold"),
                                 (f" · {present + len(loaded)} loaded  ", ""), ("(F4)", "dim"))
        else:
            view = self.knowledge_text
        if view != self.knowledge_view:
            self.knowledge_view = view
            self.query_one("#knowledge", Static).update(view)

    def select(self, project, role, child=None):
        changed = project != self.project
        self.project, self.role, self.child = project, role, child
        if child is None:
            self.anchor = project, role
        if changed:
            self.restore_knowledge_folded(project)
            self.refresh_knowledge()
        self.tick()
        node = self.nodes.get((project, role))
        if node is None:
            return
        target = node
        if child is not None:
            target = next((leaf for leaf in node.children
                           if is_external_child(leaf.data) and leaf.data[2] == child), node)
        self.query_one(Tree).move_cursor(target)

    def select_requester(self, project, role):
        """A pending/rejected request row has no chat of its own; keep its requester's chat on screen."""
        changed = project != self.project
        self.project, self.role, self.child = project, role, None
        self.anchor = project, role
        if changed:
            self.restore_knowledge_folded(project)
            self.refresh_knowledge()
        self.tick()

    def set_node_label(self, node, label):
        """Set a sidebar row's label only when it changed.

        tick() rebuilds every row's Text each poll; set_label() on an identical label still lays the tree
        out again, which costs far more than the comparison.
        """
        if getattr(node, "_last_label", None) == label:
            return
        node._last_label = label
        node.set_label(label)

    def check_owner(self):
        if not self.workspace.demo and not self.workspace.owns():
            self.notify("Another AgentHandler instance took over; closing", severity="warning")
            self.set_timer(1.5, self.action_quit)

    def tick(self):
        if not self.is_running:
            return
        self.workspace.update()
        tree = self.query_one(Tree)
        for project in self.projects:
            if (project, None) not in self.nodes:
                self.nodes[project, None] = tree.root.add("", data=(project, None), expand=True)
            self.reconcile_project(project)
        self.show_badge()
        self.query_one(QuestionsPanel).sync(self.workspace, self.project)
        self.render_chat()

    def hierarchy(self, project, roles):
        """Parent -> ordered managed children, tolerating missing/legacy hooks and bad parents."""
        role_set = set(roles)
        parents = {"coordinator": None}
        for role in roles:
            if role == "coordinator":
                continue
            parent = workspace_call(self.workspace, "parent_of", [(project, role), (role,)], default=None)
            if not isinstance(parent, str) or parent not in role_set or parent == role:
                owner = workspace_call(self.workspace, "branch_owner", [(project, role), (role,)], default=None)
                parent = owner if isinstance(owner, str) and owner in role_set and owner != role else "coordinator"
            parents[role] = parent
        # Break any parent cycle or chain into a missing parent by falling back to the branch owner/root.
        for _ in range(len(roles) + 1):
            changed = False
            for role in roles:
                current, seen = role, set()
                while current != "coordinator" and current in role_set:
                    if current in seen:
                        owner = workspace_call(self.workspace, "branch_owner", [(project, current), (current,)],
                                               default=None)
                        fallback = owner if (isinstance(owner, str) and owner in role_set
                                             and owner not in seen and owner != current) else "coordinator"
                        if parents.get(current) != fallback:
                            parents[current] = fallback
                            changed = True
                        break
                    seen.add(current)
                    current = parents.get(current, "coordinator")
            if not changed:
                break
        child_roles = {role: [] for role in roles}
        for role in roles:
            if role == "coordinator":
                continue
            parent = parents.get(role)
            if parent not in child_roles or parent == role:
                parent = "coordinator"
            child_roles[parent].append(role)
        return child_roles

    def pending_requests(self, project):
        """Pending and rejected delegation requests for PROJECT, tolerant of an absent backend hook."""
        raw = workspace_call(self.workspace, "delegation_requests", [(project,), ()], default=[])
        if isinstance(raw, dict):
            raw = list(raw.values())
        try:
            raw = list(raw or [])
        except TypeError:
            return []
        requests = []
        for request in raw:
            if not isinstance(request, dict):
                continue
            req_project = request.get("project")
            if req_project is not None and str(req_project) != str(project):
                continue
            status = str(request.get("status") or "pending").strip().lower()
            if status.startswith("pending") or status == "rejected":
                requests.append(request)
        return requests

    def reconcile_project(self, project):
        project_node = self.nodes[project, None]
        self.set_node_label(project_node, project_label(self.workspace, project))
        roles = list(dict.fromkeys(self.workspace.agents(project)))
        if "coordinator" not in roles:
            roles.insert(0, "coordinator")
        role_set = set(roles)
        child_roles = self.hierarchy(project, roles)
        # Keep existing siblings where they already sit (renames and late additions don't reshuffle the tree).
        for role in roles:
            parent_node = self.nodes.get((project, role))
            if parent_node is None:
                continue
            positions = {child.data[1]: index for index, child in enumerate(parent_node.children)
                         if is_managed_agent(child.data)}
            wanted = child_roles.get(role, [])
            existing = sorted((name for name in wanted if name in positions), key=positions.__getitem__)
            child_roles[role] = existing + [name for name in wanted if name not in positions]

        order = []

        def ensure(role, parent_node):
            node = self.nodes.get((project, role))
            if node is None:
                node = parent_node.add_leaf("", data=(project, role))
                self.nodes[project, role] = node
            elif node.data != (project, role):
                node.data = (project, role)
            order.append(role)
            for child_role in child_roles.get(role, []):
                ensure(child_role, node)
            return node

        coordinator_node = ensure("coordinator", project_node)
        for role in order:
            self.set_node_label(self.nodes[project, role],
                                agent_label(self.workspace, project, role, (project, role) in self.marks))

        desired_requests, desired_request_keys = {}, set()
        for index, request in enumerate(self.pending_requests(project)):
            requester = request.get("requester")
            if not isinstance(requester, str) or requester not in role_set:
                requester = "coordinator"
            request_id = request.get("id")
            if request_id is None:
                request_id = (request.get("worker"), request.get("task"), index)
            key = (project, request_id)
            try:
                hash(key)
            except TypeError:
                key = (project, f"request-{index}")
            if key in desired_request_keys:
                continue
            data = (project, requester, REQUEST_MARKER, request_id)
            node = self.request_nodes.get(key)
            if node is None:
                node = self.request_nodes[key] = self.nodes[project, requester].add_leaf("", data=data)
            elif node.data != data:
                node.data = data
            self.set_node_label(node, request_label(request))
            desired_requests.setdefault(requester, []).append(node)
            desired_request_keys.add(key)

        external = {}
        for role in order:
            node = self.nodes[project, role]
            existing = {child.data[2]: child for child in node.children if is_external_child(child.data)}
            leaves = []
            for row in self.workspace.children(project, role):
                child_id = row[0]
                leaf = existing.get(child_id)
                if leaf is None:
                    leaf = node.add_leaf("", data=(project, role, child_id))
                else:
                    leaf.data = (project, role, child_id)  # the parent role changes on rename
                self.set_node_label(leaf, child_label(row))
                leaves.append(leaf)
            external[role] = leaves

        desired = {project_node: [coordinator_node]}
        for role in order:
            node = self.nodes[project, role]
            desired[node] = ([self.nodes[project, child_role] for child_role in child_roles.get(role, [])]
                             + desired_requests.get(role, []) + external.get(role, []))
        self.apply_structure(desired)
        for key in [key for key in self.request_nodes if key[0] == project and key not in desired_request_keys]:
            del self.request_nodes[key]
        for key in [key for key in self.nodes if key[0] == project and key[1] not in (None, *role_set)]:
            del self.nodes[key]

    def apply_structure(self, desired):
        """Move/reorder/remove tree nodes to match DESIRED while keeping stable node objects intact."""
        tree = self.query_one(Tree)
        desired_ids = {id(node) for nodes in desired.values() for node in nodes}
        changed = False
        for parent_node, nodes in desired.items():
            for node in nodes:
                old = node.parent
                if old is not parent_node:
                    if old is not None:
                        try:
                            old._children.remove(node)
                        except ValueError:
                            pass
                        old._updates += 1
                    node._parent = parent_node
                    parent_node._children.append(node)
                    parent_node._updates += 1
                    changed = True
        for parent_node, nodes in desired.items():
            keep = {id(node) for node in nodes}
            for child in list(parent_node.children):
                if id(child) not in keep and id(child) not in desired_ids:
                    child.remove()
                    changed = True
        for parent_node, nodes in desired.items():
            if list(parent_node._children) != nodes:
                parent_node._children[:] = nodes
                parent_node._updates += 1
                changed = True
            for node in nodes:
                if node.parent is not parent_node:
                    node._parent = parent_node
                    changed = True
            if nodes and not parent_node.allow_expand:
                parent_node.allow_expand = True
                parent_node.expand()
                changed = True
        if changed:
            tree._invalidate()

    def show_chat(self, key, items):
        self.shown = key
        chat = self.chats.get(key)
        for other in self.chats.values():
            other.display = other is chat
        if chat is not None:
            return chat.update_messages(items)
        chat = self.chats[key] = Chat(items)
        self.query_one("#chats").mount(chat)
        chat.call_after_refresh(chat.scroll_end, animate=False)

    def set_header(self, content):
        """Show CONTENT in the header, skipping the update when it is already there.

        The polling tick calls this every 200 ms, and Static.update() re-lays out the whole chat, so only
        a real change is written. The header is a fixed one-line row, so it never needs a layout pass.
        """
        header = self.query_one("#header", Static)
        last = getattr(header, "_last_header", None)
        if last is not None and last == content and last.style == content.style:
            return
        header._last_header = content
        header.update(content, layout=False)

    def render_child(self, row):
        """A sub-agent's brief and result; read-only, the message box still goes to its parent."""
        row_id, label, brief, status, result, _, _ = row
        self.set_header(Text.assemble(
            (f"{self.role} › ", "dim"), (label, "bold"), f"  {status}",
            (f"  ·  read-only; you type to {self.role}", "dim")))
        self.query_one("#working", Static).display = False
        items = [((row_id, "brief"), "Brief", brief or "*The CLI does not report the brief.*")]
        if result:
            items.append(((row_id, "result"), "Error" if status == "error" else "Result", result))
        self.show_chat((self.project, self.role, row_id), items)

    def render_chat(self):
        workspace, project, role = self.workspace, self.project, self.role
        if self.child:
            found = [row for row in workspace.children(project, role) if row[0] == self.child]
            if found:
                return self.render_child(found[0])
            self.child = None  # it dropped out of the last five
        key = project, role
        rows = workspace.history_rows(project, role)
        live = [(None, "Tool" if kind == "activity" else role.capitalize(), value)
                for kind, value in workspace.live[key]]
        status = workspace.status(project, role)
        icon, style = STATES[status]
        head = Text.assemble(
            (f"{project.name} › ", "dim"), (role, "bold"), f"  {route_label(workspace, project, role)}  ")
        tail = Text.assemble((f"{icon} {status}", style))
        ctx = workspace.context_tokens(project, role)
        if ctx is not None:
            label, ctx_style = context_label(ctx)
            tail.append(f"  {label}", ctx_style)
        width = self.query_one("#header", Static).content_size.width
        if width > 0:
            room = width - tail.cell_len
            if head.cell_len > room:  # the title and route give way first, never the status or ctx
                head.truncate(max(1, room), overflow="ellipsis")
        self.set_header(Text.assemble(head, tail))
        working = self.query_one("#working", Static)
        working.display = key in workspace.active
        if working.display:
            minutes, seconds = divmod(int(time.monotonic() - workspace.started[key]), 60)
            last = next((value for kind, value in reversed(workspace.live[key]) if kind == "activity"), "thinking")
            queued = workspace.queued(project, role)
            asked = ", ".join(map(str, workspace.approvals.get(key, ())))
            if asked:
                last = f'waiting for approval {asked}: read it above, then reply "allow N" or "deny N"'
            working.update(Text.assemble(("● working ", "yellow"), (f"{minutes}m {seconds:02d}s", "bold yellow"),
                                         ("  ·  ", "dim"),
                                         (last.split("\n")[0][:120], "bold magenta" if asked else "cyan"),
                                         (f"  ·  {queued} queued, sent when this turn ends" if queued else "", "magenta")))
        items = []
        for row_id, author, body in rows + live:
            if author == "Coordinator":
                body = questions.BLOCK.sub("", goal.BLOCK.sub("", DELEGATION.sub("", body))).strip()
            if author in (role.capitalize(), "Coordinator") or author.startswith("Worker "):
                body = TASKS.sub("", body).strip()
            if body.strip():
                items.append((row_id, author, body))
        self.show_chat(key, items)

    def copy_to_clipboard(self, text):
        super().copy_to_clipboard(text)  # OSC 52, for terminals that support it
        # VTE terminals (GNOME Terminal, Ptyxis) ignore OSC 52, so also use the desktop clipboard tool.
        for tool in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if shutil.which(tool[0]):
                try:
                    subprocess.run(tool, input=text, text=True, timeout=3,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    break
                except (OSError, subprocess.TimeoutExpired):
                    continue
        self.notify(f"Copied {len(text)} characters.")

    def on_markdown_link_clicked(self, event):
        if event.markdown.query_ancestor(Screen) is self.screen_stack[0]:  # other screens open their own links
            self.open_link(event.href)

    def open_link(self, href):
        if href.lower().startswith(("http://", "https://")):
            return self.open_url(href)
        path = local_path(href)
        if path is None:
            return self.notify(f"Cannot open {href}: not a web link or an existing absolute path.", markup=False)
        if path.suffix.lower() in RUNS_WHEN_OPENED:  # an agent wrote the link; a click must not run code
            return self.notify(f"Not opening {path}: it could run a program.", severity="warning", markup=False)
        try:
            subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as error:
            self.notify(f"Could not open {path}: {error}", severity="error", markup=False)

    def on_tree_node_selected(self, event):
        data = event.node.data
        if data is None:
            return
        project, role = data[:2]
        if is_request(data):
            return self.select_requester(project, role)
        child = data[2] if is_external_child(data) else None
        self.select(project, role or "coordinator", child)

    def pending_dir(self):
        if self._pending_dir is None:
            self._pending_dir = Path(tempfile.mkdtemp(prefix="agenthandler-pending-"))
        return self._pending_dir

    def attach_paths(self, paths):
        """Validate and queue image paths in the composer; returns how many were added."""
        added = 0
        for source in paths:
            try:
                data, name, _ = clipboard.load_image(source)  # snapshot the bytes now, send the snapshot
                path = clipboard.write_private(data, name, self.pending_dir())
            except (OSError, ValueError) as error:
                self.notify(str(error), severity="error", timeout=8, markup=False)
                continue
            self.attachments.append(PendingImage(name, path, temporary=True))
            added += 1
        self.refresh_attachments()
        return added

    def attach_clipboard_image(self, data, name):
        try:
            path = clipboard.write_private(data, name, self.pending_dir())
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error", timeout=8, markup=False)
            return
        self.attachments.append(PendingImage(Path(name).name or path.name, path, temporary=True))
        self.refresh_attachments()

    def paste_from_clipboard(self, field):
        """Look for a native clipboard screenshot off the UI thread, else paste text normally."""
        context = (self.project, self.role, self.composer_serial)

        def work():
            image, error = None, None
            try:
                image = clipboard.read_clipboard_image()
            except ValueError as problem:
                error = str(problem)
            except Exception:
                image = None

            def done():
                if context != (self.project, self.role, self.composer_serial):
                    return  # another agent was selected or a message was sent meanwhile
                if error:
                    self.notify(error, severity="error", timeout=8, markup=False)
                elif image:
                    self.attach_clipboard_image(*image)
                else:
                    field.paste_text()
            try:
                self.call_from_thread(done)
            except RuntimeError:
                pass
        self.run_worker(work, thread=True, exclusive=True, group="clipboard-image", exit_on_error=False)

    def remove_attachment(self, index):
        if not self.attachments:
            return
        try:
            item = self.attachments.pop(index)
        except IndexError:
            return
        if item.temporary:
            item.path.unlink(missing_ok=True)
        self.refresh_attachments()
        field = self.query_one("#message", MessageBox)
        field.focus()

    def clear_attachments(self):
        for item in self.attachments:
            if item.temporary:
                item.path.unlink(missing_ok=True)
        self.attachments.clear()
        self.refresh_attachments()

    def refresh_attachments(self):
        if not self.is_running:
            return
        bar = self.query_one("#attachments", Horizontal)
        bar.remove_children()
        for index, item in enumerate(self.attachments):
            chip = Static(f"✕ {item.name}", classes="attachment")
            chip.attachment_index = index
            bar.mount(chip)
        bar.display = bool(self.attachments)

    def on_unmount(self):
        for item in self.attachments:
            if item.temporary:
                item.path.unlink(missing_ok=True)
        self.attachments.clear()
        if self._pending_dir is not None:
            shutil.rmtree(self._pending_dir, ignore_errors=True)
            self._pending_dir = None

    def send(self, field):
        text = field.value.strip()
        if not text and not self.attachments:
            return
        if self.completions:
            index = self.query_one("#hints", OptionList).highlighted or 0
            return self.pick(index, run=commands.ready(text))
        if text:
            paths = clipboard.paths_from_text(text, base=self.project)
            if paths is not None:
                if self.attach_paths(paths):
                    field.value = ""
                    self.tick()
                return
        if text.startswith("/"):
            try:
                message = commands.run(self, text)
            except (ValueError, OSError) as error:
                return self.notify(str(error), severity="error", timeout=8)
            if message:
                self.notify(message)
        else:
            attachments = [item.path for item in self.attachments]
            if attachments:
                try:
                    problem = self.workspace.image_error(self.project, self.role)
                except (ValueError, AttributeError) as error:
                    problem = str(error)
                if problem:
                    return self.notify(problem, severity="warning", timeout=8, markup=False)
                try:
                    self.workspace.submit(self.project, self.role, text, attachments=attachments)
                except (OSError, ValueError) as error:
                    return self.notify(str(error), severity="error", timeout=8, markup=False)
                self.clear_attachments()
            else:
                self.workspace.submit(self.project, self.role, text)
        field.value = ""
        self.composer_serial += 1
        self.tick()

    def on_text_area_changed(self, event):
        if event.text_area.id == "message":
            self.refresh_hints()

    def refresh_hints(self):
        value = self.query_one("#message", MessageBox).value
        hints = self.query_one("#hints", OptionList)
        self.completions = commands.candidates(self, value) if value.startswith("/") else []
        hints.display = bool(self.completions)
        hints.clear_options()
        hints.add_options(Text.assemble((label.split("  ")[0], "bold cyan"), ("  " + label.partition("  ")[2], "dim"))
                          for _, label in self.completions)
        if self.completions:
            hints.highlighted = 0

    def pick(self, index, run):
        """Take completion INDEX; with RUN, execute it once it needs nothing more."""
        field = self.query_one("#message", MessageBox)
        choice = self.completions[index][0]
        field.value = choice
        self.refresh_hints()
        if run and not self.completions and commands.ready(choice):
            self.send(field)

    def on_option_list_option_selected(self, event):
        if event.option_list.id == "hints":
            self.pick(event.option_index, run=True)
            self.query_one("#message", MessageBox).focus()

    def action_hint(self, step):
        hints = self.query_one("#hints", OptionList)
        if self.completions:
            hints.action_cursor_down() if step > 0 else hints.action_cursor_up()

    def action_agent(self, step):
        if self.completions:
            return self.pick(self.query_one("#hints", OptionList).highlighted or 0, run=False)
        roles = self.workspace.agents(self.project)
        self.select(self.project, roles[(roles.index(self.role) + step) % len(roles)])

    def action_projects(self):
        self.push_screen(ProjectPicker(self.projects, self.project))

    def action_settings(self):
        self.push_screen(Settings(self.project))

    def action_project(self):
        self.open_project_screen("skills")

    def open_project_screen(self, tab):
        self.push_screen(ProjectScreen(self.project, tab), lambda _: self.refresh_knowledge())

    def model_list(self, provider):
        # The list arrives in the background; redraw the hints when it does.
        return self.workspace.model_list(provider, self.hints_from_any_thread, self.project)

    def hints_from_any_thread(self, _future=None):
        if threading.current_thread() is threading.main_thread():
            self.refresh_hints()
        elif self.is_running:
            self.call_from_thread(self.refresh_hints)

    def notify_models_refreshed(self, message):
        """Show a model-refresh completion report and redraw shared-cache views on the UI thread."""
        if threading.current_thread() is threading.main_thread():
            if not self.is_running:
                return
            if message:
                self.notify(message, timeout=10)
            self.refresh_model_views()
        elif self.is_running:
            self.call_from_thread(self.notify_models_refreshed, message)

    def refresh_model_views(self):
        if threading.current_thread() is threading.main_thread():
            if self.is_running:
                self.refresh_hints()
                try:
                    screen = self.screen
                    if isinstance(screen, Settings):
                        screen.render_rows()
                except Exception:
                    pass
        elif self.is_running:
            self.call_from_thread(self.refresh_model_views)

    def edit_file(self, path):
        with self.suspend():
            try:
                subprocess.call(knowledge.editor_command(path), cwd=self.project)
            except OSError as error:
                self.notify(str(error), severity="error")
        self.refresh_knowledge()

    def check_provider(self, provider, model=None):
        """Test MODEL, else what the selected agent uses, else the provider's default."""
        project = self.project
        if model is None:
            used, model = self.workspace.route(project, self.role)
            if used != provider:
                model = self.workspace.default_model(project, provider)
        if self.workspace.demo:
            return self.notify("Start without --demo to test providers.")

        def report(future):
            result = future.result()
            self.call_from_thread(self.notify, f"{provider} / {model or 'CLI default'}: {result}",
                                  severity="information" if result.startswith("✓") else "error", timeout=10)
        self.workspace.pool.submit(test, provider, model, project).add_done_callback(report)

    def run_login(self, provider, command):
        if provider == "deepseek":
            return self.notify("DeepSeek uses an API key: /deepseek-key KEY")
        if provider == "ollama":
            return self.notify("Ollama needs no login; set the endpoint with /ollama-url [URL].")
        if self.workspace.demo:
            return self.notify("Start without --demo to sign in.")
        with self.suspend():
            print(f"\nAgentHandler: running {' '.join(command)}\n")
            try:
                status = subprocess.call(command, cwd=self.project)
                message = "Sign-in finished." if status == 0 else f"Sign-in exited with status {status}."
            except KeyboardInterrupt:
                status, message = 1, "Sign-in canceled."
            except OSError as error:
                status, message = 1, str(error)
        self.notify(message, severity="information" if status == 0 else "error")
        if status == 0:
            self.workspace.models.pop(provider, None)  # signing in can add or switch models
            self.workspace.invalidate_models(self.project, provider, auth=True)
            self.workspace.model_list(provider, self.hints_from_any_thread, self.project)
            self.workspace.refresh_models(self.project, provider, force=True,
                                          when_done=lambda _future=None: self.refresh_model_views())
            self.check_provider(provider)

    def run_skill_add(self, source, done=None):
        project = self.project

        def work():
            try:
                names = knowledge.add(source)
                found = {entry["name"]: entry for entry in knowledge.skills(project)}
                for name in names:
                    knowledge.load(project, found[name])
                message, severity = f"Added and loaded: {', '.join(names)}", "information"
            except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                message, severity = str(error), "error"
            self.call_from_thread(self.notify, message, severity=severity, timeout=10)
            self.call_from_thread(self.refresh_knowledge)
            if done:
                self.call_from_thread(done)
        self.run_worker(work, thread=True)

    def action_new_agent(self):
        self.prefill("/new ")

    def prefill(self, text):
        field = self.query_one("#message", MessageBox)
        field.value = text
        field.focus()
        field.cursor_position = len(field.value)

    def action_interrupt(self):
        sent = self.workspace.interrupt(self.project, self.role)
        self.notify("Interrupt sent." if sent else "No running turn to interrupt.")

    def action_scroll(self, direction):
        chat = self.chats[self.shown]
        if direction < 0 and chat.scroll_y == 0 and chat.hidden:
            return chat.show_earlier()
        chat.scroll_page_down() if direction > 0 else chat.scroll_page_up()


def main():
    parser = argparse.ArgumentParser(description="Talk to a project coordinator and its workers.")
    parser.add_argument("project", nargs="*", type=Path, help="Project directories (default: current directory)")
    parser.add_argument("--demo", action="store_true", help="Run locally with simulated agent replies")
    args = parser.parse_args()
    projects = list(dict.fromkeys(path.resolve() for path in (args.project or [Path.cwd()])))
    for path in projects:
        if not path.is_dir():
            parser.error(f"Project directory does not exist: {path}")
    if args.demo:
        database = ":memory:"
    else:
        state_home = os.environ.get("XDG_STATE_HOME")
        state = (Path(state_home) if state_home else Path.home() / ".local" / "state") / "agenthandler"
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        database = state / "chat.sqlite3"
    workspace = Workspace(database, demo=args.demo)
    try:
        if not args.project:
            saved = workspace.db.execute(
                "SELECT value FROM settings WHERE project='' AND name LIKE 'project:%' ORDER BY value"
            )
            projects.extend(path for (value,) in saved if (path := Path(value)).is_dir() and path not in projects)
            closed = {name for (name,) in workspace.db.execute(
                "SELECT name FROM settings WHERE project='' AND name LIKE 'closed:%'")}
            projects = [path for path in projects if f"closed:{path}" not in closed] or projects[:1]
        if not args.demo:
            for path in projects:
                problem = config.ensure_ollama_server(path)
                if problem:
                    print(f"AgentHandler: {problem}", file=sys.stderr)
        AgentHandler(workspace, projects).run()
    finally:
        workspace.close()


if __name__ == "__main__":
    main()
