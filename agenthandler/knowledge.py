"""Project skills and shared knowledge files."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

# Where skills come from. The CLI-owned ones are already active everywhere for that CLI.
SOURCES = {
    "claude": "~/.claude/skills",
    "codex": "~/.codex/skills",
    "shared": "~/.agents/skills",
    "library": "~/.local/share/agenthandler/skills",
}
# Measured: Claude reads .claude/skills, Codex reads .agents/skills, OpenCode reads both.
PROJECT_DIRS = (".claude/skills", ".agents/skills")
FILES = ("AGENTS.md", "PROJECT_MEMORY.md")
BUILTIN = Path(__file__).resolve().parent / "skills"  # shipped with AgentHandler, on unless turned off


def global_memory():
    """Path to the global rules file shared with every provider. Does not create anything."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "agenthandler" / "GLOBAL_MEMORY.md"


def loads_global_memory(provider):
    """True if PROVIDER's CLI loads global_memory() itself (its native global file is the same file)."""
    home = Path.home()
    native = {
        "claude": Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / ".claude") / "CLAUDE.md",
        "codex": Path(os.environ.get("CODEX_HOME") or home / ".codex") / "AGENTS.md",
    }
    # Measured: OpenCode reads Claude's file; its own AGENTS.md, when present, is assumed to win.
    own = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "opencode" / "AGENTS.md"
    native["opencode"] = own if own.is_file() else home / ".claude" / "CLAUDE.md"
    if provider not in native:
        return False
    return native[provider].resolve() == global_memory().resolve()


def describe(folder):
    try:
        with (folder / "SKILL.md").open(errors="replace") as stream:
            lines = stream.read(4000).splitlines()
    except OSError:
        return ""
    for index, line in enumerate(lines):
        if not line.startswith("description:"):
            continue
        value = line.partition(":")[2].strip()
        if value.rstrip("+-") in (">", "|"):  # YAML block scalar: join the indented lines below
            parts = []
            for following in lines[index + 1:]:
                if following.strip() and not following[0].isspace():
                    break
                if following.strip():
                    parts.append(following.strip())
            return " ".join(parts).strip("\"'")
        return value.strip("\"'")
    return ""


def global_manifests():
    """(label, SKILL.md) for every skill a CLI loads on its own, in every project."""
    for scope, root in SOURCES.items():
        for manifest in sorted(Path(root).expanduser().rglob("SKILL.md")):
            parts = manifest.parts
            label = (f"{scope} · synced" if "synced" in parts else f"{scope} · built-in" if ".system" in parts
                     else scope)
            yield ("library" if scope == "library" else label), manifest
    # Claude plugins: only installed ones that settings.json enables.
    claude = Path("~/.claude").expanduser()
    try:
        installed = json.loads((claude / "plugins/installed_plugins.json").read_text()).get("plugins", {})
        enabled = json.loads((claude / "settings.json").read_text()).get("enabledPlugins", {})
    except (OSError, ValueError, AttributeError):
        return
    for plugin, installs in installed.items():
        if enabled.get(plugin) and installs:
            for manifest in sorted(Path(installs[0]["installPath"]).glob("skills/*/SKILL.md")):
                yield f"claude · plugin {plugin.split('@')[0]}", manifest


def skills(project):
    """Every skill this project can see or load, with its state."""
    found = {}
    for label, manifest in global_manifests():
        entry = found.setdefault(manifest.parent.name, {"path": manifest.parent, "global": []})
        if label != "library" and label not in entry["global"]:
            entry["global"].append(label)
    for folder in PROJECT_DIRS:
        for manifest in sorted((project / folder).glob("*/SKILL.md")):
            link = manifest.parent
            entry = found.setdefault(link.name, {"path": link.resolve(), "global": []})
            entry["loaded" if link.is_symlink() else "repo"] = True
    for manifest in BUILTIN.glob("*/SKILL.md"):
        found.setdefault(manifest.parent.name, {"path": manifest.parent, "global": []})["builtin"] = True
    for name, entry in found.items():
        entry["name"] = name
        entry["description"] = describe(entry["path"])
        entry["state"] = ("in repo" if entry.get("repo") else "loaded" if entry.get("loaded")
                          else "global" if entry["global"] else "off")
        entry["where"] = "; ".join(entry["global"]) or (
            "built-in" if entry.get("builtin") else "project" if entry["state"] != "off" else "library")
    order = {"in repo": 0, "loaded": 1, "global": 2, "off": 3}
    # Shipped skills go last, so the user's own stay on top.
    return sorted(found.values(), key=lambda entry: ("builtin" in entry, order[entry["state"]], entry["name"]))


def native_labels():
    """name -> labels of the CLIs that already load that skill themselves, in every project."""
    found = {}
    for label, manifest in global_manifests():
        if label != "library":
            found.setdefault(manifest.parent.name, []).append(label)
    return found


def path_labels(path):
    """The label a skill at PATH would have as a CLI's own skill, judged by location only."""
    path, home = Path(path), Path.home()
    if path.is_relative_to(home / ".codex/skills/.system"):
        return ["codex · built-in"]
    if path.is_relative_to(home / ".codex"):
        return ["codex"]
    if path.is_relative_to(home / ".claude"):
        return ["claude"]
    return []


def folders_for(skill):
    """Project skill folders SKILL belongs in: never one a CLI that loads it natively already reads."""
    labels = skill.get("global") or path_labels(skill["path"])
    if "codex · built-in" in labels:  # depends on Codex-only tools: no other CLI can use it
        return ()
    native = {PROJECT_DIRS[0] for label in labels if label.startswith("claude")}
    native |= {PROJECT_DIRS[1] for label in labels if label.startswith(("codex", "shared"))}
    return tuple(folder for folder in PROJECT_DIRS if folder not in native)


def load(project, skill, folders=None):
    for folder in PROJECT_DIRS if folders is None else folders:
        target = project / folder / skill["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() and not target.is_symlink():
            target.symlink_to(skill["path"])
        exclude(project, f"/{folder}/{skill['name']}")


def skill_sources():
    """Folders whose skill symlinks AgentHandler creates in a project."""
    home = Path.home()
    return (BUILTIN, home / ".codex/skills", home / ".claude/skills", home / ".claude/plugins",
            Path(SOURCES["library"]).expanduser())


def is_skill_link(path):
    """True if PATH is a symlink into one of AgentHandler's skill sources."""
    path = Path(path)
    if not path.is_symlink():
        return False
    target = Path(os.path.abspath(path.parent / os.readlink(path)))
    return any(target.is_relative_to(source) for source in skill_sources())


def prune_links(project, native):
    """Remove symlinks to skills AgentHandler links that sit where the CLI already loads them itself."""
    for folder in PROJECT_DIRS:
        for link in sorted((project / folder).glob("*")):
            if not link.is_symlink():  # real folders and files belong to the repo
                continue
            target = Path(os.path.abspath(link.parent / os.readlink(link)))
            if not any(target.is_relative_to(source) for source in skill_sources()):
                continue
            skill = {"name": link.name, "path": target, "global": native.get(link.name, [])}
            if folder not in folders_for(skill):
                link.unlink()


def load_builtins(project, turned_off):
    """Link the shipped skills into PROJECT, except those TURNED_OFF(name) says the user removed."""
    if project.resolve() == Path.home():  # there, a project link would be a global one
        return
    native = native_labels()
    prune_links(project, native)
    for manifest in BUILTIN.glob("*/SKILL.md"):
        name = manifest.parent.name
        if turned_off(name):
            continue
        for folder in PROJECT_DIRS:
            link = project / folder / name
            if link.is_symlink() and not link.exists():  # left by an install that has moved
                link.unlink()
        skill = {"name": name, "path": manifest.parent, "global": native.get(name, [])}
        load(project, skill, folders_for(skill))


def offload(project, skill):
    for folder in PROJECT_DIRS:
        target = project / folder / skill["name"]
        if target.is_symlink():  # never delete a real skill folder that belongs to the repo
            target.unlink()


def exclude(project, pattern):
    """Keep machine-specific symlinks out of commits without touching the repo's .gitignore."""
    project = Path(project)
    git_entry = project / ".git"
    if git_entry.is_dir():
        info = git_entry / "info"
    elif git_entry.is_file():  # a worktree: ask git where its own exclude file is
        try:
            result = subprocess.run(["git", "-C", str(project), "rev-parse", "--git-path", "info/exclude"],
                                    capture_output=True, text=True, check=False, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return
        location = result.stdout.strip()
        if result.returncode or not location:
            return
        info = Path(location)
        if not info.is_absolute():
            info = project / info
        info = info.parent
    else:  # not a repository root: never touch a parent repo's exclude file
        return
    info.mkdir(parents=True, exist_ok=True)
    path = info / "exclude"
    text = path.read_text() if path.is_file() else ""
    if pattern not in text.splitlines():
        path.write_text(text + ("\n" if text and not text.endswith("\n") else "") + pattern + "\n")


def editor_command(path):
    return [*os.environ.get("VISUAL", os.environ.get("EDITOR", "nano")).split(), str(path)]


def library():
    path = Path(SOURCES["library"]).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def add(source):
    """Copy every skill (folder with SKILL.md) from a folder or git URL into the library; return names."""
    with tempfile.TemporaryDirectory() as scratch:
        if re.match(r"(https?|ssh|git)://|git@", source):
            root = Path(scratch) / re.sub(r"\.git$", "", source.rstrip("/").rsplit("/", 1)[-1])
            result = subprocess.run(["git", "clone", "--depth", "1", source, str(root)],
                                    capture_output=True, text=True, timeout=180)
            if result.returncode:
                raise ValueError(f"git clone failed: {result.stderr.strip()[-200:]}")
        else:
            root = Path(source).expanduser().resolve()
        manifests = [m for m in root.rglob("SKILL.md") if ".git" not in m.relative_to(root).parts]
        if not manifests:
            raise ValueError(f"No SKILL.md found in {source}")
        names = []
        for manifest in manifests:
            target = library() / manifest.parent.name
            if not target.exists():
                shutil.copytree(manifest.parent, target, ignore=shutil.ignore_patterns(".git"))
            names.append(target.name)
        return names


def create(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name):
        raise ValueError("Skill names use lowercase letters, digits and hyphens.")
    folder = library() / name
    if folder.exists():
        raise ValueError(f"{name} already exists in the library.")
    folder.mkdir()
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when ...\n---\n\n# {name}\n\nInstructions.\n")
    return folder / "SKILL.md"
