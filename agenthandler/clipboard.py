"""Screenshot image validation, clipboard capture and private snapshots."""

import os
from pathlib import Path
import re
import select
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from urllib.parse import unquote, urlparse

MAX_IMAGE_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
OTHER_IMAGE_SUFFIXES = {".gif", ".webp", ".bmp", ".tif", ".tiff", ".svg", ".heic", ".avif"}
IMAGE_TARGETS = ("image/png", "image/jpeg", "image/jpg")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _human_size(size):
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MiB"
    if size >= 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size} bytes"


def image_kind(data):
    """Return the extension for PNG/JPEG bytes, or None."""
    if data.startswith(PNG_MAGIC):
        return ".png"
    if data.startswith(JPEG_MAGIC):
        return ".jpg"
    return None


def validate_data(data, name="Image", limit=None):
    """Validate raw image bytes and return their canonical extension."""
    limit = MAX_IMAGE_BYTES if limit is None else limit
    if not data:
        raise ValueError(f"{name} is empty.")
    if len(data) > limit:
        raise ValueError(f"{name} is too large ({_human_size(len(data))}); limit is {_human_size(limit)}.")
    kind = image_kind(data)
    if kind is None:
        raise ValueError(f"{name} is not a PNG or JPEG screenshot.")
    return kind


def load_image(path, limit=None):
    """Read and validate a PNG/JPEG file; returns bytes, display name and extension."""
    limit = MAX_IMAGE_BYTES if limit is None else limit
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_IMAGES:
        raise ValueError(f"{path.name}: only PNG and JPEG images are supported.")
    try:
        # One descriptor for check and read, so the file cannot be swapped in between.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        raise ValueError(f"Image file not found: {path}") from None
    except OSError as error:
        raise ValueError(f"Cannot read image {path}: {error}") from error
    try:
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Image file not found: {path}")
            if info.st_size == 0:
                raise ValueError(f"{path.name} is empty.")
            if info.st_size > limit:
                raise ValueError(f"{path.name} is too large ({_human_size(info.st_size)}); "
                                 f"limit is {_human_size(limit)}.")
            data = stream.read(limit + 1)
    except OSError as error:
        raise ValueError(f"Cannot read image {path}: {error}") from error
    kind = validate_data(data, path.name, limit)
    expected = ".jpg" if suffix in (".jpg", ".jpeg") else ".png"
    if kind != expected:
        label = "JPEG" if expected == ".jpg" else "PNG"
        raise ValueError(f"{path.name} is not a valid {label} image.")
    return data, path.name, kind


def validate_image(path):
    """Validate PATH as a PNG/JPEG image and return its resolved path."""
    load_image(path)
    return Path(path).expanduser().resolve()


def _safe_name(name, kind):
    name = Path(str(name or "")).name.strip() or f"image{kind}"
    name = SAFE_NAME.sub("_", name).lstrip(".") or f"image{kind}"
    if Path(name).suffix.lower() not in SUPPORTED_IMAGES:
        name += kind
    return name


def _unique_path(directory, name):
    candidate = directory / name
    stem, suffix = candidate.stem, candidate.suffix
    index = 1
    while candidate.exists():
        candidate = directory / f"{stem}-{index}{suffix}"
        index += 1
    return candidate


def write_private(data, name, directory):
    """Validate DATA and write a private (0600) copy inside DIRECTORY."""
    kind = validate_data(data, name)
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        directory.chmod(0o700)
    except OSError:
        pass
    path = _unique_path(directory, _safe_name(name, kind))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def copy_private(source, root):
    """Copy a validated image into its own private snapshot folder under ROOT."""
    data, name, kind = load_image(source)
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        root.chmod(0o700)
    except OSError:
        pass
    folder = Path(tempfile.mkdtemp(prefix="img-", dir=root))
    folder.chmod(0o700)
    path = folder / _safe_name(name, kind)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return path


def _is_image_candidate(path):
    """True for supported images, rejected image formats, or image bytes without an extension."""
    if path.suffix.lower() in SUPPORTED_IMAGES or path.suffix.lower() in OTHER_IMAGE_SUFFIXES:
        return True
    try:
        with path.open("rb") as stream:
            return image_kind(stream.read(len(PNG_MAGIC))) is not None
    except OSError:
        return False


def _token_path(token, base=None):
    token = token.strip()
    if not token:
        return None
    quoted = len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"')
    if quoted:
        token = token[1:-1].strip()
    if token.lower().startswith("file://"):
        try:
            parsed = urlparse(token)
        except ValueError:  # e.g. file://[
            return None
        if parsed.scheme != "file":
            return None
        path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc != "localhost":
            path = f"//{parsed.netloc}{path}"
        return Path(path)
    candidates = [token]
    try:
        parts = shlex.split(token)
        if len(parts) == 1 and parts[0] != token:
            candidates.append(parts[0])
    except ValueError:
        pass
    for value in candidates:
        candidate = Path(os.path.expanduser(value))
        if base is not None and not candidate.is_absolute():
            candidate = Path(base) / candidate
        try:
            if candidate.is_file() and _is_image_candidate(candidate):
                return candidate
        except OSError:
            pass
    # Typed fallback: a missing path that clearly names an image still yields feedback.
    if (Path(token).suffix.lower() in SUPPORTED_IMAGES and ("/" in token or token.startswith("~"))
            and (quoted or not any(ch.isspace() for ch in token))):
        candidate = Path(os.path.expanduser(token))
        if base is not None and not candidate.is_absolute():
            candidate = Path(base) / candidate
        return candidate
    return None


def _line_paths(line, base=None):
    line = line.strip()
    if not line:
        return None
    try:
        parts = shlex.split(line)
    except ValueError:
        parts = None
    if parts and len(parts) > 1:
        paths = []
        for part in parts:
            path = _token_path(part, base)
            if path is None:
                paths = None
                break
            paths.append(path)
        if paths:
            return paths
    direct = _token_path(line, base)
    return [direct] if direct is not None else None


def paths_from_text(text, base=None):
    """Parse a pasted/dropped image path, file URI or list of them; None for ordinary text."""
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    if len(raw.encode("utf-8", errors="ignore")) > 20000:
        return None
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        return None
    paths = []
    for line in lines:
        found = _line_paths(line, base)
        if not found:
            return None
        paths.extend(found)
    return paths or None


def _capture(argv, timeout, limit):
    """Run a clipboard helper with a deadline and a bounded read; None on failure/timeout."""
    try:
        process = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
    except OSError:
        return None
    deadline = time.monotonic() + timeout
    chunks, size = [], 0
    try:
        fd = process.stdout.fileno()
        while size <= limit:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.kill()
                process.wait()
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                process.kill()
                process.wait()
                return None
            chunk = os.read(fd, min(65536, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > limit:
                process.kill()
                process.wait()
                return b"".join(chunks)
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return None
        if process.returncode != 0:
            return None
        return b"".join(chunks)
    except OSError:
        try:
            process.kill()
            process.wait()
        except OSError:
            pass
        return None
    finally:
        try:
            process.stdout.close()
        except OSError:
            pass


def clipboard_tool():
    """The desktop clipboard tool for this session: wl-paste on Wayland, xclip on X11."""
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        return "wl-paste"
    if os.environ.get("DISPLAY") and shutil.which("xclip"):
        return "xclip"
    return None


def read_clipboard_image(timeout=1.5, limit=None):
    """Return (data, filename) for a PNG/JPEG desktop clipboard image, else None."""
    limit = MAX_IMAGE_BYTES if limit is None else limit
    tool = clipboard_tool()
    if tool is None:
        return None
    list_timeout = min(timeout, 1.0)
    if tool == "wl-paste":
        listing = _capture(["wl-paste", "--list-types"], list_timeout, 65536)
    else:
        listing = _capture(["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"], list_timeout, 65536)
    if not listing:
        return None
    types = {line.strip().lower() for line in listing.decode("utf-8", errors="replace").splitlines()
             if line.strip()}
    target = next((name for name in IMAGE_TARGETS if name in types), None)
    if target is None:
        return None
    if tool == "wl-paste":
        data = _capture(["wl-paste", "--no-newline", "--type", target], timeout, limit)
    else:
        data = _capture(["xclip", "-selection", "clipboard", "-t", target, "-o"], timeout, limit)
    if data is None:
        return None
    if len(data) > limit:
        raise ValueError(f"Clipboard image is too large ({_human_size(len(data))}); limit is {_human_size(limit)}.")
    kind = validate_data(data, "Clipboard image", limit)
    return data, f"screenshot{kind}"
