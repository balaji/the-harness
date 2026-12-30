from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from the_harness.utils.files import is_sensitive_path
from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    ImagePayload,
    ImageValidationError,
    image_mime_for_path,
    load_image_bytes,
    load_image_file,
)

logger = logging.getLogger(__name__)
_CLIPBOARD_TIMEOUT_SECONDS = 5.0
_LINUX_IMAGE_MIMES: tuple[str, ...] = ("image/png", "image/jpeg", "image/webp", "image/gif")
_ESCAPED_SPACE_RE = re.compile(r"\\([ \t'\"])")
_MACOS_CLIPBOARD_SCRIPT = (
    "on run argv\n"
    "set targetPath to item 1 of argv\n"
    "set mimeTypes to {«class PNGf», «class JPEG», «class GIFf»}\n"
    "repeat with imgClass in mimeTypes\n"
    "try\n"
    "set imgData to the clipboard as imgClass\n"
    "set outFile to open for access (POSIX file targetPath) with write permission\n"
    "set eof outFile to 0\n"
    "write imgData to outFile\n"
    "close access outFile\n"
    "return (imgClass as string)\n"
    "on error\n"
    "try\n"
    "close access (POSIX file targetPath)\n"
    "end try\n"
    "end try\n"
    "end repeat\n"
    'return ""\n'
    "end run\n"
)
_WINDOWS_CLIPBOARD_SCRIPT = (
    "Add-Type -AssemblyName System.Windows.Forms; "
    "if ([System.Windows.Forms.Clipboard]::ContainsImage()) { "
    "$img = [System.Windows.Forms.Clipboard]::GetImage(); "
    "$img.Save($args[0], [System.Drawing.Imaging.ImageFormat]::Png); "
    "Write-Output 'ok' }"
)


@dataclass(frozen=True)
class ClipboardImageResult:
    """Outcome of attempting to load an image from the clipboard or a pasted path."""

    image: ImagePayload | None = None
    error: str | None = None


ClipboardImageReader = Callable[[int], ClipboardImageResult]


def read_clipboard_image(max_bytes: int = DEFAULT_MAX_IMAGE_BYTES) -> ClipboardImageResult:
    """Read an image from the OS clipboard when supported and present."""
    if sys.platform == "darwin":
        return _read_macos_clipboard(max_bytes)
    if sys.platform.startswith("linux"):
        return _read_linux_clipboard(max_bytes)
    if sys.platform == "win32":
        return _read_windows_clipboard(max_bytes)
    return ClipboardImageResult()


def parse_pasted_image_path(text: str) -> Path | None:
    """Parse a single-line pasted image path or ``file://`` URI, or return ``None``."""
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return None
    if stripped.startswith("file://"):
        parsed = urllib.parse.urlparse(stripped)
        if parsed.scheme != "file":
            return None
        candidate_str = urllib.parse.unquote(parsed.path)
        candidate = Path(candidate_str)
    else:
        unquoted = _unquote_single_path(stripped)
        if unquoted is None:
            return None
        candidate = Path(unquoted).expanduser()
    if image_mime_for_path(candidate) is None:
        return None
    return candidate


def load_workspace_image_attachment(
    raw_path: Path,
    workspace_root: Path,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> ClipboardImageResult:
    """Validate and load a pasted local or terminal-clipboard temp image path."""
    root = workspace_root.resolve()
    candidate = raw_path if raw_path.is_absolute() else root / raw_path
    target = candidate.resolve()
    if not target.exists():
        return ClipboardImageResult()
    if is_sensitive_path(target):
        return ClipboardImageResult(error=f"Blocked sensitive image path: {raw_path}")
    in_workspace = target.is_relative_to(root)
    if not in_workspace and not _is_temp_clipboard_image(target):
        return ClipboardImageResult(error=f"Blocked image outside workspace: {raw_path}")
    if target.is_dir():
        return ClipboardImageResult(error=f"Path is a directory: {raw_path}")
    label = target.relative_to(root).as_posix() if in_workspace else target.name
    try:
        payload = load_image_file(target, max_bytes=max_bytes, label=label)
    except ImageValidationError as exc:
        return ClipboardImageResult(error=str(exc))
    return ClipboardImageResult(image=payload)


def _is_temp_clipboard_image(target: Path) -> bool:
    temp_roots = {Path(tempfile.gettempdir()).resolve()}
    if os.name == "posix":
        posix_tmp = Path("/tmp")  # noqa: S108
        if posix_tmp.exists():
            temp_roots.add(posix_tmp.resolve())
    if target.parent in temp_roots:
        return True
    if target.parent.parent in temp_roots and "clipboard" in target.parent.name.lower():
        return True
    # macOS floating screenshot thumbnails drag from $TMPDIR/TemporaryItems/NSIRD_screencaptureui_*.
    return (
        target.parent.parent.parent in temp_roots
        and target.parent.parent.name == "TemporaryItems"
        and target.parent.name.startswith("NSIRD_screencaptureui_")
    )


def format_attachment_bar(images: Sequence[ImagePayload]) -> str:
    """Format a compact status bar summary for pending composer image attachments."""
    if not images:
        return ""
    parts = [img.format_summary() for img in images]
    return f"Attached: {'  '.join(parts)}  (Esc to clear)"


def _read_macos_clipboard(max_bytes: int) -> ClipboardImageResult:
    pngpaste = shutil.which("pngpaste")
    if pngpaste is not None:
        raw = _run_bytes([pngpaste, "-"])
        if raw:
            return _validate_clipboard_bytes(raw, max_bytes=max_bytes, label="clipboard.png")
    osascript = shutil.which("osascript")
    if osascript is None:
        return ClipboardImageResult()
    return _run_temp_file_script(
        [osascript, "-e", _MACOS_CLIPBOARD_SCRIPT, "--"],
        max_bytes=max_bytes,
        label="clipboard-image",
    )


def _read_linux_clipboard(max_bytes: int) -> ClipboardImageResult:
    if os.environ.get("WAYLAND_DISPLAY"):
        return _read_linux_mime_clipboard(
            "wl-paste",
            list_args=["--list-types"],
            fetch_template=["--type", "{mime}", "--no-newline"],
            max_bytes=max_bytes,
        )
    if os.environ.get("DISPLAY"):
        return _read_linux_mime_clipboard(
            "xclip",
            list_args=["-selection", "clipboard", "-t", "TARGETS", "-o"],
            fetch_template=["-selection", "clipboard", "-t", "{mime}", "-o"],
            max_bytes=max_bytes,
        )
    return ClipboardImageResult()


def _read_linux_mime_clipboard(
    tool_name: str,
    *,
    list_args: list[str],
    fetch_template: list[str],
    max_bytes: int,
) -> ClipboardImageResult:
    tool = shutil.which(tool_name)
    if tool is None:
        return ClipboardImageResult()
    types_raw = _run_bytes([tool, *list_args])
    if not types_raw:
        return ClipboardImageResult()
    available = {
        line.strip().lower() for line in types_raw.decode("utf-8", errors="ignore").splitlines()
    }
    for mime in _LINUX_IMAGE_MIMES:
        if mime in available:
            fetch_args = [arg.format(mime=mime) for arg in fetch_template]
            raw = _run_bytes([tool, *fetch_args])
            if raw:
                return _validate_clipboard_bytes(
                    raw,
                    mime_type=mime,
                    max_bytes=max_bytes,
                    label=f"clipboard.{mime.split('/')[1]}",
                )
    return ClipboardImageResult()


def _read_windows_clipboard(max_bytes: int) -> ClipboardImageResult:
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if powershell is None:
        return ClipboardImageResult()
    return _run_temp_file_script(
        [powershell, "-NoProfile", "-Command", _WINDOWS_CLIPBOARD_SCRIPT],
        max_bytes=max_bytes,
        label="clipboard.png",
    )


def _run_temp_file_script(
    prefix_args: list[str],
    *,
    max_bytes: int,
    label: str,
) -> ClipboardImageResult:
    with tempfile.TemporaryDirectory(prefix="the-harness-clip-") as tmp_dir:
        tmp_path = Path(tmp_dir) / "clipboard.img"
        try:
            proc = subprocess.run(  # noqa: S603
                [*prefix_args, str(tmp_path)],
                capture_output=True,
                timeout=_CLIPBOARD_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Clipboard image command failed: %s", exc)
            return ClipboardImageResult()
        if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            return ClipboardImageResult()
        try:
            payload = load_image_file(tmp_path, max_bytes=max_bytes, label=label)
        except ImageValidationError as exc:
            return ClipboardImageResult(error=str(exc))
        return ClipboardImageResult(image=payload)


def _run_bytes(argv: list[str]) -> bytes:
    try:
        proc = subprocess.run(  # noqa: S603
            argv,
            capture_output=True,
            timeout=_CLIPBOARD_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Clipboard command %s failed: %s", argv[0], exc)
        return b""
    return proc.stdout if proc.returncode == 0 else b""


def _validate_clipboard_bytes(
    raw: bytes,
    *,
    max_bytes: int,
    label: str,
    mime_type: str | None = None,
) -> ClipboardImageResult:
    try:
        payload = load_image_bytes(raw, mime_type=mime_type, max_bytes=max_bytes, label=label)
    except ImageValidationError as exc:
        return ClipboardImageResult(error=str(exc))
    return ClipboardImageResult(image=payload)


def _unquote_single_path(text: str) -> str | None:
    if (text.startswith("'") and text.endswith("'")) or (
        text.startswith('"') and text.endswith('"')
    ):
        try:
            parts = shlex.split(text)
        except ValueError:
            return None
        return parts[0] if len(parts) == 1 else None
    if "\\" in text:
        return _ESCAPED_SPACE_RE.sub(r"\1", text)
    return text
