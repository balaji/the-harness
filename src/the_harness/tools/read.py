import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

from the_harness.tools.protocol import FileSnapshot, RiskTier, ToolContext
from the_harness.utils.files import display_path, resolve_tool_path
from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    ImagePayload,
    ImageValidationError,
    image_mime_for_path,
    load_image_bytes,
    sniff_image_mime,
)
from the_harness.utils.text import MAX_OUTPUT_CHARS, require_str, truncate_output

DEFAULT_READ_LIMIT = 2_000
DEFAULT_DIR_LIMIT = 200
MAX_LINE_CHARS = 2_000
BINARY_SNIFF_BYTES = 8_192
READ_CHUNK_BYTES = 65_536

_MAX_CAPTURED_LINE_BYTES = MAX_LINE_CHARS * 4 + 4
_ALLOWED_CONTROL_BYTES = frozenset({8, 9, 10, 12, 13, 27})
_BINARY_CONTROL_RATIO = 0.30


class ReadTool:
    """Tool that reads line-numbered file slices, detects binaries, and lists directories."""

    name: str = "Read"
    description: str = (
        "Read a file with 1-based line numbers and optional offset/limit pagination. "
        "Attaches supported image files (PNG, JPEG, GIF, WebP) for vision-capable models, "
        "returns a notice for other binary files, and lists directories."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The path to the file or directory to read",
            },
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based line (or directory entry) number to start reading from.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    f"Maximum number of lines (default {DEFAULT_READ_LIMIT}) "
                    f"or directory entries (default {DEFAULT_DIR_LIMIT}) to return."
                ),
            },
        },
        "required": ["file_path"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Read ``file_path`` resolved relative to ``ctx.workspace_root``."""
        file_path = require_str(args, "file_path")
        if not file_path:
            return "Error: file_path argument is required"

        offset, offset_err = _parse_positive_int(args, "offset", default=1)
        if offset_err is not None:
            return offset_err
        limit, limit_err = _parse_positive_int(args, "limit", default=None)
        if limit_err is not None:
            return limit_err
        assert offset is not None

        target = resolve_tool_path(file_path, ctx.workspace_root)
        display = display_path(target, ctx.workspace_root)
        result, snapshot, image = await asyncio.to_thread(
            _read_target,
            target,
            display,
            offset,
            limit,
            image_options=(ctx.supports_vision, ctx.max_image_bytes),
        )
        if snapshot is not None:
            ctx.file_snapshots[target] = snapshot
        if image is not None:
            ctx.result_images.append(image)
        return result


def read_file(file_path: str | None, offset: int = 1, limit: int | None = None) -> str:
    """Read a file or directory with line numbers and pagination.

    Args:
        file_path: Path to the file or directory to read.
        offset: 1-based start line or entry number.
        limit: Optional maximum number of lines or entries to return.

    Returns:
        Formatted file contents, directory listing, binary notice, or error message.
    """
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"
    target = Path(file_path).expanduser()
    result, _, _ = _read_target(target, file_path, offset, limit)
    return result


def _parse_positive_int(
    args: dict[str, Any], key: str, default: int | None
) -> tuple[int | None, str | None]:
    raw = args.get(key)
    if raw is None:
        return default, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, f"Error: {key} must be an integer"
    if raw < 1:
        return None, f"Error: {key} must be >= 1"
    return raw, None


def _read_target(
    target: Path,
    display: str,
    offset: int,
    limit: int | None,
    *,
    image_options: tuple[bool, int] = (True, DEFAULT_MAX_IMAGE_BYTES),
) -> tuple[str, FileSnapshot | None, ImagePayload | None]:
    try:
        if target.is_dir():
            return _list_directory(target, display, offset, limit or DEFAULT_DIR_LIMIT), None, None
        with target.open("rb") as handle:
            st = os.fstat(handle.fileno())
            expected_image_mime = image_mime_for_path(target)
            sample = handle.read(BINARY_SNIFF_BYTES)
            if expected_image_mime is not None:
                return _read_image_handle(handle, sample, st.st_size, display, image_options)
            if is_binary_sample(sample, st.st_size):
                return _format_binary_notice(display, st.st_size), None, None
            handle.seek(0)
            effective_limit = DEFAULT_READ_LIMIT if limit is None else limit
            text, digest = _read_text_stream(handle, display, offset, effective_limit)
    except OSError as exc:
        return f"Error reading file {display}: {exc}", None, None
    else:
        snapshot = FileSnapshot(mtime_ns=st.st_mtime_ns, size=st.st_size, sha256=digest)
        return text, snapshot, None


def _read_image_handle(
    handle: BinaryIO,
    sample: bytes,
    file_size: int,
    display: str,
    image_options: tuple[bool, int],
) -> tuple[str, FileSnapshot | None, ImagePayload | None]:
    supports_vision, max_image_bytes = image_options
    if file_size == 0:
        return f"Error: Image file {display} is empty.", None, None
    actual_mime = sniff_image_mime(sample)
    if actual_mime is None:
        return (
            f"Error: Unsupported or invalid image file {display} ({file_size:,} bytes).",
            None,
            None,
        )
    if not supports_vision:
        msg = (
            f"Image file: {display} ({actual_mime}, {file_size:,} bytes). "
            "Cannot attach image because the active model does not support vision."
        )
        return msg, None, None
    if file_size > max_image_bytes:
        msg = (
            f"Error: Image file {display} ({file_size:,} bytes) exceeds maximum allowed "
            f"image size ({max_image_bytes:,} bytes)."
        )
        return msg, None, None
    remainder = max(0, max_image_bytes - len(sample)) + 1
    raw = sample + handle.read(remainder)
    try:
        payload = load_image_bytes(raw, max_bytes=max_image_bytes, label=display)
    except ImageValidationError as exc:
        return f"Error: {exc}", None, None
    msg = (
        f"Image file: {display} ({payload.mime_type}, {payload.size_bytes:,} bytes). "
        "Attached for visual inspection."
    )
    return msg, None, payload


def _list_directory(target: Path, display: str, offset: int, limit: int) -> str:
    with os.scandir(target) as it:
        entries = sorted(
            (f"{entry.name}/" if entry.is_dir(follow_symlinks=False) else entry.name)
            for entry in it
        )
    total = len(entries)
    noun = "entry" if total == 1 else "entries"
    header = f"Directory: {display} ({total} {noun})"
    if total == 0:
        return f"{header}\n(empty directory)"
    if offset > total:
        return f"Error: offset {offset} exceeds directory entry count ({total}) in {display}"

    start_idx = offset - 1
    end_idx = min(start_idx + limit, total)
    lines = [header, *entries[start_idx:end_idx]]
    if end_idx < total:
        lines.append(
            f"[Showing entries {offset}-{end_idx} of {total}. Use offset={end_idx + 1} to view more.]"
        )
    elif offset > 1:
        lines.append(f"[Showing entries {offset}-{end_idx} of {total} (end of directory).]")
    return truncate_output("\n".join(lines))


def is_binary_sample(sample: bytes, total_size: int) -> bool:
    """Return ``True`` when a leading byte sample looks like binary content."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        is_split_end = (
            total_size > len(sample)
            and exc.reason == "unexpected end of data"
            and exc.start >= len(sample) - 3
        )
        if not is_split_end:
            return True
    non_text = sum(1 for byte in sample if byte < 32 and byte not in _ALLOWED_CONTROL_BYTES)
    return (non_text / len(sample)) > _BINARY_CONTROL_RATIO


def _format_binary_notice(display: str, size: int) -> str:
    noun = "byte" if size == 1 else "bytes"
    return f"Binary file: {display} ({size:,} {noun}). Contents not displayed."


def _read_text_stream(handle: BinaryIO, display: str, offset: int, limit: int) -> tuple[str, str]:
    hasher = hashlib.sha256()
    lines: list[str] = []
    char_count = 0
    char_truncated = False
    end_target = offset + limit - 1
    line_no = 0
    in_line = False
    buf = bytearray()
    buf_overflow = False

    while chunk := handle.readline(READ_CHUNK_BYTES):
        hasher.update(chunk)
        if not in_line:
            line_no += 1
            in_line = True
            buf.clear()
            buf_overflow = False

        if offset <= line_no <= end_target and not char_truncated:
            remaining = _MAX_CAPTURED_LINE_BYTES - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                buf_overflow = True

        if chunk.endswith(b"\n"):
            if offset <= line_no <= end_target and not char_truncated:
                lines, char_count, char_truncated = _append_formatted_line(
                    lines, char_count, line_no, bytes(buf), buf_overflow=buf_overflow
                )
            in_line = False

    if in_line and offset <= line_no <= end_target and not char_truncated:
        lines, char_count, char_truncated = _append_formatted_line(
            lines, char_count, line_no, bytes(buf), buf_overflow=buf_overflow
        )

    return (
        _format_text_result(display, lines, line_no, offset, char_truncated=char_truncated),
        hasher.hexdigest(),
    )


def _append_formatted_line(
    lines: list[str],
    char_count: int,
    line_no: int,
    raw_line: bytes,
    *,
    buf_overflow: bool,
) -> tuple[list[str], int, bool]:
    formatted = format_numbered_line(line_no, raw_line, buf_overflow=buf_overflow)
    added = len(formatted) if not lines else len(formatted) + 1
    if lines and char_count + added > MAX_OUTPUT_CHARS:
        return lines, char_count, True
    lines.append(formatted)
    return lines, char_count + added, False


def format_numbered_line(line_no: int, raw_line: bytes, *, buf_overflow: bool = False) -> str:
    """Format one raw file line with a 1-based line-number prefix."""
    stripped = raw_line.rstrip(b"\n").rstrip(b"\r")
    text = stripped.decode("utf-8", errors="replace")
    if buf_overflow or len(text) > MAX_LINE_CHARS:
        text = f"{text[:MAX_LINE_CHARS]} ... [line truncated]"
    return f"{line_no}\t{text}"


def _format_text_result(
    display: str,
    lines: list[str],
    total_lines: int,
    offset: int,
    *,
    char_truncated: bool,
) -> str:
    if total_lines == 0:
        if offset == 1:
            return "(empty file)"
        return f"Error: offset {offset} exceeds total line count (0) in {display}"
    if offset > total_lines:
        return f"Error: offset {offset} exceeds total line count ({total_lines}) in {display}"

    end_line = offset + len(lines) - 1
    body = "\n".join(lines)
    if end_line < total_lines:
        suffix = f" (output truncated at {MAX_OUTPUT_CHARS} chars)" if char_truncated else ""
        return (
            f"{body}\n[Showing lines {offset}-{end_line} of {total_lines}{suffix}. "
            f"Use offset={end_line + 1} to read more.]"
        )
    if offset > 1:
        return f"{body}\n[Showing lines {offset}-{end_line} of {total_lines} (end of file).]"
    return body
