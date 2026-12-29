from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from the_harness.prompt.mentions import FileMention, LineRange, extract_file_mentions
from the_harness.tools.read import (
    BINARY_SNIFF_BYTES,
    READ_CHUNK_BYTES,
    format_numbered_line,
    is_binary_sample,
)
from the_harness.utils.files import is_sensitive_path
from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGES_PER_MESSAGE,
    ImagePayload,
    ImageValidationError,
    image_mime_for_path,
    load_image_file,
)

MAX_ATTACHMENT_FILE_LINES = 200
MAX_ATTACHMENT_TOTAL_LINES = 400
MAX_ATTACHMENT_FILE_CHARS = 16_000
MAX_ATTACHMENT_TOTAL_CHARS = 32_000


@dataclass(frozen=True)
class MentionAttachment:
    """Structured context block attached for one resolved ``@file`` mention."""

    path: str
    start_line: int
    end_line: int
    content: str
    line_count: int


@dataclass(frozen=True)
class MentionNotice:
    """Non-fatal notice emitted for a blocked, invalid, or omitted mention."""

    token: str
    reason: str

    def render(self) -> str:
        """Render the notice as a deterministic context line."""
        return f"[file mention {self.reason}: @{self.token}]"


@dataclass(frozen=True)
class ResolvedPrompt:
    """User prompt plus any resolved attachment blocks, images, and non-fatal notices."""

    prompt: str
    suffix: str
    attachments: tuple[MentionAttachment, ...]
    notices: tuple[MentionNotice, ...]
    images: tuple[ImagePayload, ...] = ()

    @property
    def content(self) -> str:
        """Return the full user message content with context blocks appended."""
        return self.apply_to(self.prompt)

    def apply_to(self, text: str) -> str:
        """Append the resolved context suffix to ``text`` when one exists."""
        if not self.suffix:
            return text
        return f"{text}\n\n{self.suffix}" if text else self.suffix


@dataclass(frozen=True)
class _CollectedLines:
    lines: tuple[str, ...]
    start_line: int
    end_line: int
    truncated: bool = False
    start_beyond_end: bool = False


@dataclass
class _Budget:
    lines_left: int
    chars_left: int
    images_left: int = DEFAULT_MAX_IMAGES_PER_MESSAGE
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES

    def consume(self, attachment: MentionAttachment) -> None:
        self.lines_left -= attachment.line_count
        self.chars_left -= len(attachment.content)

    def consume_image(self) -> None:
        self.images_left -= 1


def resolve_prompt_mentions(
    prompt: str,
    workspace_root: Path,
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_images: int = DEFAULT_MAX_IMAGES_PER_MESSAGE,
) -> ResolvedPrompt:
    """Resolve workspace ``@file`` mentions in ``prompt`` into context blocks and images."""
    mentions = extract_file_mentions(prompt)
    if not mentions:
        return ResolvedPrompt(prompt=prompt, suffix="", attachments=(), notices=(), images=())
    root = workspace_root.resolve()
    budget = _Budget(
        lines_left=MAX_ATTACHMENT_TOTAL_LINES,
        chars_left=MAX_ATTACHMENT_TOTAL_CHARS,
        images_left=max_images,
        max_image_bytes=max_image_bytes,
    )
    attachments: list[MentionAttachment] = []
    images: list[ImagePayload] = []
    notices: list[MentionNotice] = []
    seen: set[tuple[str, LineRange | None]] = set()
    for mention in mentions:
        key = (mention.path, mention.line_range)
        if key in seen:
            continue
        seen.add(key)
        resolved = _resolve_mention(mention, root, budget)
        if isinstance(resolved, MentionAttachment):
            budget.consume(resolved)
            attachments.append(resolved)
        elif isinstance(resolved, ImagePayload):
            budget.consume_image()
            images.append(resolved)
        elif isinstance(resolved, MentionNotice):
            notices.append(resolved)
    suffix = "\n\n".join(
        [attachment.content for attachment in attachments] + [notice.render() for notice in notices]
    )
    return ResolvedPrompt(
        prompt=prompt,
        suffix=suffix,
        attachments=tuple(attachments),
        notices=tuple(notices),
        images=tuple(images),
    )


def _resolve_mention(
    mention: FileMention,
    root: Path,
    budget: _Budget,
) -> MentionAttachment | ImagePayload | MentionNotice | None:
    target = _resolve_target(mention.path, root)
    if not target.exists():
        return None
    blocked = _common_rejection_reason(target, root)
    if blocked is not None:
        return MentionNotice(token=mention.token, reason=blocked)
    if image_mime_for_path(target) is not None:
        return _read_image_mention(mention, target, budget)
    text_blocked = _text_rejection_reason(mention, budget)
    if text_blocked is not None:
        return MentionNotice(token=mention.token, reason=text_blocked)
    max_lines = min(MAX_ATTACHMENT_FILE_LINES, budget.lines_left)
    max_chars = min(MAX_ATTACHMENT_FILE_CHARS, budget.chars_left)
    return _read_attachment(mention, target, max_lines, max_chars)


def _common_rejection_reason(target: Path, root: Path) -> str | None:
    if is_sensitive_path(target):
        return "blocked sensitive path"
    if not target.is_relative_to(root):
        return "blocked path outside workspace"
    if target.is_dir():
        return "blocked directory"
    return None


def _text_rejection_reason(mention: FileMention, budget: _Budget) -> str | None:
    if mention.line_range is not None and not mention.line_range.is_valid:
        return "invalid line range"
    if budget.lines_left <= 0 or budget.chars_left <= 0:
        return "attachment limit reached"
    return None


def _read_image_mention(
    mention: FileMention,
    target: Path,
    budget: _Budget,
) -> ImagePayload | MentionNotice:
    if mention.line_range is not None:
        return MentionNotice(token=mention.token, reason="line range not supported for image")
    if budget.images_left <= 0:
        return MentionNotice(token=mention.token, reason="image attachment limit reached")
    try:
        return load_image_file(
            target,
            max_bytes=budget.max_image_bytes,
            label=mention.path,
        )
    except (ImageValidationError, OSError) as exc:
        return MentionNotice(token=mention.token, reason=f"blocked image ({exc})")


def _resolve_target(raw_path: str, root: Path) -> Path:
    expanded = Path(raw_path).expanduser()
    candidate = expanded if expanded.is_absolute() else root / expanded
    return candidate.resolve()


def _read_attachment(
    mention: FileMention,
    target: Path,
    max_lines: int,
    max_chars: int,
) -> MentionAttachment | MentionNotice:
    try:
        with target.open("rb") as handle:
            st = os.fstat(handle.fileno())
            sample = handle.read(BINARY_SNIFF_BYTES)
            if is_binary_sample(sample, st.st_size):
                return MentionNotice(token=mention.token, reason="blocked binary file")
            handle.seek(0)
            collected = _collect_lines(handle, mention.line_range, max_lines, max_chars)
    except OSError:
        return MentionNotice(token=mention.token, reason="could not read path")
    if collected.start_beyond_end:
        return MentionNotice(token=mention.token, reason="line range beyond end of file")
    if not collected.lines and mention.line_range is not None:
        return MentionNotice(token=mention.token, reason="line range beyond end of file")
    content = _format_block(mention, collected, max_chars)
    return MentionAttachment(
        path=mention.path,
        start_line=collected.start_line,
        end_line=collected.end_line,
        content=content,
        line_count=len(collected.lines),
    )


def _collect_lines(
    handle: BinaryIO,
    line_range: LineRange | None,
    max_lines: int,
    max_chars: int,
) -> _CollectedLines:
    start, requested_end = _line_bounds(line_range)
    lines: list[str] = []
    char_count = 0
    line_no = 0
    truncated = False
    while raw := handle.readline(READ_CHUNK_BYTES):
        line_no += 1
        raw, overflow = _drain_long_line(handle, raw)
        if line_no < start:
            continue
        if requested_end is not None and line_no > requested_end:
            break
        if len(lines) >= max_lines:
            truncated = True
            break
        formatted = format_numbered_line(line_no, raw, buf_overflow=overflow)
        added = len(formatted) if not lines else len(formatted) + 1
        if not lines and len(formatted) > max_chars:
            truncated = True
            lines.append(_truncate_line(formatted, max_chars))
            break
        if lines and char_count + added > max_chars:
            truncated = True
            break
        lines.append(formatted)
        char_count += added
    return _finish_collection(
        lines,
        start,
        line_no,
        line_range,
        truncated=truncated,
    )


def _line_bounds(line_range: LineRange | None) -> tuple[int, int | None]:
    if line_range is None:
        return 1, None
    return line_range.start, line_range.end


def _finish_collection(
    lines: list[str],
    start: int,
    line_no: int,
    line_range: LineRange | None,
    *,
    truncated: bool,
) -> _CollectedLines:
    start_beyond = line_range is not None and not lines and line_no < start
    end_line = start + len(lines) - 1 if lines else start
    return _CollectedLines(
        lines=tuple(lines),
        start_line=start,
        end_line=end_line,
        truncated=truncated,
        start_beyond_end=start_beyond,
    )


def _truncate_line(line: str, max_chars: int) -> str:
    suffix = " ... [line truncated]"
    keep = max_chars - len(suffix)
    if keep > 0:
        return f"{line[:keep]}{suffix}"
    return line[:max_chars]


def _drain_long_line(handle: BinaryIO, raw: bytes) -> tuple[bytes, bool]:
    if raw.endswith(b"\n") or len(raw) < READ_CHUNK_BYTES:
        return raw, False
    while True:
        chunk = handle.readline(READ_CHUNK_BYTES)
        if not chunk or chunk.endswith(b"\n") or len(chunk) < READ_CHUNK_BYTES:
            return raw, True


def _format_block(
    mention: FileMention,
    collected: _CollectedLines,
    max_chars: int,
) -> str:
    lines = [f'<file path="{mention.path}" lines="{collected.start_line}-{collected.end_line}">']
    lines.extend(collected.lines)
    if collected.truncated:
        lines.append(
            f"[file mention truncated to {len(collected.lines)} line(s) / {max_chars} chars; "
            f"use @{mention.path}:start-end for a narrower range]"
        )
    lines.append("</file>")
    return "\n".join(lines)
