from __future__ import annotations

import re
from typing import TYPE_CHECKING

from the_harness.runtime import redact_secrets
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from the_harness.runtime import ApprovalRequired, ToolCallResult, ToolCallStart

ACTIVITY_SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ACTIVITY_TICK_INTERVAL_SECONDS = 0.1
DEFAULT_ACTIVITY_LABEL = "Thinking..."
RESPONDING_ACTIVITY_LABEL = "Responding..."
COMPACTING_ACTIVITY_LABEL = "Compacting conversation..."
AWAITING_CONTINUATION_ACTIVITY_LABEL = "Awaiting continuation..."
DEFAULT_MAX_ACTIVITY_WIDTH = 100
REASONING_PREVIEW_MAX_CHARS = 120
REASONING_PREVIEW_SCAN_CHARS = 2_000
MAX_LIVE_REASONING_BUFFER_CHARS = 8_000

_MIN_LIVE_WORDS = 3
_MIN_BODY_WITH_ELAPSED = 8
_BLOCK_SPLIT_RE = re.compile(r"\n\s*\n+")
_LINE_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|>\s+|[-*+]\s+|\d+\.\s+)")
_HEADING_BLOCK_RE = re.compile(r"^(?:#{1,6}\s+\S.*|(?:\*\*|__)[^*_]+(?:\*\*|__))$")
_INLINE_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\[(\u201c])")
_TOOL_VERBS: dict[str, str] = {
    "Read": "Reading",
    "Write": "Writing",
    "Edit": "Editing",
    "Bash": "Running",
    "TaskOutput": "Checking task",
    "TaskStop": "Stopping task",
    "Glob": "Searching",
    "Grep": "Searching",
    "LSP": "Inspecting",
    "WebFetch": "Fetching",
    "WebSearch": "Searching web",
    "Skill": "Running skill",
    "Todo": "Updating tasks",
}


def clean_reasoning_text(text: str) -> str:
    """Normalize reasoning markdown into plain text with collapsed horizontal whitespace."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_clean_markdown_line(line) for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def extract_live_reasoning_snippet(text: str) -> str:
    """Extract the active 1-2 sentence snippet from a live reasoning buffer."""
    if not text:
        return ""
    blocks = _extract_blocks(text)
    if not blocks:
        return ""
    last_text, last_is_heading = blocks[-1]
    if (
        len(blocks) == 1
        or len(last_text.split()) >= _MIN_LIVE_WORDS
        or last_text.endswith((".", "!", "?"))
        or last_is_heading
    ):
        selected = last_text
    else:
        selected = blocks[-2][0]
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(selected) if part.strip()]
    if len(sentences) <= 2:
        return " ".join(sentences)
    tail = sentences[-1]
    if tail.endswith((".", "!", "?")) or len(tail.split()) >= _MIN_LIVE_WORDS:
        return " ".join(sentences[-2:])
    return " ".join(sentences[-3:-1])


def extract_reasoning_preview(
    text: str,
    *,
    max_chars: int = REASONING_PREVIEW_MAX_CHARS,
) -> str:
    """Extract a concise leading preview (up to two sentences) from reasoning text."""
    single_line = " ".join(clean_reasoning_text(text).split())
    if not single_line:
        return ""
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(single_line) if part.strip()]
    lead = " ".join(sentences[:2])
    return _truncate_word_boundary(lead, max_chars)


def format_activity_elapsed(seconds: float, *, subsecond_label: bool = False) -> str:
    """Format elapsed seconds for busy indicators and reasoning headers."""
    clamped = max(0.0, seconds)
    if subsecond_label and clamped < 1.0:
        return "<1s"
    if clamped < 60.0:
        return f"{int(clamped)}s"
    mins = int(clamped // 60)
    secs = int(clamped % 60)
    return f"{mins}m {secs}s"


def format_reasoning_title(
    text: str,
    *,
    elapsed_seconds: float | None,
    finalized: bool,
) -> str:
    """Format the collapsible header title for a ``ReasoningBlock``."""
    if not finalized:
        prefix = "Thinking"
    elif elapsed_seconds is not None:
        prefix = f"Thought for {format_activity_elapsed(elapsed_seconds, subsecond_label=True)}"
    else:
        prefix = "Thought"
    preview = extract_reasoning_preview(text)
    return f"{prefix} ({preview})" if preview else prefix


def format_tool_activity(
    name: str,
    raw_arguments: str,
    *,
    secrets: Iterable[str] = (),
) -> str:
    """Format a live single-line activity label for an active tool call."""
    target = extract_tool_target(name, raw_arguments, secrets=secrets)
    verb = _TOOL_VERBS.get(name)
    if verb is not None:
        return f"{verb} {target}" if target else f"{verb}..."
    return f"Running {name}: {target}" if target else f"Running {name}..."


def format_busy_line(
    label: str,
    *,
    spinner_frame: str,
    elapsed_seconds: float,
    max_width: int = DEFAULT_MAX_ACTIVITY_WIDTH,
) -> str:
    """Format the single-line busy indicator with spinner, summary, and elapsed timer."""
    body = " ".join(label.split()) or DEFAULT_ACTIVITY_LABEL
    elapsed = format_activity_elapsed(elapsed_seconds)
    safe_width = max(1, max_width)
    min_with_elapsed = len(spinner_frame) + len(elapsed) + 2 + _MIN_BODY_WITH_ELAPSED
    if safe_width < min_with_elapsed:
        return _truncate_chars(f"{spinner_frame} {body}", safe_width)
    budget = safe_width - len(spinner_frame) - len(elapsed) - 2
    clipped = _truncate_word_boundary(body, budget)
    return f"{spinner_frame} {clipped} {elapsed}"


class TurnActivityTracker:
    """Tracks the current single-line activity summary across turn and tool events."""

    def __init__(self, *, get_secrets: Callable[[], Iterable[str]] = tuple) -> None:
        self._get_secrets = get_secrets
        self._reasoning_segment = ""
        self._active_tools: dict[str, str] = {}
        self._current_label = DEFAULT_ACTIVITY_LABEL

    @property
    def label(self) -> str:
        """Return the current activity description."""
        return self._current_label

    def reset(self, default_label: str = DEFAULT_ACTIVITY_LABEL) -> str:
        """Clear buffered reasoning and active tools, returning ``default_label``."""
        self._reasoning_segment = ""
        self._active_tools.clear()
        self._current_label = default_label
        return self._current_label

    def on_turn_start(self) -> str:
        """Clear per-segment reasoning when a new model turn begins."""
        self._reasoning_segment = ""
        self._current_label = self._latest_tool_label() or DEFAULT_ACTIVITY_LABEL
        return self._current_label

    def on_reasoning_delta(self, delta: str) -> str:
        """Append streamed reasoning and extract the latest live snippet."""
        if not delta:
            return self._current_label
        self._reasoning_segment += delta
        secrets = self._get_secrets()
        if len(self._reasoning_segment) > MAX_LIVE_REASONING_BUFFER_CHARS:
            # Redact before slicing so a secret straddling the buffer edge cannot leak.
            self._reasoning_segment = redact_secrets(self._reasoning_segment, secrets)[
                -MAX_LIVE_REASONING_BUFFER_CHARS:
            ]
            redacted = self._reasoning_segment
        else:
            redacted = redact_secrets(self._reasoning_segment, secrets)
        snippet = extract_live_reasoning_snippet(redacted)
        if snippet:
            self._current_label = snippet
        return self._current_label

    def on_text_delta(self, delta: str) -> str:
        """Switch the activity label to responding once assistant text streams."""
        if delta:
            self._reasoning_segment = ""
            self._current_label = RESPONDING_ACTIVITY_LABEL
        return self._current_label

    def on_tool_start(self, event: ToolCallStart) -> str:
        """Clear the reasoning segment and show the newly started tool activity."""
        self._reasoning_segment = ""
        label = format_tool_activity(event.name, event.arguments, secrets=self._get_secrets())
        self._active_tools[event.tool_call_id] = label
        self._current_label = label
        return self._current_label

    def on_approval_required(self, event: ApprovalRequired) -> str:
        """Show that execution is paused waiting for tool approval."""
        self._current_label = f"Awaiting approval: {event.name}"
        return self._current_label

    def on_user_input_required(self) -> str:
        """Show that execution is paused waiting for user input."""
        self._current_label = "Awaiting user input"
        return self._current_label

    def on_tool_approved(self, tool_call_id: str) -> str:
        """Restore the approved tool's activity label."""
        self._current_label = self._active_tools.get(tool_call_id, DEFAULT_ACTIVITY_LABEL)
        return self._current_label

    def on_tool_result(self, event: ToolCallResult) -> str:
        """Drop a completed tool call and clear stale reasoning before the next step."""
        self._active_tools.pop(event.tool_call_id, None)
        self._reasoning_segment = ""
        self._current_label = self._latest_tool_label() or DEFAULT_ACTIVITY_LABEL
        return self._current_label

    def on_compaction_start(self) -> str:
        """Clear reasoning and report active conversation compaction."""
        self._reasoning_segment = ""
        self._current_label = COMPACTING_ACTIVITY_LABEL
        return self._current_label

    def on_compaction_end(self) -> str:
        """Restore the active tool or default label after compaction finishes or fails."""
        self._reasoning_segment = ""
        self._current_label = self._latest_tool_label() or DEFAULT_ACTIVITY_LABEL
        return self._current_label

    def _latest_tool_label(self) -> str | None:
        if not self._active_tools:
            return None
        return next(reversed(self._active_tools.values()))


def _clean_markdown_line(line: str) -> str:
    stripped = _LINE_PREFIX_RE.sub("", line)
    stripped = _INLINE_BOLD_RE.sub(r"\2", stripped)
    stripped = _INLINE_CODE_RE.sub(r"\1", stripped)
    return " ".join(stripped.split())


def _extract_blocks(text: str) -> list[tuple[str, bool]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks: list[tuple[str, bool]] = []
    for raw_block in _BLOCK_SPLIT_RE.split(normalized):
        stripped = raw_block.strip()
        if not stripped:
            continue
        is_heading = "\n" not in stripped and bool(_HEADING_BLOCK_RE.match(stripped))
        cleaned = " ".join(clean_reasoning_text(stripped).split())
        if cleaned:
            blocks.append((cleaned, is_heading))
    return blocks


def _truncate_word_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return "…"[:max_chars]
    cutoff = text[: max_chars - 1]
    space_idx = cutoff.rfind(" ")
    if space_idx >= max_chars // 2:
        cutoff = cutoff[:space_idx]
    return cutoff.rstrip(" ,;:-") + "…"


def _truncate_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return "…"[:max_chars]
    return text[: max_chars - 1] + "…"
