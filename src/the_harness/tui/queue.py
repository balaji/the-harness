from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.utils.images import ImagePayload

DEFAULT_MAX_QUEUED_WIDTH = 80
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class QueuedPrompt:
    """A prompt submitted while a turn is busy, awaiting steering or dispatch."""

    text: str
    images: tuple[ImagePayload, ...] = ()


class PromptQueue:
    """FIFO queue holding prompts submitted while an agent turn is active."""

    def __init__(self) -> None:
        self._items: deque[QueuedPrompt] = deque()

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def items(self) -> tuple[QueuedPrompt, ...]:
        """Return a snapshot of queued prompts in FIFO order."""
        return tuple(self._items)

    def enqueue(self, text: str, images: Sequence[ImagePayload] = ()) -> QueuedPrompt:
        """Append a prompt to the back of the queue and return it."""
        item = QueuedPrompt(text=text, images=tuple(images))
        self._items.append(item)
        return item

    def pop_next(self) -> QueuedPrompt | None:
        """Pop and return the oldest queued prompt, or ``None`` if empty."""
        if not self._items:
            return None
        return self._items.popleft()

    def drain_all(self) -> tuple[QueuedPrompt, ...]:
        """Remove and return all queued prompts in FIFO order."""
        drained = tuple(self._items)
        self._items.clear()
        return drained

    def clear(self) -> tuple[QueuedPrompt, ...]:
        """Discard and return all queued prompts."""
        return self.drain_all()


def format_queued_bar(
    items: Sequence[QueuedPrompt],
    *,
    max_width: int = DEFAULT_MAX_QUEUED_WIDTH,
) -> str:
    """Format a compact plain-text summary of queued prompts for the composer bar."""
    if not items:
        return ""
    effective_width = max(20, max_width)
    if len(items) == 1:
        prefix = "Queued (1) · Esc to clear: "
        summary = _format_queued_summary(items[0])
        return _truncate(f"{prefix}{summary}", effective_width)
    lines = [f"Queued ({len(items)}) · Esc to clear:"]
    for idx, item in enumerate(items, start=1):
        summary = _format_queued_summary(item)
        lines.append(_truncate(f"  {idx}. {summary}", effective_width))
    return "\n".join(lines)


def _format_queued_summary(item: QueuedPrompt) -> str:
    collapsed = _NEWLINE_RE.sub(" ⏎ ", item.text.strip())
    if not item.images:
        return collapsed
    noun = "image" if len(item.images) == 1 else "images"
    badge = f"[{len(item.images)} {noun}]"
    return f"{collapsed} {badge}" if collapsed else badge


def _truncate(text: str, max_width: int) -> str:
    if len(text) <= max_width or max_width <= 1:
        return text
    return f"{text[: max_width - 1].rstrip()}…"
