from __future__ import annotations

import time
from typing import TYPE_CHECKING, ClassVar

from textual.containers import VerticalGroup, VerticalScroll
from textual.widgets import Collapsible, Markdown, Static
from textual.widgets.collapsible import CollapsibleTitle

from the_harness.tui.activity import REASONING_PREVIEW_SCAN_CHARS, format_reasoning_title

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.app import ComposeResult
    from textual.widgets._markdown import MarkdownStream

    from the_harness.runtime import TurnError

SCROLL_BOTTOM_THRESHOLD = 1.0
TRUNCATED_NOTICE = "[truncated: response reached max output length]"
INTERRUPTED_NOTICE = "[Interrupted]"


def format_turn_error(event: TurnError) -> str:
    """Format a plain-text notice for a turn error event."""
    return f"[error] {event.message}"


class TranscriptView(VerticalScroll):
    """Scrollable transcript container that auto-follows until the user scrolls up."""

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id)
        self.can_focus = False
        self._auto_follow = True
        self._follow_generation = 0

    def on_mount(self) -> None:
        """Anchor the transcript to the bottom as content streams in."""
        self.anchor()

    @property
    def auto_follow(self) -> bool:
        """Return whether incoming output currently auto-scrolls to the bottom."""
        return self._auto_follow

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Sync scrollbar and anchor state, pausing auto-follow on manual scroll-up."""
        super().watch_scroll_y(old_value, new_value)
        distance_from_bottom = self.max_scroll_y - new_value
        if distance_from_bottom <= SCROLL_BOTTOM_THRESHOLD:
            self._auto_follow = True
        elif new_value < old_value:
            self._auto_follow = False
            self._follow_generation += 1

    def follow_if_enabled(self, *, force: bool = False) -> None:
        """Scroll to the bottom when auto-follow is active or ``force`` is true."""
        if force:
            self._auto_follow = True
            self.anchor()
        if self._auto_follow:
            self._schedule_follow_scroll()

    async def clear_entries(self) -> None:
        """Remove all rendered transcript entries and re-enable auto-follow."""
        await self.remove_children()
        self._auto_follow = True
        self._follow_generation += 1
        self.anchor()

    def _schedule_follow_scroll(self) -> None:
        self._follow_generation += 1
        generation = self._follow_generation
        self.call_after_refresh(self._apply_follow_scroll, generation)

    def _apply_follow_scroll(self, generation: int) -> None:
        if generation != self._follow_generation or not self._auto_follow:
            return
        self.scroll_end(animate=False, immediate=True)


class UserMessage(VerticalGroup):
    """Rendered user turn entry inside the conversation transcript."""

    def __init__(self, text: str, *, images: tuple[str, ...] = ()) -> None:
        super().__init__(classes="message-user")
        self._text = text
        self._images = images

    def compose(self) -> ComposeResult:
        """Render the plain-text user message body and any attached image summaries."""
        parts = [part for part in (self._text, *self._images) if part]
        yield Static("\n".join(parts), classes="message-body", markup=False)

    @property
    def text(self) -> str:
        """Return the raw user prompt text."""
        return self._text

    @property
    def images(self) -> tuple[str, ...]:
        """Return summary strings for any attached images."""
        return self._images


class _ReasoningTitle(CollapsibleTitle):
    """Collapsible title that toggles on click without pulling focus from the composer."""

    FOCUS_ON_CLICK: ClassVar[bool] = False


class ReasoningBlock(Collapsible):
    """Collapsible block displaying streamed model reasoning tokens."""

    REASONING_ICON: ClassVar[str] = "💡"

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        show_elapsed: bool = True,
    ) -> None:
        self._text = ""
        self._preview_source = ""
        self._clock = clock
        self._show_elapsed = show_elapsed
        self._started_at: float | None = None
        self._elapsed_seconds: float | None = None
        self._finalized = False
        initial_title = "Thinking" if show_elapsed else "Thought"
        self._body = Static("", classes="reasoning-body", markup=False)
        super().__init__(
            self._body,
            title=initial_title,
            collapsed=True,
            collapsed_symbol=self.REASONING_ICON,
            expanded_symbol=self.REASONING_ICON,
            classes="reasoning-block",
        )
        self._title = _ReasoningTitle(
            label=initial_title,
            collapsed_symbol=self.REASONING_ICON,
            expanded_symbol=self.REASONING_ICON,
            collapsed=True,
        )

    @property
    def content(self) -> str:
        """Return the accumulated reasoning text."""
        return self._text

    @property
    def elapsed_seconds(self) -> float | None:
        """Return the frozen reasoning duration once finalized, if tracked."""
        return self._elapsed_seconds

    def append_delta(self, delta: str) -> None:
        """Append a reasoning delta and update the collapsed summary title."""
        if not delta:
            return
        if self._started_at is None:
            self._started_at = self._clock()
        was_finalized = self._finalized
        if self._show_elapsed and self._finalized:
            self._finalized = False
            self._elapsed_seconds = None
        self._text += delta
        self._body.update(self._text)
        preview_source = self._text[:REASONING_PREVIEW_SCAN_CHARS]
        if was_finalized or preview_source != self._preview_source:
            self._preview_source = preview_source
            self._set_title(
                format_reasoning_title(
                    self._preview_source,
                    elapsed_seconds=None,
                    finalized=not self._show_elapsed,
                )
            )

    def finalize(self) -> None:
        """Freeze the reasoning duration and update the collapsed header summary."""
        if self._finalized:
            return
        self._finalized = True
        if self._show_elapsed and self._started_at is not None:
            self._elapsed_seconds = max(0.0, self._clock() - self._started_at)
        self._set_title(
            format_reasoning_title(
                self._preview_source,
                elapsed_seconds=self._elapsed_seconds,
                finalized=True,
            )
        )

    def _set_title(self, title: str) -> None:
        if title != self.title:
            self.title = title


class AssistantMessage(VerticalGroup):
    """Assistant turn container supporting streamed reasoning and Markdown output."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        show_reasoning_elapsed: bool = True,
    ) -> None:
        super().__init__(classes="message-assistant")
        self._raw_text = ""
        self._clock = clock
        self._show_reasoning_elapsed = show_reasoning_elapsed
        self._reasoning_block: ReasoningBlock | None = None
        self._markdown: Markdown | None = None
        self._stream: MarkdownStream | None = None

    @property
    def text(self) -> str:
        """Return the accumulated raw assistant Markdown text."""
        return self._raw_text

    @property
    def reasoning_block(self) -> ReasoningBlock | None:
        """Return the collapsible reasoning widget if reasoning was emitted."""
        return self._reasoning_block

    async def append_reasoning(self, delta: str) -> None:
        """Append a reasoning token delta, mounting the reasoning block lazily."""
        if not delta:
            return
        if self._reasoning_block is None:
            self._reasoning_block = ReasoningBlock(
                clock=self._clock,
                show_elapsed=self._show_reasoning_elapsed,
            )
            await self.mount(self._reasoning_block)
        self._reasoning_block.append_delta(delta)

    async def append_text(self, delta: str) -> None:
        """Stream a Markdown text delta into the assistant Markdown widget."""
        if not delta:
            return
        if self._reasoning_block is not None:
            self._reasoning_block.finalize()
        self._raw_text += delta
        if self._markdown is None:
            self._markdown = Markdown("", classes="assistant-markdown")
            await self.mount(self._markdown)
            self._stream = Markdown.get_stream(self._markdown)
        assert self._stream is not None
        await self._stream.write(delta)

    async def finalize(self) -> None:
        """Finalize the reasoning header and flush the active Markdown stream, if any."""
        if self._reasoning_block is not None:
            self._reasoning_block.finalize()
        if self._stream is None:
            return
        stream = self._stream
        self._stream = None
        await stream.stop()


class TranscriptNotice(Static):
    """Plain-text notice widget for turn errors and truncation warnings."""

    def __init__(self, text: str, *, classes: str) -> None:
        super().__init__(text, classes=f"transcript-notice {classes}", markup=False)
