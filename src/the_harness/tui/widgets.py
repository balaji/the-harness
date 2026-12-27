from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import VerticalGroup, VerticalScroll
from textual.widgets import Collapsible, Markdown, Static

from the_harness.utils.text import truncate_output

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.widgets._markdown import MarkdownStream

    from the_harness.runtime import ToolCallResult, ToolCallStart, TurnError

TOOL_ARGS_MAX_CHARS = 240
TOOL_RESULT_MAX_CHARS = 800
SCROLL_BOTTOM_THRESHOLD = 1.0
TRUNCATED_NOTICE = "[truncated: response reached max output length]"


def format_tool_start(event: ToolCallStart) -> str:
    """Format a compact plain-text notice for a tool call start event."""
    detail = (
        truncate_output(event.arguments, max_chars=TOOL_ARGS_MAX_CHARS)
        if event.arguments
        else "(invalid arguments)"
    )
    return f"[tool] {event.name} {detail}"


def format_tool_result(event: ToolCallResult) -> str:
    """Format a compact plain-text notice for a tool call result event."""
    label = "tool error" if event.is_error else "tool result"
    detail = truncate_output(event.result, max_chars=TOOL_RESULT_MAX_CHARS)
    return f"[{label}] {event.name}: {detail}"


def format_turn_error(event: TurnError) -> str:
    """Format a plain-text notice for a turn error event."""
    return f"[error] {event.message}"


class TranscriptView(VerticalScroll):
    """Scrollable transcript container that auto-follows until the user scrolls up."""

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id)
        self._auto_follow = True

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

    def follow_if_enabled(self, *, force: bool = False) -> None:
        """Scroll to the bottom when auto-follow is active or ``force`` is true."""
        if force:
            self._auto_follow = True
            self.anchor()
        if self._auto_follow:
            self.scroll_end(animate=False)

    async def clear_entries(self) -> None:
        """Remove all rendered transcript entries and re-enable auto-follow."""
        await self.remove_children()
        self._auto_follow = True
        self.anchor()


class UserMessage(VerticalGroup):
    """Rendered user turn entry inside the conversation transcript."""

    def __init__(self, text: str) -> None:
        super().__init__(classes="message-user")
        self._text = text

    def compose(self) -> ComposeResult:
        """Render the user role label and plain-text message body."""
        yield Static("You", classes="message-role", markup=False)
        yield Static(self._text, classes="message-body", markup=False)

    @property
    def text(self) -> str:
        """Return the raw user prompt text."""
        return self._text


class ReasoningBlock(Collapsible):
    """Collapsible block displaying streamed model reasoning tokens."""

    def __init__(self) -> None:
        self._text = ""
        self._body = Static("", classes="reasoning-body", markup=False)
        super().__init__(
            self._body,
            title="Reasoning",
            collapsed=True,
            classes="reasoning-block",
        )

    @property
    def content(self) -> str:
        """Return the accumulated reasoning text."""
        return self._text

    def append_delta(self, delta: str) -> None:
        """Append a reasoning delta and update the collapsed summary title."""
        if not delta:
            return
        self._text += delta
        self._body.update(self._text)
        self.title = f"Reasoning ({len(self._text)} chars)"


class AssistantMessage(VerticalGroup):
    """Assistant turn container supporting streamed reasoning and Markdown output."""

    def __init__(self) -> None:
        super().__init__(classes="message-assistant")
        self._raw_text = ""
        self._reasoning_block: ReasoningBlock | None = None
        self._markdown: Markdown | None = None
        self._stream: MarkdownStream | None = None

    def compose(self) -> ComposeResult:
        """Render the assistant role label before lazy content blocks mount."""
        yield Static("Assistant", classes="message-role", markup=False)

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
            self._reasoning_block = ReasoningBlock()
            await self.mount(self._reasoning_block)
        self._reasoning_block.append_delta(delta)

    async def append_text(self, delta: str) -> None:
        """Stream a Markdown text delta into the assistant Markdown widget."""
        if not delta:
            return
        self._raw_text += delta
        if self._markdown is None:
            self._markdown = Markdown("", classes="assistant-markdown")
            await self.mount(self._markdown)
            self._stream = Markdown.get_stream(self._markdown)
        assert self._stream is not None
        await self._stream.write(delta)

    async def finalize(self) -> None:
        """Flush and stop the active Markdown stream, if any."""
        if self._stream is None:
            return
        stream = self._stream
        self._stream = None
        await stream.stop()


class TranscriptNotice(Static):
    """Plain-text notice widget for tool events, errors, and truncation warnings."""

    def __init__(self, text: str, *, classes: str) -> None:
        super().__init__(text, classes=f"transcript-notice {classes}", markup=False)
