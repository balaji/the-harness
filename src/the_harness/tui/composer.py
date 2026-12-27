from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static, TextArea

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

NEWLINE_KEYS: frozenset[str] = frozenset({"shift+enter", "alt+enter", "ctrl+j"})
BUSY_LABEL = "Thinking..."


class PromptInput(TextArea):
    """Multi-line prompt editor where Enter submits and modifier-Enter adds a newline."""

    class ScrollRequested(Message):
        """Posted when PageUp/PageDown is pressed on a non-scrollable prompt input."""

        def __init__(self, direction: Literal["up", "down"]) -> None:
            self.direction = direction
            super().__init__()

    class Submitted(Message):
        """Posted when the user submits a non-empty prompt."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    async def _on_key(self, event: events.Key) -> None:
        if self.disabled or self.read_only:
            if event.key == "enter" or event.key in NEWLINE_KEYS:
                event.stop()
                event.prevent_default()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self._submit_current_text()
            return
        if event.key in NEWLINE_KEYS:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if event.key in ("pageup", "pagedown") and self.max_scroll_y == 0:
            event.stop()
            event.prevent_default()
            direction: Literal["up", "down"] = "up" if event.key == "pageup" else "down"
            self.post_message(self.ScrollRequested(direction))
            return
        await super()._on_key(event)

    def _submit_current_text(self) -> None:
        text = self.text.strip()
        if not text:
            return
        self.clear()
        self.post_message(self.Submitted(text))


class PromptComposer(Vertical):
    """Sticky bottom composer combining a busy indicator with ``PromptInput``."""

    class Submitted(Message):
        """Posted when the composer emits a submitted prompt."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id)
        self._busy = False

    def compose(self) -> ComposeResult:
        """Build the busy indicator and prompt input widgets."""
        yield Static("", id="busy-indicator", markup=False)
        yield PromptInput(id="prompt-input")

    @property
    def is_busy(self) -> bool:
        """Return whether the composer is currently locked for an active turn."""
        return self._busy

    def set_busy(self, *, busy: bool) -> None:
        """Toggle busy state, disabling input while an assistant turn runs."""
        self._busy = busy
        indicator = self.query_one("#busy-indicator", Static)
        prompt_input = self.query_one("#prompt-input", PromptInput)
        indicator.update(BUSY_LABEL if busy else "")
        indicator.set_class(busy, "visible")
        prompt_input.disabled = busy
        if not busy:
            prompt_input.focus()

    def focus_input(self) -> None:
        """Focus the underlying prompt editor."""
        self.query_one("#prompt-input", PromptInput).focus()

    def show_hint(self, text: str) -> None:
        """Display a transient hint message in the indicator bar when idle."""
        if self._busy:
            return
        indicator = self.query_one("#busy-indicator", Static)
        indicator.update(text)
        indicator.add_class("visible")

    def clear_hint(self) -> None:
        """Hide any transient hint message when the composer is idle."""
        if self._busy:
            return
        indicator = self.query_one("#busy-indicator", Static)
        indicator.update("")
        indicator.remove_class("visible")

    def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        """Forward submitted text from ``PromptInput`` as ``PromptComposer.Submitted``."""
        message.stop()
        if self._busy:
            return
        self.post_message(self.Submitted(message.text))
