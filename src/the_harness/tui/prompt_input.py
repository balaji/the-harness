from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from textual.message import Message
from textual.widgets import TextArea

from the_harness.tui.autocomplete import extract_slash_query

if TYPE_CHECKING:
    from textual import events
    from textual.geometry import Size

    from the_harness.tui.composer import PromptComposer

NEWLINE_KEYS: tuple[str, ...] = ("shift+enter", "alt+enter", "ctrl+j")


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

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Update overflow line indicators whenever the vertical scroll offset changes."""
        super().watch_scroll_y(old_value, new_value)
        self._sync_scroll_indicators()

    def watch_virtual_size(self, _old_value: Size, _new_value: Size) -> None:
        """Update overflow line indicators when wrapped or edited line count changes."""
        self._sync_scroll_indicators()

    def on_resize(self) -> None:
        """Update overflow line indicators when the prompt input is resized."""
        self._sync_scroll_indicators()

    def action_undo(self) -> None:
        """Undo edits only while editable so locked turns cannot restore cleared drafts."""
        if self.read_only:
            return
        super().action_undo()

    def action_redo(self) -> None:
        """Redo edits only while editable so locked turns cannot mutate the draft."""
        if self.read_only:
            return
        super().action_redo()

    async def _on_key(self, event: events.Key) -> None:
        if self.disabled or self.read_only:
            self._handle_locked_key(event)
            return
        if (
            self._handle_word_navigation(event)
            or self._handle_autocomplete_key(event)
            or self._handle_history_key(event)
        ):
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
            self._request_transcript_scroll("up" if event.key == "pageup" else "down")
            return
        await super()._on_key(event)

    def _handle_locked_key(self, event: events.Key) -> None:
        if event.key == "enter" or event.key in NEWLINE_KEYS or event.key == "tab":
            event.stop()
            event.prevent_default()
        elif event.key in ("pageup", "pagedown"):
            event.stop()
            event.prevent_default()
            self._request_transcript_scroll("up" if event.key == "pageup" else "down")

    def _request_transcript_scroll(self, direction: Literal["up", "down"]) -> None:
        self.post_message(self.ScrollRequested(direction))

    def _sync_scroll_indicators(self) -> None:
        above = max(0, round(self.scroll_y))
        below = max(0, round(self.max_scroll_y - self.scroll_y))
        self.border_title = _format_overflow_label("up", above)
        self.border_subtitle = _format_overflow_label("down", below)

    def _composer(self) -> PromptComposer | None:
        parent = self.parent
        if parent is None or not hasattr(parent, "is_autocomplete_visible"):
            return None
        return cast("PromptComposer", parent)

    def _handle_word_navigation(self, event: events.Key) -> bool:
        action = {
            "alt+f": self.action_cursor_word_right,
            "alt+b": self.action_cursor_word_left,
        }.get(event.key)
        if action is None:
            return False
        event.stop()
        event.prevent_default()
        action()
        return True

    def _handle_autocomplete_key(self, event: events.Key) -> bool:
        composer = self._composer()
        if composer is None or not composer.is_autocomplete_visible:
            return False
        key = event.key
        handled = False
        if key in ("down", "up"):
            composer.move_autocomplete(1 if key == "down" else -1)
            handled = True
        elif key == "escape":
            composer.hide_autocomplete()
            handled = True
        elif key == "tab":
            composer.accept_autocomplete()
            handled = True
        elif key == "enter":
            handled = self._handle_autocomplete_enter(composer)
        if handled:
            event.stop()
            event.prevent_default()
        return handled

    def _handle_autocomplete_enter(self, composer: PromptComposer) -> bool:
        if composer.is_file_mention_visible:
            composer.accept_autocomplete()
            return True
        query = extract_slash_query(self.text, self.cursor_location)
        if query is not None and not composer.is_exact_slash_command(query):
            composer.accept_autocomplete()
            return True
        composer.hide_autocomplete()
        return False

    def _handle_history_key(self, event: events.Key) -> bool:
        composer = self._composer()
        if composer is None or event.key not in ("up", "down"):
            return False
        at_edge = (
            self.navigator.is_first_wrapped_line(self.cursor_location)
            if event.key == "up"
            else self.navigator.is_last_wrapped_line(self.cursor_location)
        )
        if not at_edge:
            return False
        event.stop()
        event.prevent_default()
        recalled = self._recall_history(composer, event.key)
        if recalled is None:
            return True
        composer.suppress_autocomplete_once()
        self.load_text(recalled)
        target_row = 0 if event.key == "up" else self.document.line_count - 1
        self.move_cursor((target_row, len(self.document.get_line(target_row))))
        return True

    def _recall_history(self, composer: PromptComposer, key: str) -> str | None:
        if composer.is_history_navigating and composer.current_history_entry != self.text:
            composer.reset_history_navigation()
        if self.text and not composer.is_history_navigating:
            return None
        if key == "up":
            return composer.history_previous(self.text)
        return composer.history_next()

    def paste_text_from_clipboard(self) -> None:
        """Paste plain text from the local clipboard using TextArea's default handler."""
        if self.read_only:
            return
        super().action_paste()

    def insert_pasted_text(self, text: str) -> None:
        """Insert pasted text at the current selection and refocus the editor."""
        if self.read_only:
            return
        if result := self._replace_via_keyboard(text, *self.selection):
            self.move_cursor(result.end_location)
            self.focus()

    def action_paste(self) -> None:
        """Read clipboard asynchronously for images, falling back to text paste."""
        if self.read_only:
            return
        composer = self._composer()
        if composer is not None:
            composer.request_clipboard_paste(fallback_to_text=True)
            return
        super().action_paste()

    async def _on_paste(self, event: events.Paste) -> None:
        """Attach pasted image paths or clipboard images off-thread, else let TextArea insert text."""
        if self.read_only:
            return
        composer = self._composer()
        if composer is None:
            return
        if not event.text:
            composer.request_clipboard_paste(fallback_to_text=False)
            event.stop()
            event.prevent_default()
            return
        if composer.request_pasted_path(event.text):
            event.stop()
            event.prevent_default()

    def _submit_current_text(self) -> None:
        text = self.text.strip()
        composer = self._composer()
        has_attachments = composer is not None and composer.has_attachments
        if not text and not has_attachments:
            return
        if composer is not None and text:
            composer.record_history(text)
        self.clear()
        self.post_message(self.Submitted(text))


def _format_overflow_label(direction: Literal["up", "down"], count: int) -> str:
    if count <= 0:
        return ""
    arrow = "↑" if direction == "up" else "↓"
    noun = "line" if count == 1 else "lines"
    return f"{arrow} {count} more {noun}"
