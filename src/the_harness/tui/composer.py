from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from textual.containers import Vertical
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea

from the_harness.tui.autocomplete import (
    BUILTIN_SLASH_COMMANDS,
    SlashAutocomplete,
    SlashCommand,
    extract_slash_query,
    filter_slash_commands,
)
from the_harness.tui.history import ComposerHistory

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from textual import events
    from textual.app import ComposeResult

NEWLINE_KEYS: tuple[str, ...] = ("shift+enter", "alt+enter", "ctrl+j")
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
            direction: Literal["up", "down"] = "up" if event.key == "pageup" else "down"
            self.post_message(self.ScrollRequested(direction))
            return
        await super()._on_key(event)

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
        composer = self.parent if isinstance(self.parent, PromptComposer) else None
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
            query = extract_slash_query(self.text, self.cursor_location)
            if query is not None and not composer.is_exact_slash_command(query):
                composer.accept_autocomplete()
                handled = True
            else:
                composer.hide_autocomplete()
        if handled:
            event.stop()
            event.prevent_default()
        return handled

    def _handle_history_key(self, event: events.Key) -> bool:
        composer = self.parent if isinstance(self.parent, PromptComposer) else None
        if composer is None or event.key not in ("up", "down"):
            return False
        row, _col = self.cursor_location
        if event.key == "up" and row == 0:
            recalled = composer.history_previous(self.text)
        elif event.key == "down" and row == self.document.line_count - 1:
            recalled = composer.history_next()
        else:
            return False
        if recalled is None:
            return False
        event.stop()
        event.prevent_default()
        composer.suppress_autocomplete_once()
        self.load_text(recalled)
        target_row = 0 if event.key == "up" else self.document.line_count - 1
        self.move_cursor((target_row, len(self.document.get_line(target_row))))
        return True

    def _submit_current_text(self) -> None:
        text = self.text.strip()
        if not text:
            return
        composer = self.parent if isinstance(self.parent, PromptComposer) else None
        if composer is not None:
            composer.record_history(text)
        self.clear()
        self.post_message(self.Submitted(text))


class PromptComposer(Vertical):
    """Sticky bottom composer combining a busy indicator, autocomplete, and ``PromptInput``."""

    class Submitted(Message):
        """Posted when the composer emits a submitted prompt."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(
        self,
        *,
        id: str | None = None,  # noqa: A002
        slash_commands: Sequence[SlashCommand] = BUILTIN_SLASH_COMMANDS,
        history_path: Path | None = None,
    ) -> None:
        super().__init__(id=id)
        self._busy = False
        self._suppress_autocomplete_once = False
        self._slash_commands: tuple[SlashCommand, ...] = tuple(slash_commands)
        self._history = ComposerHistory(history_path)

    def compose(self) -> ComposeResult:
        """Build the busy indicator, slash-command autocomplete, and prompt input widgets."""
        yield Static("", id="busy-indicator", markup=False)
        yield SlashAutocomplete(id="slash-autocomplete")
        yield PromptInput(id="prompt-input")

    @property
    def is_busy(self) -> bool:
        """Return whether the composer is currently locked for an active turn."""
        return self._busy

    @property
    def is_autocomplete_visible(self) -> bool:
        """Return whether the slash-command autocomplete popup is currently visible."""
        return self.query_one("#slash-autocomplete", SlashAutocomplete).is_visible

    @property
    def slash_commands(self) -> tuple[SlashCommand, ...]:
        """Return the currently registered slash commands (built-ins and skills)."""
        return self._slash_commands

    def set_slash_commands(self, commands: Sequence[SlashCommand]) -> None:
        """Replace the available slash commands and refresh active suggestions."""
        self._slash_commands = tuple(commands)
        self._refresh_autocomplete()

    def record_history(self, text: str) -> None:
        """Persist a submitted entry in composer history."""
        self._history.append(text)

    def history_previous(self, current_text: str) -> str | None:
        """Return the previous history entry, preserving ``current_text`` as draft."""
        return self._history.previous(current_text)

    def history_next(self) -> str | None:
        """Return the next history entry or restore the stashed draft."""
        return self._history.next()

    def suppress_autocomplete_once(self) -> None:
        """Skip opening the autocomplete popup on the next programmatic text change."""
        self._suppress_autocomplete_once = True

    def is_exact_slash_command(self, name: str) -> bool:
        """Return whether ``name`` exactly matches a registered slash command."""
        lowered = name.lower()
        return any(cmd.name.lower() == lowered for cmd in self._slash_commands)

    def move_autocomplete(self, delta: int) -> None:
        """Move the highlighted autocomplete suggestion by ``delta`` rows."""
        self.query_one("#slash-autocomplete", SlashAutocomplete).move_selection(delta)

    def hide_autocomplete(self) -> None:
        """Hide the slash-command autocomplete popup."""
        self.query_one("#slash-autocomplete", SlashAutocomplete).hide()

    def accept_autocomplete(self, command: SlashCommand | None = None) -> bool:
        """Insert the selected slash command at the start of the prompt input."""
        popup = self.query_one("#slash-autocomplete", SlashAutocomplete)
        selected = command if command is not None else popup.selected_command()
        if selected is None:
            return False
        prompt_input = self.query_one("#prompt-input", PromptInput)
        _row, col = prompt_input.cursor_location
        replacement = selected.token
        self._suppress_autocomplete_once = True
        prompt_input.replace(replacement, (0, 0), (0, col))
        prompt_input.move_cursor((0, len(replacement)))
        popup.hide()
        prompt_input.focus()
        return True

    def set_busy(self, *, busy: bool) -> None:
        """Toggle busy state, disabling input while an assistant turn runs."""
        self._busy = busy
        indicator = self.query_one("#busy-indicator", Static)
        prompt_input = self.query_one("#prompt-input", PromptInput)
        indicator.update(BUSY_LABEL if busy else "")
        indicator.set_class(busy, "visible")
        prompt_input.disabled = busy
        if busy:
            self.hide_autocomplete()
        else:
            prompt_input.focus()

    def focus_input(self) -> None:
        """Focus the underlying prompt editor."""
        self.query_one("#prompt-input", PromptInput).focus()

    def show_hint(self, text: str) -> None:
        """Display a transient hint message in the indicator bar when idle."""
        self._set_indicator(text, visible=True)

    def clear_hint(self) -> None:
        """Hide any transient hint message when the composer is idle."""
        self._set_indicator("", visible=False)

    def _set_indicator(self, text: str, *, visible: bool) -> None:
        if self._busy:
            return
        indicator = self.query_one("#busy-indicator", Static)
        indicator.update(text)
        indicator.set_class(visible, "visible")

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Refresh slash-command autocomplete whenever the prompt text changes."""
        if event.text_area.id == "prompt-input":
            self._refresh_autocomplete()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Apply a clicked slash-command autocomplete option."""
        if event.option_list.id != "slash-autocomplete":
            return
        event.stop()
        option_id = event.option.id
        selected = next((cmd for cmd in self._slash_commands if cmd.name == option_id), None)
        if selected is not None:
            self.accept_autocomplete(selected)

    def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        """Forward submitted text from ``PromptInput`` as ``PromptComposer.Submitted``."""
        message.stop()
        self.hide_autocomplete()
        if self._busy:
            return
        self.post_message(self.Submitted(message.text))

    def _refresh_autocomplete(self) -> None:
        popup = self.query_one("#slash-autocomplete", SlashAutocomplete)
        if self._suppress_autocomplete_once:
            self._suppress_autocomplete_once = False
            popup.hide()
            return
        if self._busy:
            popup.hide()
            return
        prompt_input = self.query_one("#prompt-input", PromptInput)
        query = extract_slash_query(prompt_input.text, prompt_input.cursor_location)
        if query is None:
            popup.hide()
            return
        matches = filter_slash_commands(query, self._slash_commands)
        popup.show_matches(matches)
