from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from textual import work
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea

from the_harness.prompt import (
    MentionQuery,
    WorkspaceFileIndex,
    extract_mention_query,
    offset_to_location,
    rank_paths,
    replace_mention_token,
)
from the_harness.tui.autocomplete import (
    BUILTIN_SLASH_COMMANDS,
    SlashAutocomplete,
    SlashCommand,
    extract_slash_query,
    filter_slash_commands,
)
from the_harness.tui.history import ComposerHistory
from the_harness.tui.mentions import FileMentionAutocomplete
from the_harness.tui.prompt_input import NEWLINE_KEYS, PromptInput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult

BUSY_LABEL = "Thinking..."
__all__ = ["BUSY_LABEL", "NEWLINE_KEYS", "PromptComposer", "PromptInput"]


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
        workspace_root: Path | None = None,
    ) -> None:
        super().__init__(id=id)
        self._busy = False
        self._suppress_autocomplete_once = False
        self._slash_commands: tuple[SlashCommand, ...] = tuple(slash_commands)
        self._history = ComposerHistory(history_path)
        self._file_index = WorkspaceFileIndex(workspace_root or Path.cwd())

    def compose(self) -> ComposeResult:
        """Build the busy indicator, autocomplete popups, and prompt input widgets."""
        yield Static("", id="busy-indicator", markup=False)
        yield SlashAutocomplete(id="slash-autocomplete")
        yield FileMentionAutocomplete(id="file-mention-autocomplete")
        yield PromptInput(id="prompt-input")

    async def on_mount(self) -> None:
        """Warm the cached workspace file index used by ``@file`` completion."""
        await self._file_index.candidates()

    @property
    def is_busy(self) -> bool:
        """Return whether the composer is currently locked for an active turn."""
        return self._busy

    @property
    def is_autocomplete_visible(self) -> bool:
        """Return whether either autocomplete popup is currently visible."""
        return self._slash_popup().is_visible or self._mention_popup().is_visible

    @property
    def is_file_mention_visible(self) -> bool:
        """Return whether the ``@file`` autocomplete popup is currently visible."""
        return self._mention_popup().is_visible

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
        """Move the highlighted suggestion in the visible autocomplete popup."""
        if self._slash_popup().is_visible:
            self._slash_popup().move_selection(delta)
        elif self._mention_popup().is_visible:
            self._mention_popup().move_selection(delta)

    def hide_autocomplete(self) -> None:
        """Hide both slash-command and file-mention autocomplete popups."""
        self._slash_popup().hide()
        self._mention_popup().hide()

    def accept_autocomplete(self, command: SlashCommand | None = None) -> bool:
        """Insert the selected slash command or ``@file`` mention at the active token."""
        if command is not None:
            return self._accept_slash(command)
        popup = self._slash_popup()
        if popup.is_visible:
            selected = popup.selected_command()
            return self._accept_slash(selected) if selected is not None else False
        mention = self._mention_popup()
        if mention.is_visible:
            return self._accept_file_mention(mention.selected_path())
        return False

    def set_busy(self, *, busy: bool) -> None:
        """Toggle busy state, disabling input while an assistant turn runs."""
        self._busy = busy
        indicator = self.query_one("#busy-indicator", Static)
        prompt_input = self._prompt_input()
        indicator.update(BUSY_LABEL if busy else "")
        indicator.set_class(busy, "visible")
        prompt_input.disabled = busy
        if busy:
            self.hide_autocomplete()
        else:
            prompt_input.focus()

    def focus_input(self) -> None:
        """Focus the underlying prompt editor."""
        self._prompt_input().focus()

    def show_hint(self, text: str) -> None:
        """Display a transient hint message in the indicator bar when idle."""
        self._set_indicator(text, visible=True)

    def clear_hint(self) -> None:
        """Hide any transient hint message when the composer is idle."""
        self._set_indicator("", visible=False)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Refresh slash-command or file-mention autocomplete when prompt text changes."""
        if event.text_area.id == "prompt-input":
            self._refresh_autocomplete()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Apply a clicked slash-command or file-mention autocomplete option."""
        if event.option_list.id == "slash-autocomplete":
            event.stop()
            selected = next(
                (cmd for cmd in self._slash_commands if cmd.name == event.option.id),
                None,
            )
            if selected is not None:
                self._accept_slash(selected)
        elif event.option_list.id == "file-mention-autocomplete":
            event.stop()
            selected_path = event.option.id or self._mention_popup().selected_path()
            self._accept_file_mention(selected_path)

    def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        """Forward submitted text from ``PromptInput`` as ``PromptComposer.Submitted``."""
        message.stop()
        self.hide_autocomplete()
        if self._busy:
            return
        self.post_message(self.Submitted(message.text))

    def _set_indicator(self, text: str, *, visible: bool) -> None:
        if self._busy:
            return
        indicator = self.query_one("#busy-indicator", Static)
        indicator.update(text)
        indicator.set_class(visible, "visible")

    def _prompt_input(self) -> PromptInput:
        return self.query_one("#prompt-input", PromptInput)

    def _slash_popup(self) -> SlashAutocomplete:
        return self.query_one("#slash-autocomplete", SlashAutocomplete)

    def _mention_popup(self) -> FileMentionAutocomplete:
        return self.query_one("#file-mention-autocomplete", FileMentionAutocomplete)

    def _accept_slash(self, selected: SlashCommand) -> bool:
        prompt_input = self._prompt_input()
        _row, col = prompt_input.cursor_location
        replacement = selected.token
        self._suppress_autocomplete_once = True
        prompt_input.replace(replacement, (0, 0), (0, col))
        prompt_input.move_cursor((0, len(replacement)))
        self._slash_popup().hide()
        prompt_input.focus()
        return True

    def _accept_file_mention(self, path: str | None) -> bool:
        if path is None:
            return False
        prompt_input = self._prompt_input()
        query = extract_mention_query(prompt_input.text, prompt_input.cursor_location)
        if query is None:
            self._mention_popup().hide()
            return False
        replacement = f"@{path}"
        start = offset_to_location(prompt_input.text, query.start)
        end = offset_to_location(prompt_input.text, query.end)
        updated, cursor_offset = replace_mention_token(prompt_input.text, query, replacement)
        self._suppress_autocomplete_once = True
        prompt_input.replace(replacement, start, end)
        prompt_input.move_cursor(offset_to_location(updated, cursor_offset))
        self._mention_popup().hide()
        prompt_input.focus()
        return True

    def _refresh_autocomplete(self) -> None:
        slash = self._slash_popup()
        mention = self._mention_popup()
        if self._suppress_autocomplete_once:
            self._suppress_autocomplete_once = False
            slash.hide()
            mention.hide()
            return
        if self._busy:
            slash.hide()
            mention.hide()
            return
        prompt_input = self._prompt_input()
        query = extract_slash_query(prompt_input.text, prompt_input.cursor_location)
        if query is not None:
            mention.hide()
            slash.show_matches(filter_slash_commands(query, self._slash_commands))
            return
        slash.hide()
        mention_query = extract_mention_query(prompt_input.text, prompt_input.cursor_location)
        if mention_query is None:
            mention.hide()
            return
        self._show_mention_matches(mention_query)

    def _show_mention_matches(self, query: MentionQuery) -> None:
        cached = self._file_index.cached_paths
        if cached is None:
            self._refresh_mention_matches(query.query)
            return
        self._mention_popup().show_matches(rank_paths(query.query, cached))

    @work(exclusive=True, group="mentions")
    async def _refresh_mention_matches(self, query_text: str) -> None:
        paths = await self._file_index.candidates()
        if not self.is_mounted:
            return
        prompt_input = self._prompt_input()
        active = extract_mention_query(prompt_input.text, prompt_input.cursor_location)
        if active is None or active.query != query_text:
            return
        self._mention_popup().show_matches(rank_paths(query_text, paths))
