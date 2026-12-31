from __future__ import annotations

import asyncio
import time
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
from the_harness.tui.activity import (
    ACTIVITY_SPINNER_FRAMES,
    ACTIVITY_TICK_INTERVAL_SECONDS,
    DEFAULT_ACTIVITY_LABEL,
    DEFAULT_MAX_ACTIVITY_WIDTH,
    format_busy_line,
)
from the_harness.tui.autocomplete import (
    BUILTIN_SLASH_COMMANDS,
    SlashAutocomplete,
    SlashCommand,
    extract_slash_query,
    filter_slash_commands,
)
from the_harness.tui.clipboard import (
    ClipboardImageReader,
    format_attachment_bar,
    load_workspace_image_attachment,
    parse_pasted_image_path,
    read_clipboard_image,
)
from the_harness.tui.history import ComposerHistory
from the_harness.tui.mentions import FileMentionAutocomplete
from the_harness.tui.prompt_input import NEWLINE_KEYS, PromptInput
from the_harness.tui.queue import PromptQueue, QueuedPrompt, format_queued_bar
from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGES_PER_MESSAGE,
    ImagePayload,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual.app import ComposeResult
    from textual.timer import Timer

BUSY_LABEL = DEFAULT_ACTIVITY_LABEL
__all__ = ["BUSY_LABEL", "NEWLINE_KEYS", "PromptComposer", "PromptInput"]


class PromptComposer(Vertical):
    """Sticky bottom composer combining a busy indicator, autocomplete, and ``PromptInput``."""

    class Submitted(Message):
        """Posted when the composer emits a submitted prompt."""

        def __init__(self, text: str, images: tuple[ImagePayload, ...] = ()) -> None:
            self.text = text
            self.images = images
            super().__init__()

    def __init__(  # noqa: PLR0913
        self,
        *,
        id: str | None = None,  # noqa: A002
        slash_commands: Sequence[SlashCommand] = BUILTIN_SLASH_COMMANDS,
        history_path: Path | None = None,
        workspace_root: Path | None = None,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        clipboard_reader: ClipboardImageReader | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(id=id)
        self._busy = False
        self._clock = clock
        self._busy_label = BUSY_LABEL
        self._busy_started_at: float | None = None
        self._spinner_index = 0
        self._busy_timer: Timer | None = None
        self._suppress_autocomplete_once = False
        self._slash_commands: tuple[SlashCommand, ...] = tuple(slash_commands)
        self._history = ComposerHistory(history_path)
        self._workspace_root = (workspace_root or Path.cwd()).resolve()
        self._file_index = WorkspaceFileIndex(self._workspace_root)
        self._max_image_bytes = max_image_bytes
        self._clipboard_reader: ClipboardImageReader = clipboard_reader or read_clipboard_image
        self._attached_images: list[ImagePayload] = []
        self._queue = PromptQueue()

    def compose(self) -> ComposeResult:
        """Build the busy indicator, queued bar, autocomplete popups, attachments, and input."""
        yield Static("", id="busy-indicator", markup=False)
        yield Static("", id="queued-bar", classes="hidden", markup=False)
        yield SlashAutocomplete(id="slash-autocomplete")
        yield FileMentionAutocomplete(id="file-mention-autocomplete")
        yield Static("", id="attachment-bar", classes="hidden", markup=False)
        yield PromptInput(id="prompt-input")

    async def on_mount(self) -> None:
        """Warm the cached workspace file index used by ``@file`` completion."""
        await self._file_index.candidates()

    def on_unmount(self) -> None:
        """Stop the busy indicator timer when the composer unmounts."""
        self._stop_busy_timer()

    def on_resize(self) -> None:
        """Re-truncate queued prompt previews when composer width changes."""
        if self._queue:
            self._sync_queued_bar()

    @property
    def is_busy(self) -> bool:
        """Return whether an agent turn or background command is currently active."""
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

    @property
    def attached_images(self) -> tuple[ImagePayload, ...]:
        """Return pending image attachments staged in the composer."""
        return tuple(self._attached_images)

    @property
    def has_attachments(self) -> bool:
        """Return whether one or more images are staged for the next submission."""
        return bool(self._attached_images)

    @property
    def queued_prompts(self) -> tuple[QueuedPrompt, ...]:
        """Return prompts currently queued while a turn is active."""
        return self._queue.items

    @property
    def has_queued_prompts(self) -> bool:
        """Return whether one or more prompts are waiting in the queue."""
        return bool(self._queue)

    @property
    def is_history_navigating(self) -> bool:
        """Return whether the composer is currently browsing recalled prompt history."""
        return self._history.is_navigating

    @property
    def current_history_entry(self) -> str | None:
        """Return the recalled history entry currently active, if any."""
        return self._history.current_entry

    def enqueue_prompt(self, text: str, images: Sequence[ImagePayload] = ()) -> QueuedPrompt:
        """Queue a follow-up or steering prompt and refresh the queue bar."""
        item = self._queue.enqueue(text, images=images)
        self._sync_queued_bar()
        return item

    def pop_next_queued(self) -> QueuedPrompt | None:
        """Pop the oldest queued prompt and refresh the queue bar."""
        item = self._queue.pop_next()
        self._sync_queued_bar()
        return item

    def drain_queued_prompts(self) -> tuple[QueuedPrompt, ...]:
        """Remove and return all queued prompts in FIFO order."""
        items = self._queue.drain_all()
        self._sync_queued_bar()
        return items

    def clear_queue(self) -> tuple[QueuedPrompt, ...]:
        """Discard all queued prompts and hide the queue bar."""
        items = self._queue.clear()
        self._sync_queued_bar()
        return items

    def attach_image(self, image: ImagePayload) -> bool:
        """Stage ``image`` for the next submission, enforcing the per-message image cap."""
        if len(self._attached_images) >= DEFAULT_MAX_IMAGES_PER_MESSAGE:
            self.show_hint(
                f"Image limit reached ({DEFAULT_MAX_IMAGES_PER_MESSAGE} images per message)."
            )
            return False
        self._attached_images.append(image)
        self._sync_attachment_bar()
        self.clear_hint()
        return True

    def clear_attachments(self) -> None:
        """Remove all pending image attachments from the composer."""
        if not self._attached_images:
            return
        self._attached_images.clear()
        self._sync_attachment_bar()

    def restore_draft(self, text: str, images: Sequence[ImagePayload] = ()) -> None:
        """Restore draft text and staged images after a rejected submission."""
        if images:
            existing = {(img.mime_type, img.data_base64) for img in self._attached_images}
            for image in images:
                if len(self._attached_images) >= DEFAULT_MAX_IMAGES_PER_MESSAGE:
                    break
                key = (image.mime_type, image.data_base64)
                if key not in existing:
                    existing.add(key)
                    self._attached_images.append(image)
            self._sync_attachment_bar()
        if text:
            prompt_input = self._prompt_input()
            self._suppress_autocomplete_once = True
            prompt_input.load_text(text)
            last_row = prompt_input.document.line_count - 1
            prompt_input.move_cursor((last_row, len(prompt_input.document.get_line(last_row))))

    def request_clipboard_paste(self, *, fallback_to_text: bool) -> None:
        """Read an image from the OS clipboard in a background worker thread."""
        self._paste_clipboard_worker(fallback_to_text=fallback_to_text)

    def request_pasted_path(self, text: str) -> bool:
        """If ``text`` looks like an image path, load it in a worker thread."""
        candidate = parse_pasted_image_path(text)
        if candidate is None:
            return False
        self._attach_pasted_path_worker(candidate, text)
        return True

    @work(exclusive=True, group="clipboard")
    async def _paste_clipboard_worker(self, *, fallback_to_text: bool) -> None:
        result = await asyncio.to_thread(self._clipboard_reader, self._max_image_bytes)
        if not self.is_mounted:
            return
        if result.image is not None:
            self.attach_image(result.image)
            return
        if result.error is not None:
            self.show_hint(result.error)
            return
        if fallback_to_text:
            self._prompt_input().paste_text_from_clipboard()

    @work(exclusive=True, group="clipboard")
    async def _attach_pasted_path_worker(self, candidate: Path, original_text: str) -> None:
        result = await asyncio.to_thread(
            load_workspace_image_attachment,
            candidate,
            self._workspace_root,
            max_bytes=self._max_image_bytes,
        )
        if not self.is_mounted:
            return
        if result.image is not None:
            self.attach_image(result.image)
            return
        if result.error is not None:
            self.show_hint(result.error)
            return
        self._prompt_input().insert_pasted_text(original_text)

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

    def reset_history_navigation(self) -> None:
        """Exit history browsing mode and clear any stashed draft."""
        self._history.reset_navigation()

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

    def set_busy(self, *, busy: bool, label: str = BUSY_LABEL) -> None:
        """Toggle the busy activity indicator while keeping input open for queuing."""
        was_busy = self._busy
        self._busy = busy
        indicator = self.query_one("#busy-indicator", Static)
        if busy:
            self._busy_label = label or BUSY_LABEL
            if not was_busy:
                self._busy_started_at = self._clock()
                self._spinner_index = 0
                self._stop_busy_timer()
                self._busy_timer = self.set_interval(
                    ACTIVITY_TICK_INTERVAL_SECONDS,
                    self._tick_busy_indicator,
                )
            self._render_busy_indicator()
        else:
            self._stop_busy_timer()
            self._busy_started_at = None
            self._busy_label = BUSY_LABEL
            indicator.update("")
            self._prompt_input().focus()
        indicator.set_class(busy, "visible")

    def set_busy_label(self, label: str) -> None:
        """Update the active busy indicator text while a turn is running."""
        self._busy_label = label or BUSY_LABEL
        if self._busy and self.is_mounted:
            self._render_busy_indicator()

    def set_overlay_active(self, *, active: bool) -> None:
        """Disable composer focus while an interactive overlay owns keyboard focus."""
        self._prompt_input().can_focus = not active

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
        """Refresh autocomplete and exit history browsing when prompt text is edited."""
        if event.text_area.id == "prompt-input":
            if self._history.is_navigating and event.text_area.text != self._history.current_entry:
                self._history.reset_navigation()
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
        """Forward submitted text and staged images as ``PromptComposer.Submitted``."""
        message.stop()
        self.hide_autocomplete()
        self.post_message(self.Submitted(message.text, images=tuple(self._attached_images)))

    def _sync_queued_bar(self) -> None:
        if not self.is_mounted:
            return
        bar = self.query_one("#queued-bar", Static)
        width = bar.size.width or self.content_size.width or (self.size.width - 2)
        label = (
            format_queued_bar(self._queue.items, max_width=width)
            if width > 0
            else format_queued_bar(self._queue.items)
        )
        bar.update(label)
        bar.set_class(not label, "hidden")

    def _sync_attachment_bar(self) -> None:
        if not self.is_mounted:
            return
        bar = self.query_one("#attachment-bar", Static)
        label = format_attachment_bar(self._attached_images)
        bar.update(label)
        bar.set_class(not label, "hidden")

    def _set_indicator(self, text: str, *, visible: bool) -> None:
        if self._busy:
            return
        indicator = self.query_one("#busy-indicator", Static)
        indicator.update(text)
        indicator.set_class(visible, "visible")

    def _render_busy_indicator(self) -> None:
        indicator = self.query_one("#busy-indicator", Static)
        started = self._busy_started_at
        elapsed = max(0.0, self._clock() - started) if started is not None else 0.0
        width = indicator.size.width or self.content_size.width or (self.size.width - 2)
        max_width = width if width > 0 else DEFAULT_MAX_ACTIVITY_WIDTH
        frame = ACTIVITY_SPINNER_FRAMES[self._spinner_index]
        indicator.update(
            format_busy_line(
                self._busy_label,
                spinner_frame=frame,
                elapsed_seconds=elapsed,
                max_width=max_width,
            )
        )

    def _tick_busy_indicator(self) -> None:
        if not self._busy or not self.is_mounted:
            self._stop_busy_timer()
            return
        self._spinner_index = (self._spinner_index + 1) % len(ACTIVITY_SPINNER_FRAMES)
        self._render_busy_indicator()

    def _stop_busy_timer(self) -> None:
        if self._busy_timer is not None:
            self._busy_timer.stop()
            self._busy_timer = None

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
