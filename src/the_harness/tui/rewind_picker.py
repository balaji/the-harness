from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.containers import VerticalGroup
from textual.message import Message
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from the_harness.tui.styles import REWIND_PICKER_CSS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from textual import events
    from textual.app import ComposeResult

    from the_harness.runtime import UserTurnEntry


def format_turn_option(entry: UserTurnEntry, *, checkpoints_after: int = 0) -> str:
    """Format a user turn row for ``RewindPicker``."""
    label = f"Turn {entry.number:<3} | {entry.preview}"
    if not entry.has_assistant_reply:
        label = f"{label} (pending)"
    if checkpoints_after > 0:
        noun = "ckpt" if checkpoints_after == 1 else "ckpts"
        label = f"{label} [{checkpoints_after} {noun} after]"
    return label


class RewindPicker(VerticalGroup):
    """Interactive picker for rewinding session history to an earlier user turn."""

    DEFAULT_CSS: ClassVar[str] = REWIND_PICKER_CSS

    class Selected(Message):
        """Posted when the user confirms a rewind target turn."""

        def __init__(self, turn: int, *, rollback_files: bool = False) -> None:
            super().__init__()
            self.turn = turn
            self.rollback_files = rollback_files

    class Cancelled(Message):
        """Posted when the user dismisses the rewind picker."""

    def __init__(
        self,
        turns: Sequence[UserTurnEntry],
        *,
        checkpoints_after_map: Mapping[int, int] | None = None,
        rollback_files: bool = False,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._turns = tuple(turns)
        self._checkpoints_after = dict(checkpoints_after_map or {})
        self._rollback_files = rollback_files

    @property
    def turns(self) -> tuple[UserTurnEntry, ...]:
        """Return the user turns displayed in this picker."""
        return self._turns

    @property
    def rollback_files(self) -> bool:
        """Return whether matching file checkpoints will be rolled back on confirm."""
        return self._rollback_files

    @property
    def highlighted_turn(self) -> UserTurnEntry | None:
        """Return the currently highlighted user turn, or ``None`` if empty."""
        option_list = self.query_one("#rewind-picker-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._turns)):
            return None
        return self._turns[index]

    def compose(self) -> ComposeResult:
        """Compose header, scrollable turn list, and interactive key hint."""
        header = f"Rewind conversation — keep through selected turn ({len(self._turns)})"
        yield Static(
            header,
            id="rewind-picker-header",
            classes="rewind-picker-header",
            markup=False,
        )
        yield OptionList(id="rewind-picker-list")
        yield Static(
            self._hint_text(),
            id="rewind-picker-hint",
            classes="rewind-picker-hint",
            markup=False,
        )

    def on_mount(self) -> None:
        """Populate turn options, highlight the prior turn when available, and focus."""
        option_list = self.query_one("#rewind-picker-list", OptionList)
        option_list.add_options(
            [
                Option(
                    format_turn_option(
                        entry,
                        checkpoints_after=self._checkpoints_after.get(entry.number, 0),
                    ),
                    id=str(entry.number),
                )
                for entry in self._turns
            ]
        )
        if self._turns:
            option_list.highlighted = max(0, len(self._turns) - 2)
        option_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Emit ``Selected`` when the user confirms a turn via Enter or click."""
        event.stop()
        if event.option_id is not None:
            turn = int(event.option_id)
            has_ckpts = self._checkpoints_after.get(turn, 0) > 0
            self.post_message(
                self.Selected(turn, rollback_files=self._rollback_files and has_ckpts)
            )

    def on_key(self, event: events.Key) -> None:
        """Handle Escape dismissal and ``r``/Space file-rollback toggle."""
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.cancel()
        elif event.key in {"r", "space"} and self._has_any_checkpoints():
            event.stop()
            event.prevent_default()
            self._rollback_files = not self._rollback_files
            hint = self.query_one("#rewind-picker-hint", Static)
            hint.update(self._hint_text())

    def cancel(self) -> None:
        """Dismiss the picker without modifying the session."""
        self.post_message(self.Cancelled())

    def _has_any_checkpoints(self) -> bool:
        return any(count > 0 for count in self._checkpoints_after.values())

    def _hint_text(self) -> str:
        if not self._has_any_checkpoints():
            return "↑/↓ navigate · Enter rewind · Esc cancel"
        state = "ON" if self._rollback_files else "OFF"
        return f"↑/↓ navigate · r toggle file rollback ({state}) · Enter rewind · Esc cancel"
