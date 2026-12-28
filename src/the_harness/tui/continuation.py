from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar, Literal

from textual.containers import Vertical, VerticalGroup
from textual.widgets import Static

from the_harness.tui.styles import CONTINUATION_PROMPT_CSS

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

ContinuationReason = Literal["max_turns", "truncated"]
OptionKey = Literal["continue", "stop"]

CONTINUATION_PROMPT_TEXT = "Please continue from where you left off."
OPTION_ROWS: tuple[tuple[OptionKey, str, str], ...] = (
    ("continue", "continuation-continue", "Continue"),
    ("stop", "continuation-stop", "Stop"),
)
OPTION_ID_TO_KEY: dict[str, OptionKey] = {widget_id: key for key, widget_id, _ in OPTION_ROWS}
SELECTED_PREFIX = ">"
UNSELECTED_PREFIX = " "


class ContinuationPrompt(VerticalGroup):
    """Inline interactive prompt asking whether to resume after truncation or max turns."""

    DEFAULT_CSS = CONTINUATION_PROMPT_CSS
    can_focus: ClassVar[bool] = True

    def __init__(
        self,
        reason: ContinuationReason,
        *,
        max_turns: int | None = None,
    ) -> None:
        self._reason = reason
        self._max_turns = max_turns
        self._future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._options: tuple[OptionKey, ...] = ("continue", "stop")
        self._selected_index = 0
        super().__init__(classes="continuation-prompt")

    def compose(self) -> ComposeResult:
        """Render the continuation header, explanation, and Continue/Stop options."""
        yield Static(self._format_header(), classes="continuation-header", markup=False)
        yield Static(self._format_message(), classes="continuation-message", markup=False)
        with Vertical(classes="continuation-options"):
            for idx, (key, widget_id, label) in enumerate(OPTION_ROWS, start=1):
                yield Static(
                    self._format_option_label(key, idx, label),
                    id=widget_id,
                    classes="continuation-option",
                    markup=False,
                )
        yield Static(
            "↑/↓ navigate · Enter select · 1-2 jump · Esc stop",
            classes="continuation-hint",
            markup=False,
        )

    def on_mount(self) -> None:
        """Select and focus the default Continue option when mounted."""
        self._sync_selection(focus_target=True)
        self.scroll_visible(animate=False)

    def on_key(self, event: events.Key) -> None:
        """Handle navigation, shortcuts, and Enter for the continuation options."""
        key = event.key
        if key in {"up", "k"}:
            event.stop()
            event.prevent_default()
            self._move_selection(-1)
        elif key in {"down", "j"}:
            event.stop()
            event.prevent_default()
            self._move_selection(1)
        elif key == "enter":
            event.stop()
            event.prevent_default()
            self._activate_option(self._options[self._selected_index])
        elif key in {"1", "2"}:
            event.stop()
            event.prevent_default()
            index = int(key) - 1
            self._selected_index = index
            self._sync_selection(focus_target=True)
            self._activate_option(self._options[index])

    def on_click(self, event: events.Click) -> None:
        """Select and activate a clicked option row."""
        widget = event.widget
        if widget is None or widget.id not in OPTION_ID_TO_KEY:
            return
        event.stop()
        opt_key = OPTION_ID_TO_KEY[widget.id]
        self._selected_index = self._options.index(opt_key)
        self._sync_selection(focus_target=False)
        self._activate_option(opt_key)

    def cancel(self) -> None:
        """Resolve a pending prompt as Stop during cancellation or shutdown."""
        self._resolve(should_continue=False)

    @property
    def reason(self) -> ContinuationReason:
        """Return the runtime reason that triggered this continuation prompt."""
        return self._reason

    @property
    def selected_option(self) -> OptionKey:
        """Return the currently highlighted option key."""
        return self._options[self._selected_index]

    async def wait_for_decision(self) -> bool:
        """Await whether the user chose to continue (``True``) or stop (``False``)."""
        return await self._future

    def _move_selection(self, delta: int) -> None:
        self._selected_index = (self._selected_index + delta) % len(self._options)
        self._sync_selection(focus_target=True)

    def _sync_selection(self, *, focus_target: bool) -> None:
        active = self._options[self._selected_index]
        for idx, (key, widget_id, label) in enumerate(OPTION_ROWS, start=1):
            row = self.query_one(f"#{widget_id}", Static)
            row.update(self._format_option_label(key, idx, label))
            row.set_class(key == active, "selected")
        if focus_target:
            self.focus()

    def _activate_option(self, key: OptionKey) -> None:
        self._resolve(should_continue=key == "continue")

    def _resolve(self, *, should_continue: bool) -> None:
        if not self._future.done():
            self._future.set_result(should_continue)

    def _format_option_label(self, key: OptionKey, number: int, label: str) -> str:
        prefix = (
            SELECTED_PREFIX if self._options[self._selected_index] == key else UNSELECTED_PREFIX
        )
        return f"{prefix} {number}. {label}"

    def _format_header(self) -> str:
        if self._reason == "max_turns":
            return "Continue?"
        return "Response truncated — continue?"

    def _format_message(self) -> str:
        if self._reason == "max_turns":
            if self._max_turns is not None:
                return f"Reached max turns ({self._max_turns}). Grant another {self._max_turns} turns and resume?"
            return "Reached max turns. Resume execution?"
        return "The model stopped at max output length. Ask it to continue from where it left off?"
