from __future__ import annotations

from contextlib import ExitStack
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalGroup
from textual.message import Message
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from the_harness.tui.scrollbar import use_slim_scrollbars
from the_harness.tui.status import format_cost, format_workspace_path
from the_harness.tui.styles import SESSION_PICKER_APP_CSS, SESSION_PICKER_CSS
from the_harness.tui.theme import apply_terminal_theme, detect_terminal_theme

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from textual import events
    from textual.binding import BindingType

    from the_harness.session import SessionSummary
    from the_harness.tui.theme import TerminalThemeMode

_EMPTY_SESSION_TITLE = "(empty session)"
_MAX_TITLE_CHARS = 56
_HINT_TEXT = "↑/↓ navigate · Enter select · Esc cancel"


def format_session_timestamp(raw: str) -> str:
    """Format an ISO-8601 timestamp into a compact local ``YYYY-MM-DD HH:MM`` label."""
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return raw or "—"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M")


def format_session_title(title: str, *, max_length: int = _MAX_TITLE_CHARS) -> str:
    """Normalize a session title or prompt snippet to a bounded single-line label."""
    collapsed = " ".join(title.split())
    if not collapsed:
        return _EMPTY_SESSION_TITLE
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 3].rstrip()}..."


def format_session_label(summary: SessionSummary, *, is_active: bool = False) -> str:
    """Format a picker row with title, updated timestamp, turn count, and cost."""
    marker = "*" if is_active else " "
    title = format_session_title(summary.title)
    updated = format_session_timestamp(summary.updated_at)
    turns = (
        f"{summary.turn_count} turn" if summary.turn_count == 1 else f"{summary.turn_count} turns"
    )
    cost = format_cost(summary.estimated_cost)
    return f"{marker} {title:<{_MAX_TITLE_CHARS}} | {updated} | {turns:<9} | {cost}"


class SessionPicker(VerticalGroup):
    """Interactive picker for selecting a persisted session to resume."""

    DEFAULT_CSS: ClassVar[str] = SESSION_PICKER_CSS

    class Selected(Message):
        """Posted when the user confirms a session selection."""

        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    class Cancelled(Message):
        """Posted when the user dismisses the session picker."""

    def __init__(
        self,
        summaries: Sequence[SessionSummary],
        *,
        current_session_id: str | None = None,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._summaries = tuple(summaries)
        self._current_session_id = current_session_id

    @property
    def summaries(self) -> tuple[SessionSummary, ...]:
        """Return the ordered session summaries displayed by this picker."""
        return self._summaries

    @property
    def highlighted_summary(self) -> SessionSummary | None:
        """Return the currently highlighted session summary, or ``None`` if empty."""
        option_list = self.query_one("#session-picker-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._summaries)):
            return None
        return self._summaries[index]

    def compose(self) -> ComposeResult:
        """Compose header, scrollable session option list, and key hint."""
        header = f"Select session to resume ({len(self._summaries)})"
        yield Static(
            header, id="session-picker-header", classes="session-picker-header", markup=False
        )
        yield OptionList(id="session-picker-list")
        yield Static(_HINT_TEXT, classes="session-picker-hint", markup=False)

    def on_mount(self) -> None:
        """Populate saved session options, highlight the first/active entry, and focus."""
        option_list = self.query_one("#session-picker-list", OptionList)
        option_list.add_options(
            [
                Option(
                    format_session_label(summary, is_active=summary.id == self._current_session_id),
                    id=summary.id,
                )
                for summary in self._summaries
            ]
        )
        if self._summaries:
            option_list.highlighted = self._initial_highlight_index()
        option_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Select a session when confirmed via Enter or click."""
        event.stop()
        if event.option_id is not None:
            self.post_message(self.Selected(str(event.option_id)))

    def on_key(self, event: events.Key) -> None:
        """Handle Escape dismissal for the session picker."""
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.cancel()

    def cancel(self) -> None:
        """Dismiss the picker without switching sessions."""
        self.post_message(self.Cancelled())

    def _initial_highlight_index(self) -> int:
        if self._current_session_id is not None:
            for index, summary in enumerate(self._summaries):
                if summary.id == self._current_session_id:
                    return index
        return 0


class SessionPickerApp(App[str | None]):
    """Standalone Textual app presenting ``SessionPicker`` for ``th -r``."""

    CSS: ClassVar[str] = SESSION_PICKER_APP_CSS
    TITLE = "the-harness — resume session"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "cancel", "Cancel", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    def __init__(
        self,
        summaries: Sequence[SessionSummary],
        *,
        workspace_root: Path,
        theme_detector: Callable[[], TerminalThemeMode] = detect_terminal_theme,
    ) -> None:
        super().__init__()
        apply_terminal_theme(self, theme_detector=theme_detector)
        self._summaries = tuple(summaries)
        self._workspace_root = workspace_root
        self._runtime_stack = ExitStack()

    def on_mount(self) -> None:
        """Install the slim vertical scrollbar renderer while the app is mounted."""
        self._runtime_stack.enter_context(use_slim_scrollbars())

    def on_unmount(self) -> None:
        """Restore the previous scrollbar renderer on exit."""
        self._runtime_stack.close()

    def compose(self) -> ComposeResult:
        """Compose workspace header and interactive session picker."""
        cwd = format_workspace_path(self._workspace_root)
        yield Static(f"Workspace: {cwd}", id="session-picker-workspace", markup=False)
        yield SessionPicker(self._summaries, id="session-picker")

    def on_session_picker_selected(self, event: SessionPicker.Selected) -> None:
        """Exit returning the selected session identifier."""
        event.stop()
        self.exit(event.session_id)

    def on_session_picker_cancelled(self, event: SessionPicker.Cancelled) -> None:
        """Exit without selecting a session."""
        event.stop()
        self.exit(None)

    def action_cancel(self) -> None:
        """Cancel session selection and exit cleanly."""
        self.exit(None)
