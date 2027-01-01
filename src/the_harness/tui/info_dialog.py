from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.containers import VerticalGroup, VerticalScroll
from textual.message import Message
from textual.widgets import Static

from the_harness.tui.styles import FULL_SCREEN_INFO_DIALOG_CSS, INFO_DIALOG_CSS

if TYPE_CHECKING:
    from rich.text import Text
    from textual import events
    from textual.app import ComposeResult

_DEFAULT_HINT = "↑/↓ scroll · PgUp/PgDn page · Enter / Esc dismiss"
_DISMISS_KEYS: frozenset[str] = frozenset({"escape", "enter", "space", "q"})


class InfoDialog(VerticalGroup):
    """Reusable scrollable, dismissible overlay mounted above the composer or full screen."""

    DEFAULT_CSS: ClassVar[str] = INFO_DIALOG_CSS + FULL_SCREEN_INFO_DIALOG_CSS

    class Dismissed(Message):
        """Posted when the user dismisses an info dialog."""

    def __init__(
        self,
        title: str,
        body: str | Text,
        *,
        hint: str = _DEFAULT_HINT,
        full_screen: bool = False,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._title = title
        self._body = body
        self._hint = hint
        self.can_focus = True
        if full_screen:
            self.add_class("full-screen")

    @property
    def title_text(self) -> str:
        """Return the header title displayed by the dialog."""
        return self._title

    @property
    def body_content(self) -> str | Text:
        """Return the content rendered inside the scrollable dialog body."""
        return self._body

    def compose(self) -> ComposeResult:
        """Compose docked header, scrollable body, and docked dismiss hint."""
        yield Static(
            self._title, id="info-dialog-header", classes="info-dialog-header", markup=False
        )
        yield VerticalScroll(
            Static(self._body, id="info-dialog-body", classes="info-dialog-body", markup=False),
            id="info-dialog-scroll",
            classes="info-dialog-scroll",
        )
        yield Static(self._hint, id="info-dialog-hint", classes="info-dialog-hint", markup=False)

    def on_mount(self) -> None:
        """Keep the scroll container unfocusable and focus the dialog for key handling."""
        self.query_one("#info-dialog-scroll", VerticalScroll).can_focus = False
        self.focus()

    def on_key(self, event: events.Key) -> None:
        """Dismiss on confirm/escape keys or forward scroll keys to the body."""
        if event.key in _DISMISS_KEYS:
            event.stop()
            event.prevent_default()
            self.cancel()
            return
        scroll = self.query_one("#info-dialog-scroll", VerticalScroll)
        actions = {
            "up": scroll.action_scroll_up,
            "k": scroll.action_scroll_up,
            "down": scroll.action_scroll_down,
            "j": scroll.action_scroll_down,
            "pageup": scroll.action_page_up,
            "pagedown": scroll.action_page_down,
            "home": scroll.action_scroll_home,
            "end": scroll.action_scroll_end,
        }
        action = actions.get(event.key)
        if action is not None:
            event.stop()
            event.prevent_default()
            action()

    def on_click(self, event: events.Click) -> None:
        """Dismiss the dialog when the user clicks the dismiss hint."""
        if event.widget is not None and event.widget.has_class("info-dialog-hint"):
            event.stop()
            self.cancel()

    def cancel(self) -> None:
        """Dismiss the info dialog."""
        self.post_message(self.Dismissed())
