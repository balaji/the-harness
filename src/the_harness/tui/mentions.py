from __future__ import annotations

from typing import TYPE_CHECKING

from textual.widgets import OptionList
from textual.widgets.option_list import Option

if TYPE_CHECKING:
    from collections.abc import Sequence


class FileMentionAutocomplete(OptionList):
    """Non-focusable dropdown showing fuzzy-matched workspace file paths."""

    DEFAULT_CSS = """
    FileMentionAutocomplete {
        height: auto;
        max-height: 8;
        margin: 0 0 1 0;
        border: round $primary;
        background: $surface;
    }

    FileMentionAutocomplete.hidden {
        display: none;
    }
    """

    can_focus = False

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id, classes="hidden")
        self._matches: list[str] = []

    @property
    def matches(self) -> tuple[str, ...]:
        """Return the currently displayed matching workspace paths."""
        return tuple(self._matches)

    @property
    def is_visible(self) -> bool:
        """Return whether the file-mention popup is currently visible."""
        return not self.has_class("hidden") and bool(self._matches)

    def show_matches(self, matches: Sequence[str]) -> None:
        """Display ``matches`` and highlight the first path, or hide when empty."""
        self._matches = list(matches)
        self.clear_options()
        if not self._matches:
            self.add_class("hidden")
            return
        self.add_options([Option(path, id=path) for path in self._matches])
        self.highlighted = 0
        self.remove_class("hidden")

    def hide(self) -> None:
        """Hide the popup and clear its current matches."""
        self._matches = []
        self.clear_options()
        self.add_class("hidden")

    def move_selection(self, delta: int) -> None:
        """Move the highlighted path by ``delta`` rows, wrapping around."""
        if not self._matches:
            return
        current = 0 if self.highlighted is None else self.highlighted
        self.highlighted = (current + delta) % len(self._matches)

    def selected_path(self) -> str | None:
        """Return the currently highlighted path, or ``None`` if unavailable."""
        if not self._matches or self.highlighted is None:
            return None
        if 0 <= self.highlighted < len(self._matches):
            return self._matches[self.highlighted]
        return None
