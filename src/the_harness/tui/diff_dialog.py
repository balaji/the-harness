from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Static

from the_harness.tui.diff_viewer import DiffViewModel
from the_harness.tui.info_dialog import InfoDialog

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

    from the_harness.tui.session_diff import SessionDiffReport

_HINT_TEXT = (
    "j/k move · gg/G top/bottom · Ctrl+d/Ctrl+u half page · { } prev/next file · "
    "Enter fold · q/Esc quit"
)
_DISMISS_KEYS: frozenset[str] = frozenset({"q", "escape"})
_HALF_PAGE_KEYS: dict[str, int] = {
    "ctrl+d": 1,
    "ctrl+u": -1,
    "pagedown": 1,
    "pageup": -1,
}
_MOVE_KEYS: dict[str, int] = {"j": 1, "down": 1, "k": -1, "up": -1}
_PREV_FILE_KEYS: frozenset[str] = frozenset({"left_curly_bracket", "left_square_bracket", "{", "["})
_NEXT_FILE_KEYS: frozenset[str] = frozenset(
    {"right_curly_bracket", "right_square_bracket", "}", "]"}
)
_FOLD_KEYS: frozenset[str] = frozenset({"enter"})
_TOP_KEYS: frozenset[str] = frozenset({"home"})
_BOTTOM_KEYS: frozenset[str] = frozenset({"end", "G"})
_SCROLL_IDS = "#info-dialog-scroll"


class DiffDialog(InfoDialog):
    """Full-screen read-only diff viewer with per-file folding and vi navigation."""

    class FoldChanged(Message):
        """Posted after the folded state of a file changes."""

        def __init__(self, file_index: int, *, folded: bool) -> None:
            self.file_index = file_index
            self.folded = folded
            super().__init__()

    def __init__(
        self,
        report: SessionDiffReport,
        *,
        id: str | None = None,  # noqa: A002
    ) -> None:
        self._model = DiffViewModel(report, folded=True)
        self._cursor = 0
        self._pending_g = False
        super().__init__(
            self._model.title,
            self._model.render(cursor=0),
            hint=_HINT_TEXT,
            full_screen=True,
            id=id,
        )

    @property
    def report(self) -> SessionDiffReport:
        """Return the underlying ``SessionDiffReport`` displayed by this dialog."""
        return self._model.report

    @property
    def cursor_row(self) -> int:
        """Return the index of the currently highlighted row."""
        return self._cursor

    @property
    def is_folded(self) -> tuple[int, ...]:
        """Return sorted file indices currently collapsed in the viewer."""
        return tuple(
            index for index in range(self._model.file_count) if self._model.is_folded(index)
        )

    @property
    def row_count(self) -> int:
        """Return the number of visible rows in the viewer."""
        return len(self._model.rows)

    def compose(self) -> ComposeResult:
        """Compose header, scrollable body, and hint, matching the info dialog layout."""
        yield Static(
            self.title_text, id="info-dialog-header", classes="info-dialog-header", markup=False
        )
        body = _DiffBody(Text(), id="info-dialog-body", classes="info-dialog-body", markup=False)
        body.attach(self)
        yield VerticalScroll(
            body,
            id="info-dialog-scroll",
            classes="info-dialog-scroll",
        )
        yield Static(self._hint, id="info-dialog-hint", classes="info-dialog-hint", markup=False)

    def on_mount(self) -> None:
        """Focus the dialog and render the initial cursor position after layout."""
        self.query_one(_SCROLL_IDS, VerticalScroll).can_focus = False
        self.focus()
        self.call_after_refresh(self._refresh)

    def on_key(self, event: events.Key) -> None:
        """Handle vi navigation, folding, and dismissal keys."""
        if event.key in _DISMISS_KEYS:
            event.stop()
            event.prevent_default()
            self.cancel()
            return
        event.stop()
        event.prevent_default()
        self._handle_key(event.key)

    def on_click(self, event: events.Click) -> None:
        """Dismiss the viewer when the dismiss hint is clicked."""
        if event.widget is not None and event.widget.has_class("info-dialog-hint"):
            event.stop()
            self.cancel()

    def fold_clicked_row(self, event: events.Click) -> None:
        """Set the cursor to the clicked row and toggle folding for a header row."""
        row_index = event.y + self._first_visible_row()
        if not (0 <= row_index < self.row_count):
            return
        if not self._model.rows[row_index].is_header:
            return
        self._cursor = row_index
        new_index, folded = self._toggle_fold()
        if folded is not None:
            self.post_message(
                self.FoldChanged(self._model.rows[new_index].file_index, folded=folded)
            )

    def _handle_key(self, key: str) -> None:
        if self._consume_pending_g(key):
            return
        if key in _TOP_KEYS:
            self._move_cursor(-self._cursor)
        elif key in _BOTTOM_KEYS:
            self._move_cursor(self.row_count)
        elif key == "g":
            self._pending_g = True
        elif key in _MOVE_KEYS:
            self._move_cursor(_MOVE_KEYS[key])
        elif key in _HALF_PAGE_KEYS:
            self._half_page(_HALF_PAGE_KEYS[key])
        elif key in _PREV_FILE_KEYS or key in _NEXT_FILE_KEYS:
            self._jump_file(forward=key in _NEXT_FILE_KEYS)
        elif key in _FOLD_KEYS:
            self._toggle_fold()

    def _consume_pending_g(self, key: str) -> bool:
        if not self._pending_g:
            return False
        self._pending_g = False
        if key == "g":
            self._move_cursor(-self._cursor)
            return True
        return False

    def _move_cursor(self, delta: int) -> None:
        self._set_cursor(self._cursor + delta)

    def _half_page(self, direction: int) -> None:
        scroll = self.query_one(_SCROLL_IDS, VerticalScroll)
        step = max(scroll.size.height // 2, 1)
        self._set_cursor(self._cursor + direction * step)

    def _jump_file(self, *, forward: bool) -> None:
        target = (
            self._model.next_header_row(self._cursor)
            if forward
            else self._model.previous_header_row(self._cursor)
        )
        if target is not None:
            self._set_cursor(target)

    def _toggle_fold(self) -> tuple[int, bool | None]:
        new_index, folded = self._model.toggle_fold(self._cursor)
        if folded is None:
            return new_index, None
        self._cursor = new_index
        self._refresh()
        return new_index, folded

    def _first_visible_row(self) -> int:
        scroll = self.query_one(_SCROLL_IDS, VerticalScroll)
        offset = max(int(scroll.scroll_y), 0)
        return offset - (2 if self._model.notice is not None else 0)

    def _set_cursor(self, index: int) -> None:
        clamped = max(0, min(index, max(self.row_count - 1, 0)))
        if clamped == self._cursor:
            return
        self._cursor = clamped
        self._refresh()

    def _refresh(self) -> None:
        self._body = self._model.render(cursor=self._cursor if self.row_count else None)
        if not self.is_mounted:
            return
        body = self.query_one("#info-dialog-body", Static)
        body.content = self._body
        self._scroll_cursor_into_view()

    def _scroll_cursor_into_view(self) -> None:
        scroll = self.query_one(_SCROLL_IDS, VerticalScroll)
        line = self._cursor + (2 if self._model.notice is not None else 0)
        visible = max(scroll.size.height, 1)
        top = int(scroll.scroll_y)
        if line < top:
            scroll.scroll_to(y=line, animate=False)
        elif line >= top + visible:
            scroll.scroll_to(y=line - visible + 1, animate=False)


class _DiffBody(Static):
    """Static body that reports row clicks back to its owning ``DiffDialog``."""

    def __init__(
        self,
        content: Text,
        *,
        id: str | None = None,  # noqa: A002
        classes: str | None = None,
        markup: bool = True,
    ) -> None:
        super().__init__(content, id=id, classes=classes, markup=markup)
        self._owner: DiffDialog | None = None

    def attach(self, owner: DiffDialog) -> None:
        """Bind the body to the dialog that handles its row clicks."""
        self._owner = owner

    async def _on_click(self, event: events.Click) -> None:
        if self._owner is not None:
            event.stop()
            self._owner.fold_clicked_row(event)
