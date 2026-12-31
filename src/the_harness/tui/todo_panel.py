from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import Vertical
from textual.widgets import Static

from the_harness.runtime import redact_secrets
from the_harness.utils.todos import TodoItem, format_todo_summary

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from textual.app import ComposeResult
    from textual.events import Click

TODO_PANEL_CSS = """
TodoPanel {
    height: auto;
    margin: 0 1;
    padding: 0 1;
    border-left: outer $accent;
    background: $surface;
}
TodoPanel.hidden {
    display: none;
}
.todo-panel-header {
    height: 1;
    text-style: bold;
    color: $text;
}
.todo-panel-header:hover {
    color: $primary;
}
.todo-panel-body {
    height: auto;
    max-height: 8;
    overflow-y: auto;
    padding: 0 0 0 1;
}
.todo-panel-body.hidden {
    display: none;
}
"""

_GLYPHS: dict[str, tuple[str, str, str]] = {
    "done": ("✓", "green", "dim strike"),
    "in_progress": ("●", "yellow bold", "bold"),
    "pending": ("○", "dim", "dim"),
}


def format_todo_panel_header(items: Sequence[TodoItem], *, expanded: bool) -> str:
    """Format the collapsible header line for ``TodoPanel``."""
    arrow = "▾" if expanded else "▸"
    return f"{arrow} Tasks ({format_todo_summary(items)})"


def render_todo_panel_body(
    items: Sequence[TodoItem],
    *,
    secrets: Iterable[str] = (),
) -> Text:
    """Render ordered checklist rows as Rich ``Text`` with secret redaction."""
    secret_tuple = tuple(secrets)
    rendered = Text()
    for idx, item in enumerate(items):
        if idx > 0:
            rendered.append("\n")
        glyph, glyph_style, text_style = _GLYPHS[item.status]
        content = redact_secrets(item.content, secret_tuple)
        rendered.append(f"{glyph} ", style=glyph_style)
        rendered.append(content, style=text_style)
    return rendered


class TodoPanelHeader(Static):
    """Clickable header bar toggling ``TodoPanel`` expansion."""

    can_focus = False

    def on_click(self, event: Click) -> None:
        """Toggle the parent ``TodoPanel`` when clicked."""
        event.stop()
        if isinstance(self.parent, TodoPanel):
            self.parent.toggle()


class TodoPanel(Vertical):
    """Compact collapsible panel displaying the session's live todo checklist."""

    DEFAULT_CSS = TODO_PANEL_CSS
    can_focus = False

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id, classes="hidden")
        self._todos: tuple[TodoItem, ...] = ()
        self._secrets: tuple[str, ...] = ()
        self._expanded = True

    @property
    def todos(self) -> tuple[TodoItem, ...]:
        """Return the checklist items currently rendered in this panel."""
        return self._todos

    @property
    def expanded(self) -> bool:
        """Return whether the checklist body is currently expanded."""
        return self._expanded

    def compose(self) -> ComposeResult:
        """Compose the clickable header and bounded scrollable checklist body."""
        yield TodoPanelHeader("", classes="todo-panel-header", markup=False)
        yield Static("", classes="todo-panel-body")

    def set_todos(
        self,
        items: Sequence[TodoItem],
        *,
        secrets: Iterable[str] = (),
        reset_expanded: bool = False,
    ) -> None:
        """Replace displayed checklist items and refresh visibility and rendering."""
        if reset_expanded:
            self._expanded = True
        self._todos = tuple(items)
        self._secrets = tuple(secrets)
        self._refresh_display()

    def clear(self) -> None:
        """Clear all displayed checklist items, reset expansion, and hide the panel."""
        self.set_todos((), reset_expanded=True)

    def toggle(self) -> None:
        """Toggle between expanded and collapsed checklist display."""
        self._expanded = not self._expanded
        self._refresh_display()

    def _refresh_display(self) -> None:
        has_items = bool(self._todos)
        self.set_class(not has_items, "hidden")
        if not self.is_mounted:
            return
        header = self.query_one(TodoPanelHeader)
        body = self.query_one(".todo-panel-body", Static)
        if not has_items:
            header.update("")
            body.update("")
            body.add_class("hidden")
            return
        header.update(format_todo_panel_header(self._todos, expanded=self._expanded))
        body.update(render_todo_panel_body(self._todos, secrets=self._secrets))
        body.set_class(not self._expanded, "hidden")
