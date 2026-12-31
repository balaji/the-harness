from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import Vertical
from textual.widgets import Static

from the_harness.runtime import SubagentState, SubagentStatus, redact_secrets
from the_harness.tui.activity import (
    ACTIVITY_SPINNER_FRAMES,
    ACTIVITY_TICK_INTERVAL_SECONDS,
    DEFAULT_MAX_ACTIVITY_WIDTH,
    format_activity_elapsed,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from textual.timer import Timer

SUBAGENT_PANEL_CSS = """
SubagentPanel {
    height: auto;
    max-height: 6;
    overflow-y: auto;
    margin: 0 1;
    padding: 0 1;
    border-left: outer $accent;
    background: $surface;
}
SubagentPanel.hidden {
    display: none;
}
.subagent-row {
    height: 1;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
"""

_ACTIVE_STATES: frozenset[SubagentState] = frozenset({"running", "waiting"})
_STATIC_GLYPHS: dict[SubagentState, tuple[str, str]] = {
    "waiting": ("?", "yellow bold"),
    "completed": ("✓", "green"),
    "error": ("✗", "red"),
}
_TEXT_STYLES: dict[SubagentState, str] = {
    "running": "",
    "waiting": "bold",
    "completed": "dim",
    "error": "red",
}


@dataclass
class _SubagentRowState:
    subagent_id: str
    parent_id: str | None
    label: str
    status: SubagentState
    step: str
    step_turn: int | None
    started_at: float
    finished_at: float | None = None

    def to_status(self, *, turn: int = 0) -> SubagentStatus:
        return SubagentStatus(
            turn=turn,
            subagent_id=self.subagent_id,
            label=self.label,
            status=self.status,
            step=self.step,
            parent_id=self.parent_id,
            step_turn=self.step_turn,
        )


def format_subagent_row_text(  # noqa: PLR0913
    state: _SubagentRowState,
    *,
    spinner_frame: str,
    now: float,
    max_width: int = DEFAULT_MAX_ACTIVITY_WIDTH,
    has_parent: bool = False,
    secrets: Iterable[str] = (),
) -> Text:
    """Render a single compact subagent status row as Rich ``Text``."""
    secret_tuple = tuple(secrets)
    glyph, glyph_style = (
        (spinner_frame, "yellow") if state.status == "running" else _STATIC_GLYPHS[state.status]
    )
    prefix = f"↳ {glyph} " if has_parent else f"{glyph} "
    end_time = state.finished_at if state.finished_at is not None else now
    elapsed = format_activity_elapsed(max(0.0, end_time - state.started_at))
    parts = [redact_secrets(state.label, secret_tuple) or "Subagent"]
    if state.step_turn is not None:
        parts.append(f"T{state.step_turn}")
    step_text = redact_secrets(state.step, secret_tuple)
    if step_text:
        parts.append(step_text)
    body = " · ".join(" ".join(part.split()) for part in parts if part.strip())
    safe_width = max(1, max_width)
    budget = safe_width - len(prefix) - len(elapsed) - 1
    rendered = Text()
    rendered.append(prefix, style=glyph_style)
    if budget >= 8:
        clipped = body if len(body) <= budget else body[: budget - 1].rstrip(" ,;:-") + "…"
        rendered.append(clipped, style=_TEXT_STYLES[state.status])
        rendered.append(f" {elapsed}", style="dim")
    else:
        fallback = (
            body
            if len(body) <= max(1, safe_width - len(prefix))
            else body[: max(0, safe_width - len(prefix) - 1)] + "…"
        )
        rendered.append(fallback, style=_TEXT_STYLES[state.status])
    return rendered


class SubagentPanel(Vertical):
    """Sticky panel showing one compact live status row per active subagent run."""

    DEFAULT_CSS = SUBAGENT_PANEL_CSS
    can_focus = False

    def __init__(
        self,
        *,
        id: str | None = None,  # noqa: A002
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(id=id, classes="hidden")
        self._clock = clock
        self._rows: dict[str, _SubagentRowState] = {}
        self._widgets: dict[str, Static] = {}
        self._secrets: tuple[str, ...] = ()
        self._spinner_index = 0
        self._timer: Timer | None = None

    @property
    def rows(self) -> tuple[SubagentStatus, ...]:
        """Return the ordered subagent status snapshots currently displayed."""
        return tuple(row.to_status() for row in self._rows.values())

    @property
    def has_active(self) -> bool:
        """Return whether any displayed subagent is currently running or waiting."""
        return any(row.status in _ACTIVE_STATES for row in self._rows.values())

    def on_mount(self) -> None:
        """Mount any pre-existing rows and start the spinner timer if active."""
        self._sync_timer()
        for subagent_id in self._rows:
            self._sync_row_widget(subagent_id)

    def on_unmount(self) -> None:
        """Stop the spinner timer when the panel unmounts."""
        self._stop_timer()

    def on_resize(self) -> None:
        """Re-truncate rendered rows when panel width changes."""
        if self._rows:
            self._render_all()

    def update_status(
        self,
        event: SubagentStatus,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        """Insert or update the sticky row for ``event.subagent_id``."""
        self._secrets = tuple(secrets)
        now = self._clock()
        existing = self._rows.get(event.subagent_id)
        if existing is None:
            state = _SubagentRowState(
                subagent_id=event.subagent_id,
                parent_id=event.parent_id,
                label=event.label,
                status=event.status,
                step=event.step,
                step_turn=event.step_turn,
                started_at=now,
                finished_at=None if event.status in _ACTIVE_STATES else now,
            )
            self._rows[event.subagent_id] = state
        else:
            existing.parent_id = event.parent_id
            existing.label = event.label
            existing.status = event.status
            existing.step = event.step
            existing.step_turn = event.step_turn
            if event.status in _ACTIVE_STATES:
                existing.finished_at = None
            elif existing.finished_at is None:
                existing.finished_at = now
        self.remove_class("hidden")
        self._sync_timer()
        if self.is_mounted:
            self._sync_row_widget(event.subagent_id)

    def clear(self) -> None:
        """Remove all subagent rows, stop the timer, and hide the panel."""
        self._stop_timer()
        self._rows.clear()
        self._spinner_index = 0
        for widget in self._widgets.values():
            if widget.parent is not None:
                widget.remove()
        self._widgets.clear()
        self.add_class("hidden")

    def _sync_row_widget(self, subagent_id: str) -> None:
        state = self._rows[subagent_id]
        rendered = self._render_state(state, now=self._clock())
        widget = self._widgets.get(subagent_id)
        if widget is None:
            widget = Static(rendered, classes="subagent-row", markup=False)
            self._widgets[subagent_id] = widget
            self.mount(widget)
            return
        widget.update(rendered)

    def _render_all(self) -> None:
        if not self.is_mounted:
            return
        now = self._clock()
        for subagent_id, state in self._rows.items():
            widget = self._widgets.get(subagent_id)
            if widget is not None:
                widget.update(self._render_state(state, now=now))

    def _render_state(self, state: _SubagentRowState, *, now: float) -> Text:
        width = self.content_size.width or (self.size.width - 2)
        max_width = width if width > 0 else DEFAULT_MAX_ACTIVITY_WIDTH
        has_parent = state.parent_id is not None and state.parent_id in self._rows
        return format_subagent_row_text(
            state,
            spinner_frame=ACTIVITY_SPINNER_FRAMES[self._spinner_index],
            now=now,
            max_width=max_width,
            has_parent=has_parent,
            secrets=self._secrets,
        )

    def _sync_timer(self) -> None:
        if self.has_active and self.is_mounted:
            if self._timer is None:
                self._timer = self.set_interval(ACTIVITY_TICK_INTERVAL_SECONDS, self._tick)
        else:
            self._stop_timer()

    def _tick(self) -> None:
        if not self.has_active or not self.is_mounted:
            self._stop_timer()
            return
        self._spinner_index = (self._spinner_index + 1) % len(ACTIVITY_SPINNER_FRAMES)
        self._render_all()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
