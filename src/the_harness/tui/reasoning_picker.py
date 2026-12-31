from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.containers import VerticalGroup
from textual.message import Message
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from the_harness.runtime import REASONING_EFFORT_CYCLE, ReasoningEffort
from the_harness.tui.styles import REASONING_PICKER_CSS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual import events
    from textual.app import ComposeResult

    from the_harness.config import ModelSpec

_HINT_TEXT = "↑/↓ navigate · Enter select · Esc cancel"
_EFFORT_DESCRIPTIONS: dict[ReasoningEffort, str] = {
    ReasoningEffort.off: "Disable reasoning",
    ReasoningEffort.minimal: "Minimal reasoning",
    ReasoningEffort.low: "Light reasoning",
    ReasoningEffort.medium: "Balanced reasoning",
    ReasoningEffort.high: "Deep reasoning",
    ReasoningEffort.xhigh: "Extra-high reasoning",
    ReasoningEffort.max: "Maximum reasoning",
}


class ReasoningPicker(VerticalGroup):
    """Interactive picker for selecting the active reasoning-effort level."""

    DEFAULT_CSS: ClassVar[str] = REASONING_PICKER_CSS

    class Selected(Message):
        """Posted when the user confirms a reasoning-effort selection."""

        def __init__(self, effort: ReasoningEffort) -> None:
            super().__init__()
            self.effort = effort

    class Cancelled(Message):
        """Posted when the user dismisses the reasoning picker."""

    def __init__(  # noqa: PLR0913
        self,
        current: ReasoningEffort | None,
        *,
        options: Sequence[ReasoningEffort] = REASONING_EFFORT_CYCLE,
        supports_reasoning: bool | None = None,
        default_effort: ReasoningEffort | None = None,
        off_description: str | None = None,
        model_label: str | None = None,
        header_note: str | None = None,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._current = current
        self._default_effort = default_effort
        self._off_description = off_description
        self._model_label = model_label
        self._supports_reasoning = supports_reasoning
        self._header_note = header_note
        self._options = tuple(options) if options else REASONING_EFFORT_CYCLE

    @property
    def highlighted_effort(self) -> ReasoningEffort | None:
        """Return the currently highlighted reasoning effort, or ``None`` if empty."""
        option_list = self.query_one("#reasoning-picker-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._options)):
            return None
        return self._options[index]

    def compose(self) -> ComposeResult:
        """Compose header, option list, and key hint."""
        header = f"Select effort for {self._model_label}" if self._model_label else "Select effort"
        if self._header_note:
            header += f" ({self._header_note})"
        elif self._supports_reasoning is False:
            header += " (active model reports supports_reasoning=false)"
        yield Static(
            header, id="reasoning-picker-header", classes="model-picker-header", markup=False
        )
        yield OptionList(id="reasoning-picker-list")
        yield Static(_HINT_TEXT, classes="model-picker-hint", markup=False)

    def on_mount(self) -> None:
        """Populate reasoning levels, highlight the current level, and focus the list."""
        option_list = self.query_one("#reasoning-picker-list", OptionList)
        option_list.add_options(
            [
                Option(
                    _format_option_label(
                        level,
                        is_active=level is self._current,
                        is_default=level is self._default_effort,
                        off_description=self._off_description,
                    ),
                    id=level.value,
                )
                for level in self._options
            ]
        )
        option_list.highlighted = (
            self._options.index(self._current) if self._current in self._options else 0
        )
        option_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Select a reasoning effort when confirmed via Enter or click."""
        event.stop()
        if event.option_id is not None:
            self.post_message(self.Selected(ReasoningEffort(str(event.option_id))))

    def on_key(self, event: events.Key) -> None:
        """Handle Escape dismissal for the reasoning picker."""
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.cancel()

    def cancel(self) -> None:
        """Dismiss the picker without changing reasoning effort."""
        self.post_message(self.Cancelled())


def off_effort_description(spec: ModelSpec) -> str:
    """Return an unambiguous description for ``off`` based on ``spec`` capabilities."""
    if spec.is_fallback:
        return "Provider default (omit parameter)"
    if not spec.supports_reasoning:
        return "Default (parameter omitted)"
    supported = {level.lower() for level in spec.reasoning_efforts}
    if "none" in supported or spec.reasoning_toggle is True:
        return "Disable reasoning"
    return "Provider default (omit parameter)"


def _format_option_label(
    effort: ReasoningEffort,
    *,
    is_active: bool,
    is_default: bool = False,
    off_description: str | None = None,
) -> str:
    marker = "*" if is_active else " "
    desc = (
        off_description
        if effort is ReasoningEffort.off and off_description
        else _EFFORT_DESCRIPTIONS[effort]
    )
    tags: list[str] = []
    if is_default:
        tags.append("default")
    if is_active:
        tags.append("current")
    suffix = f" ({', '.join(tags)})" if tags else ""
    return f"{marker} {effort.value:<7} — {desc}{suffix}"
