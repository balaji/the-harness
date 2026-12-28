from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.containers import VerticalGroup
from textual.message import Message
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from the_harness.config import ConfiguredModel, filter_configured_models
from the_harness.runtime import is_model_priced
from the_harness.tui.styles import MODEL_PICKER_CSS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual import events
    from textual.app import ComposeResult

_FILTER_PLACEHOLDER = "Filter models (e.g. google, claude, :free)..."
_HINT_TEXT = "↑/↓ navigate · PgUp/PgDn page · Type to filter · Enter select · Esc cancel"


class ModelPicker(VerticalGroup):
    """Interactive scrollable, live-filterable picker for selecting a model."""

    DEFAULT_CSS: ClassVar[str] = MODEL_PICKER_CSS

    class Selected(Message):
        """Posted when the user confirms a model selection."""

        def __init__(self, target: str) -> None:
            super().__init__()
            self.target = target

    class Cancelled(Message):
        """Posted when the user dismisses the model picker."""

    def __init__(
        self,
        models: Sequence[ConfiguredModel],
        *,
        initial_query: str = "",
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._all_models = tuple(models)
        self._visible_models: list[ConfiguredModel] = []
        self._initial_query = initial_query

    @property
    def visible_models(self) -> tuple[ConfiguredModel, ...]:
        """Return the currently displayed models matching the filter query."""
        return tuple(self._visible_models)

    @property
    def highlighted_model(self) -> ConfiguredModel | None:
        """Return the currently highlighted model, or ``None`` if empty."""
        option_list = self.query_one("#model-picker-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._visible_models)):
            return None
        return self._visible_models[index]

    def compose(self) -> ComposeResult:
        """Compose header, live filter input, scrollable option list, and key hint."""
        yield Static("", id="model-picker-header", classes="model-picker-header", markup=False)
        yield Input(
            value=self._initial_query,
            placeholder=_FILTER_PLACEHOLDER,
            id="model-picker-filter",
        )
        yield OptionList(id="model-picker-list")
        yield Static(_HINT_TEXT, classes="model-picker-hint", markup=False)

    def on_mount(self) -> None:
        """Populate options, keep list unfocusable for typing, and focus the filter input."""
        option_list = self.query_one("#model-picker-list", OptionList)
        option_list.can_focus = False
        self._apply_filter(self._initial_query)
        filter_input = self.query_one("#model-picker-filter", Input)
        filter_input.cursor_position = len(self._initial_query)
        filter_input.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Re-filter options whenever the query input changes."""
        if event.input.id == "model-picker-filter":
            event.stop()
            self._apply_filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Select the highlighted model when Enter is pressed in the filter input."""
        if event.input.id != "model-picker-filter":
            return
        event.stop()
        chosen = self.highlighted_model
        if chosen is not None:
            self.post_message(self.Selected(chosen.qualified_id))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Select a model when clicked in the option list."""
        event.stop()
        if event.option_id is not None:
            self.post_message(self.Selected(str(event.option_id)))

    def on_key(self, event: events.Key) -> None:
        """Forward navigation keys to the option list and handle Escape dismissal."""
        option_list = self.query_one("#model-picker-list", OptionList)
        actions = {
            "up": option_list.action_cursor_up,
            "down": option_list.action_cursor_down,
            "pageup": option_list.action_page_up,
            "pagedown": option_list.action_page_down,
        }
        action = actions.get(event.key)
        if action is not None:
            event.stop()
            event.prevent_default()
            action()
            return
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.cancel()

    def cancel(self) -> None:
        """Dismiss the picker without changing the active model."""
        self.post_message(self.Cancelled())

    def _apply_filter(self, query: str) -> None:
        self._visible_models = filter_configured_models(self._all_models, query)
        header = self.query_one("#model-picker-header", Static)
        option_list = self.query_one("#model-picker-list", OptionList)
        option_list.clear_options()
        total = len(self._all_models)
        count = len(self._visible_models)
        if not self._visible_models:
            header.update(
                f"No models matching '{query.strip()}' (0 / {total}) — "
                "use /model <provider>:<id> for unlisted models"
            )
            return
        header.update(f"Select model ({count} / {total})")
        option_list.add_options(
            [
                Option(_format_option_label(item), id=item.qualified_id)
                for item in self._visible_models
            ]
        )
        option_list.highlighted = 0


def _format_option_label(item: ConfiguredModel) -> str:
    marker = "*" if item.is_active else " "
    meta: list[str] = []
    if item.spec is not None and item.spec.context_window > 0:
        meta.append(f"ctx={item.spec.context_window:,}")
    meta.append("priced" if is_model_priced(item.spec) else "unpriced")
    if item.spec is not None and item.spec.supports_reasoning:
        meta.append("reasoning")
    if item.is_default:
        meta.append("default")
    return f"{marker} {item.display_name} ({', '.join(meta)})"
