from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar, Literal

from textual.containers import Horizontal, Vertical, VerticalGroup
from textual.widgets import Input, Static

from the_harness.runtime import ApprovalDecision
from the_harness.tui.styles import APPROVAL_PROMPT_CSS
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

    from the_harness.runtime import ApprovalRequest
    from the_harness.tui.approval_preview import ApprovalPreview

OptionKey = Literal["allow_once", "allow_session", "deny", "feedback"]

FEEDBACK_PLACEHOLDER = "Tell the model what to do differently..."
OPTION_ROWS: tuple[tuple[OptionKey, str, str], ...] = (
    ("allow_once", "approval-allow-once", "Allow once"),
    ("allow_session", "approval-allow-session", "Allow for session"),
    ("deny", "approval-deny", "Deny"),
)
OPTION_ID_TO_KEY: dict[str, OptionKey] = {widget_id: key for key, widget_id, _ in OPTION_ROWS}
SELECTED_PREFIX = ">"
UNSELECTED_PREFIX = " "


class ApprovalPrompt(VerticalGroup):
    """Inline interactive approval prompt suspending a gated tool call until resolved."""

    DEFAULT_CSS = APPROVAL_PROMPT_CSS
    can_focus: ClassVar[bool] = True

    def __init__(
        self,
        request: ApprovalRequest,
        preview: ApprovalPreview | None = None,
    ) -> None:
        self._request = request
        self._preview = preview
        self._target = extract_tool_target(request.tool_name, request.arguments)
        self._future: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
        self._options = self._build_visible_options()
        self._selected_index = 0
        classes = "approval-prompt"
        if request.is_sensitive:
            classes = f"{classes} sensitive"
        super().__init__(classes=classes)

    def compose(self) -> ComposeResult:
        """Render request summary, optional preview, and 4-row radio-style options."""
        yield Static(self._format_header(), classes="approval-header", markup=False)
        yield Static(self._request.reason, classes="approval-reason", markup=False)
        if self._preview is not None:
            yield Static(self._preview.label, classes="approval-preview-label", markup=False)
            preview_classes = f"approval-preview preview-{self._preview.kind}"
            yield Static(self._preview.content, classes=preview_classes, markup=False)
        with Vertical(classes="approval-options"):
            visible_num = 1
            for key, widget_id, label in OPTION_ROWS:
                if key == "allow_session" and not self._request.allow_session_allowed:
                    yield Static(
                        label,
                        id=widget_id,
                        classes="approval-option hidden",
                        markup=False,
                    )
                    continue
                yield Static(
                    self._format_option_label(key, visible_num, label),
                    id=widget_id,
                    classes="approval-option",
                    markup=False,
                )
                visible_num += 1
            with Horizontal(id="approval-feedback-row", classes="approval-option"):
                yield Static(
                    self._format_feedback_prefix(visible_num),
                    id="approval-feedback-prefix",
                    classes="approval-feedback-prefix",
                    markup=False,
                )
                yield Input(
                    placeholder=FEEDBACK_PLACEHOLDER,
                    id="approval-feedback",
                    classes="approval-feedback",
                )
        hint = f"↑/↓ navigate · Enter select · 1-{len(self._options)} jump · Esc deny"
        yield Static(hint, classes="approval-hint", markup=False)

    def on_mount(self) -> None:
        """Select and focus the first option when the prompt appears."""
        self._sync_selection(focus_target=True)
        self.scroll_visible(animate=False)

    def on_key(self, event: events.Key) -> None:
        """Handle arrow keys, number shortcuts, and Enter across the radio options."""
        key = event.key
        feedback_focused = self.query_one("#approval-feedback", Input).has_focus
        if key == "up" or (key == "k" and not feedback_focused):
            event.stop()
            event.prevent_default()
            self._move_selection(-1)
        elif key == "down" or (key == "j" and not feedback_focused):
            event.stop()
            event.prevent_default()
            self._move_selection(1)
        elif key == "enter" and not feedback_focused:
            event.stop()
            event.prevent_default()
            self._activate_option(self._options[self._selected_index])
        elif key.isdigit() and not feedback_focused:
            index = int(key) - 1
            if 0 <= index < len(self._options):
                event.stop()
                event.prevent_default()
                self._selected_index = index
                self._sync_selection(focus_target=True)
                self._activate_option(self._options[index])

    def on_click(self, event: events.Click) -> None:
        """Select and activate a clicked option row."""
        widget = event.widget
        if widget is None:
            return
        if widget.id in OPTION_ID_TO_KEY:
            opt_key = OPTION_ID_TO_KEY[widget.id]
            if opt_key not in self._options:
                return
            event.stop()
            self._selected_index = self._options.index(opt_key)
            self._sync_selection(focus_target=False)
            self._activate_option(opt_key)
        elif widget.id in {
            "approval-feedback-row",
            "approval-feedback-prefix",
            "approval-feedback",
        }:
            event.stop()
            self._selected_index = self._options.index("feedback")
            self._sync_selection(focus_target=True)

    def on_input_focus(self, event: events.Focus) -> None:
        """Highlight the feedback row whenever its input gains focus."""
        if event.sender.id == "approval-feedback":
            self._selected_index = self._options.index("feedback")
            self._sync_selection(focus_target=False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Treat Enter inside the feedback input as Deny with that feedback."""
        event.stop()
        feedback = event.value.strip() or None
        self._resolve(ApprovalDecision.deny(feedback=feedback))

    def cancel(self) -> None:
        """Resolve a pending prompt as denied during app shutdown or interruption."""
        self._resolve(ApprovalDecision.deny())

    @property
    def request(self) -> ApprovalRequest:
        """Return the ``ApprovalRequest`` rendered by this prompt."""
        return self._request

    @property
    def selected_option(self) -> OptionKey:
        """Return the currently highlighted option key."""
        return self._options[self._selected_index]

    async def wait_for_decision(self) -> ApprovalDecision:
        """Await the user's decision for this approval prompt."""
        return await self._future

    def _build_visible_options(self) -> tuple[OptionKey, ...]:
        if self._request.allow_session_allowed:
            return ("allow_once", "allow_session", "deny", "feedback")
        return ("allow_once", "deny", "feedback")

    def _move_selection(self, delta: int) -> None:
        self._selected_index = (self._selected_index + delta) % len(self._options)
        self._sync_selection(focus_target=True)

    def _sync_selection(self, *, focus_target: bool) -> None:
        active = self._options[self._selected_index]
        visible_num = 1
        for key, widget_id, label in OPTION_ROWS:
            if key == "allow_session" and not self._request.allow_session_allowed:
                continue
            row = self.query_one(f"#{widget_id}", Static)
            row.update(self._format_option_label(key, visible_num, label))
            row.set_class(key == active, "selected")
            visible_num += 1
        feedback_row = self.query_one("#approval-feedback-row", Horizontal)
        prefix = self.query_one("#approval-feedback-prefix", Static)
        prefix.update(self._format_feedback_prefix(visible_num))
        feedback_row.set_class(active == "feedback", "selected")
        if focus_target:
            if active == "feedback":
                self.query_one("#approval-feedback", Input).focus()
            else:
                self.focus()

    def _activate_option(self, key: OptionKey) -> None:
        if key == "allow_once":
            self._resolve(ApprovalDecision.allow_once())
        elif key == "allow_session":
            if self._request.allow_session_allowed:
                self._resolve(ApprovalDecision.allow_session())
        elif key == "deny":
            feedback = self.query_one("#approval-feedback", Input).value.strip() or None
            self._resolve(ApprovalDecision.deny(feedback=feedback))
        elif key == "feedback":
            self.query_one("#approval-feedback", Input).focus()

    def _resolve(self, decision: ApprovalDecision) -> None:
        if not self._future.done():
            self._future.set_result(decision)

    def _format_option_label(self, key: OptionKey, number: int, label: str) -> str:
        prefix = (
            SELECTED_PREFIX if self._options[self._selected_index] == key else UNSELECTED_PREFIX
        )
        return f"{prefix} {number}. {label}"

    def _format_feedback_prefix(self, number: int) -> str:
        is_selected = self._options[self._selected_index] == "feedback"
        prefix = SELECTED_PREFIX if is_selected else UNSELECTED_PREFIX
        return f"{prefix} {number}. "

    def _format_header(self) -> str:
        tags: list[str] = [self._request.risk_tier]
        if self._request.is_sensitive:
            tags.append("sensitive")
        if self._request.is_sandbox_escalation:
            tags.append("sandbox escalation")
        if self._request.is_external:
            tags.append("external")
        target = f" {self._target}" if self._target else ""
        return f"Approval required: {self._request.tool_name}{target}  [{', '.join(tags)}]"
