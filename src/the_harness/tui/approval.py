from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from textual.containers import Horizontal, VerticalGroup
from textual.widgets import Button, Input, Static

from the_harness.runtime import ApprovalDecision
from the_harness.tui.styles import APPROVAL_PROMPT_CSS
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from the_harness.runtime import ApprovalRequest
    from the_harness.tui.approval_preview import ApprovalPreview


class ApprovalPrompt(VerticalGroup):
    """Inline interactive approval prompt suspending a gated tool call until resolved."""

    DEFAULT_CSS = APPROVAL_PROMPT_CSS

    def __init__(
        self,
        request: ApprovalRequest,
        preview: ApprovalPreview | None = None,
    ) -> None:
        self._request = request
        self._preview = preview
        self._target = extract_tool_target(request.tool_name, request.arguments)
        self._future: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
        classes = "approval-prompt"
        if request.is_sensitive:
            classes = f"{classes} sensitive"
        super().__init__(classes=classes)

    def compose(self) -> ComposeResult:
        """Render request summary, optional preview, feedback input, and action buttons."""
        yield Static(self._format_header(), classes="approval-header", markup=False)
        yield Static(self._request.reason, classes="approval-reason", markup=False)
        if self._preview is not None:
            yield Static(self._preview.label, classes="approval-preview-label", markup=False)
            preview_classes = f"approval-preview preview-{self._preview.kind}"
            yield Static(self._preview.content, classes=preview_classes, markup=False)
        yield Input(
            placeholder="Optional feedback if denying...",
            id="approval-feedback",
            classes="approval-feedback",
        )
        with Horizontal(classes="approval-actions"):
            yield Button("Allow once", variant="success", id="approval-allow-once")
            session_classes = "" if self._request.allow_session_allowed else "hidden"
            yield Button(
                "Allow for session",
                variant="primary",
                id="approval-allow-session",
                disabled=not self._request.allow_session_allowed,
                classes=session_classes,
            )
            yield Button("Deny", variant="error", id="approval-deny")

    def on_mount(self) -> None:
        """Focus the primary allow-once action when the prompt appears."""
        allow_btn = self.query_one("#approval-allow-once", Button)
        allow_btn.focus()
        allow_btn.scroll_visible(animate=False)

    def cancel(self) -> None:
        """Resolve a pending prompt as denied during app shutdown or interruption."""
        self._resolve(ApprovalDecision.deny())

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Resolve the pending approval request from the pressed button."""
        event.stop()
        if event.button.id == "approval-allow-once":
            self._resolve(ApprovalDecision.allow_once())
        elif event.button.id == "approval-allow-session":
            if self._request.allow_session_allowed:
                self._resolve(ApprovalDecision.allow_session())
        elif event.button.id == "approval-deny":
            feedback = self._read_feedback()
            self._resolve(ApprovalDecision.deny(feedback=feedback))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Treat Enter inside the feedback input as Deny with that feedback."""
        event.stop()
        feedback = event.value.strip() or None
        self._resolve(ApprovalDecision.deny(feedback=feedback))

    @property
    def request(self) -> ApprovalRequest:
        """Return the ``ApprovalRequest`` rendered by this prompt."""
        return self._request

    async def wait_for_decision(self) -> ApprovalDecision:
        """Await the user's decision for this approval prompt."""
        return await self._future

    def _read_feedback(self) -> str | None:
        raw = self.query_one("#approval-feedback", Input).value
        return raw if raw.strip() else None

    def _resolve(self, decision: ApprovalDecision) -> None:
        if not self._future.done():
            self._future.set_result(decision)

    def _format_header(self) -> str:
        tags: list[str] = [self._request.risk_tier]
        if self._request.is_sensitive:
            tags.append("sensitive")
        if self._request.is_external:
            tags.append("external")
        target = f" {self._target}" if self._target else ""
        return f"Approval required: {self._request.tool_name}{target}  [{', '.join(tags)}]"
