from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from the_harness.tui.approval import ApprovalPrompt
from the_harness.tui.approval_preview import build_approval_preview
from the_harness.tui.continuation import ContinuationPrompt, ContinuationReason
from the_harness.tui.cost_dialog import CostDialog
from the_harness.tui.diff_dialog import DiffDialog
from the_harness.tui.help import HelpDialog
from the_harness.tui.model_picker import ModelPicker
from the_harness.tui.reasoning_picker import ReasoningPicker
from the_harness.tui.rewind_picker import RewindPicker
from the_harness.tui.session_picker import SessionPicker
from the_harness.tui.user_input import UserInputPrompt

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from rich.text import Text
    from textual.widget import Widget

    from the_harness.config import ConfiguredModel
    from the_harness.runtime import (
        ApprovalDecision,
        ApprovalRequest,
        ReasoningEffort,
        UserInputRequest,
        UserInputResponse,
        UserTurnEntry,
    )
    from the_harness.session import SessionSummary
    from the_harness.tui.info_dialog import InfoDialog
    from the_harness.tui.session_diff import SessionDiffReport
    from the_harness.tui.widgets import TranscriptView


class OverlayController:
    """Manages interactive approval prompt and picker overlays."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        workspace_root: Path,
        get_transcript: Callable[[], TranscriptView],
        mount_before_composer: Callable[[Widget], Awaitable[None]],
        mount_full_screen: Callable[[Widget], Awaitable[None]],
        on_tool_approved: Callable[[str], None],
        refocus_composer: Callable[[], None] = lambda: None,
        on_overlay_change: Callable[[], None] = lambda: None,
    ) -> None:
        self._workspace_root = workspace_root
        self._get_transcript = get_transcript
        self._mount_before_composer = mount_before_composer
        self._mount_full_screen = mount_full_screen
        self._on_tool_approved = on_tool_approved
        self._refocus_composer = refocus_composer
        self._on_overlay_change = on_overlay_change
        self._approval_lock = asyncio.Lock()
        self._user_input_lock = asyncio.Lock()
        self._active_approval: ApprovalPrompt | None = None
        self._active_user_input: UserInputPrompt | None = None
        self._active_continuation: ContinuationPrompt | None = None
        self._active_model_picker: ModelPicker | None = None
        self._active_reasoning_picker: ReasoningPicker | None = None
        self._active_session_picker: SessionPicker | None = None
        self._active_rewind_picker: RewindPicker | None = None
        self._active_info_dialog: InfoDialog | None = None

    @property
    def has_active(self) -> bool:
        """Return whether an approval prompt, continuation prompt, or picker overlay is open."""
        return (
            self._active_approval is not None
            or self._active_user_input is not None
            or self._active_continuation is not None
            or self._active_model_picker is not None
            or self._active_reasoning_picker is not None
            or self._active_session_picker is not None
            or self._active_rewind_picker is not None
            or self._active_info_dialog is not None
        )

    def cancel_approval(self) -> None:
        """Deny the active approval prompt or cancel active user-input/continuation prompts."""
        if self._active_approval is not None:
            self._active_approval.cancel()
        if self._active_user_input is not None:
            self._active_user_input.cancel()
        if self._active_continuation is not None:
            self._active_continuation.cancel()

    def cancel_active(self) -> bool:
        """Deny an open approval/input/continuation prompt or dismiss any active picker overlay."""
        for overlay in (
            self._active_approval,
            self._active_user_input,
            self._active_continuation,
            self._active_model_picker,
            self._active_reasoning_picker,
            self._active_session_picker,
            self._active_rewind_picker,
            self._active_info_dialog,
        ):
            if overlay is not None:
                overlay.cancel()
                return True
        return False

    async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Mount an inline approval prompt serially and return the user's decision."""
        async with self._approval_lock:
            transcript = self._get_transcript()
            preview = await asyncio.to_thread(
                build_approval_preview,
                request,
                self._workspace_root,
            )
            prompt = ApprovalPrompt(request, preview=preview)
            self._active_approval = prompt
            self._on_overlay_change()
            await transcript.mount(prompt)
            transcript.follow_if_enabled(force=True)
            try:
                decision = await prompt.wait_for_decision()
            finally:
                self._active_approval = None
                if prompt.is_mounted:
                    await prompt.remove()
                self._on_overlay_change()
                self._refocus_composer()
            if decision.action in {"allow_once", "allow_session"}:
                self._on_tool_approved(request.tool_call_id)
            return decision

    async def request_user_input(self, request: UserInputRequest) -> UserInputResponse:
        """Mount an inline user-input prompt serially and return the user's answers."""
        async with self._user_input_lock:
            transcript = self._get_transcript()
            prompt = UserInputPrompt(request)
            self._active_user_input = prompt
            self._on_overlay_change()
            await transcript.mount(prompt)
            transcript.follow_if_enabled(force=True)
            try:
                response = await prompt.wait_for_response()
            finally:
                self._active_user_input = None
                if prompt.is_mounted:
                    await prompt.remove()
                self._on_overlay_change()
                self._refocus_composer()
            if request.tool_call_id is not None:
                self._on_tool_approved(request.tool_call_id)
            return response

    async def request_continuation(
        self,
        reason: ContinuationReason,
        *,
        max_turns: int | None = None,
    ) -> bool:
        """Mount an inline continuation prompt in the transcript and return the user's choice."""
        transcript = self._get_transcript()
        prompt = ContinuationPrompt(reason, max_turns=max_turns)
        self._active_continuation = prompt
        self._on_overlay_change()
        await transcript.mount(prompt)
        transcript.follow_if_enabled(force=True)
        try:
            return await prompt.wait_for_decision()
        finally:
            self._active_continuation = None
            if prompt.is_mounted:
                await prompt.remove()
            self._on_overlay_change()
            self._refocus_composer()

    async def open_model_picker(
        self,
        models: tuple[ConfiguredModel, ...],
        query: str,
    ) -> None:
        """Replace any open picker with a new model picker mounted above the composer."""
        await self._close_dismissible_overlays()
        picker = ModelPicker(models, initial_query=query, id="model-picker")
        self._active_model_picker = picker
        self._on_overlay_change()
        await self._mount_before_composer(picker)

    async def close_model_picker(self) -> None:
        """Remove the active model picker if one is mounted."""
        if self._active_model_picker is not None:
            picker = self._active_model_picker
            self._active_model_picker = None
            if picker.is_mounted:
                await picker.remove()
            self._on_overlay_change()

    async def open_reasoning_picker(  # noqa: PLR0913
        self,
        current: ReasoningEffort | None,
        *,
        options: Sequence[ReasoningEffort] | None = None,
        supports_reasoning: bool | None = None,
        default_effort: ReasoningEffort | None = None,
        off_description: str | None = None,
        model_label: str | None = None,
        header_note: str | None = None,
    ) -> None:
        """Replace any open picker with a new effort picker mounted above the composer."""
        await self._close_dismissible_overlays()
        picker = (
            ReasoningPicker(
                current,
                options=options,
                supports_reasoning=supports_reasoning,
                default_effort=default_effort,
                off_description=off_description,
                model_label=model_label,
                header_note=header_note,
                id="reasoning-picker",
            )
            if options is not None
            else ReasoningPicker(
                current,
                supports_reasoning=supports_reasoning,
                default_effort=default_effort,
                off_description=off_description,
                model_label=model_label,
                header_note=header_note,
                id="reasoning-picker",
            )
        )
        self._active_reasoning_picker = picker
        self._on_overlay_change()
        await self._mount_before_composer(picker)

    async def close_reasoning_picker(self) -> None:
        """Remove the active reasoning picker if one is mounted."""
        if self._active_reasoning_picker is not None:
            picker = self._active_reasoning_picker
            self._active_reasoning_picker = None
            if picker.is_mounted:
                await picker.remove()
            self._on_overlay_change()

    async def open_session_picker(
        self,
        summaries: Sequence[SessionSummary],
        *,
        current_session_id: str | None = None,
    ) -> None:
        """Replace any open picker with a session picker mounted above the composer."""
        await self._close_dismissible_overlays()
        picker = SessionPicker(
            summaries,
            current_session_id=current_session_id,
            id="session-picker",
        )
        self._active_session_picker = picker
        self._on_overlay_change()
        await self._mount_before_composer(picker)

    async def close_session_picker(self) -> None:
        """Remove the active session picker if one is mounted."""
        if self._active_session_picker is not None:
            picker = self._active_session_picker
            self._active_session_picker = None
            if picker.is_mounted:
                await picker.remove()
            self._on_overlay_change()

    async def open_rewind_picker(
        self,
        turns: Sequence[UserTurnEntry],
        *,
        checkpoints_after_map: Mapping[int, int] | None = None,
        rollback_files: bool = False,
    ) -> None:
        """Replace any open picker with a rewind turn picker mounted above the composer."""
        await self._close_dismissible_overlays()
        picker = RewindPicker(
            turns,
            checkpoints_after_map=checkpoints_after_map,
            rollback_files=rollback_files,
            id="rewind-picker",
        )
        self._active_rewind_picker = picker
        self._on_overlay_change()
        await self._mount_before_composer(picker)

    async def close_rewind_picker(self) -> None:
        """Remove the active rewind picker if one is mounted."""
        if self._active_rewind_picker is not None:
            picker = self._active_rewind_picker
            self._active_rewind_picker = None
            if picker.is_mounted:
                await picker.remove()
            self._on_overlay_change()

    async def open_cost_dialog(self, report: str) -> None:
        """Replace any open overlay with a dismissible cost summary dialog."""
        await self._close_dismissible_overlays()
        dialog = CostDialog(report, id="cost-dialog")
        self._active_info_dialog = dialog
        self._on_overlay_change()
        await self._mount_before_composer(dialog)

    async def open_diff_dialog(self, report: SessionDiffReport) -> None:
        """Replace any open overlay with a full-screen dismissible diff dialog."""
        await self._close_dismissible_overlays()
        dialog = DiffDialog(report, id="diff-dialog")
        self._active_info_dialog = dialog
        self._on_overlay_change()
        await self._mount_full_screen(dialog)

    async def open_help_dialog(self, content: str | Text) -> None:
        """Replace any open overlay with a scrollable, dismissible help dialog."""
        await self._close_dismissible_overlays()
        dialog = HelpDialog(content, id="help-dialog")
        self._active_info_dialog = dialog
        self._on_overlay_change()
        await self._mount_before_composer(dialog)

    async def close_info_dialog(self) -> None:
        """Remove the active info dialog (cost, diff, or help) if one is mounted."""
        if self._active_info_dialog is not None:
            dialog = self._active_info_dialog
            self._active_info_dialog = None
            if dialog.is_mounted:
                await dialog.remove()
            self._on_overlay_change()

    async def _close_dismissible_overlays(self) -> None:
        await self.close_model_picker()
        await self.close_reasoning_picker()
        await self.close_session_picker()
        await self.close_rewind_picker()
        await self.close_info_dialog()
