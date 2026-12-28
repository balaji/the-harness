from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack, aclosing
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding

from the_harness.config import ConfigError
from the_harness.logging import suppress_stderr_logging
from the_harness.runtime import (
    AgentEvent,
    ApprovalDecision,
    ApprovalRequired,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
    next_permission_mode,
)
from the_harness.skills.loader import identified_claude_skills
from the_harness.tui.approval import ApprovalPrompt
from the_harness.tui.approval_preview import build_approval_preview
from the_harness.tui.autocomplete import build_slash_commands
from the_harness.tui.commands import execute_slash_command, parse_builtin_command
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.model_picker import ModelPicker
from the_harness.tui.session_diff import (
    SessionDiffView,
    collect_session_diff,
    extract_created_write_path,
    format_session_diff_notice,
)
from the_harness.tui.status import StatusBar, StatusSnapshot, resolve_context_window
from the_harness.tui.styles import APP_CSS
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import (
    INTERRUPTED_NOTICE,
    TRUNCATED_NOTICE,
    AssistantMessage,
    TranscriptNotice,
    TranscriptView,
    UserMessage,
    format_turn_error,
)
from the_harness.utils.git import detect_git_branch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual.binding import BindingType
    from textual.timer import Timer
    from textual.worker import Worker

    from the_harness.config import ConfiguredModel
    from the_harness.harness import Harness
    from the_harness.runtime import ApprovalCallback, ApprovalRequest
    from the_harness.session import Session

EXIT_CONFIRM_WINDOW_SECONDS = 1.5
EXIT_HINT_MESSAGE = "Press Ctrl+C again to exit"
CANCELLED_TOOL_RESULT = "Cancelled by user"


class HarnessTuiApp(App[None]):
    """Interactive multi-turn Textual UI backed by ``Harness`` and ``Session``."""

    CSS: ClassVar[str] = APP_CSS
    TITLE = "the-harness"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("shift+tab", "cycle_permission_mode", "Cycle mode", priority=True),
        Binding("ctrl+t", "cycle_reasoning_effort", "Cycle reasoning", priority=True),
        Binding("escape", "cancel_active", "Cancel", show=False, priority=True),
        Binding("ctrl+c", "handle_ctrl_c", "Interrupt / Exit", show=False, priority=True),
    ]

    def __init__(
        self,
        harness: Harness,
        *,
        session: Session | None = None,
        include_user_global: bool = True,
        git_branch_detector: Callable[[Path], str | None] = detect_git_branch,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self._harness = harness
        self._session = session
        self._include_user_global = include_user_global
        self._git_branch_detector = git_branch_detector
        self._clock = clock
        self._active_assistant: AssistantMessage | None = None
        self._tool_cards: dict[str, ToolCard] = {}
        self._pending_tool_args: dict[str, str] = {}
        self._session_created_files: dict[Path, None] = {}
        self._approval_lock = asyncio.Lock()
        self._active_approval: ApprovalPrompt | None = None
        self._active_model_picker: ModelPicker | None = None
        self._previous_approval_callback: ApprovalCallback | None = None
        self._turn_worker: Worker[None] | None = None
        self._last_ctrl_c_at: float | None = None
        self._exit_hint_timer: Timer | None = None
        self._last_listed_models: tuple[ConfiguredModel, ...] | None = None
        self._logging_stack = ExitStack()
        self._initial_snapshot = self._build_initial_snapshot()

    def compose(self) -> ComposeResult:
        """Compose the transcript, sticky prompt composer, and live status bar."""
        yield TranscriptView(id="transcript")
        yield PromptComposer(id="composer")
        yield StatusBar(self._initial_snapshot, id="status-bar")

    async def on_mount(self) -> None:
        """Suppress stderr logs, wire approvals, initialize session, and detect git branch."""
        self._logging_stack.enter_context(suppress_stderr_logging())
        policy = self._harness.permission_policy
        self._previous_approval_callback = policy.approval_callback
        policy.approval_callback = self._request_approval
        self.query_one("#composer", PromptComposer).focus_input()
        if self._session is None:
            self._session = await asyncio.to_thread(self._create_session)
        skills = await asyncio.to_thread(
            identified_claude_skills,
            workspace_root=self._harness.workspace_root,
        )
        self.query_one("#composer", PromptComposer).set_slash_commands(build_slash_commands(skills))
        self._refresh_git_branch()

    def on_unmount(self) -> None:
        """Restore stderr logging and any previous approval callback on exit."""
        self._stop_exit_hint_timer()
        if self._active_approval is not None:
            self._active_approval.cancel()
        self._harness.permission_policy.approval_callback = self._previous_approval_callback
        self._logging_stack.close()

    def action_cancel_active(self) -> None:
        """Deny an open approval prompt, dismiss model picker/autocomplete, or cancel turn."""
        if self._active_approval is not None:
            self._reset_exit_prompt()
            self._active_approval.cancel()
            return
        if self._active_model_picker is not None:
            self._reset_exit_prompt()
            self._active_model_picker.cancel()
            return
        composer = self.query_one("#composer", PromptComposer)
        if composer.is_autocomplete_visible:
            composer.hide_autocomplete()
            return
        if self._cancel_active_turn():
            self._reset_exit_prompt()

    def action_handle_ctrl_c(self) -> None:
        """Deny approval, dismiss model picker, cancel turn, or confirm exit on double Ctrl+C."""
        if self._active_approval is not None:
            self._reset_exit_prompt()
            self._active_approval.cancel()
            return
        if self._active_model_picker is not None:
            self._reset_exit_prompt()
            self._active_model_picker.cancel()
            return
        if self._cancel_active_turn():
            self._reset_exit_prompt()
            return
        now = self._clock()
        if (
            self._last_ctrl_c_at is not None
            and (now - self._last_ctrl_c_at) <= EXIT_CONFIRM_WINDOW_SECONDS
        ):
            self._reset_exit_prompt()
            self.exit()
            return
        self._arm_exit_prompt(now)

    def action_cycle_permission_mode(self) -> None:
        """Cycle ``PermissionPolicy.mode`` across all four modes unless approving."""
        if self._active_approval is not None or self._active_model_picker is not None:
            return
        policy = self._harness.permission_policy
        new_mode = next_permission_mode(policy.mode)
        policy.mode = new_mode
        self.query_one("#status-bar", StatusBar).update_fields(permission_mode=new_mode)

    def action_cycle_reasoning_effort(self) -> None:
        """Cycle reasoning effort across ``off``, ``low``, ``medium``, and ``high``."""
        if self._active_approval is not None or self._active_model_picker is not None:
            return
        effort = self._harness.cycle_reasoning_effort()
        self.query_one("#status-bar", StatusBar).update_fields(reasoning_effort=effort)

    def on_prompt_input_scroll_requested(self, message: PromptInput.ScrollRequested) -> None:
        """Forward PageUp/PageDown from an unscrollable composer to the transcript."""
        transcript = self.query_one("#transcript", TranscriptView)
        if message.direction == "up":
            transcript.action_page_up()
        else:
            transcript.action_page_down()

    async def on_prompt_composer_submitted(self, message: PromptComposer.Submitted) -> None:
        """Route submitted input to built-in commands or a streaming agent turn."""
        text = message.text.strip()
        if not text:
            return
        parsed = parse_builtin_command(text)
        if parsed is not None and parsed[0] == "exit":
            self.exit()
            return
        composer = self.query_one("#composer", PromptComposer)
        if composer.is_busy:
            return
        self._reset_exit_prompt()
        if parsed is not None:
            command, args = parsed
            if command == "clear":
                self._run_clear()
            elif command == "diff":
                self._run_diff()
            else:
                await self._apply_builtin_command(command, args)
            return
        self._turn_worker = self._run_turn(text)

    @property
    def session(self) -> Session | None:
        """Return the active conversation session, once initialized."""
        return self._session

    @property
    def session_created_files(self) -> tuple[Path, ...]:
        """Return paths created by successful ``Write`` calls in the current session."""
        return tuple(self._session_created_files)

    @property
    def status_snapshot(self) -> StatusSnapshot:
        """Return the current snapshot displayed in the status bar."""
        return self.query_one("#status-bar", StatusBar).snapshot

    async def on_model_picker_selected(self, event: ModelPicker.Selected) -> None:
        """Apply the model selected from the interactive picker and refocus composer."""
        event.stop()
        await self._close_model_picker()
        await self._apply_builtin_command("model", event.target)

    async def on_model_picker_cancelled(self, event: ModelPicker.Cancelled) -> None:
        """Dismiss the interactive model picker and return focus to the composer."""
        event.stop()
        await self._close_model_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    def _build_initial_snapshot(self) -> StatusSnapshot:
        config = self._harness.config
        return StatusSnapshot(
            model=config.model,
            provider=config.provider,
            workspace_root=self._harness.workspace_root,
            permission_mode=self._harness.permission_policy.mode,
            context_window=resolve_context_window(config),
            reasoning_effort=self._harness.reasoning_effort,
        )

    def _create_session(self) -> Session:
        return self._harness.create_session(include_user_global=self._include_user_global)

    async def _apply_builtin_command(self, command: str, args: str) -> None:
        result = execute_slash_command(
            command,
            args,
            harness=self._harness,
            session=self._session,
            listed_models=self._last_listed_models,
        )
        if command == "model":
            self._last_listed_models = result.displayed_models
        if result.open_model_picker and result.displayed_models is not None:
            await self._open_model_picker(result.displayed_models, result.picker_query)
            return
        if result.status_updates:
            self.query_one("#status-bar", StatusBar).update_fields(**result.status_updates)
        if result.notice is not None:
            transcript = self.query_one("#transcript", TranscriptView)
            await transcript.mount(TranscriptNotice(result.notice, classes=result.notice_class))
            transcript.follow_if_enabled(force=True)
        self.query_one("#composer", PromptComposer).focus_input()

    async def _open_model_picker(
        self,
        models: tuple[ConfiguredModel, ...],
        query: str,
    ) -> None:
        await self._close_model_picker()
        picker = ModelPicker(models, initial_query=query, id="model-picker")
        self._active_model_picker = picker
        composer = self.query_one("#composer", PromptComposer)
        await self.mount(picker, before=composer)

    async def _close_model_picker(self) -> None:
        if self._active_model_picker is not None:
            picker = self._active_model_picker
            self._active_model_picker = None
            if picker.is_mounted:
                await picker.remove()

    async def _request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        async with self._approval_lock:
            transcript = self.query_one("#transcript", TranscriptView)
            preview = await asyncio.to_thread(
                build_approval_preview,
                request,
                self._harness.workspace_root,
            )
            prompt = ApprovalPrompt(request, preview=preview)
            self._active_approval = prompt
            await transcript.mount(prompt)
            transcript.follow_if_enabled(force=True)
            try:
                decision = await prompt.wait_for_decision()
            finally:
                self._active_approval = None
                if prompt.is_mounted:
                    await prompt.remove()
            if decision.action in {"allow_once", "allow_session"}:
                card = self._tool_cards.get(request.tool_call_id)
                if card is not None:
                    card.set_running()
            return decision

    @work(exclusive=True, group="git")
    async def _refresh_git_branch(self) -> None:
        branch = await asyncio.to_thread(self._git_branch_detector, self._harness.workspace_root)
        self.query_one("#status-bar", StatusBar).update_fields(git_branch=branch)

    @work(exclusive=True, group="turn")
    async def _run_clear(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        status_bar = self.query_one("#status-bar", StatusBar)
        await self._finalize_active_assistant()
        self._tool_cards.clear()
        self._pending_tool_args.clear()
        self._session_created_files.clear()
        await transcript.clear_entries()
        self._session = await asyncio.to_thread(self._create_session)
        status_bar.update_fields(context_tokens=0, estimated_cost=None)
        self._refresh_git_branch()
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_diff(self) -> None:
        created_files = tuple(self._session_created_files)
        report = await asyncio.to_thread(
            collect_session_diff,
            self._harness.workspace_root,
            created_files,
        )
        if not self.is_mounted:
            return
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        notice = format_session_diff_notice(report)
        if notice is not None:
            await transcript.mount(TranscriptNotice(notice[0], classes=notice[1]))
        if report.has_changes:
            await transcript.mount(SessionDiffView(report))
        transcript.follow_if_enabled(force=True)
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_turn(self, prompt: str) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        transcript.focus()
        try:
            if self._session is None:
                self._session = await asyncio.to_thread(self._create_session)
            await transcript.mount(UserMessage(prompt))
            transcript.follow_if_enabled(force=True)
            self._session.add_user_message(prompt)
            async with aclosing(self._harness.stream(self._session)) as events:
                async for event in events:
                    await self._handle_event(event)
        except asyncio.CancelledError:
            if self.is_mounted:
                await self._handle_turn_cancelled(transcript)
            raise
        except ConfigError as exc:
            await self._finalize_active_assistant()
            await transcript.mount(TranscriptNotice(f"[error] {exc}", classes="notice-error"))
            transcript.follow_if_enabled()
        finally:
            self._turn_worker = None
            if self.is_mounted:
                await self._finalize_active_assistant()
                composer.set_busy(busy=False)
                self._refresh_git_branch()

    async def _handle_event(self, event: AgentEvent) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        if isinstance(event, (TurnStart, TurnComplete)):
            await self._handle_turn_boundary(transcript, event)
        elif isinstance(event, (ReasoningDelta, TextDelta)):
            await self._handle_assistant_delta(transcript, event)
        elif isinstance(event, ToolCallStart):
            await self._handle_tool_start(transcript, event)
        elif isinstance(event, ToolOutputDelta):
            self._handle_tool_output(transcript, event)
        elif isinstance(event, ApprovalRequired):
            self._handle_approval_required(transcript, event)
        elif isinstance(event, ToolCallResult):
            await self._handle_tool_result(transcript, event)
        elif isinstance(event, TurnError):
            await self._mount_error_notice(transcript, event)
        elif isinstance(event, TurnUsage):
            self._update_usage(event)

    async def _handle_turn_boundary(
        self,
        transcript: TranscriptView,
        event: TurnStart | TurnComplete,
    ) -> None:
        await self._finalize_active_assistant()
        if isinstance(event, TurnComplete) and event.truncated:
            await transcript.mount(TranscriptNotice(TRUNCATED_NOTICE, classes="notice-warning"))
            transcript.follow_if_enabled()

    async def _handle_assistant_delta(
        self,
        transcript: TranscriptView,
        event: ReasoningDelta | TextDelta,
    ) -> None:
        assistant = await self._ensure_active_assistant(transcript)
        if isinstance(event, ReasoningDelta):
            await assistant.append_reasoning(event.delta)
        else:
            await assistant.append_text(event.delta)
        transcript.follow_if_enabled()

    async def _handle_tool_start(
        self,
        transcript: TranscriptView,
        event: ToolCallStart,
    ) -> None:
        await self._finalize_active_assistant()
        if event.name == "Write":
            self._pending_tool_args[event.tool_call_id] = event.arguments
        card = ToolCard(event)
        self._tool_cards[event.tool_call_id] = card
        await transcript.mount(card)
        transcript.follow_if_enabled()

    def _handle_tool_output(
        self,
        transcript: TranscriptView,
        event: ToolOutputDelta,
    ) -> None:
        card = self._tool_cards.get(event.tool_call_id)
        if card is None:
            return
        card.append_output(event.chunk)
        transcript.follow_if_enabled()

    def _handle_approval_required(
        self,
        transcript: TranscriptView,
        event: ApprovalRequired,
    ) -> None:
        card = self._tool_cards.get(event.tool_call_id)
        if card is not None:
            card.set_awaiting_approval(event.reason)
            transcript.follow_if_enabled()

    async def _handle_tool_result(
        self,
        transcript: TranscriptView,
        event: ToolCallResult,
    ) -> None:
        await self._finalize_active_assistant()
        raw_args = self._pending_tool_args.pop(event.tool_call_id, "")
        if event.status == "success":
            created_path = extract_created_write_path(
                event.name,
                event.result,
                raw_args,
                self._harness.workspace_root,
            )
            if created_path is not None:
                self._session_created_files[created_path] = None
        card = self._tool_cards.pop(event.tool_call_id, None)
        if card is None:
            fallback_start = ToolCallStart(
                turn=event.turn,
                tool_call_id=event.tool_call_id,
                name=event.name,
                arguments="",
            )
            card = ToolCard(fallback_start)
            await transcript.mount(card)
        card.complete(event)
        transcript.follow_if_enabled()

    async def _mount_error_notice(
        self,
        transcript: TranscriptView,
        event: TurnError,
    ) -> None:
        await self._finalize_active_assistant()
        await transcript.mount(TranscriptNotice(format_turn_error(event), classes="notice-error"))
        transcript.follow_if_enabled()

    def _update_usage(self, event: TurnUsage) -> None:
        cumulative_cost = (
            event.cumulative.estimated_cost
            if event.cumulative is not None
            else (self._session.usage.estimated_cost if self._session is not None else None)
        )
        self.query_one("#status-bar", StatusBar).update_fields(
            context_tokens=event.usage.input_tokens,
            estimated_cost=cumulative_cost,
        )

    async def _ensure_active_assistant(self, transcript: TranscriptView) -> AssistantMessage:
        if self._active_assistant is None:
            self._active_assistant = AssistantMessage()
            await transcript.mount(self._active_assistant)
        return self._active_assistant

    async def _finalize_active_assistant(self) -> None:
        if self._active_assistant is None:
            return
        assistant = self._active_assistant
        self._active_assistant = None
        await assistant.finalize()
        self.query_one("#transcript", TranscriptView).follow_if_enabled()

    async def _handle_turn_cancelled(self, transcript: TranscriptView) -> None:
        await self._finalize_active_assistant()
        for tool_call_id, card in list(self._tool_cards.items()):
            card.complete(
                ToolCallResult(
                    turn=0,
                    tool_call_id=tool_call_id,
                    name=card.tool_name,
                    result=CANCELLED_TOOL_RESULT,
                    is_error=True,
                    status="denied",
                )
            )
        self._tool_cards.clear()
        self._pending_tool_args.clear()
        await transcript.mount(TranscriptNotice(INTERRUPTED_NOTICE, classes="notice-warning"))
        transcript.follow_if_enabled()

    def _cancel_active_turn(self) -> bool:
        if self._turn_worker is None or self._turn_worker.is_finished:
            return False
        self._turn_worker.cancel()
        return True

    def _arm_exit_prompt(self, now: float) -> None:
        self._last_ctrl_c_at = now
        self._stop_exit_hint_timer()
        self.query_one("#composer", PromptComposer).show_hint(EXIT_HINT_MESSAGE)
        self._exit_hint_timer = self.set_timer(
            EXIT_CONFIRM_WINDOW_SECONDS,
            self._reset_exit_prompt,
        )

    def _reset_exit_prompt(self) -> None:
        self._last_ctrl_c_at = None
        self._stop_exit_hint_timer()
        if self.is_mounted:
            self.query_one("#composer", PromptComposer).clear_hint()

    def _stop_exit_hint_timer(self) -> None:
        if self._exit_hint_timer is None:
            return
        self._exit_hint_timer.stop()
        self._exit_hint_timer = None
