from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from the_harness.runtime import (
    AgentEvent,
    ApprovalRequired,
    CompactionComplete,
    CompactionFailed,
    CompactionStart,
    ReasoningDelta,
    SubagentStatus,
    TextDelta,
    TodoUpdated,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
    UserInputRequired,
)
from the_harness.tui.activity import TurnActivityTracker
from the_harness.tui.compaction import (
    format_compaction_complete,
    format_compaction_failed,
    format_compaction_start,
)
from the_harness.tui.session_diff import extract_created_write_path
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import (
    INTERRUPTED_NOTICE,
    TRUNCATED_NOTICE,
    AssistantMessage,
    TranscriptNotice,
    format_turn_error,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from the_harness.session import Session
    from the_harness.tui.continuation import ContinuationReason
    from the_harness.tui.status import StatusBar
    from the_harness.tui.widgets import TranscriptView
    from the_harness.utils.todos import TodoItem

CANCELLED_TOOL_RESULT = "Cancelled by user"


@dataclass(frozen=True)
class RecordedTurnError:
    """Captured runtime turn error recorded for transcript export."""

    turn: int
    cause: str
    message: str
    timestamp: str


class TranscriptEventController:
    """Projects runtime ``AgentEvent`` updates onto transcript and status bar widgets."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        workspace_root: Path,
        get_session: Callable[[], Session | None],
        get_transcript: Callable[[], TranscriptView],
        get_status_bar: Callable[[], StatusBar],
        get_secrets: Callable[[], Iterable[str]] = tuple,
        set_activity: Callable[[str], None] = lambda _label: None,
        on_effort_sync: Callable[[], None] = lambda: None,
        on_todos_updated: Callable[[tuple[TodoItem, ...]], None] = lambda _items: None,
        on_subagent_status: Callable[[SubagentStatus], None] = lambda _event: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._workspace_root = workspace_root
        self._get_session = get_session
        self._get_transcript = get_transcript
        self._get_status_bar = get_status_bar
        self._get_secrets = get_secrets
        self._set_activity = set_activity
        self._on_effort_sync = on_effort_sync
        self._on_todos_updated = on_todos_updated
        self._on_subagent_status = on_subagent_status
        self._clock = clock
        self._activity = TurnActivityTracker(get_secrets=get_secrets)
        self._active_assistant: AssistantMessage | None = None
        self._tool_cards: dict[str, ToolCard] = {}
        self._pending_tool_args: dict[str, str] = {}
        self._session_created_files: dict[Path, None] = {}
        self._turn_errors: list[RecordedTurnError] = []
        self._pending_continuation: ContinuationReason | None = None

    @property
    def turn_errors(self) -> tuple[RecordedTurnError, ...]:
        """Return runtime turn errors captured during the current session."""
        return tuple(self._turn_errors)

    def consume_pending_continuation(self) -> ContinuationReason | None:
        """Return and clear any pending continuation reason from the finished stream."""
        reason = self._pending_continuation
        self._pending_continuation = None
        return reason

    @property
    def created_files(self) -> tuple[Path, ...]:
        """Return paths created by successful ``Write`` calls in the current session."""
        return tuple(self._session_created_files)

    def record_created_file(self, path: Path) -> None:
        """Track a file created in the current session for ``/diff`` reporting."""
        self._session_created_files[path] = None

    def forget_created_files(self, paths: Iterable[Path]) -> None:
        """Remove rolled-back paths from the session-created file list."""
        for path in paths:
            self._session_created_files.pop(path, None)

    def mark_tool_running(self, tool_call_id: str) -> None:
        """Transition an awaiting-approval tool card back to running state."""
        card = self._tool_cards.get(tool_call_id)
        if card is not None:
            card.set_running()
        self._set_activity(self._activity.on_tool_approved(tool_call_id))

    def reset_activity(self) -> None:
        """Reset buffered live reasoning and active tool status text."""
        self._activity.reset()

    def reset(self) -> None:
        """Clear tracked tool cards, pending arguments, and session-created files."""
        self._tool_cards.clear()
        self._pending_tool_args.clear()
        self._session_created_files.clear()
        self._turn_errors.clear()
        self._pending_continuation = None
        self._activity.reset()

    async def handle_event(self, event: AgentEvent) -> None:
        """Route a single runtime ``AgentEvent`` to its transcript or status handler."""
        transcript = self._get_transcript()
        if isinstance(event, (TurnStart, TurnComplete)):
            await self._handle_turn_boundary(transcript, event)
        elif isinstance(event, (ReasoningDelta, TextDelta)):
            await self._handle_assistant_delta(transcript, event)
        elif isinstance(event, ToolCallStart):
            await self._handle_tool_start(transcript, event)
        elif isinstance(event, ToolOutputDelta):
            self._handle_tool_output(transcript, event)
        elif isinstance(event, (ApprovalRequired, UserInputRequired)):
            self._handle_prompt_required(transcript, event)
        elif isinstance(event, ToolCallResult):
            await self._handle_tool_result(transcript, event)
        elif isinstance(event, TurnError):
            await self._mount_error_notice(transcript, event)
        elif isinstance(event, (TurnUsage, TodoUpdated, SubagentStatus)):
            self._handle_state_event(event)
        elif isinstance(event, (CompactionStart, CompactionComplete, CompactionFailed)):
            await self._handle_compaction(transcript, event)

    async def finalize_assistant(self) -> None:
        """Finalize the currently streaming assistant message, if any."""
        if self._active_assistant is None:
            return
        assistant = self._active_assistant
        self._active_assistant = None
        await assistant.finalize()
        self._get_transcript().follow_if_enabled()

    async def handle_turn_cancelled(self, transcript: TranscriptView) -> None:
        """Mark in-flight tool cards denied and append an interruption notice."""
        await self.finalize_assistant()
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
        self._activity.reset()
        await transcript.mount(TranscriptNotice(INTERRUPTED_NOTICE, classes="notice-warning"))
        transcript.follow_if_enabled()

    async def _handle_turn_boundary(
        self,
        transcript: TranscriptView,
        event: TurnStart | TurnComplete,
    ) -> None:
        await self.finalize_assistant()
        if isinstance(event, TurnStart):
            self._pending_continuation = None
            self._on_effort_sync()
            self._set_activity(self._activity.on_turn_start())
            return
        self._on_effort_sync()
        if event.truncated:
            self._pending_continuation = "truncated"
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
            self._set_activity(self._activity.on_reasoning_delta(event.delta))
        else:
            await assistant.append_text(event.delta)
            self._set_activity(self._activity.on_text_delta(event.delta))
        transcript.follow_if_enabled()

    async def _handle_tool_start(
        self,
        transcript: TranscriptView,
        event: ToolCallStart,
    ) -> None:
        await self.finalize_assistant()
        self._set_activity(self._activity.on_tool_start(event))
        if event.name == "Write":
            self._pending_tool_args[event.tool_call_id] = event.arguments
        card = ToolCard(event, secrets=self._get_secrets())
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

    def _handle_prompt_required(
        self,
        transcript: TranscriptView,
        event: ApprovalRequired | UserInputRequired,
    ) -> None:
        if isinstance(event, ApprovalRequired):
            self._handle_approval_required(transcript, event)
        else:
            self._handle_user_input_required(transcript, event)

    def _handle_approval_required(
        self,
        transcript: TranscriptView,
        event: ApprovalRequired,
    ) -> None:
        self._set_activity(self._activity.on_approval_required(event))
        card = self._tool_cards.get(event.tool_call_id)
        if card is not None:
            card.set_awaiting_approval(event.reason)
            transcript.follow_if_enabled()

    def _handle_user_input_required(
        self,
        transcript: TranscriptView,
        event: UserInputRequired,
    ) -> None:
        self._set_activity(self._activity.on_user_input_required())
        if event.tool_call_id is None:
            return
        card = self._tool_cards.get(event.tool_call_id)
        if card is not None:
            card.set_awaiting_input(event.message or None)
            transcript.follow_if_enabled()

    async def _handle_tool_result(
        self,
        transcript: TranscriptView,
        event: ToolCallResult,
    ) -> None:
        await self.finalize_assistant()
        self._set_activity(self._activity.on_tool_result(event))
        raw_args = self._pending_tool_args.pop(event.tool_call_id, "")
        if event.status == "success":
            created_path = extract_created_write_path(
                event.name,
                event.result,
                raw_args,
                self._workspace_root,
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
            card = ToolCard(fallback_start, secrets=self._get_secrets())
            await transcript.mount(card)
        card.complete(event)
        transcript.follow_if_enabled()

    async def _mount_error_notice(
        self,
        transcript: TranscriptView,
        event: TurnError,
    ) -> None:
        await self.finalize_assistant()
        self._turn_errors.append(
            RecordedTurnError(
                turn=event.turn,
                cause=event.cause,
                message=event.message,
                timestamp=datetime.now(UTC).isoformat(),
            )
        )
        if event.cause == "max_turns":
            self._pending_continuation = "max_turns"
            await transcript.mount(TranscriptNotice(event.message, classes="notice-warning"))
            transcript.follow_if_enabled()
            return
        await transcript.mount(TranscriptNotice(format_turn_error(event), classes="notice-error"))
        transcript.follow_if_enabled()

    async def _handle_compaction(
        self,
        transcript: TranscriptView,
        event: CompactionStart | CompactionComplete | CompactionFailed,
    ) -> None:
        await self.finalize_assistant()
        if isinstance(event, CompactionStart):
            self._set_activity(self._activity.on_compaction_start())
            text, css_class = format_compaction_start(event), "notice-info"
        elif isinstance(event, CompactionComplete):
            self._set_activity(self._activity.on_compaction_end())
            text, css_class = format_compaction_complete(event), "notice-info"
            session = self._get_session()
            updates: dict[str, int | float | None] = {"context_tokens": event.tokens_after}
            if session is not None:
                updates["estimated_cost"] = session.usage.estimated_cost
            self._get_status_bar().update_fields(**updates)
        else:
            self._set_activity(self._activity.on_compaction_end())
            text, css_class = format_compaction_failed(event)
        await transcript.mount(TranscriptNotice(text, classes=css_class))
        transcript.follow_if_enabled()

    def _handle_state_event(self, event: TurnUsage | TodoUpdated | SubagentStatus) -> None:
        if isinstance(event, TurnUsage):
            self._update_usage(event)
        elif isinstance(event, TodoUpdated):
            self._on_todos_updated(event.todos)
        else:
            self._on_subagent_status(event)

    def _update_usage(self, event: TurnUsage) -> None:
        session = self._get_session()
        cumulative_cost = (
            event.cumulative.estimated_cost
            if event.cumulative is not None
            else (session.usage.estimated_cost if session is not None else None)
        )
        updates: dict[str, int | float | None] = {"estimated_cost": cumulative_cost}
        if event.context_tokens is not None:
            updates["context_tokens"] = event.context_tokens
        elif event.usage.input_tokens > 0 or event.context_window is None:
            updates["context_tokens"] = event.usage.input_tokens
        if event.context_window is not None:
            updates["context_window"] = event.context_window
        self._get_status_bar().update_fields(**updates)
        self._on_effort_sync()

    async def _ensure_active_assistant(self, transcript: TranscriptView) -> AssistantMessage:
        if self._active_assistant is None:
            self._active_assistant = AssistantMessage(clock=self._clock)
            await transcript.mount(self._active_assistant)
        return self._active_assistant
