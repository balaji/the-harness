from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.runtime.doom_loop import SKIPPED_DOOM_LOOP_RESULT, DoomLoopDetector, DoomLoopMatch
from the_harness.runtime.events import AgentEvent, ToolCallResult, ToolCallStart, TurnError
from the_harness.runtime.hooks import append_hook_annotations
from the_harness.runtime.telemetry import (
    PermissionDecisionLabel,
    ToolCallTelemetry,
    elapsed_ms,
    emit_tool_call,
)
from the_harness.runtime.tool_conflicts import BatchItem, build_next_batch
from the_harness.runtime.tool_execution import (
    ToolExecutionContext,
    build_approval_event,
    capture_pre_mutation,
    classify_execution_result,
    execute_prepared_to_queue,
    refresh_file_snapshot,
    resolve_tool_approval,
)
from the_harness.session import ImageBlock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence

    from the_harness.session import Session, ToolCallRecord
    from the_harness.utils.images import ImagePayload

DEFAULT_MAX_TOOL_CONCURRENCY = 8


@dataclass
class _BatchState:
    batch: list[BatchItem]
    completed: dict[int, ToolCallResult] = field(default_factory=dict)
    completed_by_id: dict[str, ToolCallResult] = field(default_factory=dict)
    completed_images: dict[int, tuple[ImagePayload, ...]] = field(default_factory=dict)
    completed_images_by_id: dict[str, tuple[ImagePayload, ...]] = field(default_factory=dict)
    pre_annotations: dict[int, tuple[str, ...]] = field(default_factory=dict)
    permission_decisions: dict[int, PermissionDecisionLabel] = field(default_factory=dict)
    approved: list[tuple[int, BatchItem]] = field(default_factory=list)
    tasks: list[asyncio.Task[None]] = field(default_factory=list)
    queue: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    next_commit: int = 0
    finished_normally: bool = False

    def record_result(
        self,
        batch_idx: int,
        event: ToolCallResult,
        images: tuple[ImagePayload, ...] = (),
    ) -> None:
        self.completed[batch_idx] = event
        self.completed_by_id[event.tool_call_id] = event
        if images:
            self.completed_images[batch_idx] = images
            self.completed_images_by_id[event.tool_call_id] = images


@dataclass(frozen=True)
class _CallCompleted:
    batch_index: int
    event: ToolCallResult
    images: tuple[ImagePayload, ...] = ()


@dataclass(frozen=True)
class _CallFailed:
    exc: BaseException


def backfill_tool_results(
    session: Session,
    tool_calls: Sequence[ToolCallRecord],
    content: str,
    *,
    completed_results: Mapping[str, ToolCallResult] | None = None,
    completed_images: Mapping[str, tuple[ImagePayload, ...]] | None = None,
) -> None:
    """Append missing tool messages for ``tool_calls`` in original call order."""
    recorded_ids: set[str] = set()
    for msg in reversed(session.messages):
        if msg.role == "tool" and msg.tool_call_id is not None:
            recorded_ids.add(msg.tool_call_id)
        elif msg.role == "assistant":
            break
    for tool_call in tool_calls:
        if tool_call.id in recorded_ids:
            continue
        completed = completed_results.get(tool_call.id) if completed_results is not None else None
        raw_images = completed_images.get(tool_call.id, ()) if completed_images is not None else ()
        blocks = tuple(ImageBlock.from_payload(img) for img in raw_images)
        session.add_tool_message(
            tool_call.id,
            completed.result if completed is not None else content,
            content_blocks=blocks,
        )


async def run_tool_call_batches(  # noqa: PLR0913
    turn: int,
    tool_calls: Sequence[ToolCallRecord],
    exec_ctx: ToolExecutionContext,
    detector: DoomLoopDetector,
    *,
    max_concurrency: int = DEFAULT_MAX_TOOL_CONCURRENCY,
    cancelled_result: str,
    on_doom_loop: Callable[[int, DoomLoopMatch], TurnError],
) -> AsyncIterator[AgentEvent]:
    """Execute ``tool_calls`` using conflict-aware concurrent batching."""
    runner = _BatchRunner(
        turn=turn,
        tool_calls=tool_calls,
        exec_ctx=exec_ctx,
        detector=detector,
        max_concurrency=max_concurrency,
        cancelled_result=cancelled_result,
        on_doom_loop=on_doom_loop,
    )
    async with aclosing(runner.run()) as events:
        async for event in events:
            yield event


class _BatchRunner:
    def __init__(  # noqa: PLR0913
        self,
        *,
        turn: int,
        tool_calls: Sequence[ToolCallRecord],
        exec_ctx: ToolExecutionContext,
        detector: DoomLoopDetector,
        max_concurrency: int,
        cancelled_result: str,
        on_doom_loop: Callable[[int, DoomLoopMatch], TurnError],
    ) -> None:
        self._turn = turn
        self._tool_calls = tool_calls
        self._exec_ctx = exec_ctx
        self._detector = detector
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._cancelled_result = cancelled_result
        self._on_doom_loop = on_doom_loop
        self._offset = 0

    async def run(self) -> AsyncIterator[AgentEvent]:
        """Partition ``tool_calls`` lazily into batches and yield their events."""
        try:
            while self._offset < len(self._tool_calls):
                batch = build_next_batch(self._turn, self._tool_calls, self._offset, self._exec_ctx)
                async with aclosing(self._run_batch(batch)) as events:
                    async for event in events:
                        yield event
                        if isinstance(event, TurnError):
                            return
                self._offset += len(batch)
        except asyncio.CancelledError, GeneratorExit:
            backfill_tool_results(self._exec_ctx.session, self._tool_calls, self._cancelled_result)
            raise

    async def _run_batch(self, batch: list[BatchItem]) -> AsyncIterator[AgentEvent]:
        state = _BatchState(batch=batch)
        try:
            async with aclosing(self._run_gate_phase(state)) as gate_events:
                async for event in gate_events:
                    yield event
                    if isinstance(event, TurnError):
                        return
            if not state.approved:
                state.finished_normally = True
                return
            async with aclosing(self._run_exec_phase(state)) as exec_events:
                async for event in exec_events:
                    yield event
                    if isinstance(event, TurnError):
                        return
            state.finished_normally = True
        finally:
            if not state.finished_normally:
                await _cancel_and_drain(state.tasks)
                _drain_completed_from_queue(state)
                backfill_tool_results(
                    self._exec_ctx.session,
                    self._tool_calls,
                    self._cancelled_result,
                    completed_results=state.completed_by_id,
                    completed_images=state.completed_images_by_id,
                )

    async def _run_gate_phase(self, state: _BatchState) -> AsyncIterator[AgentEvent]:
        for batch_idx, item in enumerate(state.batch):
            async with aclosing(self._gate_single_call(batch_idx, item, state)) as events:
                async for event in events:
                    if isinstance(event, ToolCallResult):
                        match = self._commit_ready(state)
                        yield event
                        if match is not None:
                            yield await self._finish_doom_loop(state, match)
                            return
                    else:
                        yield event

    async def _gate_single_call(
        self,
        batch_idx: int,
        item: BatchItem,
        state: _BatchState,
    ) -> AsyncIterator[AgentEvent]:
        tc = item.tool_call
        name = tc.name if tc.type == "function" else tc.type
        arguments = tc.arguments if tc.type == "function" else ""
        yield ToolCallStart(turn=self._turn, tool_call_id=tc.id, name=name, arguments=arguments)
        if item.immediate_event is not None:
            known_tool = self._exec_ctx.registry.get(name)
            self._emit_and_record_denial(
                state,
                batch_idx,
                item.immediate_event,
                risk_tier=known_tool.risk_tier if known_tool is not None else None,
                permission_decision="skipped",
            )
            yield item.immediate_event
            return
        assert item.tool is not None and item.args is not None
        evaluation = self._exec_ctx.policy.evaluate(item.tool, item.args, self._exec_ctx.ctx)
        if evaluation.action == "deny":
            denied = _denied_result(self._turn, tc, evaluation.reason)
            self._emit_and_record_denial(
                state,
                batch_idx,
                denied,
                risk_tier=item.tool.risk_tier,
                permission_decision="deny",
            )
            yield denied
            return
        if self._exec_ctx.hook_runner is not None:
            pre_outcome = await self._exec_ctx.hook_runner.run_pre_tool_use(
                turn=self._turn,
                session=self._exec_ctx.session,
                tool_call=tc,
                tool=item.tool,
                args=item.args,
            )
            if pre_outcome.blocked:
                reason = pre_outcome.feedback or "Error: Tool call blocked by PreToolUse hook."
                denied = _denied_result(self._turn, tc, reason)
                self._emit_and_record_denial(
                    state,
                    batch_idx,
                    denied,
                    risk_tier=item.tool.risk_tier,
                    permission_decision="hook_deny",
                )
                yield denied
                return
            if pre_outcome.annotations:
                state.pre_annotations[batch_idx] = pre_outcome.annotations
        permission_decision: PermissionDecisionLabel = "allow"
        if evaluation.action == "ask":
            yield build_approval_event(
                self._turn, tc, item.tool, self._exec_ctx.policy.mode, evaluation
            )
            denial, permission_decision = await resolve_tool_approval(
                self._exec_ctx.policy, tc, item.tool, item.args, evaluation
            )
            if denial is not None:
                denied = _denied_result(self._turn, tc, denial)
                self._emit_and_record_denial(
                    state,
                    batch_idx,
                    denied,
                    risk_tier=item.tool.risk_tier,
                    permission_decision=permission_decision,
                )
                yield denied
                return
        state.permission_decisions[batch_idx] = permission_decision
        state.approved.append((batch_idx, item))

    async def _run_exec_phase(self, state: _BatchState) -> AsyncIterator[AgentEvent]:
        state.tasks = [
            asyncio.create_task(
                self._run_prepared_call(
                    batch_idx,
                    item,
                    state.queue,
                    pre_annotations=state.pre_annotations.get(batch_idx, ()),
                    permission_decision=state.permission_decisions.get(batch_idx, "allow"),
                )
            )
            for batch_idx, item in state.approved
        ]
        remaining = len(state.tasks)
        while remaining > 0:
            msg = await state.queue.get()
            if isinstance(msg, _CallFailed):
                raise msg.exc
            if isinstance(msg, _CallCompleted):
                remaining -= 1
                state.record_result(msg.batch_index, msg.event, msg.images)
                match = self._commit_ready(state)
                yield msg.event
                if match is not None:
                    yield await self._finish_doom_loop(state, match)
                    return
            else:
                yield msg

    async def _run_prepared_call(
        self,
        batch_idx: int,
        item: BatchItem,
        queue: asyncio.Queue[Any],
        *,
        pre_annotations: tuple[str, ...] = (),
        permission_decision: PermissionDecisionLabel = "allow",
    ) -> None:
        assert item.tool is not None and item.args is not None
        exec_start: float | None = None
        try:
            async with self._semaphore:
                await capture_pre_mutation(item.tool.name, item.args, self._exec_ctx)
                exec_start = self._exec_ctx.clock()
                result, images = await execute_prepared_to_queue(
                    self._turn,
                    item.tool_call,
                    item.tool,
                    item.args,
                    exec_ctx=self._exec_ctx,
                    queue=queue,
                )
                duration_ms = elapsed_ms(exec_start, self._exec_ctx.clock())
            is_error, status = classify_execution_result(item.tool.name, result)
            post_annotations: tuple[str, ...] = ()
            if self._exec_ctx.hook_runner is not None:
                post_outcome = await self._exec_ctx.hook_runner.run_post_tool_use(
                    turn=self._turn,
                    session=self._exec_ctx.session,
                    tool_call=item.tool_call,
                    tool=item.tool,
                    args=item.args,
                    tool_output=result,
                    status=status,
                    is_error=is_error,
                )
                post_annotations = post_outcome.annotations
                if not is_error and post_outcome.results:
                    await refresh_file_snapshot(item.tool.name, item.args, self._exec_ctx)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001
            self._emit_tool_telemetry(
                ToolCallResult(
                    turn=self._turn,
                    tool_call_id=item.tool_call.id,
                    name=item.tool.name,
                    result="",
                    is_error=True,
                    status="error",
                ),
                risk_tier=item.tool.risk_tier,
                permission_decision=permission_decision,
                duration_ms=(
                    elapsed_ms(exec_start, self._exec_ctx.clock())
                    if exec_start is not None
                    else 0.0
                ),
            )
            queue.put_nowait(_CallFailed(exc))
            return
        combined_result = append_hook_annotations(
            result,
            pre_annotations=pre_annotations,
            post_annotations=post_annotations,
        )
        result_event = ToolCallResult(
            turn=self._turn,
            tool_call_id=item.tool_call.id,
            name=item.tool.name,
            result=combined_result,
            is_error=is_error,
            status=status,
        )
        self._emit_tool_telemetry(
            result_event,
            risk_tier=item.tool.risk_tier,
            permission_decision=permission_decision,
            duration_ms=duration_ms,
        )
        queue.put_nowait(_CallCompleted(batch_idx, result_event, images))

    def _emit_and_record_denial(
        self,
        state: _BatchState,
        batch_idx: int,
        event: ToolCallResult,
        *,
        risk_tier: str | None,
        permission_decision: PermissionDecisionLabel,
    ) -> None:
        self._emit_tool_telemetry(
            event,
            risk_tier=risk_tier,
            permission_decision=permission_decision,
            duration_ms=0.0,
        )
        state.record_result(batch_idx, event)

    def _emit_tool_telemetry(
        self,
        event: ToolCallResult,
        *,
        risk_tier: str | None,
        permission_decision: PermissionDecisionLabel,
        duration_ms: float,
    ) -> None:
        emit_tool_call(
            ToolCallTelemetry(
                session_id=self._exec_ctx.session.id,
                turn=event.turn,
                tool_call_id=event.tool_call_id,
                tool_name=event.name,
                risk_tier=risk_tier,
                permission_decision=permission_decision,
                duration_ms=duration_ms,
                status=event.status,
                is_error=event.is_error,
            ),
            secrets=self._exec_ctx.secrets,
        )

    def _commit_ready(self, state: _BatchState) -> DoomLoopMatch | None:
        while state.next_commit in state.completed:
            res = state.completed[state.next_commit]
            images = state.completed_images.get(state.next_commit, ())
            blocks = tuple(ImageBlock.from_payload(img) for img in images)
            tc = state.batch[state.next_commit].tool_call
            self._exec_ctx.session.add_tool_message(
                res.tool_call_id,
                res.result,
                content_blocks=blocks,
            )
            args = tc.arguments if tc.type == "function" else ""
            match = self._detector.record(
                res.name,
                args,
                failed=res.is_error or res.status != "success",
            )
            state.next_commit += 1
            if match is not None:
                return match
        return None

    async def _finish_doom_loop(self, state: _BatchState, match: DoomLoopMatch) -> TurnError:
        await _cancel_and_drain(state.tasks)
        _drain_completed_from_queue(state)
        state.finished_normally = True
        backfill_tool_results(
            self._exec_ctx.session,
            self._tool_calls,
            SKIPPED_DOOM_LOOP_RESULT,
            completed_results=state.completed_by_id,
            completed_images=state.completed_images_by_id,
        )
        return self._on_doom_loop(self._turn, match)


def _drain_completed_from_queue(state: _BatchState) -> None:
    while True:
        try:
            msg = state.queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if isinstance(msg, _CallCompleted):
            state.record_result(msg.batch_index, msg.event, msg.images)


async def _cancel_and_drain(tasks: Sequence[asyncio.Task[None]]) -> None:
    pending = [task for task in tasks if not task.done()]
    if not pending:
        return
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


def _denied_result(turn: int, tool_call: ToolCallRecord, reason: str) -> ToolCallResult:
    return ToolCallResult(
        turn=turn,
        tool_call_id=tool_call.id,
        name=tool_call.name,
        result=reason,
        is_error=True,
        status="denied",
    )
