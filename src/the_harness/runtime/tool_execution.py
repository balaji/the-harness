from __future__ import annotations

import asyncio
import inspect
import re
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from the_harness.runtime.events import (
    AgentEvent,
    ApprovalRequired,
    ToolCallResult,
    ToolCallStart,
    ToolCallStatus,
    ToolOutputDelta,
)
from the_harness.runtime.permissions import (
    ApprovalRequest,
    PermissionEvaluation,
    PermissionMode,
    PermissionPolicy,
    format_fail_closed_denial,
    format_user_denial,
)
from the_harness.utils.files import resolve_tool_path

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from the_harness.runtime.checkpoints import CheckpointStore
    from the_harness.session import Session, ToolCallRecord
    from the_harness.tools import Tool, ToolContext, ToolRegistry
    from the_harness.tools.protocol import ToolOutputStream


_MUTATING_TOOLS: frozenset[str] = frozenset({"Edit", "Write"})


_TIMEOUT_PREFIXES: tuple[str, ...] = (
    "Error: command timed out after ",
    "Error: grep timed out",
    "Error: glob search timed out",
    "Error: web fetch timed out",
    "Error: web search timed out",
)
_BASH_NON_ZERO_EXIT_RE = re.compile(r"^Command exited with code -?\d+(?::|$)")
_NON_COLON_ERROR_PREFIXES: tuple[str, ...] = (
    "Error reading file ",
    "Error executing command:",
)


@dataclass(frozen=True)
class ToolExecutionContext:
    """Bundled dependencies for executing a single tool call."""

    registry: ToolRegistry
    ctx: ToolContext
    policy: PermissionPolicy
    session: Session
    checkpoint_store: CheckpointStore | None = None


async def execute_tool_call(
    turn: int,
    tool_call: ToolCallRecord,
    exec_ctx: ToolExecutionContext,
) -> AsyncIterator[AgentEvent]:
    """Validate, permission-check, and execute a single tool call."""
    if tool_call.type != "function":
        yield ToolCallStart(turn=turn, tool_call_id=tool_call.id, name=tool_call.type, arguments="")
        err = f"Error: unsupported tool call type '{tool_call.type}'"
        yield _record_tool_result(
            exec_ctx.session,
            ToolCallResult(
                turn=turn,
                tool_call_id=tool_call.id,
                name=tool_call.type,
                result=err,
                is_error=True,
                status="error",
            ),
        )
        return

    yield ToolCallStart(
        turn=turn,
        tool_call_id=tool_call.id,
        name=tool_call.name,
        arguments=tool_call.arguments,
    )
    tool, args, prep_error = exec_ctx.registry.prepare_call(tool_call.name, tool_call.arguments)
    if prep_error is not None:
        yield _record_tool_result(
            exec_ctx.session,
            ToolCallResult(
                turn=turn,
                tool_call_id=tool_call.id,
                name=tool_call.name,
                result=prep_error,
                is_error=True,
                status="error",
            ),
        )
        return
    assert tool is not None and args is not None

    evaluation = exec_ctx.policy.evaluate(tool, args, exec_ctx.ctx)
    if evaluation.action == "deny":
        yield _record_tool_result(
            exec_ctx.session,
            ToolCallResult(
                turn=turn,
                tool_call_id=tool_call.id,
                name=tool_call.name,
                result=evaluation.reason,
                is_error=True,
                status="denied",
            ),
        )
        return
    if evaluation.action == "ask":
        yield _approval_event(turn, tool_call, tool, exec_ctx.policy.mode, evaluation)
        denial = await _request_approval(exec_ctx.policy, tool_call, tool, args, evaluation)
        if denial is not None:
            yield _record_tool_result(
                exec_ctx.session,
                ToolCallResult(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=tool_call.name,
                    result=denial,
                    is_error=True,
                    status="denied",
                ),
            )
            return

    await _capture_pre_mutation(tool.name, args, exec_ctx)
    result = ""
    async for item in _execute_with_output_events(turn, tool_call, tool, args, exec_ctx):
        if isinstance(item, ToolOutputDelta):
            yield item
        else:
            result = item
    is_error, status = classify_execution_result(tool.name, result)
    yield _record_tool_result(
        exec_ctx.session,
        ToolCallResult(
            turn=turn,
            tool_call_id=tool_call.id,
            name=tool_call.name,
            result=result,
            is_error=is_error,
            status=status,
        ),
    )


async def _request_approval(
    policy: PermissionPolicy,
    tool_call: ToolCallRecord,
    tool: Tool,
    args: dict[str, Any],
    evaluation: PermissionEvaluation,
) -> str | None:
    callback = policy.approval_callback
    if callback is None:
        return format_fail_closed_denial(evaluation.reason)
    request = ApprovalRequest(
        tool_call_id=tool_call.id,
        tool_name=tool.name,
        arguments=tool_call.arguments,
        parsed_args=args,
        risk_tier=tool.risk_tier,
        mode=policy.mode,
        reason=evaluation.reason,
        is_sensitive=evaluation.is_sensitive,
        is_external=evaluation.is_external,
        allow_session_allowed=evaluation.allow_session_allowed,
        session_scope=evaluation.session_scope,
        target_paths=evaluation.target_paths,
    )
    decision = await callback(request)
    if decision.action == "allow_once":
        return None
    if decision.action == "allow_session":
        policy.record_session_grant(evaluation.session_scope, is_sensitive=evaluation.is_sensitive)
        return None
    if decision.action == "deny":
        return format_user_denial(decision.feedback)
    return format_fail_closed_denial(evaluation.reason)


def _approval_event(
    turn: int,
    tool_call: ToolCallRecord,
    tool: Tool,
    mode: PermissionMode,
    evaluation: PermissionEvaluation,
) -> ApprovalRequired:
    return ApprovalRequired(
        turn=turn,
        tool_call_id=tool_call.id,
        name=tool_call.name,
        arguments=tool_call.arguments,
        reason=evaluation.reason,
        risk_tier=tool.risk_tier,
        mode=mode,
        is_sensitive=evaluation.is_sensitive,
        is_external=evaluation.is_external,
        allow_session_allowed=evaluation.allow_session_allowed,
        session_scope=evaluation.session_scope,
        target_paths=tuple(str(p) for p in evaluation.target_paths),
    )


def classify_execution_result(tool_name: str, result: str) -> tuple[bool, ToolCallStatus]:
    """Classify a tool result string into ``(is_error, status)``."""
    is_error = result.startswith("Error:")
    if result.startswith(_TIMEOUT_PREFIXES):
        return is_error, "timeout"
    if is_error:
        return True, "error"
    if tool_name == "Read" and result.startswith(_NON_COLON_ERROR_PREFIXES[0]):
        return False, "error"
    if tool_name == "Bash" and (
        _BASH_NON_ZERO_EXIT_RE.match(result) is not None
        or result.startswith(_NON_COLON_ERROR_PREFIXES[1])
    ):
        return False, "error"
    return False, "success"


async def _capture_pre_mutation(
    tool_name: str,
    args: dict[str, Any],
    exec_ctx: ToolExecutionContext,
) -> None:
    store = exec_ctx.checkpoint_store
    if store is None or tool_name not in _MUTATING_TOOLS:
        return
    file_path = args.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return
    target = resolve_tool_path(file_path, exec_ctx.ctx.workspace_root)
    await asyncio.to_thread(store.capture, target)


def _record_tool_result(session: Session, event: ToolCallResult) -> ToolCallResult:
    session.add_tool_message(event.tool_call_id, event.result)
    return event


async def _execute_with_output_events(
    turn: int,
    tool_call: ToolCallRecord,
    tool: Tool,
    args: dict[str, Any],
    exec_ctx: ToolExecutionContext,
) -> AsyncIterator[ToolOutputDelta | str]:
    queue: asyncio.Queue[ToolOutputDelta | None] = asyncio.Queue()
    prior_callback = exec_ctx.ctx.on_tool_output

    async def _on_output(stream: ToolOutputStream, chunk: str) -> None:
        if chunk:
            queue.put_nowait(
                ToolOutputDelta(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    stream=stream,
                    chunk=chunk,
                )
            )
        if prior_callback is not None:
            result = prior_callback(stream, chunk)
            if inspect.isawaitable(result):
                await result

    call_ctx = replace(exec_ctx.ctx, on_tool_output=_on_output)

    async def _run() -> str:
        try:
            return await exec_ctx.registry.execute_prepared(tool, args, call_ctx)
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(_run())
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
        result = await task
    except BaseException:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        raise
    yield result
