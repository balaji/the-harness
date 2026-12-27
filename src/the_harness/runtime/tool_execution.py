from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from the_harness.runtime.events import (
    AgentEvent,
    ApprovalRequired,
    ToolCallResult,
    ToolCallStart,
)
from the_harness.runtime.permissions import (
    ApprovalRequest,
    PermissionEvaluation,
    PermissionMode,
    PermissionPolicy,
    format_fail_closed_denial,
    format_user_denial,
)
from the_harness.session import Session, ToolCallRecord
from the_harness.tools import Tool, ToolContext, ToolRegistry


async def execute_tool_call(
    turn: int,
    tool_call: ToolCallRecord,
    *,
    registry: ToolRegistry,
    ctx: ToolContext,
    policy: PermissionPolicy,
    session: Session,
) -> AsyncIterator[AgentEvent]:
    """Validate, permission-check, and execute a single tool call."""
    if tool_call.type != "function":
        yield ToolCallStart(turn=turn, tool_call_id=tool_call.id, name=tool_call.type, arguments="")
        err = f"Error: unsupported tool call type '{tool_call.type}'"
        yield _record_tool_result(session, turn, tool_call.id, tool_call.type, err, True)
        return

    yield ToolCallStart(
        turn=turn,
        tool_call_id=tool_call.id,
        name=tool_call.name,
        arguments=tool_call.arguments,
    )
    tool, args, prep_error = registry.prepare_call(tool_call.name, tool_call.arguments)
    if prep_error is not None:
        yield _record_tool_result(session, turn, tool_call.id, tool_call.name, prep_error, True)
        return
    assert tool is not None and args is not None

    evaluation = policy.evaluate(tool, args, ctx)
    if evaluation.action == "deny":
        yield _record_tool_result(
            session, turn, tool_call.id, tool_call.name, evaluation.reason, True
        )
        return
    if evaluation.action == "ask":
        yield _approval_event(turn, tool_call, tool, policy.mode, evaluation)
        denial = await _request_approval(policy, tool_call, tool, args, evaluation)
        if denial is not None:
            yield _record_tool_result(session, turn, tool_call.id, tool_call.name, denial, True)
            return

    result = await registry.execute_prepared(tool, args, ctx)
    yield _record_tool_result(
        session, turn, tool_call.id, tool_call.name, result, result.startswith("Error:")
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


def _record_tool_result(
    session: Session,
    turn: int,
    tool_call_id: str,
    name: str,
    result: str,
    is_error: bool,
) -> ToolCallResult:
    session.add_tool_message(tool_call_id, result)
    return ToolCallResult(
        turn=turn, tool_call_id=tool_call_id, name=name, result=result, is_error=is_error
    )
