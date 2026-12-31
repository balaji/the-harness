from __future__ import annotations

import asyncio
import inspect
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from the_harness.runtime.events import (
    AgentEvent,
    ApprovalRequired,
    TodoUpdated,
    ToolCallStatus,
    ToolOutputDelta,
    UserInputRequired,
)
from the_harness.runtime.permissions import (
    ApprovalRequest,
    PermissionEvaluation,
    PermissionMode,
    PermissionPolicy,
    format_fail_closed_denial,
    format_user_denial,
)
from the_harness.tools import SANDBOX_WARNING_PREFIX
from the_harness.utils.files import capture_file_snapshot, resolve_tool_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from the_harness.runtime.checkpoints import CheckpointStore
    from the_harness.runtime.hooks import HookRunner
    from the_harness.runtime.telemetry import PermissionDecisionLabel
    from the_harness.session import Session, ToolCallRecord
    from the_harness.tools import Tool, ToolContext, ToolRegistry
    from the_harness.tools.protocol import ToolOutputStream
    from the_harness.tools.user_input import UserInputRequest, UserInputResponse
    from the_harness.utils.images import ImagePayload
    from the_harness.utils.todos import TodoItem


_MUTATING_TOOLS: frozenset[str] = frozenset({"Edit", "Write"})


_TIMEOUT_PREFIXES: tuple[str, ...] = (
    "Error: command timed out after ",
    "Error: grep timed out",
    "Error: glob search timed out",
    "Error: web fetch timed out",
    "Error: web search timed out",
    "Error: MCP tool call timed out",
)
_BASH_NON_ZERO_EXIT_RE = re.compile(r"^Command exited with code -?\d+(?::|$)")
_NON_COLON_ERROR_PREFIXES: tuple[str, ...] = (
    "Error reading file ",
    "Error executing command:",
)


@dataclass(frozen=True)
class ActiveSubagentEmitter:
    """Task-scoped sink forwarding nested subagent status events to the root loop queue."""

    turn: int
    emit: Callable[[AgentEvent], None]


_ACTIVE_SUBAGENT_EMITTER: ContextVar[ActiveSubagentEmitter | None] = ContextVar(
    "active_subagent_emitter",
    default=None,
)


def current_subagent_emitter() -> ActiveSubagentEmitter | None:
    """Return the active root-loop subagent event emitter for the current task, if any."""
    return _ACTIVE_SUBAGENT_EMITTER.get()


@contextmanager
def _bind_subagent_emitter(turn: int, emit: Callable[[AgentEvent], None]) -> Iterator[None]:
    if _ACTIVE_SUBAGENT_EMITTER.get() is not None:
        yield
        return
    token = _ACTIVE_SUBAGENT_EMITTER.set(ActiveSubagentEmitter(turn=turn, emit=emit))
    try:
        yield
    finally:
        _ACTIVE_SUBAGENT_EMITTER.reset(token)


@dataclass(frozen=True)
class ToolExecutionContext:
    """Bundled dependencies for executing a single tool call."""

    registry: ToolRegistry
    ctx: ToolContext
    policy: PermissionPolicy
    session: Session
    checkpoint_store: CheckpointStore | None = None
    hook_runner: HookRunner | None = None
    secrets: tuple[str, ...] = ()
    clock: Callable[[], float] = time.perf_counter


async def resolve_tool_approval(
    policy: PermissionPolicy,
    tool_call: ToolCallRecord,
    tool: Tool,
    args: dict[str, Any],
    evaluation: PermissionEvaluation,
) -> tuple[str | None, PermissionDecisionLabel]:
    """Await user approval and return ``(denial_message_or_none, decision_label)``."""
    callback = policy.approval_callback
    if callback is None:
        return format_fail_closed_denial(evaluation.reason), "fail_closed_deny"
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
        is_sandbox_escalation=evaluation.is_sandbox_escalation,
        allow_session_allowed=evaluation.allow_session_allowed,
        session_scope=evaluation.session_scope,
        target_paths=evaluation.target_paths,
    )
    decision = await callback(request)
    if decision.action == "allow_once":
        return None, "allow_once"
    if decision.action == "allow_session":
        policy.record_session_grant(evaluation.session_scope, is_sensitive=evaluation.is_sensitive)
        return None, "allow_session"
    if decision.action == "deny":
        return format_user_denial(decision.feedback), "user_deny"
    return format_fail_closed_denial(evaluation.reason), "fail_closed_deny"


async def request_tool_approval(
    policy: PermissionPolicy,
    tool_call: ToolCallRecord,
    tool: Tool,
    args: dict[str, Any],
    evaluation: PermissionEvaluation,
) -> str | None:
    """Await user approval for a gated call, returning a denial message or ``None``."""
    denial, _ = await resolve_tool_approval(policy, tool_call, tool, args, evaluation)
    return denial


def build_approval_event(
    turn: int,
    tool_call: ToolCallRecord,
    tool: Tool,
    mode: PermissionMode,
    evaluation: PermissionEvaluation,
) -> ApprovalRequired:
    """Construct the ``ApprovalRequired`` event emitted before awaiting approval."""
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
        is_sandbox_escalation=evaluation.is_sandbox_escalation,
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
    if tool_name == "Bash":
        normalized = _strip_sandbox_warning(result)
        if _BASH_NON_ZERO_EXIT_RE.match(normalized) is not None or normalized.startswith(
            _NON_COLON_ERROR_PREFIXES[1]
        ):
            return False, "error"
    return False, "success"


def _strip_sandbox_warning(result: str) -> str:
    if result.startswith(SANDBOX_WARNING_PREFIX) and "\n" in result:
        return result.split("\n", 1)[1]
    return result


async def capture_pre_mutation(
    tool_name: str,
    args: dict[str, Any],
    exec_ctx: ToolExecutionContext,
) -> None:
    """Capture a pre-mutation checkpoint for ``Write`` or ``Edit`` off the event loop."""
    store = exec_ctx.checkpoint_store
    if store is None or tool_name not in _MUTATING_TOOLS:
        return
    file_path = args.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return
    target = resolve_tool_path(file_path, exec_ctx.ctx.workspace_root)
    await asyncio.to_thread(store.capture, target)


async def refresh_file_snapshot(
    tool_name: str,
    args: dict[str, Any],
    exec_ctx: ToolExecutionContext,
) -> None:
    """Refresh a tracked ``Write``/``Edit`` snapshot after a ``PostToolUse`` hook runs."""
    if tool_name not in _MUTATING_TOOLS:
        return
    file_path = args.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return
    target = resolve_tool_path(file_path, exec_ctx.ctx.workspace_root)
    if target not in exec_ctx.ctx.file_snapshots:
        return
    try:
        raw = await asyncio.to_thread(target.read_bytes)
    except FileNotFoundError:
        exec_ctx.ctx.file_snapshots.pop(target, None)
        return
    except OSError:
        return
    exec_ctx.ctx.file_snapshots[target] = capture_file_snapshot(target, raw)


async def execute_prepared_to_queue(  # noqa: PLR0913
    turn: int,
    tool_call: ToolCallRecord,
    tool: Tool,
    args: dict[str, Any],
    *,
    exec_ctx: ToolExecutionContext,
    queue: asyncio.Queue[Any],
) -> tuple[str, tuple[ImagePayload, ...]]:
    """Execute a prepared tool call, forwarding output chunks as ``ToolOutputDelta`` events."""
    prior_callback = exec_ctx.ctx.on_tool_output
    prior_user_input = exec_ctx.ctx.user_input_callback
    prior_todo_update = exec_ctx.ctx.on_todo_update
    call_images: list[ImagePayload] = []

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

    async def _on_user_input(request: UserInputRequest) -> UserInputResponse:
        assert prior_user_input is not None
        scoped = (
            request
            if request.tool_call_id == tool_call.id
            else replace(request, tool_call_id=tool_call.id)
        )
        queue.put_nowait(
            UserInputRequired(
                turn=turn,
                request_id=scoped.request_id,
                tool_call_id=scoped.tool_call_id,
                message=scoped.message,
                question_count=len(scoped.questions),
            )
        )
        return await prior_user_input(scoped)

    async def _on_todo_update(items: tuple[TodoItem, ...]) -> None:
        exec_ctx.session.set_todos(items)
        queue.put_nowait(TodoUpdated(turn=turn, todos=items))
        if prior_todo_update is not None:
            result = prior_todo_update(items)
            if inspect.isawaitable(result):
                await result

    call_ctx = replace(
        exec_ctx.ctx,
        on_tool_output=_on_output,
        user_input_callback=_on_user_input if prior_user_input is not None else None,
        todos=list(exec_ctx.session.todos),
        on_todo_update=_on_todo_update,
        result_images=call_images,
    )
    with _bind_subagent_emitter(turn, queue.put_nowait):
        result = await exec_ctx.registry.execute_prepared(tool, args, call_ctx)
    return result, tuple(call_images)
