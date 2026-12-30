from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._background import (
    DEFAULT_LOG_LIMIT_CHARS,
    BackgroundLogSlice,
    BackgroundTaskError,
    BackgroundTaskInfo,
)
from the_harness.utils.text import MAX_OUTPUT_CHARS, optional_str, require_str

_MAX_LIST_COMMAND_CHARS = 160

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext


class TaskOutputTool:
    """Read-only tool to list background shell tasks or read incremental logs."""

    name: str = "TaskOutput"
    description: str = (
        "List background shell tasks (when task_id is omitted) or read bounded, "
        "incremental stdout/stderr log output for a specific background task."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": (
                    "Optional background task ID (e.g. 'bg-1'). Omit to list all tasks."
                ),
            },
            "offset": {
                "type": "integer",
                "description": (
                    "Optional character offset to read from (>= 0). When omitted, reads "
                    "incrementally from the last cursor position for this task."
                ),
            },
            "limit": {
                "type": "integer",
                "description": (
                    f"Optional maximum characters to return "
                    f"(default {DEFAULT_LOG_LIMIT_CHARS}, max {MAX_OUTPUT_CHARS})."
                ),
            },
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """List all background tasks or read bounded logs for ``task_id``."""
        manager = ctx.background_tasks
        if manager is None:
            return "Error: background tasks are not available in this context"

        task_id = optional_str(args, "task_id")
        if task_id is None:
            return _format_task_list(manager.list_tasks())
        if not task_id.strip():
            return "Error: task_id must not be empty"
        return _read_task_logs(manager, task_id.strip(), args)


class TaskStopTool:
    """Tool that terminates a running background shell task by task ID."""

    name: str = "TaskStop"
    description: str = "Terminate a running background shell task and its process group by task ID."
    risk_tier: RiskTier = "execute"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["task_id"],
        "properties": {
            "task_id": {
                "type": "string",
                "description": "The background task ID to terminate (e.g. 'bg-1').",
            },
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Terminate ``task_id``'s process group cleanly and report final status."""
        manager = ctx.background_tasks
        if manager is None:
            return "Error: background tasks are not available in this context"

        task_id = require_str(args, "task_id").strip()
        if not task_id:
            return "Error: task_id argument is required"

        try:
            info, was_running = await manager.stop(task_id)
        except BackgroundTaskError as exc:
            return f"Error: {exc}"
        if not was_running:
            return (
                f"Task {info.task_id} was already {info.status} ({_format_exit_and_elapsed(info)})."
            )
        return (
            f"Stopped task {info.task_id} "
            f"(pid {info.pid}, status: {info.status}, {_format_exit_and_elapsed(info)})."
        )


def _read_task_logs(manager: Any, task_id: str, args: dict[str, Any]) -> str:
    offset, offset_error = _resolve_offset(args)
    if offset_error is not None:
        return offset_error
    limit, limit_error = _resolve_limit(args)
    if limit_error is not None:
        return limit_error
    assert limit is not None
    try:
        log_slice = manager.read_output(task_id, offset=offset, limit=limit)
    except BackgroundTaskError as exc:
        return f"Error: {exc}"
    return _format_log_slice(log_slice)


def _resolve_offset(args: dict[str, Any]) -> tuple[int | None, str | None]:
    raw = args.get("offset")
    if raw is None:
        return None, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "Error: offset must be an integer"
    if raw < 0:
        return None, "Error: offset must be a non-negative integer"
    return raw, None


def _resolve_limit(args: dict[str, Any]) -> tuple[int | None, str | None]:
    raw = args.get("limit")
    if raw is None:
        return DEFAULT_LOG_LIMIT_CHARS, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "Error: limit must be an integer"
    if raw <= 0:
        return None, "Error: limit must be a positive integer"
    return min(raw, MAX_OUTPUT_CHARS), None


def _format_task_list(tasks: list[BackgroundTaskInfo]) -> str:
    if not tasks:
        return "No background tasks."
    lines = ["Background tasks:"]
    lines.extend(
        f"- {info.task_id}: status={info.status}, pid={info.pid}, "
        f"{_format_exit_and_elapsed(info)}, chars={info.total_chars}, "
        f"cmd={_format_command_preview(info.command)}"
        for info in tasks
    )
    return "\n".join(lines)


def _format_command_preview(command: str) -> str:
    collapsed = " ".join(command.split())
    if len(collapsed) <= _MAX_LIST_COMMAND_CHARS:
        return collapsed
    return collapsed[: _MAX_LIST_COMMAND_CHARS - 1] + "…"


def _format_log_slice(log_slice: BackgroundLogSlice) -> str:
    info = log_slice.info
    header = (
        f"Task {info.task_id} (status: {info.status}, pid: {info.pid}, "
        f"{_format_exit_and_elapsed(info)}, offset: {log_slice.start_offset}..{log_slice.next_offset}, "
        f"total_chars: {info.total_chars})"
    )
    notes: list[str] = []
    if log_slice.dropped_chars > 0:
        notes.append(
            f"[{log_slice.dropped_chars} earlier char(s) evicted from rolling buffer; "
            f"showing from offset {log_slice.start_offset}]"
        )
    if log_slice.has_more:
        notes.append(
            f'[More output available; call TaskOutput(task_id="{info.task_id}") '
            f"or offset={log_slice.next_offset}]"
        )
    body = log_slice.output or "(no new output)"
    parts = [header, *notes, body]
    return "\n".join(parts)


def _format_exit_and_elapsed(info: BackgroundTaskInfo) -> str:
    exit_part = f"exit={info.returncode}" if info.returncode is not None else "exit=-"
    return f"{exit_part}, elapsed={info.elapsed_seconds:.1f}s"
