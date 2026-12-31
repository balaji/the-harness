from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from the_harness.runtime.events import ToolCallResult
from the_harness.utils.files import resolve_tool_path

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from the_harness.runtime.tool_execution import ToolExecutionContext
    from the_harness.session import ToolCallRecord
    from the_harness.tools import Tool

AccessMode = Literal["read", "write", "barrier"]

_PATH_WRITE_TOOLS: frozenset[str] = frozenset({"Write", "Edit"})
_DEFAULT_ROOT_READ_TOOLS: frozenset[str] = frozenset({"Glob", "Grep"})
_BARRIER_READ_TOOLS: frozenset[str] = frozenset({"Skill", "Subagent", "AskQuestion", "Todo"})


@dataclass(frozen=True)
class CallAccess:
    """Resolved concurrency classification and canonical paths for a tool call."""

    mode: AccessMode
    paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class BatchItem:
    """Prepared tool call entry scheduled inside a single execution batch."""

    tool_call: ToolCallRecord
    access: CallAccess
    tool: Tool | None = None
    args: dict[str, Any] | None = None
    immediate_event: ToolCallResult | None = None


def build_next_batch(
    turn: int,
    tool_calls: Sequence[ToolCallRecord],
    start_index: int,
    exec_ctx: ToolExecutionContext,
) -> list[BatchItem]:
    """Build the next conflict-free batch starting at ``start_index``."""
    first = _prepare_batch_item(turn, tool_calls[start_index], exec_ctx)
    batch = [first]
    if first.access.mode == "barrier":
        return batch

    seen_read: list[Path] = []
    seen_write: list[Path] = []
    _record_access_paths(first.access, seen_read, seen_write)
    idx = start_index + 1
    while idx < len(tool_calls):
        item = _prepare_batch_item(turn, tool_calls[idx], exec_ctx)
        if _conflicts_with_batch(item.access, seen_read, seen_write):
            break
        batch.append(item)
        _record_access_paths(item.access, seen_read, seen_write)
        idx += 1
    return batch


def _prepare_batch_item(
    turn: int,
    tool_call: ToolCallRecord,
    exec_ctx: ToolExecutionContext,
) -> BatchItem:
    if tool_call.type != "function":
        return _barrier_error_item(
            turn,
            tool_call,
            name=tool_call.type,
            result=f"Error: unsupported tool call type '{tool_call.type}'",
        )
    tool, args, prep_error = exec_ctx.registry.prepare_call(tool_call.name, tool_call.arguments)
    if prep_error is not None:
        return _barrier_error_item(turn, tool_call, name=tool_call.name, result=prep_error)
    assert tool is not None and args is not None
    if exec_ctx.hook_runner is not None and exec_ctx.hook_runner.has_tool_hooks(tool.name):
        access = CallAccess("barrier")
    else:
        access = _classify_call_access(tool, args, exec_ctx.ctx.workspace_root)
    return BatchItem(tool_call=tool_call, access=access, tool=tool, args=args)


def _barrier_error_item(
    turn: int,
    tool_call: ToolCallRecord,
    *,
    name: str,
    result: str,
) -> BatchItem:
    return BatchItem(
        tool_call=tool_call,
        access=CallAccess("barrier"),
        immediate_event=ToolCallResult(
            turn=turn,
            tool_call_id=tool_call.id,
            name=name,
            result=result,
            is_error=True,
            status="error",
        ),
    )


def _classify_call_access(tool: Tool, args: dict[str, Any], workspace_root: Path) -> CallAccess:
    if tool.risk_tier == "execute" or tool.name in _BARRIER_READ_TOOLS:
        return CallAccess("barrier")
    if tool.risk_tier == "write":
        if tool.name not in _PATH_WRITE_TOOLS:
            return CallAccess("barrier")
        resolved = _resolve_required_arg_path(args, "file_path", workspace_root)
        return CallAccess("barrier") if resolved is None else CallAccess("write", (resolved,))
    return _classify_read_access(tool.name, args, workspace_root)


def _classify_read_access(tool_name: str, args: dict[str, Any], workspace_root: Path) -> CallAccess:
    if tool_name == "Read":
        resolved = _resolve_required_arg_path(args, "file_path", workspace_root)
        return CallAccess("barrier") if resolved is None else CallAccess("read", (resolved,))
    if tool_name == "LSP":
        return _classify_lsp_access(args, workspace_root)
    if tool_name in _DEFAULT_ROOT_READ_TOOLS:
        return _classify_search_access(args, workspace_root)
    return CallAccess("read")


def _classify_lsp_access(args: dict[str, Any], workspace_root: Path) -> CallAccess:
    target = _resolve_required_arg_path(args, "filePath", workspace_root)
    if target is None:
        return CallAccess("barrier")
    if args.get("operation") == "findReferences":
        root = _safe_resolve_root(workspace_root)
        return CallAccess("barrier") if root is None else CallAccess("read", (target, root))
    return CallAccess("read", (target,))


def _classify_search_access(args: dict[str, Any], workspace_root: Path) -> CallAccess:
    raw = args.get("path")
    if raw is None:
        root = _safe_resolve_root(workspace_root)
        return CallAccess("barrier") if root is None else CallAccess("read", (root,))
    if not isinstance(raw, str) or not raw.strip():
        return CallAccess("barrier")
    resolved = _safe_resolve_path(raw, workspace_root)
    return CallAccess("barrier") if resolved is None else CallAccess("read", (resolved,))


def _resolve_required_arg_path(args: dict[str, Any], key: str, workspace_root: Path) -> Path | None:
    raw = args.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _safe_resolve_path(raw, workspace_root)


def _safe_resolve_path(raw: str, workspace_root: Path) -> Path | None:
    if "\x00" in raw:
        return None
    try:
        resolved = resolve_tool_path(raw, workspace_root)
        if any(part.is_symlink() for part in (resolved, *resolved.parents)):
            return None
    except OSError, RuntimeError, ValueError:
        return None
    return resolved


def _safe_resolve_root(workspace_root: Path) -> Path | None:
    try:
        resolved = workspace_root.resolve()
        if any(part.is_symlink() for part in (resolved, *resolved.parents)):
            return None
    except OSError, RuntimeError, ValueError:
        return None
    return resolved


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _conflicts_with_batch(
    access: CallAccess,
    seen_read: Sequence[Path],
    seen_write: Sequence[Path],
) -> bool:
    if access.mode == "barrier":
        return True
    if access.mode == "write":
        return any(
            _paths_overlap(path, other)
            for path in access.paths
            for other in (*seen_read, *seen_write)
        )
    return any(_paths_overlap(path, other) for path in access.paths for other in seen_write)


def _record_access_paths(
    access: CallAccess,
    seen_read: list[Path],
    seen_write: list[Path],
) -> None:
    if access.mode == "write":
        seen_write.extend(access.paths)
    elif access.mode == "read":
        seen_read.extend(access.paths)
