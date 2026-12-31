from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.utils.todos import (
    MAX_TODO_ITEMS,
    VALID_TODO_STATUSES,
    format_todo_list,
    parse_todo_items,
)

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext


class TodoTool:
    """Built-in tool that manages the session's ordered structured todo checklist."""

    name = "Todo"
    description = (
        "Create or replace the session's ordered task checklist for multi-step work. "
        "Each item has a unique `id`, concise `content`, and `status` in "
        "`pending`, `in_progress`, or `done`. Pass an empty array to clear the list."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": (
                    f"Complete ordered checklist (at most {MAX_TODO_ITEMS} items). "
                    "Replaces the previous checklist state."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Unique identifier for the checklist item.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Short, imperative description of the step.",
                        },
                        "status": {
                            "type": "string",
                            "enum": list(VALID_TODO_STATUSES),
                            "description": "Current item status.",
                        },
                    },
                    "required": ["id", "content", "status"],
                },
            }
        },
        "required": ["todos"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Validate and store ``args['todos']`` on ``ctx``, returning the formatted list."""
        parsed = parse_todo_items(args.get("todos"))
        if isinstance(parsed, str):
            return parsed
        previous = tuple(ctx.todos)
        ctx.todos[:] = parsed
        if ctx.on_todo_update is not None:
            result = ctx.on_todo_update(parsed)
            if inspect.isawaitable(result):
                await result
        return format_todo_list(parsed, previous=previous)
