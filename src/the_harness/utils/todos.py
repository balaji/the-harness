from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

TodoStatus = Literal["pending", "in_progress", "done"]

VALID_TODO_STATUSES: tuple[TodoStatus, ...] = ("pending", "in_progress", "done")
_VALID_STATUS_SET: frozenset[str] = frozenset(VALID_TODO_STATUSES)
MAX_TODO_ITEMS = 50
TODO_COMPACTION_HEADER = "## Active Todo List (Verbatim)"

_STATUS_MARKERS: dict[TodoStatus, str] = {
    "pending": "[ ]",
    "in_progress": "[~]",
    "done": "[x]",
}


@dataclass(frozen=True)
class TodoItem:
    """Single ordered checklist item tracked on a session."""

    id: str
    content: str
    status: TodoStatus = "pending"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Todo item 'id' must be a non-empty string.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Todo item 'content' must be a non-empty string.")
        if not isinstance(self.status, str) or self.status not in _VALID_STATUS_SET:
            allowed = ", ".join(VALID_TODO_STATUSES)
            raise ValueError(f"Invalid todo status {self.status!r}; expected one of: {allowed}.")
        object.__setattr__(self, "id", self.id.strip())
        object.__setattr__(self, "content", self.content.strip())

    def to_dict(self) -> dict[str, str]:
        """Serialize the todo item to a JSON-compatible dictionary."""
        return {"id": self.id, "content": self.content, "status": self.status}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TodoItem:
        """Deserialize and validate a todo item from a mapping."""
        if not isinstance(data, Mapping):
            raise TypeError("Todo item must be a mapping.")
        return cls(
            id=data.get("id"),  # type: ignore[arg-type]
            content=data.get("content"),  # type: ignore[arg-type]
            status=data.get("status", "pending"),  # type: ignore[arg-type]
        )


def parse_todo_items(raw_items: Any) -> tuple[TodoItem, ...] | str:
    """Validate raw ``todos`` tool input into canonical ``TodoItem`` records or an error."""
    if not isinstance(raw_items, list):
        return "Error: Todo requires a 'todos' array."
    if len(raw_items) > MAX_TODO_ITEMS:
        return f"Error: Todo list exceeds maximum of {MAX_TODO_ITEMS} items."
    items: list[TodoItem] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_items, start=1):
        parsed = _parse_single_item(idx, entry)
        if isinstance(parsed, str):
            return parsed
        if parsed.id in seen_ids:
            return f"Error: Duplicate todo item id {parsed.id!r}."
        seen_ids.add(parsed.id)
        items.append(parsed)
    return tuple(items)


def has_active_todos(items: Sequence[TodoItem]) -> bool:
    """Return whether any item in ``items`` is not yet ``done``."""
    return any(item.status != "done" for item in items)


def count_todo_statuses(items: Sequence[TodoItem]) -> tuple[int, int, int]:
    """Return ``(done, in_progress, pending)`` counts for ``items``."""
    done = sum(1 for item in items if item.status == "done")
    in_progress = sum(1 for item in items if item.status == "in_progress")
    pending = sum(1 for item in items if item.status == "pending")
    return done, in_progress, pending


def format_todo_summary(items: Sequence[TodoItem]) -> str:
    """Format a compact progress summary string for ``items``."""
    if not items:
        return "0 items"
    done, in_progress, pending = count_todo_statuses(items)
    parts = [f"{done}/{len(items)} done"]
    if in_progress:
        parts.append(f"{in_progress} in progress")
    if pending:
        parts.append(f"{pending} pending")
    return ", ".join(parts)


def format_todo_list(
    items: Sequence[TodoItem],
    *,
    previous: Sequence[TodoItem] = (),
) -> str:
    """Format ``items`` as a concise checklist showing any status transitions."""
    if not items:
        return "Todo list cleared (0 items)."
    prev_status = {item.id: item.status for item in previous}
    lines = [f"Updated todo list ({format_todo_summary(items)}):"]
    for item in items:
        marker = _STATUS_MARKERS[item.status]
        old = prev_status.get(item.id)
        transition = f" ({old} -> {item.status})" if old is not None and old != item.status else ""
        lines.append(f"- {marker} {item.id}: {item.content}{transition}")
    return "\n".join(lines)


def format_todo_compaction_block(items: Sequence[TodoItem]) -> str:
    """Format the checklist verbatim for compaction summaries when active items exist."""
    if not items or not has_active_todos(items):
        return ""
    lines = [TODO_COMPACTION_HEADER]
    for item in items:
        marker = _STATUS_MARKERS[item.status]
        lines.append(f"- {marker} `{item.id}` ({item.status}): {item.content}")
    return "\n".join(lines)


def _parse_single_item(idx: int, entry: Any) -> TodoItem | str:
    if not isinstance(entry, dict):
        return f"Error: Todo item #{idx} must be an object."
    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return f"Error: Todo item #{idx} requires a non-empty 'id' string."
    raw_content = entry.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        return f"Error: Todo item #{idx} requires a non-empty 'content' string."
    raw_status = entry.get("status")
    if not isinstance(raw_status, str) or raw_status not in _VALID_STATUS_SET:
        allowed = ", ".join(VALID_TODO_STATUSES)
        return (
            f"Error: Todo item #{idx} ({raw_id.strip()!r}) has invalid status "
            f"{raw_status!r}; expected one of: {allowed}."
        )
    return TodoItem(id=raw_id, content=raw_content, status=raw_status)  # type: ignore[arg-type]
