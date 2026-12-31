from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.session.models import Message, Session, TokenUsage
from the_harness.session.transcript import TRANSCRIPT_VERSION, ReplayedTranscript

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from the_harness.utils.todos import TodoItem


@dataclass
class SyncState:
    """In-memory snapshot of the last persisted transcript state."""

    active_dicts: list[dict[str, Any]]
    raw_messages: list[Message]
    turn_usage_count: int
    compaction_count: int
    initial_usage: TokenUsage
    updated_at: str
    usage: TokenUsage
    mtime_ns: int
    size: int
    todos: tuple[TodoItem, ...] = ()
    backend_meta: tuple[str | None, str | None, str | None] = (None, None, None)


@dataclass
class DeltaPlan:
    """Planned JSONL records and updated raw/compaction tracking state."""

    records: list[dict[str, Any]]
    raw_messages: list[Message]
    compaction_count: int


def make_meta_record(
    session: Session, workspace_root: Path, initial_usage: TokenUsage
) -> dict[str, Any]:
    """Build the initial ``session_meta`` JSONL record."""
    record: dict[str, Any] = {
        "type": "session_meta",
        "version": TRANSCRIPT_VERSION,
        "id": session.id,
        "workspace_root": str(workspace_root),
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "initial_usage": initial_usage.to_dict(),
    }
    if not session.turn_usage and session.model_usage:
        record["model_usage"] = {k: v.to_dict() for k, v in session.model_usage.items()}
    if not session.turn_usage and session.model_turns:
        record["model_turns"] = dict(session.model_turns)
    if session.todos:
        record["todos"] = [item.to_dict() for item in session.todos]
    if session.backend_transport is not None:
        record["backend_transport"] = session.backend_transport
    if session.backend_provider is not None:
        record["backend_provider"] = session.backend_provider
    if session.backend_session_id is not None:
        record["backend_session_id"] = session.backend_session_id
    return record


def make_todos_record(todos: Sequence[TodoItem], *, updated_at: str) -> dict[str, Any]:
    """Build a ``todos`` JSONL record persisting the session's structured checklist."""
    return {
        "type": "todos",
        "todos": [item.to_dict() for item in todos],
        "updated_at": updated_at,
    }


def make_backend_meta_record(session: Session, *, updated_at: str) -> dict[str, Any]:
    """Build a ``backend_meta`` JSONL record persisting CLI backend session identity."""
    return {
        "type": "backend_meta",
        "backend_transport": session.backend_transport,
        "backend_provider": session.backend_provider,
        "backend_session_id": session.backend_session_id,
        "updated_at": updated_at,
    }


def make_message_record(message: Message, *, updated_at: str | None = None) -> dict[str, Any]:
    """Build an append-only ``message`` JSONL record."""
    record: dict[str, Any] = {"type": "message", "message": message.to_dict()}
    if updated_at is not None and updated_at != message.timestamp:
        record["updated_at"] = updated_at
    return record


def make_message_update_record(
    index: int, message: Message, *, updated_at: str | None = None
) -> dict[str, Any]:
    """Build a ``message_update`` JSONL record for in-place message updates."""
    record: dict[str, Any] = {
        "type": "message_update",
        "index": index,
        "message": message.to_dict(),
    }
    if updated_at is not None:
        record["updated_at"] = updated_at
    return record


def make_usage_record(
    usage: TokenUsage,
    *,
    updated_at: str,
    cumulative: TokenUsage | None = None,
    model_usage: Mapping[str, TokenUsage] | None = None,
    model_turns: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build a ``usage`` JSONL record for a newly recorded turn."""
    record: dict[str, Any] = {"type": "usage", "usage": usage.to_dict(), "updated_at": updated_at}
    if cumulative is not None:
        record["cumulative"] = cumulative.to_dict()
    if model_usage:
        record["model_usage"] = {k: v.to_dict() for k, v in model_usage.items()}
    if model_turns:
        record["model_turns"] = dict(model_turns)
    return record


def make_compaction_record(
    messages: Sequence[Message], *, updated_at: str, summary: str | None = None
) -> dict[str, Any]:
    """Build a ``compaction`` JSONL record replacing only the active view."""
    record: dict[str, Any] = {
        "type": "compaction",
        "messages": [msg.to_dict() for msg in messages],
        "updated_at": updated_at,
    }
    if summary is not None:
        record["summary"] = summary
    return record


def state_from_replay(replayed: ReplayedTranscript, mtime_ns: int, size: int) -> SyncState:
    """Build a ``SyncState`` snapshot from a replayed transcript."""
    return SyncState(
        active_dicts=[msg.to_dict() for msg in replayed.session.messages],
        raw_messages=list(replayed.raw_messages),
        turn_usage_count=len(replayed.session.turn_usage),
        compaction_count=replayed.compaction_count,
        initial_usage=replayed.initial_usage,
        updated_at=replayed.session.updated_at,
        usage=replayed.session.usage,
        mtime_ns=mtime_ns,
        size=size,
        todos=tuple(replayed.session.todos),
        backend_meta=(
            replayed.session.backend_transport,
            replayed.session.backend_provider,
            replayed.session.backend_session_id,
        ),
    )


def build_initial_records(
    session: Session,
    workspace_root: Path,
) -> tuple[list[dict[str, Any]], TokenUsage]:
    """Build the initial meta, message, and usage records for a new transcript."""
    initial_usage = TokenUsage() if session.turn_usage else session.usage
    records: list[dict[str, Any]] = [make_meta_record(session, workspace_root, initial_usage)]
    last_idx = len(session.messages) - 1
    for idx, msg in enumerate(session.messages):
        msg_updated_at = (
            session.updated_at if (idx == last_idx and not session.turn_usage) else None
        )
        records.append(make_message_record(msg, updated_at=msg_updated_at))
    records.extend(build_usage_records(session, 0, initial_usage))
    return records, initial_usage


def build_usage_records(
    session: Session,
    start_index: int,
    base_usage: TokenUsage,
) -> list[dict[str, Any]]:
    """Build JSONL ``usage`` records for newly appended ``turn_usage`` entries."""
    new_entries = session.turn_usage[start_index:]
    if not new_entries:
        return []
    projected = base_usage
    for entry in new_entries:
        projected = projected + entry
    records: list[dict[str, Any]] = []
    last_idx = len(new_entries) - 1
    for idx, entry in enumerate(new_entries):
        is_last = idx == last_idx
        cumulative = session.usage if (is_last and projected != session.usage) else None
        records.append(
            make_usage_record(
                entry,
                updated_at=session.updated_at,
                cumulative=cumulative,
                model_usage=(session.model_usage or None) if is_last else None,
                model_turns=(session.model_turns or None) if is_last else None,
            )
        )
    return records


def compute_message_delta(
    persisted: SyncState,
    messages: Sequence[Message],
    new_dicts: list[dict[str, Any]],
    updated_at: str,
) -> DeltaPlan:
    """Compute minimal JSONL records to transition from ``persisted`` to ``messages``."""
    old_dicts = persisted.active_dicts
    old_len = len(old_dicts)
    if len(new_dicts) >= old_len and new_dicts[:old_len] == old_dicts:
        suffix = list(messages[old_len:])
        records = [make_message_record(msg, updated_at=updated_at) for msg in suffix]
        return DeltaPlan(records, [*persisted.raw_messages, *suffix], persisted.compaction_count)

    tool_update_idx = _single_tool_update_index(old_dicts, new_dicts)
    if tool_update_idx is not None:
        raw_messages = list(persisted.raw_messages)
        if persisted.compaction_count == 0 and tool_update_idx < len(raw_messages):
            raw_messages[tool_update_idx] = messages[tool_update_idx]
        suffix = list(messages[old_len:])
        raw_messages.extend(suffix)
        records = [
            make_message_update_record(
                tool_update_idx, messages[tool_update_idx], updated_at=updated_at
            ),
            *(make_message_record(msg, updated_at=updated_at) for msg in suffix),
        ]
        return DeltaPlan(records, raw_messages, persisted.compaction_count)

    record = make_compaction_record(messages, updated_at=updated_at)
    return DeltaPlan([record], list(persisted.raw_messages), persisted.compaction_count + 1)


def _single_tool_update_index(
    old_dicts: Sequence[dict[str, Any]],
    new_dicts: Sequence[dict[str, Any]],
) -> int | None:
    if len(new_dicts) < len(old_dicts):
        return None
    diff_indices = [idx for idx, old_msg in enumerate(old_dicts) if old_msg != new_dicts[idx]]
    if len(diff_indices) != 1:
        return None
    idx = diff_indices[0]
    old_msg = old_dicts[idx]
    new_msg = new_dicts[idx]
    if (
        old_msg.get("role") == "tool"
        and new_msg.get("role") == "tool"
        and old_msg.get("tool_call_id") == new_msg.get("tool_call_id")
    ):
        return idx
    return None
