from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.session.models import Message, Session, TokenUsage
from the_harness.session.transcript import (
    ReplayedTranscript,
    make_compaction_record,
    make_message_record,
    make_message_update_record,
    make_meta_record,
    make_usage_record,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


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


@dataclass
class DeltaPlan:
    """Planned JSONL records and updated raw/compaction tracking state."""

    records: list[dict[str, Any]]
    raw_messages: list[Message]
    compaction_count: int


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
        cumulative = session.usage if (idx == last_idx and projected != session.usage) else None
        records.append(
            make_usage_record(entry, updated_at=session.updated_at, cumulative=cumulative)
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
