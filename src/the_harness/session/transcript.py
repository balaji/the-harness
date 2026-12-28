from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from the_harness.session.models import Message, Session, TokenUsage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TRANSCRIPT_VERSION = 1
TRANSCRIPT_FILE_MODE = 0o600
_REPLAY_ERRORS = (
    UnicodeDecodeError,
    json.JSONDecodeError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
)

logger = logging.getLogger(__name__)


class SessionStorageError(ValueError):
    """Raised when a session transcript is missing a header or corrupted mid-file."""


@dataclass
class ReplayedTranscript:
    """Result of replaying an append-only JSONL session transcript."""

    session: Session
    raw_messages: list[Message]
    initial_usage: TokenUsage
    compaction_count: int
    valid_end_offset: int
    had_corrupted_tail: bool
    ends_with_newline: bool


@dataclass
class _ReplayState:
    session_id: str | None = None
    workspace_root: Path | None = None
    created_at: str = ""
    updated_at: str = ""
    initial_usage: TokenUsage = field(default_factory=TokenUsage)
    usage: TokenUsage = field(default_factory=TokenUsage)
    turn_usage: list[TokenUsage] = field(default_factory=list)
    active_messages: list[Message] = field(default_factory=list)
    raw_messages: list[Message] = field(default_factory=list)
    compaction_count: int = 0

    def apply(self, record: Mapping[str, Any]) -> None:
        record_type = record.get("type")
        if record_type == "session_meta":
            self._apply_meta(record)
        elif record_type == "message":
            self._apply_message(record)
        elif record_type == "message_update":
            self._apply_message_update(record)
        elif record_type == "usage":
            self._apply_usage(record)
        elif record_type == "compaction":
            self._apply_compaction(record)
        else:
            raise ValueError(f"Unknown transcript record type: {record_type!r}")

    def _apply_meta(self, record: Mapping[str, Any]) -> None:
        self.session_id = str(record["id"])
        self.workspace_root = Path(str(record["workspace_root"]))
        self.created_at = str(record["created_at"])
        self.updated_at = str(record.get("updated_at") or self.created_at)
        self.initial_usage = TokenUsage.from_dict(record.get("initial_usage") or {})
        self.usage = self.initial_usage

    def _apply_message(self, record: Mapping[str, Any]) -> None:
        message = Message.from_dict(record["message"])
        self.raw_messages.append(message)
        self.active_messages.append(message)
        self.updated_at = str(record.get("updated_at") or message.timestamp)

    def _apply_message_update(self, record: Mapping[str, Any]) -> None:
        index = int(record["index"])
        if index < 0 or index >= len(self.active_messages):
            raise IndexError(f"message_update index out of range: {index}")
        message = Message.from_dict(record["message"])
        self.active_messages[index] = message
        if self.compaction_count == 0 and index < len(self.raw_messages):
            self.raw_messages[index] = message
        if record.get("updated_at"):
            self.updated_at = str(record["updated_at"])

    def _apply_usage(self, record: Mapping[str, Any]) -> None:
        entry = TokenUsage.from_dict(record["usage"])
        self.turn_usage.append(entry)
        cumulative = record.get("cumulative")
        self.usage = (
            TokenUsage.from_dict(cumulative) if cumulative is not None else (self.usage + entry)
        )
        self.updated_at = str(record["updated_at"])

    def _apply_compaction(self, record: Mapping[str, Any]) -> None:
        raw_compacted = record["messages"]
        if not isinstance(raw_compacted, list):
            raise TypeError("Compaction 'messages' must be a list")
        self.active_messages = [Message.from_dict(item) for item in raw_compacted]
        self.compaction_count += 1
        self.updated_at = str(record["updated_at"])

    def to_replayed(
        self,
        path: Path,
        valid_end_offset: int,
        *,
        had_corrupted_tail: bool,
        ends_with_newline: bool,
    ) -> ReplayedTranscript:
        if self.session_id is None or self.workspace_root is None:
            raise SessionStorageError(f"Session transcript {path} has no valid header")
        session = Session(
            id=self.session_id,
            workspace_root=self.workspace_root,
            created_at=self.created_at,
            updated_at=self.updated_at,
            messages=self.active_messages,
            usage=self.usage,
            turn_usage=self.turn_usage,
        )
        return ReplayedTranscript(
            session=session,
            raw_messages=self.raw_messages,
            initial_usage=self.initial_usage,
            compaction_count=self.compaction_count,
            valid_end_offset=valid_end_offset,
            had_corrupted_tail=had_corrupted_tail,
            ends_with_newline=ends_with_newline,
        )


def make_meta_record(
    session: Session, workspace_root: Path, initial_usage: TokenUsage
) -> dict[str, Any]:
    """Build the initial ``session_meta`` JSONL record."""
    return {
        "type": "session_meta",
        "version": TRANSCRIPT_VERSION,
        "id": session.id,
        "workspace_root": str(workspace_root),
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "initial_usage": initial_usage.to_dict(),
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
    usage: TokenUsage, *, updated_at: str, cumulative: TokenUsage | None = None
) -> dict[str, Any]:
    """Build a ``usage`` JSONL record for a newly recorded turn."""
    record: dict[str, Any] = {"type": "usage", "usage": usage.to_dict(), "updated_at": updated_at}
    if cumulative is not None:
        record["cumulative"] = cumulative.to_dict()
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


def append_jsonl_records(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    repair_offset: int | None = None,
    ensure_leading_newline: bool = False,
) -> None:
    """Optionally repair a truncated tail and durably append JSONL records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if repair_offset is not None and path.exists():
        with path.open("r+b") as handle:
            handle.truncate(repair_offset)
            handle.flush()
            os.fsync(handle.fileno())
    payload = _encode_records(records, ensure_leading_newline=ensure_leading_newline)
    if not payload:
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    fd = os.open(path, flags, TRANSCRIPT_FILE_MODE)
    with os.fdopen(fd, "ab") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def replay_transcript(path: Path) -> ReplayedTranscript:
    """Replay a JSONL transcript, tolerating a truncated trailing record."""
    with path.open("rb") as handle:
        raw_lines = handle.readlines()
    state, valid_end_offset, had_corrupted_tail, ends_with_newline = _replay_lines(path, raw_lines)
    return state.to_replayed(
        path,
        valid_end_offset,
        had_corrupted_tail=had_corrupted_tail,
        ends_with_newline=ends_with_newline,
    )


def _replay_lines(path: Path, raw_lines: Sequence[bytes]) -> tuple[_ReplayState, int, bool, bool]:
    last_non_empty = _last_non_empty_index(raw_lines)
    state = _ReplayState()
    offset = 0
    valid_end_offset = 0
    had_corrupted_tail = False
    ends_with_newline = True
    for idx, raw_line in enumerate(raw_lines):
        offset += len(raw_line)
        if not raw_line.strip():
            continue
        try:
            _parse_and_apply(raw_line, state)
        except _REPLAY_ERRORS as exc:
            if idx == last_non_empty:
                logger.warning("Ignoring truncated trailing record in %s: %s", path, exc)
                had_corrupted_tail = True
                break
            raise SessionStorageError(
                f"Corrupted record in session transcript {path}: {exc}"
            ) from exc
        valid_end_offset = offset
        ends_with_newline = raw_line.endswith(b"\n")
    return state, valid_end_offset, had_corrupted_tail, ends_with_newline


def _encode_records(records: Sequence[Mapping[str, Any]], *, ensure_leading_newline: bool) -> bytes:
    if not records:
        return b""
    chunks = [json.dumps(r, separators=(",", ":")).encode("utf-8") + b"\n" for r in records]
    return (b"\n" if ensure_leading_newline else b"") + b"".join(chunks)


def _last_non_empty_index(raw_lines: Sequence[bytes]) -> int:
    for idx in range(len(raw_lines) - 1, -1, -1):
        if raw_lines[idx].strip():
            return idx
    return -1


def _parse_and_apply(raw_line: bytes, state: _ReplayState) -> None:
    record = json.loads(raw_line.decode("utf-8"))
    if not isinstance(record, dict):
        raise TypeError("Transcript record must be a JSON object")
    state.apply(record)
