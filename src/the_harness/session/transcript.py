from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from the_harness.session.models import Message, Session, TokenUsage
from the_harness.utils.todos import TodoItem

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
    model_usage: dict[str, TokenUsage] = field(default_factory=dict)
    model_turns: dict[str, int] = field(default_factory=dict)
    active_messages: list[Message] = field(default_factory=list)
    raw_messages: list[Message] = field(default_factory=list)
    compaction_count: int = 0
    todos: list[TodoItem] = field(default_factory=list)
    backend_transport: str | None = None
    backend_provider: str | None = None
    backend_session_id: str | None = None

    def apply(self, record: Mapping[str, Any]) -> None:
        record_type = record.get("type")
        if record_type == "session_meta":
            self._apply_meta(record)
        elif record_type == "backend_meta":
            self._apply_backend_meta(record)
        elif record_type == "todos":
            self._apply_todos(record)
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
        raw_model_usage = record.get("model_usage") or {}
        raw_model_turns = record.get("model_turns") or {}
        self.model_usage = {k: TokenUsage.from_dict(v) for k, v in raw_model_usage.items()}
        self.model_turns = {k: int(v) for k, v in raw_model_turns.items()}
        self.todos = [TodoItem.from_dict(item) for item in record.get("todos") or ()]
        self._set_backend_meta(record)

    def _apply_todos(self, record: Mapping[str, Any]) -> None:
        raw_todos = record.get("todos")
        if not isinstance(raw_todos, list):
            raise TypeError("Todos record 'todos' must be a list")
        self.todos = [TodoItem.from_dict(item) for item in raw_todos]
        if record.get("updated_at"):
            self.updated_at = str(record["updated_at"])

    def _apply_backend_meta(self, record: Mapping[str, Any]) -> None:
        self._set_backend_meta(record)
        if record.get("updated_at"):
            self.updated_at = str(record["updated_at"])

    def _set_backend_meta(self, record: Mapping[str, Any]) -> None:
        raw_transport = record.get("backend_transport")
        raw_provider = record.get("backend_provider")
        raw_backend_sid = record.get("backend_session_id")
        self.backend_transport = str(raw_transport) if raw_transport is not None else None
        self.backend_provider = str(raw_provider) if raw_provider is not None else None
        self.backend_session_id = str(raw_backend_sid) if raw_backend_sid is not None else None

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
        if "model_usage" in record:
            raw_model_usage = record["model_usage"] or {}
            self.model_usage = {k: TokenUsage.from_dict(v) for k, v in raw_model_usage.items()}
        if "model_turns" in record:
            raw_model_turns = record["model_turns"] or {}
            self.model_turns = {k: int(v) for k, v in raw_model_turns.items()}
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
            model_usage=self.model_usage,
            model_turns=self.model_turns,
            todos=self.todos,
            backend_transport=self.backend_transport,
            backend_provider=self.backend_provider,
            backend_session_id=self.backend_session_id,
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
