from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from the_harness.session.models import Message, Session, TokenUsage
from the_harness.utils.files import atomic_write_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

INDEX_VERSION = 1
DEFAULT_TITLE_MAX_LENGTH = 120
INDEX_FILE_MODE = 0o600

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionSummary:
    """Compact metadata describing a persisted workspace session."""

    id: str
    workspace_root: Path
    title: str
    created_at: str
    updated_at: str
    turn_count: int
    usage: TokenUsage
    backend_transport: str | None = None
    backend_provider: str | None = None
    backend_session_id: str | None = None

    @property
    def estimated_cost(self) -> float | None:
        """Return the cumulative estimated USD cost, if available."""
        return self.usage.estimated_cost

    def to_dict(self) -> dict[str, Any]:
        """Serialize the summary to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "id": self.id,
            "workspace_root": str(self.workspace_root),
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "turn_count": self.turn_count,
            "usage": self.usage.to_dict(),
        }
        if self.backend_transport is not None:
            data["backend_transport"] = self.backend_transport
        if self.backend_provider is not None:
            data["backend_provider"] = self.backend_provider
        if self.backend_session_id is not None:
            data["backend_session_id"] = self.backend_session_id
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionSummary:
        """Deserialize a session summary from a dictionary."""
        raw_transport = data.get("backend_transport")
        raw_provider = data.get("backend_provider")
        raw_backend_sid = data.get("backend_session_id")
        return cls(
            id=str(data["id"]),
            workspace_root=Path(str(data["workspace_root"])),
            title=str(data.get("title", "")),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            turn_count=int(data["turn_count"]),
            usage=TokenUsage.from_dict(data.get("usage") or {}),
            backend_transport=str(raw_transport) if raw_transport is not None else None,
            backend_provider=str(raw_provider) if raw_provider is not None else None,
            backend_session_id=str(raw_backend_sid) if raw_backend_sid is not None else None,
        )


def extract_title(
    messages: Sequence[Message],
    max_length: int = DEFAULT_TITLE_MAX_LENGTH,
) -> str:
    """Return a normalized preview of the first non-empty user message."""
    for message in messages:
        if message.role != "user":
            continue
        collapsed = " ".join(message.text_content.split())
        if not collapsed and message.images:
            collapsed = message.images[0].format_summary()
        if not collapsed:
            continue
        if len(collapsed) <= max_length:
            return collapsed
        if max_length < 4:
            return collapsed[:max_length]
        return f"{collapsed[: max_length - 3].rstrip()}..."
    return ""


def count_turns(messages: Sequence[Message], turn_usage: Sequence[TokenUsage]) -> int:
    """Return the turn count from recorded usage entries or assistant messages."""
    assistant_turns = sum(1 for msg in messages if msg.role == "assistant")
    return max(len(turn_usage), assistant_turns)


def derive_session_summary(
    session: Session,
    *,
    raw_messages: Sequence[Message] | None = None,
    title: str | None = None,
) -> SessionSummary:
    """Build a ``SessionSummary`` using raw transcript messages when available."""
    source_messages = raw_messages if raw_messages is not None else session.messages
    resolved_title = extract_title(source_messages) if title is None else title
    return SessionSummary(
        id=session.id,
        workspace_root=session.workspace_root.expanduser().resolve(),
        title=resolved_title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        turn_count=count_turns(source_messages, session.turn_usage),
        usage=session.usage,
        backend_transport=session.backend_transport,
        backend_provider=session.backend_provider,
        backend_session_id=session.backend_session_id,
    )


def sort_summaries_by_recency(summaries: Iterable[SessionSummary]) -> list[SessionSummary]:
    """Return summaries ordered newest-first by ``updated_at`` and ``created_at``."""
    return sorted(
        summaries,
        key=lambda entry: (
            _parse_iso_timestamp(entry.updated_at),
            _parse_iso_timestamp(entry.created_at),
            entry.id,
        ),
        reverse=True,
    )


def read_workspace_index(index_path: Path) -> dict[str, SessionSummary] | None:
    """Read and validate ``index.json``, returning ``None`` if missing or invalid."""
    if not index_path.exists():
        return None
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        return _parse_index_payload(raw)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Failed to read session index %s: %s", index_path, exc)
        return None


def write_workspace_index(
    index_path: Path,
    workspace_root: Path,
    entries: Mapping[str, SessionSummary],
) -> None:
    """Atomically write the workspace session metadata index."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": INDEX_VERSION,
        "workspace_root": str(workspace_root),
        "sessions": {session_id: summary.to_dict() for session_id, summary in entries.items()},
    }
    serialized = f"{json.dumps(payload, indent=2, sort_keys=True)}\n"
    atomic_write_text(index_path, serialized, mode=INDEX_FILE_MODE)


def _parse_index_payload(raw: Any) -> dict[str, SessionSummary]:
    if not isinstance(raw, dict) or raw.get("version") != INDEX_VERSION:
        raise ValueError("Unsupported or malformed session index header")
    sessions = raw.get("sessions")
    if not isinstance(sessions, dict):
        raise TypeError("Session index 'sessions' field must be a mapping")
    return {
        str(session_id): SessionSummary.from_dict(entry) for session_id, entry in sessions.items()
    }


def _parse_iso_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
