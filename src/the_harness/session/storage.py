from __future__ import annotations

import hashlib
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from the_harness.session.delta import (
    DeltaPlan,
    SyncState,
    build_initial_records,
    build_usage_records,
    compute_message_delta,
    make_backend_meta_record,
    make_compaction_record,
    make_todos_record,
    state_from_replay,
)
from the_harness.session.index import (
    SessionSummary,
    derive_session_summary,
    read_workspace_index,
    sort_summaries_by_recency,
    write_workspace_index,
)
from the_harness.session.transcript import (
    SessionStorageError,
    append_jsonl_records,
    replay_transcript,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.session.models import Message, Session, TokenUsage

DEFAULT_SESSIONS_SUBDIR = Path(".local") / "share" / "the-harness" / "sessions"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

logger = logging.getLogger(__name__)


def default_sessions_dir() -> Path:
    """Return the default local session storage root directory."""
    return Path.home() / DEFAULT_SESSIONS_SUBDIR


def canonical_workspace_root(workspace_root: Path | str) -> Path:
    """Return the canonical, symlink-resolved path for ``workspace_root``."""
    return Path(workspace_root).expanduser().resolve()


def workspace_key(workspace_root: Path | str) -> str:
    """Return a collision-free storage key for a canonical workspace path."""
    canonical = os.fspath(canonical_workspace_root(workspace_root))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SessionStore:
    """Crash-safe, workspace-keyed local persistence backed by JSONL and an atomic index."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = (
            base_dir.expanduser().resolve() if base_dir is not None else _resolve_default_base_dir()
        )
        self._sync_cache: dict[tuple[Path, str], SyncState] = {}

    @property
    def base_dir(self) -> Path:
        """Return the root directory under which workspace sessions are stored."""
        return self._base_dir

    def workspace_dir(self, workspace_root: Path | str) -> Path:
        """Return the storage directory for the given workspace."""
        return self._base_dir / workspace_key(workspace_root)

    def session_path(self, workspace_root: Path | str, session_id: str) -> Path:
        """Return the transcript path for ``session_id`` inside ``workspace_root``."""
        _validate_session_id(session_id)
        return self.workspace_dir(workspace_root) / f"{session_id}.jsonl"

    def index_path(self, workspace_root: Path | str) -> Path:
        """Return the metadata index path for ``workspace_root``."""
        return self.workspace_dir(workspace_root) / "index.json"

    def save_session(self, session: Session) -> SessionSummary:
        """Durably persist ``session`` incrementally and update the workspace index."""
        _validate_session_id(session.id)
        canonical_root = canonical_workspace_root(session.workspace_root)
        path = self.session_path(canonical_root, session.id)
        if not path.exists():
            return self._write_new_session(path, canonical_root, session)
        return self._append_session_delta(path, canonical_root, session)

    def record_compaction(
        self,
        session: Session,
        compacted_messages: Sequence[Message],
        *,
        summary: str | None = None,
    ) -> SessionSummary:
        """Persist pre-compaction history, then append a compaction view replacement."""
        self.save_session(session)
        canonical_root = canonical_workspace_root(session.workspace_root)
        path = self.session_path(canonical_root, session.id)
        persisted, _, _ = self._resolve_persisted_state(path, canonical_root, session.id)
        compacted_list = list(compacted_messages)
        updated_at = datetime.now(UTC).isoformat()
        record = make_compaction_record(compacted_list, updated_at=updated_at, summary=summary)
        append_jsonl_records(path, [record])
        session.messages = compacted_list
        session.updated_at = updated_at
        plan = DeltaPlan([], persisted.raw_messages, persisted.compaction_count + 1)
        self._store_sync_state(path, session, plan, persisted.initial_usage)
        try:
            return self._upsert_index(canonical_root, session, persisted.raw_messages)
        except OSError as exc:
            logger.warning(
                "Compaction persisted for session %s, but failed to update index: %s",
                session.id,
                exc,
            )
            return derive_session_summary(session, raw_messages=persisted.raw_messages)

    def load_session(self, workspace_root: Path | str, session_id: str) -> Session:
        """Load the active view of ``session_id`` for ``workspace_root``."""
        return replay_transcript(self.session_path(workspace_root, session_id)).session

    def load_raw_messages(self, workspace_root: Path | str, session_id: str) -> list[Message]:
        """Load the full uncompacted raw message transcript for ``session_id``."""
        return replay_transcript(self.session_path(workspace_root, session_id)).raw_messages

    def list_sessions(self, workspace_root: Path | str) -> list[SessionSummary]:
        """Return workspace session summaries ordered by recency using the index."""
        canonical_root = canonical_workspace_root(workspace_root)
        return sort_summaries_by_recency(self._load_or_rebuild_index(canonical_root).values())

    def get_summary(self, workspace_root: Path | str, session_id: str) -> SessionSummary | None:
        """Return the indexed summary for ``session_id``, or ``None`` if absent."""
        _validate_session_id(session_id)
        canonical_root = canonical_workspace_root(workspace_root)
        return self._load_or_rebuild_index(canonical_root).get(session_id)

    def delete_session(self, workspace_root: Path | str, session_id: str) -> bool:
        """Delete a session transcript and remove its workspace index entry."""
        canonical_root = canonical_workspace_root(workspace_root)
        path = self.session_path(canonical_root, session_id)
        self._sync_cache.pop((canonical_root, session_id), None)
        existed = path.exists()
        if existed:
            path.unlink()
        index_file = self.index_path(canonical_root)
        entries = read_workspace_index(index_file)
        if entries is not None and session_id in entries:
            entries.pop(session_id)
            write_workspace_index(index_file, canonical_root, entries)
            return True
        return existed

    def _write_new_session(
        self, path: Path, canonical_root: Path, session: Session
    ) -> SessionSummary:
        records, initial_usage = build_initial_records(session, canonical_root)
        append_jsonl_records(path, records)
        raw_messages = list(session.messages)
        plan = DeltaPlan([], raw_messages, 0)
        self._store_sync_state(path, session, plan, initial_usage)
        return self._upsert_index(canonical_root, session, raw_messages)

    def _append_session_delta(
        self, path: Path, canonical_root: Path, session: Session
    ) -> SessionSummary:
        persisted, repair_offset, ensure_newline = self._resolve_persisted_state(
            path, canonical_root, session.id
        )
        new_dicts = [msg.to_dict() for msg in session.messages]
        delta = compute_message_delta(persisted, session.messages, new_dicts, session.updated_at)
        delta.records.extend(
            build_usage_records(session, persisted.turn_usage_count, persisted.usage)
        )
        current_todos = tuple(session.todos)
        if current_todos != persisted.todos:
            delta.records.append(make_todos_record(current_todos, updated_at=session.updated_at))
        current_backend_meta = (
            session.backend_transport,
            session.backend_provider,
            session.backend_session_id,
        )
        if current_backend_meta != persisted.backend_meta:
            delta.records.append(make_backend_meta_record(session, updated_at=session.updated_at))
        if (
            not delta.records
            and repair_offset is None
            and session.updated_at == persisted.updated_at
            and session.usage == persisted.usage
        ):
            return self._ensure_indexed(canonical_root, session, persisted.raw_messages)
        append_jsonl_records(
            path,
            delta.records,
            repair_offset=repair_offset,
            ensure_leading_newline=ensure_newline,
        )
        self._store_sync_state(path, session, delta, persisted.initial_usage)
        return self._upsert_index(canonical_root, session, delta.raw_messages)

    def _resolve_persisted_state(
        self, path: Path, canonical_root: Path, session_id: str
    ) -> tuple[SyncState, int | None, bool]:
        st = path.stat()
        cached = self._sync_cache.get((canonical_root, session_id))
        if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
            return cached, None, False
        replayed = replay_transcript(path)
        state = state_from_replay(replayed, st.st_mtime_ns, st.st_size)
        self._sync_cache[(canonical_root, session_id)] = state
        repair_offset = replayed.valid_end_offset if replayed.had_corrupted_tail else None
        return state, repair_offset, (not replayed.ends_with_newline)

    def _store_sync_state(
        self,
        path: Path,
        session: Session,
        plan: DeltaPlan,
        initial_usage: TokenUsage,
    ) -> None:
        st = path.stat()
        canonical_root = canonical_workspace_root(session.workspace_root)
        self._sync_cache[(canonical_root, session.id)] = SyncState(
            active_dicts=[msg.to_dict() for msg in session.messages],
            raw_messages=plan.raw_messages,
            turn_usage_count=len(session.turn_usage),
            compaction_count=plan.compaction_count,
            initial_usage=initial_usage,
            updated_at=session.updated_at,
            usage=session.usage,
            mtime_ns=st.st_mtime_ns,
            size=st.st_size,
            todos=tuple(session.todos),
            backend_meta=(
                session.backend_transport,
                session.backend_provider,
                session.backend_session_id,
            ),
        )

    def _load_or_rebuild_index(self, canonical_root: Path) -> dict[str, SessionSummary]:
        entries = read_workspace_index(self.index_path(canonical_root))
        if entries is not None:
            return entries
        if not self.workspace_dir(canonical_root).is_dir():
            return {}
        return self._rebuild_workspace_index(canonical_root)

    def _rebuild_workspace_index(self, canonical_root: Path) -> dict[str, SessionSummary]:
        entries: dict[str, SessionSummary] = {}
        for transcript_path in sorted(self.workspace_dir(canonical_root).glob("*.jsonl")):
            try:
                replayed = replay_transcript(transcript_path)
            except (OSError, SessionStorageError) as exc:
                logger.warning(
                    "Skipping unreadable session transcript %s: %s", transcript_path, exc
                )
                continue
            entries[replayed.session.id] = derive_session_summary(
                replayed.session, raw_messages=replayed.raw_messages
            )
        write_workspace_index(self.index_path(canonical_root), canonical_root, entries)
        return entries

    def _upsert_index(
        self, canonical_root: Path, session: Session, raw_messages: Sequence[Message]
    ) -> SessionSummary:
        summary = derive_session_summary(session, raw_messages=raw_messages)
        entries = self._load_or_rebuild_index(canonical_root)
        entries[session.id] = summary
        write_workspace_index(self.index_path(canonical_root), canonical_root, entries)
        return summary

    def _ensure_indexed(
        self, canonical_root: Path, session: Session, raw_messages: Sequence[Message]
    ) -> SessionSummary:
        entries = read_workspace_index(self.index_path(canonical_root))
        if entries is not None and session.id in entries:
            return entries[session.id]
        return self._upsert_index(canonical_root, session, raw_messages)


def _resolve_default_base_dir() -> Path:
    return default_sessions_dir()


def _validate_session_id(session_id: str) -> None:
    if not _SESSION_ID_RE.match(session_id):
        raise ValueError(f"Invalid session id: {session_id!r}")
