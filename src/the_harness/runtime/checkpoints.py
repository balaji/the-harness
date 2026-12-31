from __future__ import annotations

import logging
import shutil
import stat
import tempfile
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from the_harness.utils.files import (
    FileSnapshot,
    atomic_write_bytes,
    capture_file_snapshot,
    sha256_bytes,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)
_TEMP_PREFIX = "the-harness-checkpoints-"
_DEFAULT_FILE_MODE = 0o644


class LspNotifier(Protocol):
    """Minimal LSP notification surface needed after checkpoint rollback."""

    def notify_document_change(self, file_name: str) -> None:
        """Notify the LSP server that ``file_name`` was restored or modified."""
        ...

    def notify_document_close(self, file_name: str) -> None:
        """Notify the LSP server that ``file_name`` was deleted or closed."""
        ...


@dataclass(frozen=True)
class FileCheckpointEntry:
    """Pre-turn filesystem state captured before a file's first mutation in a turn."""

    path: Path
    existed: bool
    sha256: str | None = None
    mode: int | None = None


@dataclass(frozen=True)
class TurnCheckpoint:
    """Collection of pre-turn file states recorded during a single user turn."""

    entries: tuple[FileCheckpointEntry, ...]
    user_turn: int | None = None


@dataclass(frozen=True)
class UndoResult:
    """Outcome of rolling back the most recent checkpointed turn."""

    restored: tuple[Path, ...] = ()
    deleted: tuple[Path, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def changed_paths(self) -> tuple[Path, ...]:
        """Return all paths restored or deleted by the rollback."""
        return self.restored + self.deleted


class CheckpointStore:
    """In-memory LIFO stack of per-turn file checkpoints backed by off-workspace blobs."""

    def __init__(self, *, storage_dir: Path | None = None) -> None:
        self._explicit_storage_dir = storage_dir
        self._storage_dir: Path | None = storage_dir
        self._storage_finalizer: weakref.finalize[[Path], None] | None = None
        self._stack: list[TurnCheckpoint] = []
        self._active_turn: dict[Path, FileCheckpointEntry] | None = None
        self._active_user_turn: int | None = None
        self._turn_depth = 0
        self._lock = threading.RLock()

    @property
    def depth(self) -> int:
        """Return the number of checkpointed turns available for rollback."""
        with self._lock:
            return len(self._stack)

    @property
    def has_checkpoints(self) -> bool:
        """Return whether at least one turn checkpoint is available to undo."""
        with self._lock:
            return bool(self._stack)

    @property
    def is_turn_active(self) -> bool:
        """Return whether a checkpoint turn scope is currently open."""
        with self._lock:
            return self._active_turn is not None

    @contextmanager
    def turn(self, *, user_turn: int | None = None) -> Iterator[None]:
        """Open a per-turn checkpoint scope, committing changed entries on exit."""
        with self._lock:
            if self._turn_depth == 0:
                self._active_turn = {}
                self._active_user_turn = user_turn
            elif self._active_user_turn is None and user_turn is not None:
                self._active_user_turn = user_turn
            self._turn_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._turn_depth -= 1
                if self._turn_depth == 0:
                    self._commit_active_turn()

    def capture(self, target: Path) -> None:
        """Snapshot ``target`` if it has not yet been recorded in the active turn."""
        with self._lock:
            if self._active_turn is None:
                return
            resolved = target.resolve()
            if resolved in self._active_turn:
                return
            entry = self._snapshot_path(resolved)
            if entry is not None:
                self._active_turn[resolved] = entry

    def count_after_turn(self, user_turn: int) -> int:
        """Return how many stacked checkpoints belong to turns strictly after ``user_turn``."""
        with self._lock:
            return sum(
                1 for cp in self._stack if cp.user_turn is not None and cp.user_turn > user_turn
            )

    def rollback_after_turn(
        self,
        user_turn: int,
        *,
        file_snapshots: dict[Path, FileSnapshot] | None = None,
        lsp_tool: LspNotifier | None = None,
    ) -> UndoResult:
        """Roll back all checkpoints strictly after ``user_turn`` in LIFO order."""
        with self._lock:
            restored: list[Path] = []
            deleted: list[Path] = []
            errors: list[str] = []
            while self._stack:
                top = self._stack[-1]
                if top.user_turn is None or top.user_turn <= user_turn:
                    break
                result = self.undo(file_snapshots=file_snapshots, lsp_tool=lsp_tool)
                if result is None:
                    break
                restored.extend(result.restored)
                deleted.extend(result.deleted)
                errors.extend(result.errors)
                if result.errors:
                    break
            return UndoResult(
                restored=tuple(restored),
                deleted=tuple(deleted),
                errors=tuple(errors),
            )

    def undo(
        self,
        *,
        file_snapshots: dict[Path, FileSnapshot] | None = None,
        lsp_tool: LspNotifier | None = None,
    ) -> UndoResult | None:
        """Roll back the most recent checkpointed turn, or return ``None`` if empty."""
        with self._lock:
            if not self._stack:
                return None
            checkpoint = self._stack.pop()
            restored: list[Path] = []
            deleted: list[Path] = []
            errors: list[str] = []
            failed_entries: list[FileCheckpointEntry] = []
            for entry in checkpoint.entries:
                try:
                    if entry.existed:
                        self._restore_entry(entry, file_snapshots=file_snapshots, lsp_tool=lsp_tool)
                        restored.append(entry.path)
                    elif _delete_entry(entry, file_snapshots=file_snapshots, lsp_tool=lsp_tool):
                        deleted.append(entry.path)
                except OSError as exc:
                    logger.warning("Failed to undo checkpoint for %s: %s", entry.path, exc)
                    errors.append(f"{entry.path}: {exc}")
                    failed_entries.append(entry)
            if failed_entries:
                self._stack.append(
                    TurnCheckpoint(entries=tuple(failed_entries), user_turn=checkpoint.user_turn)
                )
            return UndoResult(
                restored=tuple(restored),
                deleted=tuple(deleted),
                errors=tuple(errors),
            )

    def clear(self) -> None:
        """Discard all recorded checkpoints and remove owned temporary backup storage."""
        with self._lock:
            self._stack.clear()
            self._active_turn = None
            self._active_user_turn = None
            self._turn_depth = 0
            if self._storage_finalizer is not None:
                self._storage_finalizer()
                self._storage_finalizer = None
            if self._explicit_storage_dir is None:
                self._storage_dir = None

    def _commit_active_turn(self) -> None:
        active = self._active_turn
        user_turn = self._active_user_turn
        self._active_turn = None
        self._active_user_turn = None
        if not active:
            return
        changed = tuple(entry for entry in active.values() if _has_changed_since(entry))
        if changed:
            self._stack.append(TurnCheckpoint(entries=changed, user_turn=user_turn))
            logger.debug("Recorded checkpoint with %d file(s)", len(changed))

    def _snapshot_path(self, resolved: Path) -> FileCheckpointEntry | None:
        try:
            if resolved.is_dir():
                return None
            if not resolved.exists() and not resolved.is_symlink():
                return FileCheckpointEntry(path=resolved, existed=False)
            mode = stat.S_IMODE(resolved.stat().st_mode)
            raw = resolved.read_bytes()
            digest = sha256_bytes(raw)
            self._write_blob(digest, raw)
            return FileCheckpointEntry(path=resolved, existed=True, sha256=digest, mode=mode)
        except OSError as exc:
            logger.warning("Failed to snapshot %s before mutation: %s", resolved, exc)
            return None

    def _write_blob(self, digest: str, data: bytes) -> None:
        blob_path = self._ensure_storage_dir() / digest
        if not blob_path.exists():
            blob_path.write_bytes(data)

    def _read_blob(self, digest: str) -> bytes:
        blob_path = self._ensure_storage_dir() / digest
        return blob_path.read_bytes()

    def _ensure_storage_dir(self) -> Path:
        if self._storage_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
            self._storage_dir = temp_dir
            self._storage_finalizer = weakref.finalize(
                self, shutil.rmtree, temp_dir, ignore_errors=True
            )
        else:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
        return self._storage_dir

    def _restore_entry(
        self,
        entry: FileCheckpointEntry,
        *,
        file_snapshots: dict[Path, FileSnapshot] | None,
        lsp_tool: LspNotifier | None,
    ) -> None:
        if entry.sha256 is None:
            return
        data = self._read_blob(entry.sha256)
        entry.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(
            entry.path, data, entry.mode if entry.mode is not None else _DEFAULT_FILE_MODE
        )
        if file_snapshots is not None and entry.path in file_snapshots:
            file_snapshots[entry.path] = capture_file_snapshot(entry.path, data)
        if lsp_tool is not None:
            lsp_tool.notify_document_change(str(entry.path))


def _delete_entry(
    entry: FileCheckpointEntry,
    *,
    file_snapshots: dict[Path, FileSnapshot] | None,
    lsp_tool: LspNotifier | None,
) -> bool:
    removed = False
    if entry.path.exists() or entry.path.is_symlink():
        entry.path.unlink()
        removed = True
    if file_snapshots is not None:
        file_snapshots.pop(entry.path, None)
    if removed and lsp_tool is not None:
        lsp_tool.notify_document_close(str(entry.path))
    return removed


def _has_changed_since(entry: FileCheckpointEntry) -> bool:
    try:
        if not entry.existed:
            return entry.path.exists() or entry.path.is_symlink()
        if not entry.path.exists() or entry.path.is_dir():
            return True
        if stat.S_IMODE(entry.path.stat().st_mode) != entry.mode:
            return True
        return sha256_bytes(entry.path.read_bytes()) != entry.sha256
    except OSError:
        return True
