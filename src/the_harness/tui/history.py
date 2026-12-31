from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from the_harness.config.defaults import USER_HISTORY_PATH
from the_harness.utils.files import atomic_write_text

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_MAX_HISTORY = 500
_HISTORY_FILE_MODE = 0o600
_logger = logging.getLogger(__name__)


class ComposerHistory:
    """Bounded, persistent prompt history with draft preservation for Up/Down recall."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_entries: int = DEFAULT_MAX_HISTORY,
    ) -> None:
        self._path = USER_HISTORY_PATH if path is None else path
        self._max_entries = max(1, max_entries)
        self._entries: list[str] = self._load()
        self._index: int | None = None
        self._draft: str = ""

    @property
    def entries(self) -> tuple[str, ...]:
        """Return persisted history entries from oldest to newest."""
        return tuple(self._entries)

    @property
    def is_navigating(self) -> bool:
        """Return whether the cursor is currently browsing a recalled history entry."""
        return self._index is not None

    @property
    def current_entry(self) -> str | None:
        """Return the history entry currently being browsed, if any."""
        if self._index is None:
            return None
        return self._entries[self._index]

    def append(self, text: str) -> None:
        """Record a non-empty entry, suppressing consecutive duplicates, and persist."""
        cleaned = text.strip()
        self.reset_navigation()
        if not cleaned:
            return
        if self._entries and self._entries[-1] == cleaned:
            return
        self._entries.append(cleaned)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries :]
        self._persist()

    def previous(self, current_text: str) -> str | None:
        """Move backward to the previous history entry, stashing ``current_text`` once."""
        if not self._entries:
            return None
        if self._index is None:
            self._draft = current_text
            self._index = len(self._entries) - 1
            return self._entries[self._index]
        if self._index == 0:
            return None
        self._index -= 1
        return self._entries[self._index]

    def next(self) -> str | None:
        """Move forward through history, restoring the stashed draft past the newest entry."""
        if self._index is None:
            return None
        if self._index < len(self._entries) - 1:
            self._index += 1
            return self._entries[self._index]
        draft = self._draft
        self.reset_navigation()
        return draft

    def reset_navigation(self) -> None:
        """Exit history browsing mode and clear any stashed draft."""
        self._index = None
        self._draft = ""

    def _load(self) -> list[str]:
        if not self._path.is_file():
            return []
        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            _logger.warning("Failed to read composer history %s: %s", self._path, exc)
            return []
        entries: list[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, str):
                cleaned = value.strip()
                if cleaned and (not entries or entries[-1] != cleaned):
                    entries.append(cleaned)
        return entries[-self._max_entries :]

    def _persist(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = "".join(f"{json.dumps(entry)}\n" for entry in self._entries)
            atomic_write_text(self._path, payload, _HISTORY_FILE_MODE)
        except OSError as exc:
            _logger.warning("Failed to persist composer history %s: %s", self._path, exc)
