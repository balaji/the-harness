from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import Config

SELECTION_FILE_MODE = 0o600
_SHARED_KEY = "shared"
_PROVIDER_KEY = "provider"
_MODEL_KEY = "model"
_EFFORT_KEY = "effort"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersistedSelection:
    """Raw persisted ``/model`` and ``/effort`` choices for one backend scope."""

    provider: str | None = None
    model: str | None = None
    effort: str | None = None


@dataclass(frozen=True)
class SelectionStore:
    """Persisted last in-session ``/model`` and ``/effort`` choices for a backend scope.

    API-key selections are shared across providers so a hand-picked model is not lost when
    another OpenAI-compatible provider is already active. Delegated CLI backends keep their
    own scope because model ids and effort levels come from per-backend ACP ``configOptions``.
    """

    path: Path

    def read(self, config: Config) -> PersistedSelection:
        """Return the persisted provider/model/effort for ``config``'s backend scope."""
        entry = self._read_entry(config)
        if entry is None:
            return PersistedSelection()
        provider = entry.get(_PROVIDER_KEY)
        model = entry.get(_MODEL_KEY)
        effort = entry.get(_EFFORT_KEY)
        return PersistedSelection(
            provider=provider if isinstance(provider, str) else None,
            model=model if isinstance(model, str) and model.strip() else None,
            effort=effort if isinstance(effort, str) else None,
        )

    def save_model(self, config: Config) -> None:
        """Record the active ``config`` provider/model selection."""
        self._update_entry(config, provider=config.provider, model=config.model)

    def save_effort(self, config: Config, effort: str) -> None:
        """Record the active effort level for the active backend scope."""
        self._update_entry(config, effort=effort)

    def _update_entry(self, config: Config, **fields: str) -> None:
        payload = self._read()
        entry = _entry_for(payload, config)
        cleaned = {key: value for key, value in (entry or {}).items() if isinstance(value, str)}
        cleaned.update(fields)
        payload[_scope_key(config)] = cleaned
        self._write(payload)

    def _read_entry(self, config: Config) -> dict[str, Any] | None:
        entry = _entry_for(self._read(), config)
        return entry or None

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load persisted selection from %s: %s", self.path, exc)
            return {}
        if not isinstance(raw, dict):
            logger.warning("Persisted selection file %s must contain a JSON object", self.path)
            return {}
        return {key: value for key, value in raw.items() if isinstance(value, dict)}

    def _write(self, payload: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            _write_atomic(self.path, content)
        except OSError as exc:
            logger.warning("Failed to persist selection to %s: %s", self.path, exc)


def _scope_key(config: Config) -> str:
    return config.transport if config.is_cli_backend else _SHARED_KEY


def _entry_for(payload: dict[str, Any], config: Config) -> dict[str, Any] | None:
    entry = payload.get(_scope_key(config))
    return entry if isinstance(entry, dict) else None


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.chmod(SELECTION_FILE_MODE)
        tmp_path.replace(path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
