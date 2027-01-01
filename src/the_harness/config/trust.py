from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

TRUSTED_WORKSPACES_KEY = "trustedWorkspaces"
logger = logging.getLogger(__name__)


def load_trusted_workspaces(path: Path) -> tuple[str, ...]:
    """Load absolute trusted workspace paths from ``path``, warning on corrupt JSON."""
    if not path.is_file():
        return ()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load trusted workspaces from %s: %s", path, exc)
        return ()
    if not isinstance(raw, dict):
        logger.warning("Trusted workspaces file %s must contain a JSON object", path)
        return ()
    entries = raw.get(TRUSTED_WORKSPACES_KEY)
    if entries is None:
        return ()
    if not isinstance(entries, list):
        logger.warning(
            "'%s' in trusted workspaces file %s must be a list of paths",
            TRUSTED_WORKSPACES_KEY,
            path,
        )
        return ()
    cleaned: list[str] = []
    for item in entries:
        if not isinstance(item, str) or not item.strip():
            logger.warning("Ignoring invalid trusted workspace entry %r in %s", item, path)
            continue
        candidate = Path(item.strip()).expanduser()
        if not candidate.is_absolute():
            logger.warning("Ignoring relative trusted workspace entry %r in %s", item, path)
            continue
        cleaned.append(str(candidate.resolve()))
    return tuple(dict.fromkeys(cleaned))


def save_trusted_workspace(path: Path, workspace_root: Path) -> tuple[str, ...]:
    """Persist ``workspace_root`` atomically to ``path`` with mode ``0600``."""
    resolved = str(workspace_root.resolve())
    existing = list(load_trusted_workspaces(path))
    updated = tuple(sorted(set(existing) | {resolved}))
    payload = json.dumps({TRUSTED_WORKSPACES_KEY: list(updated)}, indent=2) + "\n"
    _write_json_atomic(path, payload)
    return updated


def _write_json_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.chmod(0o600)
        tmp_path.replace(path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
