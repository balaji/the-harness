from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from the_harness.tools._gitignore import walk_files_python
from the_harness.utils.files import display_path

if TYPE_CHECKING:
    from pathlib import Path


class WorkspaceFileIndex:
    """Lazily cached, gitignore-aware workspace file path index."""

    def __init__(self, workspace_root: Path) -> None:
        self._workspace_root = workspace_root.resolve()
        self._paths: tuple[str, ...] | None = None
        self._lock = asyncio.Lock()

    @property
    def cached_paths(self) -> tuple[str, ...] | None:
        """Return the cached relative paths, or ``None`` if not loaded yet."""
        return self._paths

    async def candidates(self) -> tuple[str, ...]:
        """Return sorted workspace-relative paths, loading them off the event loop once."""
        cached = self._paths
        if cached is not None:
            return cached
        async with self._lock:
            if self._paths is None:
                self._paths = await asyncio.to_thread(self._discover)
            return self._paths

    async def refresh(self) -> tuple[str, ...]:
        """Drop the cached snapshot and reload workspace paths."""
        self._paths = None
        return await self.candidates()

    def _discover(self) -> tuple[str, ...]:
        files = walk_files_python(self._workspace_root, self._workspace_root)
        return tuple(sorted(display_path(path, self._workspace_root) for path in files))
