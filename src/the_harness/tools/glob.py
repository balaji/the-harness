import asyncio
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._gitignore import has_skipped_dir, walk_files_python
from the_harness.utils.search import (
    DEFAULT_MAX_GLOB_RESULTS,
    RgResolver,
    cap_lines,
    find_rg,
    format_display_path,
    matches_glob_pattern,
    resolve_search_root,
    rg_cwd_and_target_args,
    rg_skip_dir_args,
    run_rg,
    strip_dot_slash,
)
from the_harness.utils.text import MAX_OUTPUT_CHARS, optional_str, require_str

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext


class GlobTool:
    """Tool that finds files matching a glob pattern, sorted newest-mtime first."""

    name: str = "Glob"
    description: str = (
        "Find files matching a glob pattern, sorted by modification time (newest first). "
        "Prefer this over Bash for file discovery. "
        "Skips .git, node_modules, .venv, __pycache__, and respects .gitignore."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {
                "type": "string",
                "description": (
                    "Glob pattern to match file paths (e.g., '**/*.py', 'src/**/*.ts', '*.md')."
                ),
            },
            "path": {
                "type": "string",
                "description": (
                    "Optional directory to search in "
                    "(relative to workspace root or absolute; defaults to workspace root)."
                ),
            },
        },
    }

    def __init__(
        self,
        max_results: int = DEFAULT_MAX_GLOB_RESULTS,
        max_output_chars: int = MAX_OUTPUT_CHARS,
        rg_resolver: RgResolver | None = None,
    ) -> None:
        self._max_results = max_results
        self._max_output_chars = max_output_chars
        self._rg_resolver: RgResolver = find_rg if rg_resolver is None else rg_resolver

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Find files matching ``pattern`` under ``path`` or ``ctx.workspace_root``."""
        raw_pattern = require_str(args, "pattern")
        pattern = strip_dot_slash(raw_pattern)
        if not pattern:
            return "Error: pattern argument is required"

        search_root, path_error = resolve_search_root(
            optional_str(args, "path"),
            ctx.workspace_root,
            require_dir=True,
        )
        if path_error is not None:
            return path_error
        assert search_root is not None

        candidates, error = await self._discover_files(search_root, ctx.workspace_root)
        if error is not None:
            return error
        assert candidates is not None

        matched = await asyncio.to_thread(
            _filter_and_sort,
            candidates,
            search_root,
            ctx.workspace_root,
            pattern,
        )
        if not matched:
            return "No files found"
        return cap_lines(
            matched,
            self._max_results,
            noun="files",
            max_chars=self._max_output_chars,
        )

    async def _discover_files(
        self,
        search_root: Path,
        workspace_root: Path,
    ) -> tuple[list[Path] | None, str | None]:
        rg_path = self._rg_resolver()
        if rg_path is not None:
            files, error = await _discover_with_rg(rg_path, search_root, workspace_root)
            if error is not None:
                return None, error
            if files is not None:
                return files, None
        return await asyncio.to_thread(walk_files_python, search_root, workspace_root), None


async def _discover_with_rg(
    rg_path: str,
    search_root: Path,
    workspace_root: Path,
) -> tuple[list[Path] | None, str | None]:
    cwd, target_args = rg_cwd_and_target_args(search_root, workspace_root)
    # Do not pass a positive -g <pattern> to rg --files because -g overrides .gitignore.
    rg_args = [
        "--no-config",
        "--files",
        "--hidden",
        "--no-require-git",
        "--null",
        *rg_skip_dir_args(),
        *target_args,
    ]
    try:
        returncode, stdout, stderr = await run_rg(rg_path, rg_args, cwd)
    except TimeoutError:
        return None, "Error: glob search timed out"
    except OSError:
        return None, None

    if returncode == 1 and not stdout:
        return [], None
    if returncode not in (0, 1) and not stdout:
        return None, f"Error: {stderr.strip() or 'ripgrep failed'}"

    paths: list[Path] = []
    for entry in stdout.split("\0"):
        if not entry:
            continue
        candidate = Path(entry)
        paths.append(candidate if candidate.is_absolute() else (cwd / candidate).resolve())
    return paths, None


def _filter_and_sort(
    candidates: list[Path],
    search_root: Path,
    workspace_root: Path,
    pattern: str,
) -> list[str]:
    scored: list[tuple[int, str]] = []
    for candidate in candidates:
        try:
            rel = PurePosixPath(candidate.relative_to(search_root).as_posix())
        except ValueError:
            continue
        if has_skipped_dir(rel) or not matches_glob_pattern(rel.as_posix(), pattern):
            continue
        try:
            mtime_ns = candidate.stat().st_mtime_ns
        except OSError:
            continue
        scored.append((mtime_ns, format_display_path(candidate, workspace_root)))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [display for _, display in scored]
