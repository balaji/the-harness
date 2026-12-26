import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools._grep_python import search_python
from the_harness.tools._grep_rg import search_with_rg
from the_harness.tools._search_utils import (
    DEFAULT_MAX_GREP_MATCHES,
    RgResolver,
    find_rg,
    resolve_search_root,
)
from the_harness.tools.protocol import RiskTier, ToolContext
from the_harness.utils.string_utils import MAX_OUTPUT_CHARS, optional_str, require_str

_OUTPUT_MODES: frozenset[str] = frozenset({"files_with_matches", "content", "count"})


@dataclass(frozen=True)
class _GrepOptions:
    pattern: str
    target: Path
    glob: str | None
    file_type: str | None
    case_insensitive: bool
    literal: bool
    context: int
    output_mode: str


class GrepTool:
    """Tool that searches file contents via ripgrep with a pure-Python fallback."""

    name: str = "Grep"
    description: str = (
        "Search file contents with regex or literal patterns using ripgrep "
        "(with pure-Python fallback). Prefer this over Bash for searching file contents. "
        "Skips .git, node_modules, .venv, __pycache__, and respects .gitignore."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex or literal string to search for.",
            },
            "path": {
                "type": "string",
                "description": (
                    "Optional file or directory to search "
                    "(relative to workspace root or absolute; defaults to workspace root)."
                ),
            },
            "glob": {
                "type": "string",
                "description": "Optional file glob filter (e.g., '*.py', 'src/**/*.ts').",
            },
            "type": {
                "type": "string",
                "description": "Optional file type filter (e.g., 'py', 'ts', 'md').",
            },
            "case_insensitive": {
                "type": "boolean",
                "description": "Match case-insensitively (default false).",
            },
            "literal": {
                "type": "boolean",
                "description": "Treat pattern as a literal string instead of regex (default false).",
            },
            "context": {
                "type": "integer",
                "description": (
                    "Number of context lines before and after each match in 'content' mode "
                    "(default 0)."
                ),
            },
            "output_mode": {
                "type": "string",
                "enum": ["files_with_matches", "content", "count"],
                "description": "Output format (default 'files_with_matches').",
            },
        },
    }

    def __init__(
        self,
        max_matches: int = DEFAULT_MAX_GREP_MATCHES,
        max_output_chars: int = MAX_OUTPUT_CHARS,
        rg_resolver: RgResolver | None = None,
    ) -> None:
        self._max_matches = max_matches
        self._max_output_chars = max_output_chars
        self._rg_resolver: RgResolver = find_rg if rg_resolver is None else rg_resolver

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Search file contents according to ``args`` under ``ctx.workspace_root``."""
        options, error = _parse_options(args, ctx.workspace_root)
        if error is not None:
            return error
        assert options is not None

        rg_path = self._rg_resolver()
        if rg_path is not None:
            rg_result = await search_with_rg(
                rg_path=rg_path,
                pattern=options.pattern,
                target=options.target,
                workspace_root=ctx.workspace_root,
                glob=options.glob,
                file_type=options.file_type,
                case_insensitive=options.case_insensitive,
                literal=options.literal,
                context=options.context,
                output_mode=options.output_mode,
                max_matches=self._max_matches,
                max_output_chars=self._max_output_chars,
            )
            if rg_result is not None:
                return rg_result

        return await asyncio.to_thread(
            search_python,
            pattern=options.pattern,
            target=options.target,
            workspace_root=ctx.workspace_root,
            glob=options.glob,
            file_type=options.file_type,
            case_insensitive=options.case_insensitive,
            literal=options.literal,
            context=options.context,
            output_mode=options.output_mode,
            max_matches=self._max_matches,
            max_output_chars=self._max_output_chars,
        )


def _parse_options(
    args: dict[str, Any], workspace_root: Path
) -> tuple[_GrepOptions | None, str | None]:
    pattern = require_str(args, "pattern")
    if not pattern:
        return None, "Error: pattern argument is required"

    glob = optional_str(args, "glob")
    if glob is not None and not glob.strip():
        return None, "Error: glob must not be empty"
    file_type = optional_str(args, "type")
    if file_type is not None and not file_type.strip():
        return None, "Error: type must not be empty"

    case_insensitive, ci_error = _optional_bool(args, "case_insensitive")
    literal, lit_error = _optional_bool(args, "literal")
    context, ctx_error = _optional_non_negative_int(args, "context")
    output_mode, mode_error = _parse_output_mode(args)
    for err in (ci_error, lit_error, ctx_error, mode_error):
        if err is not None:
            return None, err

    target, path_error = resolve_search_root(
        optional_str(args, "path"), workspace_root, require_dir=False
    )
    if path_error is not None:
        return None, path_error
    assert target is not None

    return (
        _GrepOptions(
            pattern=pattern,
            target=target,
            glob=glob,
            file_type=file_type,
            case_insensitive=case_insensitive,
            literal=literal,
            context=context,
            output_mode=output_mode,
        ),
        None,
    )


def _optional_bool(args: dict[str, Any], key: str) -> tuple[bool, str | None]:
    raw = args.get(key)
    if raw is None:
        return False, None
    if not isinstance(raw, bool):
        return False, f"Error: {key} must be a boolean"
    return raw, None


def _optional_non_negative_int(args: dict[str, Any], key: str) -> tuple[int, str | None]:
    raw = args.get(key)
    if raw is None:
        return 0, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0, f"Error: {key} must be an integer"
    if raw < 0:
        return 0, f"Error: {key} must be a non-negative integer"
    return raw, None


def _parse_output_mode(args: dict[str, Any]) -> tuple[str, str | None]:
    raw = optional_str(args, "output_mode")
    mode = "files_with_matches" if raw is None else raw
    if mode not in _OUTPUT_MODES:
        return "", f"Error: output_mode must be one of {sorted(_OUTPUT_MODES)}"
    return mode, None
