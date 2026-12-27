import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from the_harness.utils.text import truncate_output

SKIPPED_DIRS: frozenset[str] = frozenset({".git", "node_modules", ".venv", "__pycache__"})
DEFAULT_MAX_GLOB_RESULTS = 200
DEFAULT_MAX_GREP_MATCHES = 200
RG_TIMEOUT_SECONDS = 30.0
MAX_FALLBACK_FILE_BYTES = 2_000_000

TYPE_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "py": (".py", ".pyi"),
    "python": (".py", ".pyi"),
    "js": (".js", ".mjs", ".cjs"),
    "javascript": (".js", ".mjs", ".cjs"),
    "ts": (".ts", ".mts", ".cts"),
    "typescript": (".ts", ".mts", ".cts"),
    "tsx": (".tsx",),
    "jsx": (".jsx",),
    "json": (".json",),
    "yaml": (".yaml", ".yml"),
    "yml": (".yaml", ".yml"),
    "toml": (".toml",),
    "md": (".md", ".markdown"),
    "markdown": (".md", ".markdown"),
    "sh": (".sh", ".bash", ".zsh"),
    "shell": (".sh", ".bash", ".zsh"),
    "rust": (".rs",),
    "rs": (".rs",),
    "go": (".go",),
    "java": (".java",),
    "c": (".c", ".h"),
    "cpp": (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".h"),
    "h": (".h", ".hpp"),
    "html": (".html", ".htm"),
    "css": (".css",),
    "sql": (".sql",),
    "txt": (".txt",),
    "xml": (".xml",),
    "rb": (".rb",),
    "ruby": (".rb",),
}

RgResolver = Callable[[], str | None]


def find_rg() -> str | None:
    """Return the path to the ``rg`` executable on ``PATH``, or ``None``."""
    return shutil.which("rg")


def rg_skip_dir_args() -> list[str]:
    """Return ripgrep glob exclusion flags for all directories in ``SKIPPED_DIRS``."""
    args: list[str] = []
    for name in sorted(SKIPPED_DIRS):
        args.extend(["-g", f"!{name}", "-g", f"!{name}/**"])
    return args


def resolve_search_root(
    raw_path: str | None,
    workspace_root: Path,
    *,
    require_dir: bool,
) -> tuple[Path | None, str | None]:
    """Resolve an optional search path relative to ``workspace_root``."""
    if raw_path is None:
        target = workspace_root.resolve()
    elif not raw_path.strip():
        return None, "Error: path must not be empty"
    else:
        target = (workspace_root / Path(raw_path).expanduser()).resolve()

    if not target.exists():
        return None, f"Error: path does not exist: {raw_path}"
    if require_dir and not target.is_dir():
        return None, f"Error: path is not a directory: {raw_path}"
    return target, None


def format_display_path(target: Path, workspace_root: Path) -> str:
    """Return ``target`` relative to ``workspace_root`` as POSIX, or absolute if outside."""
    try:
        return target.relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(target)


def rg_cwd_and_target_args(target: Path, workspace_root: Path) -> tuple[Path, list[str]]:
    """Compute ``(cwd, target_args)`` so ripgrep emits clean workspace-relative paths."""
    resolved_root = workspace_root.resolve()
    try:
        rel = target.relative_to(resolved_root)
    except ValueError:
        cwd = target if target.is_dir() else target.parent
        return cwd, ["--", str(target)]
    if rel == Path():
        return resolved_root, []
    return resolved_root, ["--", rel.as_posix()]


async def run_rg(
    rg_path: str,
    args: list[str],
    cwd: Path,
    timeout_seconds: float = RG_TIMEOUT_SECONDS,
) -> tuple[int, str, str]:
    """Execute ``rg`` directly with an argument list (never via a shell)."""
    proc = await asyncio.create_subprocess_exec(
        rg_path,
        *args,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            stdout_bytes, stderr_bytes = await proc.communicate()
    except TimeoutError, asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise

    return (
        proc.returncode or 0,
        stdout_bytes.decode("utf-8", errors="replace"),
        stderr_bytes.decode("utf-8", errors="replace"),
    )


def strip_dot_slash(pattern: str) -> str:
    """Remove leading ``./`` prefixes without disturbing hidden names like ``.github``."""
    normalized = pattern.strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def expand_braces(pattern: str) -> list[str]:
    """Expand ``{a,b}`` brace alternatives in ``pattern`` into concrete patterns."""
    start = pattern.find("{")
    if start == -1:
        return [pattern]

    end = _find_matching_brace(pattern, start)
    if end == -1:
        return [pattern]

    prefix = pattern[:start]
    suffix = pattern[end + 1 :]
    alternatives = _split_top_level_commas(pattern[start + 1 : end])
    expanded: list[str] = []
    for alt in alternatives:
        expanded.extend(expand_braces(f"{prefix}{alt}{suffix}"))
    return expanded


def matches_glob_pattern(rel_posix: str, pattern: str) -> bool:
    """Return ``True`` if ``rel_posix`` matches ``pattern`` with brace expansion."""
    normalized = strip_dot_slash(pattern)
    candidate = PurePosixPath(rel_posix)
    return any(candidate.full_match(variant) for variant in expand_braces(normalized))


def matches_grep_glob(rel_posix: str, pattern: str) -> bool:
    """Match ``rel_posix`` against a single positive ``rg -g`` glob pattern."""
    candidate = PurePosixPath(rel_posix)
    basename = PurePosixPath(candidate.name)
    for raw_variant in expand_braces(pattern):
        variant = raw_variant.lstrip("/")
        if "/" not in variant and not raw_variant.startswith("/"):
            if basename.full_match(variant) or candidate.full_match(f"**/{variant}"):
                return True
        elif candidate.full_match(variant):
            return True
    return False


def matches_user_glob(rel_posix: str, pattern: str) -> bool:
    """Match ``rel_posix`` against a user ``Grep`` glob, honoring leading ``!`` negation."""
    if pattern.startswith("!"):
        return not matches_grep_glob(rel_posix, pattern[1:])
    return matches_grep_glob(rel_posix, pattern)


def cap_lines(
    lines: list[str],
    max_items: int,
    *,
    noun: str,
    max_chars: int,
    truncated_early: bool = False,
) -> str:
    """Cap output lines to ``max_items`` with an omission notice and character limit."""
    if truncated_early or len(lines) > max_items:
        shown = lines[:max_items]
        if truncated_early:
            notice = (
                f"... [results capped at {max_items} {noun}; "
                "refine pattern or path to narrow results]"
            )
        else:
            omitted = len(lines) - max_items
            notice = (
                f"... [{omitted} more {noun} omitted; refine pattern or path to narrow results]"
            )
        body = "\n".join([*shown, notice])
    else:
        body = "\n".join(lines)
    return truncate_output(body, max_chars=max_chars)


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts
