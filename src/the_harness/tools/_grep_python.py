import re
from pathlib import Path

from the_harness.tools._gitignore import walk_files_python
from the_harness.tools._search_utils import (
    MAX_FALLBACK_FILE_BYTES,
    TYPE_EXTENSIONS,
    cap_lines,
    format_display_path,
    matches_user_glob,
)

_BINARY_SNIFF_BYTES = 8192


def search_python(
    *,
    pattern: str,
    target: Path,
    workspace_root: Path,
    glob: str | None,
    file_type: str | None,
    case_insensitive: bool,
    literal: bool,
    context: int,
    output_mode: str,
    max_matches: int,
    max_output_chars: int,
) -> str:
    """Search files in pure Python when ripgrep is unavailable."""
    regex, regex_error = _compile_pattern(pattern, case_insensitive, literal)
    if regex_error is not None:
        return regex_error
    assert regex is not None

    extensions, type_error = _resolve_type_extensions(file_type)
    if type_error is not None:
        return type_error

    candidates = _collect_candidates(target, workspace_root, extensions, glob)
    entries, truncated_early = _scan_files(
        candidates, regex, workspace_root, context, output_mode, max_matches
    )
    if not entries:
        return "No matches found"
    return cap_lines(
        entries,
        max_matches,
        noun="matches",
        max_chars=max_output_chars,
        truncated_early=truncated_early,
    )


def _compile_pattern(
    pattern: str, case_insensitive: bool, literal: bool
) -> tuple[re.Pattern[str] | None, str | None]:
    flags = re.IGNORECASE if case_insensitive else 0
    raw = re.escape(pattern) if literal else pattern
    try:
        return re.compile(raw, flags), None
    except re.error as e:
        return None, f"Error: invalid regex pattern: {e}"


def _resolve_type_extensions(file_type: str | None) -> tuple[tuple[str, ...] | None, str | None]:
    if file_type is None:
        return None, None
    extensions = TYPE_EXTENSIONS.get(file_type.lower())
    if extensions is None:
        return None, f"Error: unrecognized file type: {file_type}"
    return extensions, None


def _collect_candidates(
    target: Path,
    workspace_root: Path,
    extensions: tuple[str, ...] | None,
    glob: str | None,
) -> list[Path]:
    if target.is_file():
        return [target]

    raw_files = walk_files_python(target, workspace_root)
    filtered: list[Path] = []
    for path in raw_files:
        if extensions is not None and path.suffix.lower() not in extensions:
            continue
        if glob is not None and not matches_user_glob(path.relative_to(target).as_posix(), glob):
            continue
        filtered.append(path)
    filtered.sort(key=lambda item: format_display_path(item, workspace_root))
    return filtered


def _scan_files(
    candidates: list[Path],
    regex: re.Pattern[str],
    workspace_root: Path,
    context: int,
    output_mode: str,
    max_matches: int,
) -> tuple[list[str], bool]:
    entries: list[str] = []
    for path in candidates:
        lines = _read_text_lines(path)
        if lines is None:
            continue
        match_indices = [idx for idx, line in enumerate(lines) if regex.search(line)]
        if not match_indices:
            continue
        display = format_display_path(path, workspace_root)
        entries.extend(_format_file_entries(display, lines, match_indices, context, output_mode))
        if len(entries) > max_matches:
            return entries, True
    return entries, False


def _read_text_lines(path: Path) -> list[str] | None:
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_FALLBACK_FILE_BYTES)
    except OSError:
        return None
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        return None
    return raw.decode("utf-8", errors="replace").splitlines()


def _format_file_entries(
    display_path: str,
    lines: list[str],
    match_indices: list[int],
    context: int,
    output_mode: str,
) -> list[str]:
    if output_mode == "files_with_matches":
        return [display_path]
    if output_mode == "count":
        return [f"{display_path}:{len(match_indices)}"]
    return _format_content_entries(display_path, lines, match_indices, context)


def _format_content_entries(
    display_path: str,
    lines: list[str],
    match_indices: list[int],
    context: int,
) -> list[str]:
    match_set = set(match_indices)
    selected: list[int] = []
    last = len(lines) - 1
    for idx in match_indices:
        start = max(0, idx - context)
        end = min(last, idx + context)
        begin = start if not selected else max(start, selected[-1] + 1)
        selected.extend(range(begin, end + 1))

    entries: list[str] = []
    prev_idx: int | None = None
    for idx in selected:
        if prev_idx is not None and idx > prev_idx + 1:
            entries.append("--")
        sep = ":" if idx in match_set else "-"
        entries.append(f"{display_path}{sep}{idx + 1}{sep}{lines[idx]}")
        prev_idx = idx
    return entries
