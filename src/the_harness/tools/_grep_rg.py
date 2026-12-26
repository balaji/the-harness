from dataclasses import dataclass
from pathlib import Path

from the_harness.tools._search_utils import (
    cap_lines,
    matches_user_glob,
    rg_cwd_and_target_args,
    rg_skip_dir_args,
    run_rg,
)

_RG_FILE_BATCH_SIZE = 200


@dataclass(frozen=True)
class _RgOptions:
    rg_path: str
    pattern: str
    target: Path
    workspace_root: Path
    glob: str | None
    file_type: str | None
    case_insensitive: bool
    literal: bool
    context: int
    output_mode: str
    max_matches: int
    max_output_chars: int


async def search_with_rg(
    *,
    rg_path: str,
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
) -> str | None:
    """Search files using ripgrep; return ``None`` only when ``rg`` fails to spawn."""
    opts = _RgOptions(
        rg_path=rg_path,
        pattern=pattern,
        target=target,
        workspace_root=workspace_root,
        glob=glob,
        file_type=file_type,
        case_insensitive=case_insensitive,
        literal=literal,
        context=context,
        output_mode=output_mode,
        max_matches=max_matches,
        max_output_chars=max_output_chars,
    )
    if opts.glob is not None and not opts.glob.startswith("!") and opts.target.is_dir():
        return await _search_with_positive_glob(opts)
    return await _search_single_pass(opts)


async def _search_single_pass(opts: _RgOptions) -> str | None:
    cwd, target_args = rg_cwd_and_target_args(opts.target, opts.workspace_root)
    rg_args = _build_rg_args(opts, target_args)
    stdout, error = await _invoke_rg(opts.rg_path, rg_args, cwd)
    if error is not None:
        return error
    if stdout is None:
        return None
    lines = stdout.splitlines()
    if not lines:
        return "No matches found"
    if opts.output_mode in ("files_with_matches", "count"):
        lines.sort()
    return cap_lines(lines, opts.max_matches, noun="matches", max_chars=opts.max_output_chars)


async def _search_with_positive_glob(opts: _RgOptions) -> str | None:
    assert opts.glob is not None
    cwd, target_args = rg_cwd_and_target_args(opts.target, opts.workspace_root)
    # Positive --glob overrides .gitignore in rg; list non-ignored matches first and filter.
    stage1_args = _build_stage1_rg_args(opts, target_args)
    stdout, error = await _invoke_rg(opts.rg_path, stage1_args, cwd)
    if error is not None:
        return error
    if stdout is None:
        return None
    kept = _filter_rg_files(stdout, cwd, opts.target, opts.glob)
    if not kept:
        return "No matches found"
    if opts.output_mode == "files_with_matches":
        return cap_lines(kept, opts.max_matches, noun="matches", max_chars=opts.max_output_chars)
    return await _run_stage2(opts, kept, cwd)


async def _run_stage2(opts: _RgOptions, kept: list[str], cwd: Path) -> str | None:
    lines: list[str] = []
    truncated_early = False
    base_args = [
        "--no-config",
        "--color=never",
        *_mode_flags(opts),
        *_common_match_flags(opts),
        "-e",
        opts.pattern,
    ]
    for start in range(0, len(kept), _RG_FILE_BATCH_SIZE):
        chunk = kept[start : start + _RG_FILE_BATCH_SIZE]
        stdout, error = await _invoke_rg(opts.rg_path, [*base_args, "--", *chunk], cwd)
        if error is not None:
            return error
        if stdout is None:
            return None
        if stdout:
            lines.extend(stdout.splitlines())
            if len(lines) > opts.max_matches:
                truncated_early = True
                break
    if not lines:
        return "No matches found"
    if opts.output_mode == "count":
        lines.sort()
    return cap_lines(
        lines,
        opts.max_matches,
        noun="matches",
        max_chars=opts.max_output_chars,
        truncated_early=truncated_early,
    )


async def _invoke_rg(rg_path: str, rg_args: list[str], cwd: Path) -> tuple[str | None, str | None]:
    try:
        returncode, stdout, stderr = await run_rg(rg_path, rg_args, cwd)
    except TimeoutError:
        return None, "Error: grep timed out"
    except OSError:
        return None, None
    if returncode == 1 and not stdout:
        return "", None
    if returncode == 2 and not stdout:
        return None, f"Error: {stderr.strip() or 'ripgrep failed'}"
    return stdout, None


def _build_rg_args(opts: _RgOptions, target_args: list[str]) -> list[str]:
    args = ["--no-config", "--hidden", "--no-require-git", "--color=never"]
    args.extend(_mode_flags(opts))
    args.extend(_common_match_flags(opts))
    if opts.file_type is not None:
        args.extend(["--type", opts.file_type])
    if opts.glob is not None:
        args.extend(["--glob", opts.glob])
    # Place skipped-dir exclusions after user --glob so a glob cannot re-include them.
    args.extend(rg_skip_dir_args())
    args.extend(["-e", opts.pattern, *target_args])
    return args


def _build_stage1_rg_args(opts: _RgOptions, target_args: list[str]) -> list[str]:
    args = ["--no-config", "--hidden", "--no-require-git", "--color=never"]
    args.extend(["--files-with-matches", "--null"])
    args.extend(_common_match_flags(opts))
    if opts.file_type is not None:
        args.extend(["--type", opts.file_type])
    args.extend(rg_skip_dir_args())
    args.extend(["-e", opts.pattern, *target_args])
    return args


def _mode_flags(opts: _RgOptions) -> list[str]:
    if opts.output_mode == "files_with_matches":
        return ["--files-with-matches"]
    if opts.output_mode == "content":
        flags = ["--line-number", "--with-filename", "--no-heading"]
        if opts.context > 0:
            flags.extend(["-C", str(opts.context)])
        return flags
    return ["--count", "--with-filename"]


def _common_match_flags(opts: _RgOptions) -> list[str]:
    flags: list[str] = []
    if opts.case_insensitive:
        flags.append("--ignore-case")
    if opts.literal:
        flags.append("--fixed-strings")
    return flags


def _filter_rg_files(stdout: str, cwd: Path, target: Path, glob: str) -> list[str]:
    kept: list[str] = []
    for entry in stdout.split("\0"):
        if not entry:
            continue
        resolved = Path(entry) if Path(entry).is_absolute() else (cwd / entry).resolve()
        try:
            rel = resolved.relative_to(target).as_posix()
        except ValueError:
            continue
        if matches_user_glob(rel, glob):
            kept.append(entry)
    kept.sort()
    return kept
