import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS: frozenset[str] = frozenset({".git", "node_modules", ".venv", "__pycache__"})


@dataclass(frozen=True)
class _IgnoreRule:
    pattern: str
    base_dir: Path
    negated: bool
    dir_only: bool
    anchored: bool


def has_skipped_dir(rel_path: PurePosixPath | Path) -> bool:
    """Return ``True`` if any component of ``rel_path`` is in ``SKIPPED_DIRS``."""
    return any(part in SKIPPED_DIRS for part in rel_path.parts)


def walk_files_python(search_root: Path, workspace_root: Path) -> list[Path]:
    """Walk ``search_root`` skipping noisy directories and honoring ``.gitignore`` rules."""
    resolved_search = search_root.resolve()
    resolved_workspace = workspace_root.resolve()
    ancestor_rules = _load_ancestor_rules(resolved_search, resolved_workspace)
    rules_by_dir: dict[Path, tuple[_IgnoreRule, ...]] = {}
    results: list[Path] = []

    for dirpath_str, dirnames, filenames in os.walk(resolved_search, topdown=True):
        current_dir = Path(dirpath_str)
        inherited = rules_by_dir.get(current_dir.parent, ancestor_rules)
        rules = inherited + _parse_gitignore(current_dir / ".gitignore")
        rules_by_dir[current_dir] = rules

        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIPPED_DIRS and not _is_ignored(current_dir / name, True, rules)
        )
        for name in sorted(filenames):
            candidate = current_dir / name
            if not _is_ignored(candidate, False, rules):
                results.append(candidate)

    return results


def _load_ancestor_rules(search_root: Path, workspace_root: Path) -> tuple[_IgnoreRule, ...]:
    if search_root == workspace_root:
        return ()
    try:
        rel = search_root.relative_to(workspace_root)
    except ValueError:
        return ()

    rules: list[_IgnoreRule] = []
    current = workspace_root
    rules.extend(_parse_gitignore(current / ".gitignore"))
    for part in rel.parts[:-1]:
        current = current / part
        rules.extend(_parse_gitignore(current / ".gitignore"))
    return tuple(rules)


def _parse_gitignore(gitignore_path: Path) -> tuple[_IgnoreRule, ...]:
    if not gitignore_path.is_file():
        return ()
    try:
        text = gitignore_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()

    base_dir = gitignore_path.parent
    rules: list[_IgnoreRule] = []
    for raw_line in text.splitlines():
        rule = _parse_rule(raw_line, base_dir)
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def _parse_rule(raw_line: str, base_dir: Path) -> _IgnoreRule | None:
    line = raw_line.rstrip("\r")
    if not line.strip() or line.startswith("#"):
        return None

    negated = line.startswith("!")
    if negated:
        line = line[1:]
    dir_only = line.endswith("/")
    if dir_only:
        line = line.rstrip("/")
    anchored = line.startswith("/")
    if anchored:
        line = line.lstrip("/")
    if "/" in line:
        anchored = True
    if not line:
        return None

    return _IgnoreRule(
        pattern=line,
        base_dir=base_dir,
        negated=negated,
        dir_only=dir_only,
        anchored=anchored,
    )


def _is_ignored(path: Path, is_dir: bool, rules: tuple[_IgnoreRule, ...]) -> bool:
    ignored = False
    for rule in rules:
        if _rule_matches(path, is_dir, rule):
            ignored = not rule.negated
    return ignored


def _rule_matches(path: Path, is_dir: bool, rule: _IgnoreRule) -> bool:
    if rule.dir_only and not is_dir:
        return False
    try:
        rel = path.relative_to(rule.base_dir)
    except ValueError:
        return False

    rel_posix = PurePosixPath(rel.as_posix())
    if rule.anchored:
        return rel_posix.full_match(rule.pattern)
    return PurePosixPath(path.name).full_match(rule.pattern) or rel_posix.full_match(
        f"**/{rule.pattern}"
    )
