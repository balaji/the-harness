import logging
from pathlib import Path

import frontmatter
import yaml

from the_harness.skills.skill import Skill
from the_harness.utils.text import validate_argument_names

logger = logging.getLogger(__name__)
DEFAULT_SKILL_DIRS: tuple[str, ...] = (".claude/skills", ".agents/skills")


def identified_claude_skills(
    skills_dir: str | Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Skill]:
    """Discover and load valid ``SKILL.md`` definitions from skill directories.

    Args:
        skills_dir: Optional root directory containing per-skill subdirectories.
            When omitted, searches ``DEFAULT_SKILL_DIRS`` (``.claude/skills`` and
            ``.agents/skills``) in order, with later directories taking precedence
            on name collisions.
        workspace_root: Optional base directory used to resolve relative
            ``skills_dir`` paths instead of ``Path.cwd()``.

    Returns:
        A dict mapping skill name to loaded ``Skill`` instances. Entries that fail
        to parse or have invalid metadata are logged and skipped.
    """
    dirs: tuple[str | Path, ...] = DEFAULT_SKILL_DIRS if skills_dir is None else (skills_dir,)
    skills: dict[str, Skill] = {}
    for directory in dirs:
        skills.update(_load_skills_from_dir(directory, workspace_root))
    return skills


def _load_skills_from_dir(
    skills_dir: str | Path,
    workspace_root: Path | None,
) -> dict[str, Skill]:
    root = Path(skills_dir)
    if not root.is_absolute() and workspace_root is not None:
        root = workspace_root / root
    if not root.is_dir():
        return {}

    skills: dict[str, Skill] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        skill_file = entry / "SKILL.md"
        if not skill_file.is_file():
            continue
        try:
            fm = frontmatter.load(skill_file)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            logger.warning("Failed to load skill %s: %s", skill_file, exc)
            continue

        name = fm.get("name")
        description = fm.get("description")
        if isinstance(name, str) and isinstance(description, str):
            arguments = _parse_frontmatter_arguments(fm.get("arguments"))
            if arguments is None:
                logger.warning("Invalid arguments in skill %s: %r", skill_file, fm.get("arguments"))
                continue
            context = _parse_frontmatter_context(fm.get("context"))
            if context is None:
                logger.warning("Invalid context in skill %s: %r", skill_file, fm.get("context"))
                continue
            body = fm.content if isinstance(fm.content, str) else ""
            skills[name] = Skill(
                name=name,
                description=description,
                path=skill_file,
                body=body,
                arguments=arguments,
                context=context,
            )

    return skills


def _parse_frontmatter_arguments(raw: object) -> tuple[str, ...] | None:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        return None
    arguments = tuple(raw)
    try:
        validate_argument_names(arguments)
    except ValueError:
        return None
    return arguments


def _parse_frontmatter_context(raw: object) -> str | None:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        return None
    context = raw.strip()
    if context not in ("", Skill.FORK_CONTEXT):
        return None
    return context
