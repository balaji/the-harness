import logging
from pathlib import Path

import frontmatter
import yaml

from the_harness.skills.skill import Skill
from the_harness.utils.string_utils import validate_argument_names

logger = logging.getLogger(__name__)


def identified_claude_skills(
    skills_dir: str | Path = ".claude/skills",
    workspace_root: Path | None = None,
) -> dict[str, Skill]:
    """Discover and load valid ``SKILL.md`` definitions from a directory.

    Args:
        skills_dir: Root directory containing per-skill subdirectories.
        workspace_root: Optional base directory used to resolve relative
            ``skills_dir`` paths instead of ``Path.cwd()``.

    Returns:
        A dict mapping skill name to loaded ``Skill`` instances. Entries that fail
        to parse or have invalid metadata are logged and skipped.
    """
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
