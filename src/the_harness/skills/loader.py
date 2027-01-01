import logging
from pathlib import Path
from typing import TYPE_CHECKING

import frontmatter
import yaml

from the_harness.skills.skill import Skill, validate_allowed_tools, validate_skill_model
from the_harness.utils.text import validate_argument_names

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)
DEFAULT_SKILL_DIRS: tuple[str, ...] = (".claude/skills", ".agents/skills")
USER_SKILLS_SUBDIR = Path(".config") / "the-harness" / "skills"


def default_user_skills_dir() -> Path:
    """Return the default user-global skills directory."""
    return Path.home() / USER_SKILLS_SUBDIR


def identified_claude_skills(
    skills_dir: str | Path | None = None,
    workspace_root: Path | None = None,
    *,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
    extra_dirs: Sequence[Path] = (),
) -> dict[str, Skill]:
    """Discover and load valid ``SKILL.md`` definitions from skill directories.

    Args:
        skills_dir: Optional root directory containing per-skill subdirectories.
            When omitted, searches user-global skills (when ``include_user_global``
            is ``True``), then ``extra_dirs`` (e.g. active plugins), followed by
            ``DEFAULT_SKILL_DIRS`` (``.claude/skills`` and ``.agents/skills``) in
            order, with later directories taking precedence on name collisions.
        workspace_root: Optional base directory used to resolve relative
            ``skills_dir`` paths instead of ``Path.cwd()``.
        user_config_dir: Optional replacement for ``~/.config/the-harness``; global
            skills are loaded from ``user_config_dir / "skills"``.
        include_user_global: Whether to include user-global skills when
            ``skills_dir`` is omitted.
        extra_dirs: Optional additional skill roots (such as plugin ``skills/``
            directories) layered after user-global skills and before project dirs.

    Returns:
        A dict mapping skill name to loaded ``Skill`` instances. Entries that fail
        to parse or have invalid metadata are logged and skipped.
    """
    dirs = _resolve_skill_dirs(
        skills_dir=skills_dir,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
        extra_dirs=extra_dirs,
    )
    skills: dict[str, Skill] = {}
    for directory in dirs:
        skills.update(_load_skills_from_dir(directory, workspace_root))
    return skills


def _resolve_skill_dirs(
    *,
    skills_dir: str | Path | None,
    user_config_dir: Path | None,
    include_user_global: bool,
    extra_dirs: Sequence[Path] = (),
) -> tuple[str | Path, ...]:
    if skills_dir is not None:
        return (skills_dir,)
    if not include_user_global:
        return (*extra_dirs, *DEFAULT_SKILL_DIRS)
    global_dir = (
        user_config_dir / "skills" if user_config_dir is not None else default_user_skills_dir()
    )
    return (global_dir, *extra_dirs, *DEFAULT_SKILL_DIRS)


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
        skill = _load_skill_file(skill_file)
        if skill is not None:
            skills[skill.name] = skill
    return skills


def _load_skill_file(skill_file: Path) -> Skill | None:
    try:
        fm = frontmatter.load(skill_file)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        logger.warning("Failed to load skill %s: %s", skill_file, exc)
        return None

    name = fm.get("name")
    description = fm.get("description")
    if not isinstance(name, str) or not isinstance(description, str):
        return None

    parsed = _parse_skill_metadata(skill_file, fm)
    if parsed is None:
        return None
    arguments, context, allowed_tools, model = parsed
    body = fm.content if isinstance(fm.content, str) else ""
    return Skill(
        name=name,
        description=description,
        path=skill_file,
        body=body,
        arguments=arguments,
        context=context,
        allowed_tools=allowed_tools,
        model=model,
    )


def _parse_skill_metadata(
    skill_file: Path,
    fm: frontmatter.Post,
) -> tuple[tuple[str, ...], str, tuple[str, ...] | None, str | None] | None:
    arguments = _parse_frontmatter_arguments(fm.get("arguments"))
    if arguments is None:
        logger.warning("Invalid arguments in skill %s: %r", skill_file, fm.get("arguments"))
        return None
    context = _parse_frontmatter_context(fm.get("context"))
    if context is None:
        logger.warning("Invalid context in skill %s: %r", skill_file, fm.get("context"))
        return None
    allowed_tools, tools_valid = _parse_frontmatter_allowed_tools(fm.get("allowed-tools"))
    if not tools_valid:
        logger.warning(
            "Invalid allowed-tools in skill %s: %r",
            skill_file,
            fm.get("allowed-tools"),
        )
        return None
    model, model_valid = _parse_frontmatter_model(fm.get("model"))
    if not model_valid:
        logger.warning("Invalid model in skill %s: %r", skill_file, fm.get("model"))
        return None
    return arguments, context, allowed_tools, model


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


def _parse_frontmatter_allowed_tools(raw: object) -> tuple[tuple[str, ...] | None, bool]:
    if raw is None:
        return None, True
    if not isinstance(raw, list):
        return None, False
    if not all(isinstance(item, str) for item in raw):
        return None, False
    normalized = tuple(dict.fromkeys(item.strip() for item in raw))
    try:
        validate_allowed_tools(normalized)
    except ValueError:
        return None, False
    return normalized, True


def _parse_frontmatter_model(raw: object) -> tuple[str | None, bool]:
    if raw is None:
        return None, True
    if not isinstance(raw, str):
        return None, False
    model = raw.strip()
    try:
        validate_skill_model(model)
    except ValueError:
        return None, False
    return model, True
