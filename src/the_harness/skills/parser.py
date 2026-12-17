import logging
from dataclasses import dataclass
from pathlib import Path

import frontmatter
import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path


def identified_claude_skills(skills_dir: str | Path = ".claude/skills") -> list[Skill]:
    root = Path(skills_dir)
    if not root.is_dir():
        return []

    skills: list[Skill] = []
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
            skills.append(Skill(name=name, description=description, path=skill_file))

    return skills
