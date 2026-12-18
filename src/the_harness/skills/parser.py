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
    body: str


def identified_claude_skills(skills_dir: str | Path = ".claude/skills") -> dict[str, Skill]:
    root = Path(skills_dir)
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
            body = fm.content if isinstance(fm.content, str) else ""
            skills[name] = Skill(name=name, description=description, path=skill_file, body=body)

    return skills
