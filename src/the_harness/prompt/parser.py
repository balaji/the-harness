import logging
import re
import shlex
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import frontmatter
import yaml

logger = logging.getLogger(__name__)

_ARGUMENT_PATTERN = re.compile(
    r"(?<!\\)(?P<prefix>(?:\\\\)*)"
    r"(?:\$ARGUMENTS\[(?P<bracket_idx>\d+)\]|\$ARGUMENTS\b|\$(?P<pos_idx>\d+)\b)"
)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str

    def has_arguments(self) -> bool:
        return bool(_ARGUMENT_PATTERN.search(self.body))


def _split_arguments(phrase: str) -> list[str]:
    if not phrase.strip():
        return []
    try:
        return shlex.split(phrase)
    except ValueError:
        return phrase.split()


def substitute_arguments(s: Skill, phrase: str) -> str:
    if not s.has_arguments():
        cleaned = phrase.strip()
        if not cleaned:
            return s.body
        if not s.body.strip():
            return f"ARGUMENTS: {cleaned}"
        return f"{s.body.rstrip()}\n\nARGUMENTS: {cleaned}"

    args = _split_arguments(phrase)

    def _replace(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        idx_str = match.group("bracket_idx") or match.group("pos_idx")
        if idx_str is not None:
            idx = int(idx_str)
            value = args[idx] if idx < len(args) else ""
        else:
            value = phrase
        return f"{prefix}{value}"

    return _ARGUMENT_PATTERN.sub(_replace, s.body)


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


def _parse_slash_command(token: str) -> str | None:
    if len(token) < 2 or not token.startswith("/") or token.startswith("//"):
        return None
    name = token[1:].rstrip(".,;:!?")
    if not name or "/" in name:
        return None
    return name


def slash_commands_in_prompt(prompt: str, skills: Collection[str]) -> dict[str, str]:
    names: list[str] = []
    last_end = 0
    for match in re.finditer(r"\S+", prompt):
        name = _parse_slash_command(match.group())
        if name is None or name not in skills:
            break
        if name not in names:
            names.append(name)
        last_end = match.end()

    if not names:
        return {}

    context = prompt[last_end:].strip()
    return {name: context for name in names}
