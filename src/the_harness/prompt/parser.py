import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection


def slash_commands_in_prompt(prompt: str, skills: Collection[str]) -> dict[str, str]:
    """Extract leading slash commands that match known skills and map them to trailing context.

    Args:
        prompt: The raw user prompt string.
        skills: Collection of valid skill names.

    Returns:
        A dict mapping each unique matched slash command name (in order of appearance)
        to the remaining prompt text after the last leading command.
    """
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
    return dict.fromkeys(names, context)


def _parse_slash_command(token: str) -> str | None:
    if len(token) < 2 or not token.startswith("/") or token.startswith("//"):
        return None
    name = token[1:].rstrip(".,;:!?")
    if not name or "/" in name:
        return None
    return name
