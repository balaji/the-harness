from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from textual.widgets import OptionList
from textual.widgets.option_list import Option

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from the_harness.skills.skill import Skill

_LEADING_SLASH_QUERY = re.compile(r"^/([^\s/]*)$")


@dataclass(frozen=True)
class SlashCommand:
    """Metadata for a built-in or skill-backed slash command."""

    name: str
    description: str

    @property
    def token(self) -> str:
        """Return the slash-prefixed command token (e.g. ``/clear``)."""
        return f"/{self.name}"


BUILTIN_SLASH_COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand(name="clear", description="Clear conversation and start a new session"),
    SlashCommand(
        name="compact",
        description="Summarize the conversation to free context (optional focus)",
    ),
    SlashCommand(name="cost", description="Show session token and cost breakdown"),
    SlashCommand(name="diff", description="Review uncommitted workspace and session changes"),
    SlashCommand(name="exit", description="Exit the-harness"),
    SlashCommand(
        name="export",
        description="Export redacted transcript to Markdown or JSON ([md|json] [path])",
    ),
    SlashCommand(
        name="fork",
        description="Fork the session into a new ID (optionally through a turn number)",
    ),
    SlashCommand(name="help", description="Show slash commands, skills, and keybindings"),
    SlashCommand(name="model", description="List, filter, or switch the active model"),
    SlashCommand(name="effort", description="Choose or set effort level"),
    SlashCommand(name="resume", description="Resume a saved session for this workspace"),
    SlashCommand(
        name="rewind",
        description="Rewind conversation to an earlier user turn (optional file rollback)",
    ),
    SlashCommand(name="undo", description="Undo file edits and creations from the last turn"),
)


def build_slash_commands(skills: Mapping[str, Skill]) -> tuple[SlashCommand, ...]:
    """Combine built-in TUI commands with discovered workspace and global skills."""
    commands: list[SlashCommand] = list(BUILTIN_SLASH_COMMANDS)
    builtin_names = {cmd.name for cmd in BUILTIN_SLASH_COMMANDS}
    for name in sorted(skills):
        if name in builtin_names:
            continue
        skill = skills[name]
        commands.append(SlashCommand(name=name, description=skill.description))
    return tuple(commands)


def extract_slash_query(text: str, cursor_location: tuple[int, int]) -> str | None:
    """Return the active slash-command query if the cursor is inside a leading command."""
    row, col = cursor_location
    if row != 0:
        return None
    lines = text.split("\n", 1)
    prefix = lines[0][:col]
    match = _LEADING_SLASH_QUERY.match(prefix)
    if match is None:
        return None
    return match.group(1)


def filter_slash_commands(
    query: str,
    commands: Sequence[SlashCommand],
) -> list[SlashCommand]:
    """Return commands whose name starts with ``query`` (case-insensitive)."""
    needle = query.lower()
    return [cmd for cmd in commands if cmd.name.lower().startswith(needle)]


def _format_option_label(command: SlashCommand) -> str:
    if command.description:
        return f"{command.token:<14} {command.description}"
    return command.token


class SlashAutocomplete(OptionList):
    """Non-focusable dropdown showing matching leading slash commands."""

    can_focus = False

    def __init__(self, *, id: str | None = None) -> None:  # noqa: A002
        super().__init__(id=id, classes="hidden")
        self._matches: list[SlashCommand] = []

    @property
    def matches(self) -> tuple[SlashCommand, ...]:
        """Return the currently displayed matching slash commands."""
        return tuple(self._matches)

    @property
    def is_visible(self) -> bool:
        """Return whether the autocomplete popup is currently visible."""
        return not self.has_class("hidden") and bool(self._matches)

    def show_matches(self, matches: Sequence[SlashCommand]) -> None:
        """Display ``matches`` and highlight the first option, or hide when empty."""
        self._matches = list(matches)
        self.clear_options()
        if not self._matches:
            self.add_class("hidden")
            return
        self.add_options([Option(_format_option_label(cmd), id=cmd.name) for cmd in self._matches])
        self.highlighted = 0
        self.remove_class("hidden")

    def hide(self) -> None:
        """Hide the popup and clear its current matches."""
        self._matches = []
        self.clear_options()
        self.add_class("hidden")

    def move_selection(self, delta: int) -> None:
        """Move the highlighted command by ``delta`` rows, wrapping around."""
        if not self._matches:
            return
        current = 0 if self.highlighted is None else self.highlighted
        self.highlighted = (current + delta) % len(self._matches)

    def selected_command(self) -> SlashCommand | None:
        """Return the currently highlighted command, or ``None`` if unavailable."""
        if not self._matches or self.highlighted is None:
            return None
        if 0 <= self.highlighted < len(self._matches):
            return self._matches[self.highlighted]
        return None
