from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS
from the_harness.tui.composer import NEWLINE_KEYS
from the_harness.tui.info_dialog import InfoDialog

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.binding import BindingType

    from the_harness.tui.autocomplete import SlashCommand

_HELP_TITLE = "Help"
_HELP_HINT = "↑/↓ scroll · PgUp/PgDn page · Home/End jump · Enter / Esc dismiss"
_SECTION_STYLE = "bold cyan"
_LABEL_STYLE = "bold"
_EXTRA_KEYBINDINGS: tuple[tuple[str, str], ...] = (
    ("Enter", "Submit prompt or accept autocomplete suggestion"),
    ("Ctrl+V", "Paste clipboard image (or text) into composer"),
    ("Up / Down", "Cycle history when empty; move cursor in text"),
    ("Alt+F / Alt+B", "Move cursor forward / backward by word"),
    ("PageUp / PageDown", "Scroll transcript when composer is not scrollable"),
)


class HelpDialog(InfoDialog):
    """Scrollable, dismissible overlay displaying commands, skills, and keybindings."""

    def __init__(
        self,
        content: str | Text,
        *,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(_HELP_TITLE, content, hint=_HELP_HINT, id=id)


def format_help_notice(
    commands: Sequence[SlashCommand],
    bindings: Sequence[BindingType],
) -> str:
    """Format a plain-text ``/help`` reference listing commands, skills, and keybindings."""
    return str(render_help_content(commands, bindings))


def render_help_content(
    commands: Sequence[SlashCommand],
    bindings: Sequence[BindingType],
    *,
    section_style: str = _SECTION_STYLE,
) -> Text:
    """Render styled ``/help`` content with section headings and highlighted tokens."""
    builtin_names = {cmd.name for cmd in BUILTIN_SLASH_COMMANDS}
    builtins = [cmd for cmd in commands if cmd.name in builtin_names]
    skills = [cmd for cmd in commands if cmd.name not in builtin_names]

    text = Text()
    _append_section_entries(
        text,
        "Commands:",
        [(f"{cmd.token:<14}", cmd.description) for cmd in builtins],
        heading_style=section_style,
    )
    text.append("\n")
    _append_section_entries(
        text,
        "Inline shell:",
        [("!<command>    ", "Run a shell command in workspace_root (no LLM turn)")],
        heading_style=section_style,
    )
    if skills:
        text.append("\n")
        _append_section_entries(
            text,
            "Skills:",
            [(f"{skill.token:<14}", skill.description) for skill in skills],
            heading_style=section_style,
        )
    text.append("\n")
    _append_section_entries(
        text,
        "Keybindings:",
        _collect_keybinding_entries(bindings),
        heading_style=section_style,
    )
    return text


def _collect_keybinding_entries(bindings: Sequence[BindingType]) -> list[tuple[str, str]]:
    newline_label = " / ".join(_format_binding_key(k) for k in NEWLINE_KEYS)
    extra_bindings = (
        _EXTRA_KEYBINDINGS[0],
        (newline_label, "Insert newline in composer"),
        *_EXTRA_KEYBINDINGS[1:],
    )
    entries = [(f"{key:<34}", description) for key, description in extra_bindings]
    for binding in bindings:
        if hasattr(binding, "key") and hasattr(binding, "description"):
            key_label = _format_binding_key(binding.key)
            entries.append((f"{key_label:<34}", binding.description))
    return entries


def _append_section_entries(
    text: Text,
    heading: str,
    entries: Sequence[tuple[str, str]],
    *,
    heading_style: str = _SECTION_STYLE,
) -> None:
    text.append(heading, style=heading_style)
    for label, description in entries:
        text.append("\n  ")
        text.append(label, style=_LABEL_STYLE)
        text.append(f" {description}")
    text.append("\n")


def _format_binding_key(raw_key: str) -> str:
    parts = [part.capitalize() if part != "ctrl" else "Ctrl" for part in raw_key.split("+")]
    return "+".join(parts)
