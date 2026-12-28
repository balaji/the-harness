from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS
from the_harness.tui.composer import NEWLINE_KEYS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.binding import BindingType

    from the_harness.tui.autocomplete import SlashCommand


_EXTRA_KEYBINDINGS: tuple[tuple[str, str], ...] = (
    ("Enter", "Submit prompt or accept autocomplete suggestion"),
    ("Up / Down", "Navigate prompt history at first/last line"),
    ("Alt+F / Alt+B", "Move cursor forward / backward by word"),
    ("PageUp / PageDown", "Scroll transcript when composer is not scrollable"),
)


def format_help_notice(
    commands: Sequence[SlashCommand],
    bindings: Sequence[BindingType],
) -> str:
    """Format a plain-text ``/help`` reference listing commands, skills, and keybindings."""
    builtin_names = {cmd.name for cmd in BUILTIN_SLASH_COMMANDS}
    builtins = [cmd for cmd in commands if cmd.name in builtin_names]
    skills = [cmd for cmd in commands if cmd.name not in builtin_names]

    lines = ["Commands:"]
    lines.extend(f"  {cmd.token:<14} {cmd.description}" for cmd in builtins)

    lines.append("")
    lines.append("Inline shell:")
    lines.append("  !<command>     Run a shell command in workspace_root (no LLM turn)")

    if skills:
        lines.append("")
        lines.append("Skills:")
        lines.extend(f"  {skill.token:<14} {skill.description}" for skill in skills)

    newline_label = " / ".join(_format_binding_key(k) for k in NEWLINE_KEYS)
    extra_bindings = (
        _EXTRA_KEYBINDINGS[0],
        (newline_label, "Insert newline in composer"),
        *_EXTRA_KEYBINDINGS[1:],
    )
    lines.append("")
    lines.append("Keybindings:")
    for key, description in extra_bindings:
        lines.append(f"  {key:<34} {description}")
    for binding in bindings:
        if hasattr(binding, "key") and hasattr(binding, "description"):
            key_label = _format_binding_key(binding.key)
            lines.append(f"  {key_label:<34} {binding.description}")
    return "\n".join(lines)


def _format_binding_key(raw_key: str) -> str:
    parts = [part.capitalize() if part != "ctrl" else "Ctrl" for part in raw_key.split("+")]
    return "+".join(parts)
