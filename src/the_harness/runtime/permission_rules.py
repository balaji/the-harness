"""Declarative permission-rule matching against tool invocations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.runtime.guardrails import (
    PathInspection,
    match_allow_command,
    match_deny_commands,
    match_path_rules,
    match_tool_rules,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from the_harness.config.models import PermissionRules


def match_deny_rule(
    tool_name: str,
    args: dict[str, Any],
    inspection: PathInspection,
    rules: PermissionRules,
    *,
    workspace_root: Path | None = None,
) -> str | None:
    """Return the first configured deny rule matching this invocation."""
    tool_match = match_tool_rules(tool_name, rules.deny_tools)
    if tool_match is not None:
        return tool_match
    if tool_name == "Bash":
        command = args.get("command")
        if isinstance(command, str) and command.strip():
            cmd_match = match_deny_commands(command, rules.deny_commands)
            if cmd_match is not None:
                return cmd_match
    return match_path_rules(
        inspection.resolved_paths,
        rules.deny_paths,
        workspace_root=workspace_root,
    )


def match_allow_rule(
    tool_name: str,
    args: dict[str, Any],
    inspection: PathInspection,
    rules: PermissionRules,
    *,
    workspace_root: Path | None = None,
) -> str | None:
    """Return a matched allow rule name, or ``None`` when nothing matches."""
    tool_match = match_tool_rules(tool_name, rules.allow_tools)
    if tool_match is not None:
        return tool_match
    if tool_name == "Bash":
        command = args.get("command")
        if isinstance(command, str) and command.strip():
            return match_allow_command(command, rules.allow_commands)
        return None
    return match_path_rules(
        inspection.resolved_paths,
        rules.allow_paths,
        workspace_root=workspace_root,
    )
