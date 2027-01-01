from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

HookEventName = Literal["PreToolUse", "PostToolUse", "SessionStart", "TurnComplete"]
HookSource = Literal["user", "project"]

HOOK_EVENT_NAMES: tuple[HookEventName, ...] = (
    "PreToolUse",
    "PostToolUse",
    "SessionStart",
    "TurnComplete",
)
TOOL_HOOK_EVENTS: frozenset[str] = frozenset({"PreToolUse", "PostToolUse"})
DEFAULT_HOOK_TIMEOUT_SECONDS: float = 10.0
MAX_HOOK_TIMEOUT_SECONDS: float = 600.0


@dataclass(frozen=True)
class HookDefinition:
    """Single configured lifecycle shell hook entry."""

    event: HookEventName
    command: str
    matchers: tuple[str, ...] = ()
    timeout_seconds: float = DEFAULT_HOOK_TIMEOUT_SECONDS
    enabled: bool = True
    source: HookSource = "user"
    cwd: Path | None = None
    extra_env: tuple[tuple[str, str], ...] = ()
    source_path: Path | None = None
    matcher_is_regex: bool = False

    def matches_tool(self, tool_name: str) -> bool:
        """Return ``True`` when this hook applies to ``tool_name``."""
        if not self.matchers:
            return True
        if self.matcher_is_regex:
            return any(re.fullmatch(pattern, tool_name) is not None for pattern in self.matchers)
        return any(fnmatch.fnmatchcase(tool_name, pattern) for pattern in self.matchers)


@dataclass(frozen=True)
class HooksConfig:
    """Layered configuration for lifecycle shell hooks and project trust rules."""

    enabled: bool = True
    default_timeout_seconds: float = DEFAULT_HOOK_TIMEOUT_SECONDS
    allow_project_hooks: bool = False
    trusted_project_roots: tuple[str, ...] = ()
    pre_tool_use: tuple[HookDefinition, ...] = ()
    post_tool_use: tuple[HookDefinition, ...] = ()
    session_start: tuple[HookDefinition, ...] = ()
    turn_complete: tuple[HookDefinition, ...] = ()

    def __bool__(self) -> bool:
        """Return ``True`` when at least one hook is configured."""
        return bool(
            self.pre_tool_use or self.post_tool_use or self.session_start or self.turn_complete
        )

    def hooks_for(self, event: HookEventName) -> tuple[HookDefinition, ...]:
        """Return all configured hooks for ``event`` regardless of trust or enabled flags."""
        if event == "PreToolUse":
            return self.pre_tool_use
        if event == "PostToolUse":
            return self.post_tool_use
        if event == "SessionStart":
            return self.session_start
        return self.turn_complete

    def all_hooks(self) -> tuple[HookDefinition, ...]:
        """Return all configured hooks across every lifecycle event."""
        return (*self.pre_tool_use, *self.post_tool_use, *self.session_start, *self.turn_complete)

    def has_project_hooks(self) -> bool:
        """Return ``True`` when any enabled hook originates from project config."""
        return any(hook.enabled and hook.source == "project" for hook in self.all_hooks())

    def is_project_trusted(self, workspace_root: Path) -> bool:
        """Return ``True`` when project-level hooks may execute for ``workspace_root``."""
        if self.allow_project_hooks:
            return True
        if not self.trusted_project_roots:
            return False
        resolved_workspace = workspace_root.resolve()
        for raw_root in self.trusted_project_roots:
            candidate = Path(raw_root).expanduser().resolve()
            if resolved_workspace == candidate or resolved_workspace.is_relative_to(candidate):
                return True
        return False

    def active_hooks_for(
        self,
        event: HookEventName,
        *,
        workspace_root: Path,
        tool_name: str | None = None,
    ) -> tuple[HookDefinition, ...]:
        """Return enabled, trusted, and matcher-compatible hooks for ``event``."""
        if not self.enabled:
            return ()
        trusted = self.is_project_trusted(workspace_root)
        active: list[HookDefinition] = []
        for hook in self.hooks_for(event):
            if not hook.enabled:
                continue
            if hook.source == "project" and not trusted:
                continue
            if tool_name is not None and not hook.matches_tool(tool_name):
                continue
            active.append(hook)
        return tuple(active)

    def skipped_project_hooks(self, workspace_root: Path) -> tuple[HookDefinition, ...]:
        """Return enabled project hooks skipped because ``workspace_root`` is untrusted."""
        if not self.enabled or self.is_project_trusted(workspace_root):
            return ()
        return tuple(hook for hook in self.all_hooks() if hook.enabled and hook.source == "project")
