from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual.widgets import Static

from the_harness.runtime import PermissionMode, ReasoningEffort, format_usd

if TYPE_CHECKING:
    from the_harness.config import Config

MISSING_VALUE = "—"


@dataclass(frozen=True)
class StatusSnapshot:
    """Immutable view model rendered in the TUI status bar."""

    model: str
    provider: str
    workspace_root: Path
    permission_mode: PermissionMode
    git_branch: str | None = None
    context_tokens: int = 0
    context_window: int | None = None
    estimated_cost: float | None = None
    reasoning_effort: ReasoningEffort = ReasoningEffort.off
    is_cli_backend: bool = False
    billing_label: str | None = None
    effort_label: str | None = None
    effort_supported: bool = True


def resolve_context_window(config: Config) -> int | None:
    """Return the active model's context window, or ``None`` if unknown."""
    window = config.active_model_spec().context_window
    return window if window > 0 else None


def format_workspace_path(workspace_root: Path) -> str:
    """Shorten ``workspace_root`` under the user's home directory when possible."""
    resolved = workspace_root.resolve()
    home = Path.home().resolve()
    try:
        relative = resolved.relative_to(home)
    except ValueError:
        return str(resolved)
    return "~" if str(relative) == "." else f"~/{relative}"


def format_context_usage(tokens: int, context_window: int | None) -> str:
    """Format token count with optional context window percentage."""
    safe_tokens = max(tokens, 0)
    if context_window is not None and context_window > 0:
        percent = (safe_tokens / context_window) * 100
        return f"{safe_tokens:,}/{context_window:,} ({percent:.1f}%)"
    return f"{safe_tokens:,}"


def format_cost(estimated_cost: float | None) -> str:
    """Format cumulative estimated USD cost, returning ``—`` when unpriced."""
    if estimated_cost is None:
        return MISSING_VALUE
    return format_usd(estimated_cost)


def _split_status_bar(snapshot: StatusSnapshot) -> tuple[str, str]:
    cwd = format_workspace_path(snapshot.workspace_root)
    branch = snapshot.git_branch or MISSING_VALUE
    context = format_context_usage(snapshot.context_tokens, snapshot.context_window)
    billing = (
        f"plan:{snapshot.billing_label or 'subscription'}"
        if snapshot.is_cli_backend
        else f"cost:{format_cost(snapshot.estimated_cost)}"
    )
    effort_segment = _format_effort_segment(snapshot)
    prefix = (
        f"{snapshot.provider}/{snapshot.model} | {cwd} | git:{branch} | "
        f"ctx:{context} | {billing} | {effort_segment}"
    )
    return prefix, f"mode:{snapshot.permission_mode.value}"


def _format_effort_segment(snapshot: StatusSnapshot) -> str:
    if snapshot.is_cli_backend:
        if not snapshot.effort_supported:
            return ""
        label = snapshot.effort_label or "default"
        return f"effort:{label} | "
    return f"effort:{snapshot.reasoning_effort.value} | "


def format_status_bar(snapshot: StatusSnapshot) -> str:
    """Format the single-line status bar summary for ``snapshot``."""
    prefix, mode_segment = _split_status_bar(snapshot)
    return f"{prefix}{mode_segment}"


class StatusBar(Static):
    """Persistent bottom bar displaying model, workspace, usage, cost, and mode."""

    COMPONENT_CLASSES: ClassVar[set[str]] = {"status-bar--mode-auto"}

    def __init__(self, snapshot: StatusSnapshot, *, id: str | None = None) -> None:  # noqa: A002
        self._snapshot = snapshot
        super().__init__(format_status_bar(snapshot), id=id, markup=False)
        self._sync_mode_class(snapshot.permission_mode)

    @property
    def snapshot(self) -> StatusSnapshot:
        """Return the current status snapshot rendered by this bar."""
        return self._snapshot

    def render(self) -> Text:
        """Render the status bar, highlighting only the mode segment in ``auto`` mode."""
        prefix, mode_segment = _split_status_bar(self._snapshot)
        rendered = Text(prefix)
        mode_style = (
            self.get_component_rich_style("status-bar--mode-auto", partial=True)
            if self._snapshot.permission_mode is PermissionMode.auto
            else ""
        )
        rendered.append(mode_segment, style=mode_style)
        return rendered

    def update_snapshot(self, snapshot: StatusSnapshot) -> None:
        """Replace the displayed status snapshot and re-render the bar."""
        self._snapshot = snapshot
        self._sync_mode_class(snapshot.permission_mode)
        self.update(format_status_bar(snapshot))

    def update_fields(self, **changes: object) -> None:
        """Update selected fields on the current snapshot and re-render."""
        self.update_snapshot(replace(self._snapshot, **changes))  # type: ignore[arg-type]

    def _sync_mode_class(self, mode: PermissionMode) -> None:
        self.set_class(mode is PermissionMode.auto, "mode-auto")
