from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.config import Config, ConfigError, ConfiguredModel, list_configured_models
from the_harness.runtime import (
    ReasoningEffort,
    format_cost_report,
    is_model_priced,
    parse_reasoning_effort,
)
from the_harness.tui.status import resolve_context_window

if TYPE_CHECKING:
    from the_harness.harness import Harness
    from the_harness.session import Session

_EXACT_COMMANDS: frozenset[str] = frozenset({"/clear", "/diff", "/exit"})
_ARG_COMMANDS: frozenset[str] = frozenset({"/model", "/cost", "/reasoning"})


@dataclass(frozen=True)
class SlashCommandResult:
    """Outcome of executing a built-in TUI slash command without an LLM turn."""

    notice: str | None = None
    notice_class: str = "notice-info"
    status_updates: dict[str, Any] = field(default_factory=dict)


def parse_builtin_command(text: str) -> tuple[str, str] | None:
    """Parse a built-in slash command and its trailing arguments, or return ``None``."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    if stripped in _EXACT_COMMANDS:
        return (stripped[1:], "")
    parts = stripped.split(maxsplit=1)
    token = parts[0].lower()
    if token not in _ARG_COMMANDS:
        return None
    args = parts[1].strip() if len(parts) > 1 else ""
    return (token[1:], args)


def execute_slash_command(
    command: str,
    args: str,
    *,
    harness: Harness,
    session: Session | None,
) -> SlashCommandResult:
    """Execute ``/model``, ``/cost``, or ``/reasoning`` and return notice and status updates."""
    if command == "model":
        return _handle_model_command(args, harness=harness)
    if command == "cost":
        return _handle_cost_command(args, harness=harness, session=session)
    if command == "reasoning":
        return _handle_reasoning_command(args, harness=harness)
    return SlashCommandResult(
        notice=f"[error] Unknown command: /{command}", notice_class="notice-error"
    )


def _handle_model_command(args: str, *, harness: Harness) -> SlashCommandResult:
    if not args:
        models = list_configured_models(harness.config, extra_models=harness.known_models)
        return SlashCommandResult(notice=_format_model_list(models), notice_class="notice-info")
    try:
        new_config = harness.switch_model(args)
    except ConfigError as exc:
        return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")

    context_window = resolve_context_window(new_config)
    lines = [f"Switched model to {new_config.provider}/{new_config.model}"]
    if context_window is not None:
        lines[0] += f" (ctx: {context_window:,})"
    warning = _unsupported_reasoning_note(new_config, harness.reasoning_effort)
    if warning is not None:
        lines.append(warning)
    return SlashCommandResult(
        notice="\n".join(lines),
        notice_class="notice-info",
        status_updates={
            "model": new_config.model,
            "provider": new_config.provider,
            "context_window": context_window,
        },
    )


def _handle_cost_command(
    args: str,
    *,
    harness: Harness,
    session: Session | None,
) -> SlashCommandResult:
    if args:
        return SlashCommandResult(notice="[error] Usage: /cost", notice_class="notice-error")
    return SlashCommandResult(
        notice=format_cost_report(session, harness.config),
        notice_class="notice-info",
    )


def _handle_reasoning_command(args: str, *, harness: Harness) -> SlashCommandResult:
    if not args:
        effort = harness.cycle_reasoning_effort()
    else:
        try:
            effort = parse_reasoning_effort(args)
        except ValueError as exc:
            return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")
        harness.set_reasoning_effort(effort)

    lines = [f"Reasoning effort set to {effort.value}"]
    warning = _unsupported_reasoning_note(harness.config, effort)
    if warning is not None:
        lines.append(warning)
    return SlashCommandResult(
        notice="\n".join(lines),
        notice_class="notice-info",
        status_updates={"reasoning_effort": effort},
    )


def _format_model_list(models: list[ConfiguredModel]) -> str:
    if not models:
        return "No configured models found."
    lines = ["Configured models:"]
    for idx, item in enumerate(models, start=1):
        marker = "*" if item.is_active else " "
        meta: list[str] = []
        if item.spec is not None and item.spec.context_window > 0:
            meta.append(f"ctx={item.spec.context_window:,}")
        meta.append("priced" if is_model_priced(item.spec) else "unpriced")
        if item.spec is not None and item.spec.supports_reasoning:
            meta.append("reasoning")
        if item.is_default:
            meta.append("default")
        details = ", ".join(meta)
        lines.append(f"  {marker} {idx}. {item.display_name} ({details})")
    lines.append("Switch with /model <id>, /model <provider>:<id>, or /model <#>.")
    return "\n".join(lines)


def _unsupported_reasoning_note(config: Config, effort: ReasoningEffort) -> str | None:
    if effort is ReasoningEffort.off:
        return None
    try:
        spec = config.active_model_spec()
    except ConfigError:
        return None
    if not spec.supports_reasoning:
        return (
            f"Note: {config.provider}/{config.model} reports supports_reasoning=false; "
            "reasoning parameter will be omitted."
        )
    return None
