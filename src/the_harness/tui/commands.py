from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.config import (
    Config,
    ConfigError,
    ConfiguredModel,
    filter_configured_models,
    list_configured_models,
    resolve_model_target,
)
from the_harness.runtime import (
    ReasoningEffort,
    allowed_reasoning_efforts,
    format_cost_report,
    parse_reasoning_effort,
    session_has_images,
)
from the_harness.tui.status import resolve_context_window

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.harness import Harness
    from the_harness.session import Session

_EXACT_COMMANDS: frozenset[str] = frozenset(
    {"/clear", "/diff", "/exit", "/help", "/resume", "/undo"}
)
_ARG_COMMANDS: frozenset[str] = frozenset(
    {"/compact", "/cost", "/effort", "/export", "/fork", "/model", "/rewind"}
)


@dataclass(frozen=True)
class SlashCommandResult:
    """Outcome of executing a built-in TUI slash command without an LLM turn."""

    notice: str | None = None
    notice_class: str = "notice-info"
    status_updates: dict[str, Any] = field(default_factory=dict)
    displayed_models: tuple[ConfiguredModel, ...] | None = None
    open_model_picker: bool = False
    open_reasoning_picker: bool = False
    open_cost_dialog: bool = False
    cost_report: str | None = None
    picker_query: str = ""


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
    listed_models: Sequence[ConfiguredModel] | None = None,
) -> SlashCommandResult:
    """Execute ``/model``, ``/cost``, or ``/effort`` and return notice and status updates."""
    if command == "model":
        return _handle_model_command(
            args,
            harness=harness,
            session=session,
            listed_models=listed_models,
        )
    if command == "cost":
        return _handle_cost_command(args, harness=harness, session=session)
    if command == "effort":
        return _handle_effort_command(args, harness=harness)
    return SlashCommandResult(
        notice=f"[error] Unknown command: /{command}", notice_class="notice-error"
    )


def _handle_model_command(
    args: str,
    *,
    harness: Harness,
    session: Session | None,
    listed_models: Sequence[ConfiguredModel] | None,
) -> SlashCommandResult:
    all_models = list_configured_models(harness.config, extra_models=harness.known_models)
    if not args:
        return _model_picker_result(all_models, query="")
    if any(ch.isspace() for ch in args) or args.startswith(":"):
        matches = filter_configured_models(all_models, args)
        if not matches:
            return SlashCommandResult(
                notice=(
                    f"No models matching '{args}'. Switch directly with /model <provider>:<id>."
                ),
                notice_class="notice-info",
            )
        return _model_picker_result(all_models, query=args)
    if args.isdigit() and listed_models:
        return _switch_by_index(args, listed_models, harness=harness, session=session)
    return _resolve_or_filter_model(
        args,
        all_models,
        harness=harness,
        session=session,
        listed_models=listed_models,
    )


def _switch_by_index(
    raw_index: str,
    listed_models: Sequence[ConfiguredModel],
    *,
    harness: Harness,
    session: Session | None,
) -> SlashCommandResult:
    index = int(raw_index)
    if not (1 <= index <= len(listed_models)):
        return SlashCommandResult(
            notice=(
                f"[error] Model index '{raw_index}' out of range (1-{len(listed_models)}). "
                "Run /model to browse available models."
            ),
            notice_class="notice-error",
        )
    return _switch_to_target(
        listed_models[index - 1].qualified_id,
        harness=harness,
        session=session,
    )


def _resolve_or_filter_model(
    args: str,
    all_models: list[ConfiguredModel],
    *,
    harness: Harness,
    session: Session | None,
    listed_models: Sequence[ConfiguredModel] | None,
) -> SlashCommandResult:
    try:
        provider, model_id = resolve_model_target(
            harness.config,
            args,
            extra_models=harness.known_models,
            listed_models=listed_models,
        )
    except ConfigError as exc:
        if (
            ":" not in args
            and not args.isdigit()
            and "Ambiguous model" not in str(exc)
            and filter_configured_models(all_models, args)
        ):
            return _model_picker_result(all_models, query=args)
        return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")
    return _switch_to_target(f"{provider}:{model_id}", harness=harness, session=session)


def _model_picker_result(
    all_models: list[ConfiguredModel],
    *,
    query: str,
) -> SlashCommandResult:
    return SlashCommandResult(
        displayed_models=tuple(all_models),
        open_model_picker=True,
        picker_query=query,
    )


def _switch_to_target(
    target: str,
    *,
    harness: Harness,
    session: Session | None,
) -> SlashCommandResult:
    previous_effort = harness.reasoning_effort
    try:
        new_config = harness.switch_model(target, session=session)
    except ConfigError as exc:
        return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")
    context_window = resolve_context_window(new_config)
    spec = new_config.active_model_spec()
    lines = [f"Switched model to {new_config.provider}/{new_config.model}"]
    if new_config.is_cli_backend:
        lines[0] += f" ({new_config.transport})"
    elif context_window is not None:
        lines[0] += f" (ctx: {context_window:,})"
    elif spec.is_fallback:
        lines[0] += " (unlisted; fallback metadata)"
    effort_label, _, effort_supported = harness.effort_status()
    status_updates: dict[str, Any] = {
        "model": new_config.model,
        "provider": new_config.provider,
        "context_window": context_window,
        "is_cli_backend": new_config.is_cli_backend,
        "billing_label": new_config.billing_label,
        "effort_label": effort_label,
        "effort_supported": effort_supported,
    }
    if not new_config.is_cli_backend and harness.reasoning_effort is not previous_effort:
        lines.append(
            f"Effort adjusted from {previous_effort.value} to "
            f"{harness.reasoning_effort.value} for {new_config.provider}/{new_config.model}."
        )
        status_updates["reasoning_effort"] = harness.reasoning_effort
    warning = (
        None
        if new_config.is_cli_backend
        else _unsupported_reasoning_note(new_config, harness.reasoning_effort)
    )
    if warning is not None:
        lines.append(warning)
    if not spec.supports_vision and session is not None and session_has_images(session):
        lines.append(
            "Note: Earlier images in this conversation will be replaced with text "
            "placeholders while using this text-only model."
        )
    return SlashCommandResult(
        notice="\n".join(lines),
        notice_class="notice-info",
        status_updates=status_updates,
        displayed_models=None,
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
        open_cost_dialog=True,
        cost_report=format_cost_report(session, harness.config),
    )


def _handle_effort_command(args: str, *, harness: Harness) -> SlashCommandResult:
    if harness.config.is_cli_backend:
        return _handle_cli_effort_command(args, harness=harness)
    if not args:
        return SlashCommandResult(open_reasoning_picker=True)
    try:
        effort = parse_reasoning_effort(args)
    except ValueError as exc:
        return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")
    spec = harness.config.active_model_spec()
    allowed = allowed_reasoning_efforts(spec)
    if spec.supports_reasoning and effort not in allowed:
        valid = ", ".join(level.value for level in allowed)
        return SlashCommandResult(
            notice=(
                f"[error] Effort '{effort.value}' is not supported by "
                f"{harness.config.provider}/{harness.config.model}. Choose from: {valid}"
            ),
            notice_class="notice-error",
        )
    harness.set_reasoning_effort(effort)

    lines = [f"Effort set to {effort.value}"]
    warning = _unsupported_reasoning_note(harness.config, effort)
    if warning is not None:
        lines.append(warning)
    return SlashCommandResult(
        notice="\n".join(lines),
        notice_class="notice-info",
        status_updates={"reasoning_effort": effort},
    )


def _handle_cli_effort_command(args: str, *, harness: Harness) -> SlashCommandResult:
    _label, allowed, supported = harness.effort_status()
    if not supported:
        return SlashCommandResult(
            notice=(
                f"{harness.config.provider}/{harness.config.model} does not expose "
                "a configurable effort setting."
            ),
            notice_class="notice-info",
        )
    if not args:
        return SlashCommandResult(open_reasoning_picker=True)
    try:
        effort = parse_reasoning_effort(args)
    except ValueError as exc:
        return SlashCommandResult(notice=f"[error] {exc}", notice_class="notice-error")
    if allowed and effort not in allowed:
        valid = ", ".join(level.value for level in allowed)
        return SlashCommandResult(
            notice=(
                f"[error] Effort '{effort.value}' is not supported by "
                f"{harness.config.provider}/{harness.config.model}. Choose from: {valid}"
            ),
            notice_class="notice-error",
        )
    harness.set_reasoning_effort(effort)
    return SlashCommandResult(
        notice=f"Effort set to {effort.value}",
        notice_class="notice-info",
        status_updates={"reasoning_effort": effort, "effort_label": effort.value},
    )


def _unsupported_reasoning_note(config: Config, effort: ReasoningEffort) -> str | None:
    if effort is ReasoningEffort.off:
        return None
    spec = config.active_model_spec()
    if not spec.is_fallback and not spec.supports_reasoning:
        return (
            f"Note: {config.provider}/{config.model} reports supports_reasoning=false; "
            "reasoning parameter will be omitted."
        )
    return None
