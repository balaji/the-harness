from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from the_harness.config import (
    USER_SELECTION_PATH,
    Config,
    ConfigError,
    SelectionStore,
    load_config,
    start_background_catalog_refresh,
)
from the_harness.harness import Harness
from the_harness.headless import (
    EXIT_ERROR,
    EXIT_INVALID_ARGS,
    EXIT_OK,
    CliEventRenderer,
    HeadlessEventTracker,
    HeadlessUsageError,
    OutputFormat,
    emit_json_summary,
    make_event_handlers,
    resolve_headless_prompt,
    validate_headless_limits,
    write_stderr_line,
)
from the_harness.logging import (
    add_logging_secrets,
    configure_logging,
    format_logging_oserror,
    is_logging_configured,
    resolve_cli_log_level,
    suppress_stderr_logging,
)
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    DEFAULT_PERMISSION_MODE,
    BackendPreflightError,
    PermissionMode,
    PermissionPolicy,
    is_model_priced,
)
from the_harness.session import Session, SessionStorageError, session_from_raw_messages
from the_harness.tui import HarnessTuiApp, SessionPickerApp

if TYPE_CHECKING:
    from pathlib import Path

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.config import ModelSpec
    from the_harness.session import SessionStore, SessionSummary
    from the_harness.tools import ToolRegistry
    from the_harness.tools.lsp import LSPTool

logger = logging.getLogger(__name__)


def _apply_persisted_selection(harness: Harness, config: Config | None, args: Any) -> None:
    if isinstance(config, Config):
        return
    if getattr(args, "provider", None) or getattr(args, "model", None):
        return
    if isinstance(harness.config, Config) and harness.config.explicit_selection:
        return
    harness.restore_persisted_selection()


def _init_headless_harness(  # noqa: PLR0913
    args: Any,
    *,
    config: Config | None,
    resolved_config: Config,
    workspace_root: Path | None,
    registry: ToolRegistry | None,
    resolved_turns: int,
    resolved_budget: float | None,
    permission_policy: PermissionPolicy | None,
    lsp_tool_override: LSPTool | None,
) -> Harness:
    _warn_if_unpriced_budget(resolved_config, resolved_budget)
    active_policy = _resolve_permission_policy(args, permission_policy, resolved_config)
    harness = Harness(
        config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        max_turns=resolved_turns,
        max_budget_usd=resolved_budget,
        permission_policy=active_policy,
        lsp_tool=lsp_tool_override,
        selection_store=SelectionStore(USER_SELECTION_PATH),
    )
    _apply_persisted_selection(harness, config, args)
    add_logging_secrets(harness.known_secrets())
    if config is None and isinstance(resolved_config, Config):
        start_background_catalog_refresh(resolved_config, on_refresh=harness.update_catalog_models)
    return harness


def the_loop(  # noqa: PLR0913
    args: Any,
    *,
    max_turns: int | None = None,
    max_budget_usd: float | None = None,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    permission_policy: PermissionPolicy | None = None,
    exit_on_nonzero: bool = False,
    read_stdin: bool = False,
) -> str | None:
    """Run the headless CLI agent loop and emit output in the selected format."""
    verbose = bool(getattr(args, "verbose", False))
    debug = bool(getattr(args, "debug", False))
    log_file = getattr(args, "log_file", None)
    trace_file = getattr(args, "trace_file", None)
    try:
        _ensure_cli_logging(
            verbose=verbose,
            debug=debug,
            log_file=log_file,
            trace_file=trace_file,
        )
    except OSError as exc:
        write_stderr_line(format_logging_oserror(exc, log_file, trace_file))
        if exit_on_nonzero:
            raise SystemExit(EXIT_INVALID_ARGS) from exc
        return None
    output_format: OutputFormat = getattr(args, "output_format", None) or "text"
    raw_turns = max_turns if max_turns is not None else getattr(args, "max_turns", None)
    raw_budget = (
        max_budget_usd if max_budget_usd is not None else getattr(args, "max_budget_usd", None)
    )
    try:
        resolved_turns, resolved_budget = validate_headless_limits(raw_turns, raw_budget)
        prompt = resolve_headless_prompt(getattr(args, "p", None), read_stdin=read_stdin)
        resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    except (HeadlessUsageError, ConfigError) as exc:
        write_stderr_line(str(exc))
        if exit_on_nonzero:
            raise SystemExit(EXIT_INVALID_ARGS) from exc
        return None

    harness = _init_headless_harness(
        args,
        config=config,
        resolved_config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        resolved_turns=resolved_turns,
        resolved_budget=resolved_budget,
        permission_policy=permission_policy,
        lsp_tool_override=lsp_tool_override,
    )
    if not _preflight_or_exit(harness, exit_on_nonzero=exit_on_nonzero):
        harness.close()
        return None
    tracker = HeadlessEventTracker()
    on_event, on_complete = make_event_handlers(output_format, tracker, verbose=verbose or debug)
    completed_session: list[Session] = []

    def _finish(session: Session) -> None:
        completed_session.append(session)
        on_complete(session)

    try:
        result = asyncio.run(
            _run_headless_prompt(harness, prompt, on_event=on_event, on_complete=_finish)
        )
    except KeyboardInterrupt:
        tracker.mark_interrupted()
        result = tracker.content
    finally:
        harness.close()

    session = completed_session[0] if completed_session else None
    if output_format == "json":
        emit_json_summary(tracker, session=session, model=resolved_config.model)

    _, exit_code = tracker.outcome()
    if exit_on_nonzero and exit_code != EXIT_OK:
        raise SystemExit(exit_code)
    return result


def run_tui(  # noqa: PLR0913
    args: Any,
    *,
    session: Session | None = None,
    session_store: SessionStore | None = None,
    max_turns: int | None = None,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    permission_policy: PermissionPolicy | None = None,
) -> None:
    """Launch the interactive Textual TUI with resolved CLI configuration."""
    verbose = bool(getattr(args, "verbose", False))
    debug = bool(getattr(args, "debug", False))
    log_file = getattr(args, "log_file", None)
    trace_file = getattr(args, "trace_file", None)
    try:
        _ensure_cli_logging(
            verbose=verbose,
            debug=debug,
            log_file=log_file,
            trace_file=trace_file,
        )
    except OSError as exc:
        write_stderr_line(format_logging_oserror(exc, log_file, trace_file))
        raise SystemExit(EXIT_INVALID_ARGS) from exc
    raw_turns = max_turns if max_turns is not None else getattr(args, "max_turns", None)
    try:
        resolved_turns, _ = validate_headless_limits(raw_turns, None)
        resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    except (HeadlessUsageError, ConfigError) as exc:
        write_stderr_line(str(exc))
        raise SystemExit(EXIT_INVALID_ARGS) from exc
    active_policy = _resolve_permission_policy(args, permission_policy, resolved_config)
    harness = Harness(
        config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        max_turns=resolved_turns,
        permission_policy=active_policy,
        lsp_tool=lsp_tool_override,
        session_store=session_store,
        selection_store=SelectionStore(USER_SELECTION_PATH),
    )
    _apply_persisted_selection(harness, config, args)
    add_logging_secrets(harness.known_secrets())
    try:
        resolved_session = session
        if resolved_session is None:
            if bool(getattr(args, "continue_session", False)):
                resolved_session = _load_latest_session(harness)
            elif bool(getattr(args, "resume", False)):
                resolved_session = _pick_session_to_resume(harness)
                if resolved_session is None:
                    return
        if resolved_session is not None:
            _bind_resumed_or_exit(harness, resolved_session)
        _preflight_or_exit(harness, exit_on_nonzero=True)
        tui_app = HarnessTuiApp(harness, session=resolved_session)
        if config is None and isinstance(resolved_config, Config):

            def _on_catalog_refresh(models: dict[str, ModelSpec]) -> None:
                harness.update_catalog_models(models)
                tui_app.notify_catalog_refreshed()

            start_background_catalog_refresh(resolved_config, on_refresh=_on_catalog_refresh)
        with suppress_stderr_logging():
            tui_app.run()
    finally:
        harness.close()


def run_agent(  # noqa: PLR0913
    messages: list[ChatCompletionMessageParam] | Session,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    permission_policy: PermissionPolicy | None = None,
) -> str | None:
    """Run ``AgentLoop`` synchronously over ``messages`` and return final content."""
    resolved_config = config or load_config()
    harness = Harness(
        config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        max_turns=max_turns,
        permission_policy=permission_policy,
        lsp_tool=lsp_tool_override,
    )
    session = (
        messages
        if isinstance(messages, Session)
        else session_from_raw_messages(messages, harness.workspace_root)
    )
    renderer = CliEventRenderer(stream_text=True)
    try:
        result = harness.run_sync(session, on_event=renderer.handle)
    finally:
        harness.close()
    renderer.finish(session)
    return result


def create_session(
    *,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    system_prompt: str | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
) -> Session:
    """Create a session initialized once with the assembled system prompt and skills."""
    harness = Harness(workspace_root=workspace_root, registry=registry)
    return harness.create_session(
        system_prompt=system_prompt,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
    )


def subagent_messages(
    body: str, workspace_root: Path | None = None
) -> list[ChatCompletionMessageParam]:
    """Build the initial, isolated conversation for a forked skill subagent."""
    return Harness(workspace_root=workspace_root).subagent_messages(body)


async def _run_headless_prompt(
    harness: Harness,
    prompt: str,
    *,
    on_event: Any,
    on_complete: Any,
) -> str | None:
    try:
        return await harness.run_prompt(prompt, on_event=on_event, on_complete=on_complete)
    finally:
        await harness.aclose()


def _bind_resumed_or_exit(harness: Harness, session: Session) -> None:
    try:
        harness.bind_resumed_session(session)
    except ConfigError as exc:
        write_stderr_line(str(exc))
        raise SystemExit(EXIT_INVALID_ARGS) from exc


def _preflight_or_exit(harness: Harness, *, exit_on_nonzero: bool) -> bool:
    try:
        harness.preflight_sync()
    except BackendPreflightError as exc:
        write_stderr_line(str(exc))
        if exit_on_nonzero:
            raise SystemExit(EXIT_ERROR) from exc
        return False
    return True


def _warn_if_unpriced_budget(config: Config, max_budget_usd: float | None) -> None:
    if max_budget_usd is None:
        return
    if config.is_cli_backend:
        write_stderr_line(
            f"Warning: --max-budget-usd is not supported for CLI agent backend "
            f"'{config.provider}' ({config.transport}); skipping budget enforcement."
        )
        return
    model_spec = config.active_model_spec()
    if not is_model_priced(model_spec):
        write_stderr_line(
            f"Warning: --max-budget-usd is set, but model '{config.model}' has no pricing "
            "metadata; skipping budget enforcement."
        )


def _resolve_permission_policy(
    args: Any,
    permission_policy: PermissionPolicy | None,
    config: Config | None = None,
) -> PermissionPolicy:
    if permission_policy is not None:
        return permission_policy
    raw_mode = getattr(args, "permission_mode", None)
    mode = PermissionMode(raw_mode) if raw_mode is not None else DEFAULT_PERMISSION_MODE
    rules = config.permission_rules if isinstance(config, Config) else None
    return PermissionPolicy(mode=mode, rules=rules)


def _ensure_cli_logging(
    *,
    verbose: bool,
    debug: bool,
    log_file: str | None,
    trace_file: str | None = None,
) -> None:
    if verbose or debug or log_file is not None or trace_file is not None:
        configure_logging(
            level=resolve_cli_log_level(verbose=verbose, debug=debug),
            log_file=log_file,
            trace_file=trace_file,
        )
    elif not is_logging_configured():
        configure_logging()


def _cli_overrides(args: Any) -> dict[str, Any]:
    return {
        "provider": getattr(args, "provider", None),
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
        "sandbox": getattr(args, "sandbox", None),
    }


def _list_sessions_or_exit(harness: Harness) -> list[SessionSummary]:
    try:
        return harness.session_store.list_sessions(harness.workspace_root)
    except (OSError, SessionStorageError) as exc:
        logger.warning("Failed to list sessions for %s: %s", harness.workspace_root, exc)
        write_stderr_line(
            f"Error: Unable to list saved sessions for workspace '{harness.workspace_root}': {exc}"
        )
        raise SystemExit(EXIT_INVALID_ARGS) from exc


def _load_latest_session(harness: Harness) -> Session:
    summaries = _list_sessions_or_exit(harness)
    if not summaries:
        write_stderr_line(
            f"Error: No saved session found for workspace '{harness.workspace_root}'."
        )
        raise SystemExit(EXIT_INVALID_ARGS)
    return _load_session_or_exit(harness, summaries[0].id)


def _pick_session_to_resume(harness: Harness) -> Session | None:
    summaries = _list_sessions_or_exit(harness)
    if not summaries:
        write_stderr_line(
            f"Error: No saved sessions found for workspace '{harness.workspace_root}'."
        )
        raise SystemExit(EXIT_INVALID_ARGS)
    picker_app = SessionPickerApp(summaries, workspace_root=harness.workspace_root)
    with suppress_stderr_logging():
        selected_id = picker_app.run()
    if selected_id is None:
        return None
    return _load_session_or_exit(harness, selected_id)


def _load_session_or_exit(harness: Harness, session_id: str) -> Session:
    try:
        return harness.session_store.load_session(harness.workspace_root, session_id)
    except (OSError, SessionStorageError) as exc:
        logger.warning("Failed to load session %s: %s", session_id, exc)
        write_stderr_line(f"Error: Unable to load saved session '{session_id}': {exc}")
        raise SystemExit(EXIT_INVALID_ARGS) from exc
