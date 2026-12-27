from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, Any

from the_harness.config import Config, load_config
from the_harness.harness import Harness
from the_harness.logging import configure_logging, is_logging_configured, suppress_stderr_logging
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    AgentEvent,
    PermissionMode,
    PermissionPolicy,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    format_usage_summary,
)
from the_harness.session import Session, session_from_raw_messages
from the_harness.tui import HarnessTuiApp
from the_harness.utils.text import truncate_output

if TYPE_CHECKING:
    from pathlib import Path

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.tools import ToolRegistry
    from the_harness.tools.lsp import LSPTool


def the_loop(  # noqa: PLR0913
    args: Any,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    permission_policy: PermissionPolicy | None = None,
) -> str | None:
    """Run the headless CLI agent loop and stream events to stdout/stderr."""
    if not is_logging_configured():
        configure_logging()
    resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    active_policy = _resolve_permission_policy(args, permission_policy)
    harness = Harness(
        config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        max_turns=max_turns,
        permission_policy=active_policy,
        lsp_tool=lsp_tool_override,
    )
    renderer = _CliEventRenderer(stream_text=True)
    return asyncio.run(
        harness.run_prompt(args.p, on_event=renderer.handle, on_complete=renderer.finish)
    )


def run_tui(  # noqa: PLR0913
    args: Any,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    permission_policy: PermissionPolicy | None = None,
) -> None:
    """Launch the interactive Textual TUI with resolved CLI configuration."""
    if not is_logging_configured():
        configure_logging()
    resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    active_policy = _resolve_permission_policy(args, permission_policy)
    harness = Harness(
        config=resolved_config,
        workspace_root=workspace_root,
        registry=registry,
        max_turns=max_turns,
        permission_policy=active_policy,
        lsp_tool=lsp_tool_override,
    )
    tui_app = HarnessTuiApp(harness)
    with suppress_stderr_logging():
        tui_app.run()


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
    renderer = _CliEventRenderer(stream_text=True)
    result = harness.run_sync(session, on_event=renderer.handle)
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


class _CliEventRenderer:
    def __init__(self, *, stream_text: bool = False) -> None:
        self._stream_text = stream_text
        self._last_text_char: str | None = None

    def handle(self, event: AgentEvent) -> None:
        if self._stream_text and isinstance(event, TextDelta):
            _write_stdout(event.delta, flush=True)
            self._last_text_char = event.delta[-1] if event.delta else self._last_text_char
        elif (
            self._stream_text
            and self._last_text_char is not None
            and isinstance(event, (ToolCallStart, TurnComplete, TurnError))
        ):
            if self._last_text_char != "\n":
                _write_stdout("\n", flush=True)
            self._last_text_char = None
        _render_cli_event(event)

    def finish(self, session: Session | None = None) -> None:
        if self._stream_text and session is not None and session.turn_usage:
            _write_stderr_line(format_usage_summary(session.usage))


def _render_cli_event(event: AgentEvent) -> None:
    if isinstance(event, ToolCallStart):
        detail = truncate_output(event.arguments) if event.arguments else "(invalid arguments)"
        _write_stderr_line(f"[tool] {event.name} {detail}")
    elif isinstance(event, ToolCallResult):
        _write_stderr_line(event.result)
    elif isinstance(event, TurnError):
        _write_stderr_line(event.message)
    elif isinstance(event, TurnComplete) and event.truncated:
        _write_stderr_line("[truncated: response reached max output length]")


def _write_stdout(text: str, *, flush: bool = False) -> None:
    sys.stdout.write(text)
    if flush:
        sys.stdout.flush()


def _write_stderr_line(text: str) -> None:
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _resolve_permission_policy(
    args: Any,
    permission_policy: PermissionPolicy | None,
) -> PermissionPolicy:
    if permission_policy is not None:
        return permission_policy
    raw_mode = getattr(args, "permission_mode", None)
    mode = PermissionMode(raw_mode) if raw_mode is not None else PermissionMode.ask
    return PermissionPolicy(mode=mode)


def _cli_overrides(args: Any) -> dict[str, Any]:
    return {
        "provider": getattr(args, "provider", None),
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
    }
