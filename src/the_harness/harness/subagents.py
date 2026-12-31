from __future__ import annotations

import inspect
import json
import logging
from contextlib import aclosing
from typing import TYPE_CHECKING
from uuid import uuid4

from the_harness.config import Config, ConfigError, is_known_model, switch_config_model
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    ActiveSubagentEmitter,
    AgentEvent,
    AgentLoop,
    ApprovalRequired,
    CompactionComplete,
    CompactionFailed,
    CompactionStart,
    ReasoningDelta,
    SubagentState,
    SubagentStatus,
    TextDelta,
    TodoUpdated,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    UserInputRequired,
    current_subagent_emitter,
    redact_secrets,
)
from the_harness.session import session_from_raw_messages
from the_harness.tools import ToolContext

from .messages import filter_tool_registry
from .resources import sandbox_spec_from_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable
    from pathlib import Path

    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.skills.skill import AsyncSubagentRunner, SubagentOptions
    from the_harness.tools import (
        BackgroundTaskManager,
        FileSnapshot,
        ToolRegistry,
        WebSearchProvider,
    )
    from the_harness.tools.lsp import LSPTool

DEFAULT_MAX_SUBAGENT_DEPTH = 3
_SUBAGENT_LABEL_MAX_CHARS = 48
_SUBAGENT_STEP_MAX_CHARS = 64
_TOOL_VERBS: dict[str, str] = {
    "Read": "Reading",
    "Write": "Writing",
    "Edit": "Editing",
    "Bash": "Running",
    "TaskOutput": "Checking task",
    "TaskStop": "Stopping task",
    "Glob": "Searching",
    "Grep": "Searching",
    "LSP": "Inspecting",
    "WebFetch": "Fetching",
    "WebSearch": "Searching web",
    "Skill": "Running skill",
    "Subagent": "Running subagent",
    "Todo": "Updating tasks",
}
_TOOL_TARGET_KEYS: tuple[str, ...] = (
    "file_path",
    "filePath",
    "path",
    "command",
    "pattern",
    "url",
    "query",
    "name",
    "prompt",
)

logger = logging.getLogger(__name__)


async def drain_events(
    events: AsyncIterator[AgentEvent],
    *,
    on_event: Callable[[AgentEvent], None] | None = None,
) -> str | None:
    """Consume an event stream, forwarding each event and returning final turn content."""
    return await _drain_subagent_events(events, on_event=on_event, report_errors=False)


async def _drain_subagent_events(
    events: AsyncIterator[AgentEvent],
    *,
    on_event: Callable[[AgentEvent], None] | None = None,
    on_status_event: Callable[[AgentEvent], None] | None = None,
    report_errors: bool = False,
    forward_todo_updates: bool = True,
) -> str | None:
    final_content: str | None = None
    last_error: TurnError | None = None
    async with aclosing(events) as stream:
        async for event in stream:
            if on_status_event is not None:
                on_status_event(event)
            if on_event is not None and (
                forward_todo_updates or not isinstance(event, TodoUpdated)
            ):
                on_event(event)
            if isinstance(event, TurnComplete):
                final_content = event.content
            elif isinstance(event, TurnError):
                last_error = event
    if final_content is not None:
        return final_content
    if report_errors and last_error is not None:
        return _format_subagent_error(last_error.message)
    return None


def _truncate_line(text: str, max_chars: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip(" ,;:-") + "…"


def _format_subagent_label(body: str, *, secrets: Iterable[str]) -> str:
    redacted = redact_secrets(body, secrets)
    for line in redacted.splitlines():
        cleaned = line.strip()
        if cleaned:
            return _truncate_line(cleaned, _SUBAGENT_LABEL_MAX_CHARS)
    return "Subagent"


def _extract_tool_target_preview(raw_arguments: str, *, secrets: Iterable[str]) -> str:
    if not raw_arguments.strip():
        return ""
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    for key in _TOOL_TARGET_KEYS:
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            return _truncate_line(redact_secrets(value.strip(), secrets), 36)
    return ""


def _format_subagent_tool_step(event: ToolCallStart, *, secrets: Iterable[str]) -> str:
    verb = _TOOL_VERBS.get(event.name)
    target = _extract_tool_target_preview(event.arguments, secrets=secrets)
    if verb is not None:
        return f"{verb} {target}" if target else f"{verb}..."
    return f"Running {event.name}: {target}" if target else f"Running {event.name}..."


class _SubagentProgressReporter:
    def __init__(
        self,
        emitter: ActiveSubagentEmitter,
        *,
        subagent_id: str,
        parent_id: str | None,
        label: str,
        secrets: tuple[str, ...],
    ) -> None:
        self._emitter = emitter
        self._subagent_id = subagent_id
        self._parent_id = parent_id
        self._label = label
        self._secrets = secrets
        self._step_turn: int | None = None
        self._last_key: tuple[SubagentState, str, int | None] | None = None
        self._terminal = False

    def emit(
        self,
        status: SubagentState,
        step: str,
        *,
        step_turn: int | None = None,
    ) -> None:
        if step_turn is not None:
            self._step_turn = step_turn
        clean_step = _truncate_line(redact_secrets(step, self._secrets), _SUBAGENT_STEP_MAX_CHARS)
        key = (status, clean_step, self._step_turn)
        if key == self._last_key:
            return
        self._last_key = key
        if status in {"completed", "error"}:
            self._terminal = True
        self._emitter.emit(
            SubagentStatus(
                turn=self._emitter.turn,
                subagent_id=self._subagent_id,
                label=self._label,
                status=status,
                step=clean_step,
                parent_id=self._parent_id,
                step_turn=self._step_turn,
            )
        )

    def on_event(self, event: AgentEvent) -> None:
        classified = _classify_subagent_event(event, secrets=self._secrets)
        if classified is None:
            return
        status, step, step_turn = classified
        self.emit(status, step, step_turn=step_turn)

    def finish(self, output: str | None) -> None:
        if self._terminal:
            return
        if output is None:
            self.emit("error", "Error: subagent did not complete")
        elif output.startswith("Error:"):
            self.emit("error", output)
        else:
            self.emit("completed", "Done")


_STATIC_EVENT_STATUS: dict[type[AgentEvent], tuple[SubagentState, str]] = {
    ToolCallResult: ("running", "Thinking..."),
    CompactionComplete: ("running", "Thinking..."),
    CompactionFailed: ("running", "Thinking..."),
    CompactionStart: ("running", "Compacting..."),
    UserInputRequired: ("waiting", "Awaiting user input"),
    TurnComplete: ("completed", "Done"),
}


def _classify_subagent_event(
    event: AgentEvent,
    *,
    secrets: Iterable[str],
) -> tuple[SubagentState, str, int | None] | None:
    classified: tuple[SubagentState, str, int | None] | None = None
    static = _STATIC_EVENT_STATUS.get(type(event))
    if static is not None:
        classified = (static[0], static[1], None)
    elif isinstance(event, TurnStart):
        classified = ("running", "Thinking...", event.turn)
    elif isinstance(event, (ReasoningDelta, TextDelta)):
        if event.delta:
            step = "Thinking..." if isinstance(event, ReasoningDelta) else "Responding..."
            classified = ("running", step, None)
    elif isinstance(event, ToolCallStart):
        classified = ("running", _format_subagent_tool_step(event, secrets=secrets), None)
    elif isinstance(event, ApprovalRequired):
        classified = ("waiting", f"Awaiting approval: {event.name}", None)
    elif isinstance(event, TurnError):
        classified = ("error", _format_subagent_error(event.message), None)
    return classified


def _format_subagent_error(message: str) -> str:
    if message.startswith("Error:"):
        return message
    return f"Error: {message}"


async def close_if_async(client: object) -> None:
    """Await ``client.close()`` when it is defined as a coroutine function."""
    close = getattr(client, "close", None)
    if inspect.iscoroutinefunction(close):
        await close()


def resolve_subagent_target(  # noqa: PLR0913
    base_config: Config,
    base_client: AsyncOpenAI,
    model_override: str | None,
    *,
    known_models: set[tuple[str, str]],
    client_builder: Callable[[Config], AsyncOpenAI],
    require_known_model: bool = False,
) -> tuple[Config, AsyncOpenAI, bool]:
    """Resolve the config/client pair and ownership flag for a subagent run."""
    if model_override is None:
        return base_config, base_client, False
    target_config = switch_config_model(base_config, model_override, extra_models=known_models)
    if target_config.is_cli_backend:
        raise ConfigError(
            f"CLI backend '{target_config.provider}' ({target_config.transport}) "
            "is not supported for subagents"
        )
    if require_known_model and not is_known_model(
        base_config,
        target_config.provider,
        target_config.model,
        extra_models=known_models,
    ):
        raise ConfigError(
            f"Unknown model '{model_override}'. Must match a configured or catalog model."
        )
    connection_changed = (
        target_config.provider != base_config.provider
        or target_config.base_url != base_config.base_url
        or target_config.api_key_env != base_config.api_key_env
    )
    if not connection_changed:
        return target_config, base_client, False
    return target_config, client_builder(target_config), True


def _make_subagent_reporter(
    body: str,
    *,
    subagent_id: str,
    parent_id: str | None,
    secrets: tuple[str, ...],
) -> _SubagentProgressReporter | None:
    emitter = current_subagent_emitter()
    if emitter is None:
        return None
    return _SubagentProgressReporter(
        emitter,
        subagent_id=subagent_id,
        parent_id=parent_id,
        label=_format_subagent_label(body, secrets=secrets),
        secrets=secrets,
    )


def _fail_subagent(reporter: _SubagentProgressReporter | None, message: str) -> str:
    if reporter is not None:
        reporter.emit("error", message)
    return message


def build_subagent_runner(  # noqa: PLR0913
    *,
    workspace_root: Path,
    file_snapshots: dict[Path, FileSnapshot],
    known_models: set[tuple[str, str]],
    resolve_config: Callable[[], Config],
    client_builder: Callable[[Config], AsyncOpenAI],
    get_web_search_provider: Callable[[], WebSearchProvider | None],
    background_tasks: BackgroundTaskManager | None = None,
    build_messages: Callable[..., list[ChatCompletionMessageParam]],
    build_loop: Callable[..., AgentLoop],
    parent_registry: ToolRegistry,
    base_client: AsyncOpenAI,
    base_config: Config | None,
    shared_read_paths: set[Path],
    lsp_tool: LSPTool | None,
    on_event: Callable[[AgentEvent], None] | None,
    get_secrets: Callable[[], Iterable[str]] = tuple,
    user_config_dir: Path | None,
    include_user_global: bool,
    parent_max_turns: int = DEFAULT_MAX_TURNS,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
    parent_id: str | None = None,
) -> AsyncSubagentRunner:
    """Build a recursive async subagent runner sharing workspace policy and snapshots."""

    async def _runner(body: str, *, options: SubagentOptions | None = None) -> str | None:
        subagent_id = f"sub-{uuid4().hex[:8]}"
        reporter = _make_subagent_reporter(
            body,
            subagent_id=subagent_id,
            parent_id=parent_id,
            secrets=tuple(get_secrets()),
        )
        if depth >= max_depth:
            return _fail_subagent(
                reporter, f"Error: maximum subagent nesting depth ({max_depth}) exceeded"
            )
        active_base_config = base_config if base_config is not None else resolve_config()
        model_override = options.model if options is not None else None
        allowed_tools = options.allowed_tools if options is not None else None
        requested_max_turns = options.max_turns if options is not None else None
        require_known_model = options.require_known_model if options is not None else False
        effective_max_turns = (
            parent_max_turns
            if requested_max_turns is None
            else min(requested_max_turns, parent_max_turns)
        )
        if effective_max_turns < 1:
            return _fail_subagent(reporter, "Error: max_turns must be at least 1")
        try:
            sub_config, sub_client, owns_client = resolve_subagent_target(
                active_base_config,
                base_client,
                model_override,
                known_models=known_models,
                client_builder=client_builder,
                require_known_model=require_known_model,
            )
        except ConfigError as exc:
            label = "subagent" if require_known_model else "skill"
            logger.warning("Invalid %s model override %r: %s", label, model_override, exc)
            return _fail_subagent(
                reporter, f"Error: invalid {label} model override '{model_override}': {exc}"
            )

        sub_registry = filter_tool_registry(parent_registry, allowed_tools)
        child_runner = build_subagent_runner(
            workspace_root=workspace_root,
            file_snapshots=file_snapshots,
            known_models=known_models,
            resolve_config=resolve_config,
            client_builder=client_builder,
            get_web_search_provider=get_web_search_provider,
            background_tasks=background_tasks,
            build_messages=build_messages,
            build_loop=build_loop,
            parent_registry=sub_registry,
            base_client=sub_client,
            base_config=sub_config,
            shared_read_paths=shared_read_paths,
            lsp_tool=lsp_tool,
            on_event=on_event,
            get_secrets=get_secrets,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            parent_max_turns=effective_max_turns,
            depth=depth + 1,
            max_depth=max_depth,
            parent_id=subagent_id,
        )
        sub_session = session_from_raw_messages(
            build_messages(
                body,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            ),
            workspace_root,
        )
        model_spec = sub_config.active_model_spec()
        sub_ctx = ToolContext(
            workspace_root=workspace_root,
            lsp_tool=lsp_tool,
            web_search_provider=get_web_search_provider(),
            background_tasks=background_tasks,
            subagent_runner=child_runner,
            file_snapshots=file_snapshots,
            allowed_read_paths=shared_read_paths,
            supports_vision=model_spec.supports_vision,
            max_image_bytes=sub_config.max_image_bytes,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            sandbox=sandbox_spec_from_config(sub_config),
        )
        sub_loop = build_loop(
            sub_ctx,
            sub_client,
            config=sub_config,
            registry=sub_registry,
            max_turns=effective_max_turns,
            persist_compaction=False,
            enable_session_hooks=False,
        )
        if reporter is not None:
            reporter.emit("running", "Starting...")
        try:
            output = await _drain_subagent_events(
                sub_loop.run(sub_session),
                on_event=on_event,
                on_status_event=reporter.on_event if reporter is not None else None,
                report_errors=require_known_model,
                forward_todo_updates=False,
            )
            if reporter is not None:
                reporter.finish(output)
            return output
        finally:
            if owns_client:
                await close_if_async(sub_client)

    return _runner
