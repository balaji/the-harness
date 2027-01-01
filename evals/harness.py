from __future__ import annotations

import asyncio
import copy
import json
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI

from the_harness.config import Config, ConfigError
from the_harness.harness import (
    Harness,
    _filter_tool_registry,
    _prompt_skill_registry,
    build_async_client,
)
from the_harness.harness.resources import sandbox_spec_from_config
from the_harness.harness.subagents import DEFAULT_MAX_SUBAGENT_DEPTH, resolve_subagent_target
from the_harness.mcp import MCPManager
from the_harness.mcp import build_server_specs as build_mcp_server_specs
from the_harness.prompt import build_system_prompt, resolve_prompt_mentions
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    PermissionMode,
    PermissionPolicy,
    ReasoningEffort,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    clamp_reasoning_effort,
)
from the_harness.session import (
    ImageBlock,
    Message,
    Session,
    TokenUsage,
    session_from_raw_messages,
)
from the_harness.skills.loader import identified_claude_skills
from the_harness.tools import (
    BackgroundTaskManager,
    ToolContext,
    ToolRegistry,
    WebSearchProvider,
    build_default_registry,
    build_mcp_tools,
    build_web_search_provider,
)

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.skills.skill import AsyncSubagentRunner, Skill, SubagentOptions
    from the_harness.tools.lsp import LSPTool

DEFAULT_EVAL_MAX_TURNS = 10


@dataclass(frozen=True)
class ToolCallTrace:
    """Captured start and result details for a single tool invocation."""

    turn: int
    tool_call_id: str
    name: str
    arguments: str
    parsed_args: dict[str, Any] | None
    result: str
    is_error: bool


@dataclass(frozen=True)
class SubagentTrace:
    """Captured prompt, outcome, and tool trajectory for one subagent invocation."""

    body: str
    output: str | None
    events: tuple[AgentEvent, ...]
    tool_calls: tuple[ToolCallTrace, ...]
    turns: int
    error: TurnError | None
    usage: TokenUsage
    allowed_tools: tuple[str, ...] | None = None
    tool_names: tuple[str, ...] = ()
    model: str | None = None
    provider: str | None = None

    def calls_for(self, tool_name: str) -> list[ToolCallTrace]:
        """Return all captured subagent tool calls matching ``tool_name``."""
        return [call for call in self.tool_calls if call.name == tool_name]


@dataclass(frozen=True)
class EvalRun:
    """Outcome, tool trajectory, and token usage from one eval execution."""

    events: tuple[AgentEvent, ...]
    tool_calls: tuple[ToolCallTrace, ...]
    final_content: str | None
    finish_reason: str | None
    error: TurnError | None
    usage: TokenUsage
    turns: int
    subagent_runs: tuple[SubagentTrace, ...] = ()
    initial_user_message: str | None = None
    messages: tuple[Message, ...] = ()
    truncated: bool = False
    turn_usage: tuple[TokenUsage, ...] = ()
    projected_requests: tuple[tuple[dict[str, Any], ...], ...] = ()
    session: Session | None = None

    def calls_for(self, tool_name: str) -> list[ToolCallTrace]:
        """Return all captured tool calls matching ``tool_name``."""
        return [call for call in self.tool_calls if call.name == tool_name]

    def bash_commands(self) -> list[str]:
        """Return command strings for every ``Bash`` call with valid string input."""
        commands: list[str] = []
        for call in self.calls_for("Bash"):
            command = call.parsed_args.get("command") if call.parsed_args is not None else None
            if isinstance(command, str):
                commands.append(command)
        return commands

    def summary(self) -> str:
        """Format a concise debug summary for assertion failure messages."""
        tools = [f"{call.name}({call.arguments})" for call in self.tool_calls]
        return (
            f"turns={self.turns} finish_reason={self.finish_reason!r} "
            f"error={self.error!r} tools={tools} subagents={len(self.subagent_runs)} "
            f"usage=(in={self.usage.input_tokens}, out={self.usage.output_tokens}) "
            f"final_content={self.final_content!r}"
        )


def snapshot_workspace(root: Path) -> dict[str, bytes | None]:
    """Snapshot relative POSIX paths to file bytes or ``None`` for directories."""
    resolved = root.resolve()
    entries: dict[str, bytes | None] = {}
    for path in sorted(resolved.rglob("*"), key=lambda item: item.relative_to(resolved).as_posix()):
        rel = path.relative_to(resolved).as_posix()
        entries[rel] = None if path.is_dir() else path.read_bytes()
    return entries


def run_eval(
    *,
    prompt: str,
    workspace_root: Path,
    config: Config,
    registry: ToolRegistry | None = None,
    lsp_tool: LSPTool | None = None,
    mcp_manager: MCPManager | None = None,
    web_search_provider: WebSearchProvider | None = None,
    max_turns: int = DEFAULT_EVAL_MAX_TURNS,
    system_prompt: str | None = None,
    enable_skills: bool = True,
    user_config_dir: Path | None = None,
    include_user_global: bool = False,
    permission_policy: PermissionPolicy | None = None,
    reasoning_effort: ReasoningEffort = ReasoningEffort.off,
    context_safety_reserve: int | None = None,
) -> EvalRun:
    """Execute ``AgentLoop`` synchronously for an eval case and capture its trace."""
    return asyncio.run(
        _run_eval_async(
            prompt=prompt,
            workspace_root=workspace_root,
            config=config,
            registry=registry,
            lsp_tool=lsp_tool,
            mcp_manager=mcp_manager,
            web_search_provider=web_search_provider,
            max_turns=max_turns,
            system_prompt=system_prompt,
            enable_skills=enable_skills,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            permission_policy=permission_policy,
            reasoning_effort=reasoning_effort,
            context_safety_reserve=context_safety_reserve,
        )
    )


async def _run_eval_async(
    *,
    prompt: str,
    workspace_root: Path,
    config: Config,
    registry: ToolRegistry | None,
    lsp_tool: LSPTool | None,
    mcp_manager: MCPManager | None,
    web_search_provider: WebSearchProvider | None,
    max_turns: int,
    system_prompt: str | None,
    enable_skills: bool,
    user_config_dir: Path | None,
    include_user_global: bool,
    permission_policy: PermissionPolicy | None = None,
    reasoning_effort: ReasoningEffort = ReasoningEffort.off,
    context_safety_reserve: int | None = None,
) -> EvalRun:
    resolved_root = await asyncio.to_thread(workspace_root.resolve)
    active_registry = registry if registry is not None else build_default_registry()
    active_mcp, owns_mcp = _resolve_eval_mcp_manager(mcp_manager, config, resolved_root)
    registered_mcp: list[str] = []
    if active_mcp is not None:
        discovered = await asyncio.to_thread(active_mcp.connect_all)
        for tool in build_mcp_tools(active_mcp, discovered):
            if tool.name not in active_registry:
                active_registry.register(tool)
                registered_mcp.append(tool.name)
    active_search = (
        web_search_provider
        if web_search_provider is not None
        else (
            build_web_search_provider(config.web_search.to_provider_settings())
            if config.web_search.is_configured()
            else None
        )
    )
    active_policy = (
        permission_policy
        if permission_policy is not None
        else PermissionPolicy(mode=PermissionMode.auto)
    )
    allowed_read_paths: set[Path] = set()
    background_tasks = BackgroundTaskManager()
    subagent_runs: list[SubagentTrace] = []
    projected_requests: list[tuple[dict[str, Any], ...]] = []

    try:
        async with AsyncOpenAI(
            api_key=config.resolve_api_key(),
            base_url=config.base_url,
            timeout=config.request_timeout_seconds,
            max_retries=0,
        ) as client:
            recording_client = _RecordingAsyncOpenAI(client, projected_requests)
            loaded_skills = (
                identified_claude_skills(
                    workspace_root=resolved_root,
                    user_config_dir=user_config_dir,
                    include_user_global=include_user_global,
                    extra_dirs=config.plugins.skill_dirs(),
                )
                if enable_skills
                else {}
            )
            prompt_registry = (
                _prompt_skill_registry(prompt, loaded_skills, active_registry)
                if enable_skills
                else active_registry
            )
            runner = _make_subagent_runner(
                client=client,
                max_turns=max_turns,
                config=config,
                workspace_root=resolved_root,
                registry=prompt_registry,
                subagent_runs=subagent_runs,
                permission_policy=active_policy,
                allowed_read_paths=allowed_read_paths,
                background_tasks=background_tasks,
                reasoning_effort=reasoning_effort,
                web_search_provider=active_search,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            session = await _build_session(
                prompt=prompt,
                workspace_root=resolved_root,
                registry=active_registry,
                system_prompt=system_prompt,
                enable_skills=enable_skills,
                skills=loaded_skills,
                subagent_runner=runner,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
                extra_files=config.plugins.rule_files(),
                max_image_bytes=config.max_image_bytes,
            )
            initial_user_message = next(
                (msg.text_content for msg in reversed(session.messages) if msg.role == "user"),
                None,
            )
            model_spec = config.active_model_spec()
            ctx = ToolContext(
                workspace_root=resolved_root,
                lsp_tool=lsp_tool,
                web_search_provider=active_search,
                background_tasks=background_tasks,
                subagent_runner=runner,
                allowed_read_paths=allowed_read_paths,
                supports_vision=model_spec.supports_vision,
                max_image_bytes=config.max_image_bytes,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
                extra_skill_dirs=config.plugins.skill_dirs(),
                sandbox=sandbox_spec_from_config(config),
            )
            loop = AgentLoop(
                config=config,
                registry=prompt_registry,
                ctx=ctx,
                client=recording_client,
                max_turns=max_turns,
                permission_policy=active_policy,
                reasoning_effort=reasoning_effort,
                context_safety_reserve=context_safety_reserve,
            )
            events = [event async for event in loop.run(session)]
    finally:
        await background_tasks.aclose()
        for name in registered_mcp:
            active_registry.unregister(name)
        if owns_mcp and active_mcp is not None:
            await asyncio.to_thread(active_mcp.close)

    return _build_eval_run(
        events,
        session.usage,
        tuple(subagent_runs),
        initial_user_message,
        tuple(session.messages),
        tuple(session.turn_usage),
        tuple(projected_requests),
        session,
    )


def _resolve_eval_mcp_manager(
    mcp_manager: MCPManager | None,
    config: Config,
    workspace_root: Path,
) -> tuple[MCPManager | None, bool]:
    if mcp_manager is not None:
        return mcp_manager, False
    if not config.mcp.enabled:
        return None, False
    trust_project_stdio = config.hooks.is_project_trusted(workspace_root)
    mappings = config.mcp.to_spec_mappings(trust_project_stdio=trust_project_stdio)
    if not mappings:
        return None, False
    specs = build_mcp_server_specs(mappings, workspace_root)
    return MCPManager(workspace_root, specs), True


async def _build_session(
    *,
    prompt: str,
    workspace_root: Path,
    registry: ToolRegistry,
    system_prompt: str | None,
    enable_skills: bool,
    subagent_runner: AsyncSubagentRunner,
    skills: dict[str, Skill] | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = False,
    extra_files: tuple[Path, ...] = (),
    max_image_bytes: int | None = None,
) -> Session:
    if not enable_skills:
        session = Session(workspace_root=workspace_root)
        active_prompt = (
            system_prompt
            if system_prompt is not None
            else build_system_prompt(
                workspace_root=workspace_root,
                registry=registry,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
                extra_files=extra_files,
            ).render()
        )
        session.add_system_message(active_prompt)
        mention_kwargs = {"max_image_bytes": max_image_bytes} if max_image_bytes is not None else {}
        resolution = await asyncio.to_thread(
            resolve_prompt_mentions,
            prompt,
            workspace_root,
            **mention_kwargs,
        )
        image_blocks = tuple(ImageBlock.from_payload(img) for img in resolution.images)
        session.add_user_message(resolution.content, content_blocks=image_blocks)
        return session

    harness = Harness(workspace_root=workspace_root, registry=registry)
    if skills is not None:
        raw_messages = await harness.build_initial_messages(
            prompt,
            skills=skills,
            subagent_runner=subagent_runner,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
    else:
        raw_messages = await harness.initialize_messages(
            prompt,
            subagent_runner=subagent_runner,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
    return session_from_raw_messages(raw_messages, workspace_root)


def _make_subagent_runner(
    *,
    client: AsyncOpenAI,
    max_turns: int,
    config: Config,
    workspace_root: Path,
    registry: ToolRegistry,
    subagent_runs: list[SubagentTrace],
    permission_policy: PermissionPolicy | None = None,
    allowed_read_paths: set[Path] | None = None,
    background_tasks: BackgroundTaskManager | None = None,
    reasoning_effort: ReasoningEffort = ReasoningEffort.off,
    web_search_provider: WebSearchProvider | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH,
) -> AsyncSubagentRunner:
    shared_policy = (
        permission_policy
        if permission_policy is not None
        else PermissionPolicy(mode=PermissionMode.auto)
    )
    shared_read_paths = allowed_read_paths if allowed_read_paths is not None else set()

    async def _runner(body: str, *, options: SubagentOptions | None = None) -> str | None:
        if depth >= max_depth:
            return f"Error: maximum subagent nesting depth ({max_depth}) exceeded"
        allowed_tools = options.allowed_tools if options is not None else None
        model_override = options.model if options is not None else None
        requested_max_turns = options.max_turns if options is not None else None
        require_known_model = options.require_known_model if options is not None else False
        effective_max_turns = (
            max_turns if requested_max_turns is None else min(requested_max_turns, max_turns)
        )
        if effective_max_turns < 1:
            return "Error: max_turns must be at least 1"
        sub_registry = _filter_tool_registry(registry, allowed_tools)
        try:
            sub_config, sub_client, owns_client = resolve_subagent_target(
                config,
                client,
                model_override,
                known_models=set(),
                client_builder=build_async_client,
                require_known_model=require_known_model,
            )
        except ConfigError as exc:
            label = "subagent" if require_known_model else "skill"
            return f"Error: invalid {label} model override '{model_override}': {exc}"

        child_runner = _make_subagent_runner(
            client=sub_client,
            max_turns=effective_max_turns,
            config=sub_config,
            workspace_root=workspace_root,
            registry=sub_registry,
            subagent_runs=subagent_runs,
            permission_policy=shared_policy,
            allowed_read_paths=shared_read_paths,
            background_tasks=background_tasks,
            reasoning_effort=reasoning_effort,
            web_search_provider=web_search_provider,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            depth=depth + 1,
            max_depth=max_depth,
        )
        sub_session = session_from_raw_messages(
            Harness(workspace_root=workspace_root).subagent_messages(
                body,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            ),
            workspace_root,
        )
        sub_ctx = ToolContext(
            workspace_root=workspace_root,
            web_search_provider=web_search_provider,
            background_tasks=background_tasks,
            subagent_runner=child_runner,
            allowed_read_paths=shared_read_paths,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            sandbox=sandbox_spec_from_config(sub_config),
        )
        sub_effort = clamp_reasoning_effort(reasoning_effort, sub_config.active_model_spec())
        sub_loop = AgentLoop(
            config=sub_config,
            registry=sub_registry,
            ctx=sub_ctx,
            client=sub_client,
            max_turns=effective_max_turns,
            permission_policy=shared_policy,
            reasoning_effort=sub_effort,
        )
        try:
            async with aclosing(sub_loop.run(sub_session)) as stream:
                sub_events = [event async for event in stream]
        finally:
            if owns_client:
                await sub_client.close()
        tool_calls, final_content, _, _, error, turns = _collect_trace(sub_events)
        subagent_runs.append(
            SubagentTrace(
                body=body,
                output=final_content,
                events=tuple(sub_events),
                tool_calls=tool_calls,
                turns=turns,
                error=error,
                usage=sub_session.usage,
                allowed_tools=allowed_tools,
                tool_names=tuple(tool.name for tool in sub_registry),
                model=sub_config.model,
                provider=sub_config.provider,
            )
        )
        if final_content is None and require_known_model and error is not None:
            if error.message.startswith("Error:"):
                return error.message
            return f"Error: {error.message}"
        return final_content

    return _runner


def _build_eval_run(
    events: list[AgentEvent],
    usage: TokenUsage,
    subagent_runs: tuple[SubagentTrace, ...] = (),
    initial_user_message: str | None = None,
    messages: tuple[Message, ...] = (),
    turn_usage: tuple[TokenUsage, ...] = (),
    projected_requests: tuple[tuple[dict[str, Any], ...], ...] = (),
    session: Session | None = None,
) -> EvalRun:
    tool_calls, final_content, finish_reason, truncated, error, turns = _collect_trace(events)
    return EvalRun(
        events=tuple(events),
        tool_calls=tool_calls,
        final_content=final_content,
        finish_reason=finish_reason,
        error=error,
        usage=usage,
        turns=turns,
        subagent_runs=subagent_runs,
        initial_user_message=initial_user_message,
        messages=messages,
        truncated=truncated,
        turn_usage=turn_usage,
        projected_requests=projected_requests,
        session=session,
    )


class _RecordingCompletions:
    def __init__(
        self,
        completions: Any,
        recorded: list[tuple[dict[str, Any], ...]],
    ) -> None:
        self._completions = completions
        self._recorded = recorded

    async def create(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages", ())
        self._recorded.append(tuple(copy.deepcopy(dict(m)) for m in messages))
        return await self._completions.create(**kwargs)


class _RecordingAsyncOpenAI:
    def __init__(
        self,
        client: AsyncOpenAI,
        recorded: list[tuple[dict[str, Any], ...]],
    ) -> None:
        self._client = client
        self.api_key = client.api_key
        self.chat = type(
            "_Chat", (), {"completions": _RecordingCompletions(client.chat.completions, recorded)}
        )()


def _collect_trace(
    events: list[AgentEvent],
) -> tuple[tuple[ToolCallTrace, ...], str | None, str | None, bool, TurnError | None, int]:
    pending: dict[str, ToolCallStart] = {}
    tool_calls: list[ToolCallTrace] = []
    final_content: str | None = None
    finish_reason: str | None = None
    truncated = False
    error: TurnError | None = None
    turns = 0

    for event in events:
        if isinstance(event, TurnStart):
            turns = max(turns, event.turn)
        elif isinstance(event, ToolCallStart):
            pending[event.tool_call_id] = event
        elif isinstance(event, ToolCallResult):
            start = pending.pop(event.tool_call_id, None)
            arguments = start.arguments if start is not None else ""
            tool_calls.append(
                ToolCallTrace(
                    turn=event.turn,
                    tool_call_id=event.tool_call_id,
                    name=event.name,
                    arguments=arguments,
                    parsed_args=_parse_json_dict(arguments),
                    result=event.result,
                    is_error=event.is_error,
                )
            )
        elif isinstance(event, TurnComplete):
            final_content = event.content
            finish_reason = event.finish_reason
            truncated = event.truncated
        elif isinstance(event, TurnError):
            error = event

    return tuple(tool_calls), final_content, finish_reason, truncated, error, turns


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
