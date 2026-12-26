import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, cast

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from the_harness.config import Config, load_config
from the_harness.logging import configure_logging, is_logging_configured
from the_harness.lsp.lsp_client import LSPClient
from the_harness.prompt import build_system_prompt, format_skills_section
from the_harness.prompt.parser import slash_commands_in_prompt
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    AgentEvent,
    AgentLoop,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    format_usage_summary,
)
from the_harness.session import Message, MessageRole, Session, ToolCallRecord
from the_harness.skills.loader import identified_claude_skills
from the_harness.skills.skill import Skill
from the_harness.tools import ToolContext, ToolRegistry, build_default_registry
from the_harness.tools.lsp import LSPTool
from the_harness.utils.text import truncate_output

SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent running a task on behalf of a parent agent. Complete the task "
    "using the available tools. Your final message is returned verbatim to the parent "
    "agent as the result, so end with a concise, self-contained answer."
)

logger = logging.getLogger(__name__)
_LSP_TOOL: LSPTool | None = None
_LSP_INITIALIZED = False
_DEFAULT_REGISTRY = build_default_registry()


def the_loop(
    args: Any,
    max_turns: int = DEFAULT_MAX_TURNS,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
) -> str | None:
    """Run the headless CLI agent loop and stream events to stdout/stderr."""
    if not is_logging_configured():
        configure_logging()
    resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    resolved_root = (workspace_root or Path.cwd()).resolve()
    return asyncio.run(
        _run_cli_loop(
            prompt=args.p,
            config=resolved_config,
            max_turns=max_turns,
            lsp_tool_override=lsp_tool_override,
            workspace_root=resolved_root,
            registry=registry,
        )
    )


def run_agent(
    messages: list[ChatCompletionMessageParam] | Session,
    max_turns: int = DEFAULT_MAX_TURNS,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
) -> str | None:
    """Run ``AgentLoop`` synchronously over ``messages`` and return final content."""
    resolved_config = config or load_config()
    resolved_root = (workspace_root or Path.cwd()).resolve()
    active_registry = registry or _DEFAULT_REGISTRY
    session = (
        messages
        if isinstance(messages, Session)
        else _session_from_raw_messages(messages, resolved_root)
    )
    return asyncio.run(
        _run_session_async(
            session=session,
            config=resolved_config,
            max_turns=max_turns,
            lsp_tool_override=lsp_tool_override,
            workspace_root=resolved_root,
            registry=active_registry,
        )
    )


def create_session(
    *,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    system_prompt: str | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
) -> Session:
    """Create a session initialized once with the assembled system prompt and skills."""
    resolved_root = (workspace_root or Path.cwd()).resolve()
    skills = _load_skills(workspace_root)
    system_messages = _build_system_messages(
        workspace_root=resolved_root,
        registry=registry,
        skills=skills,
        system_prompt=system_prompt,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
    )
    return _session_from_raw_messages(system_messages, resolved_root)


def subagent_messages(
    body: str, workspace_root: Path | None = None
) -> list[ChatCompletionMessageParam]:
    """Build the initial, isolated conversation for a forked skill subagent."""
    skills = _load_skills(workspace_root)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT}
    ]
    messages.extend(_skills_system_messages(skills))
    messages.append({"role": "user", "content": body})
    return messages


async def _run_cli_loop(
    *,
    prompt: str,
    config: Config,
    max_turns: int,
    lsp_tool_override: LSPTool | None,
    workspace_root: Path,
    registry: ToolRegistry | None,
) -> str | None:
    active_registry = registry or _DEFAULT_REGISTRY
    active_lsp = (
        lsp_tool_override if lsp_tool_override is not None else _get_lsp_tool(workspace_root)
    )
    client = _build_async_client(config)
    runner = _make_subagent_runner(
        client=client,
        max_turns=max_turns,
        config=config,
        lsp_tool=active_lsp,
        workspace_root=workspace_root,
        registry=active_registry,
    )
    raw_messages = await _initialize_messages_async(
        prompt,
        workspace_root=workspace_root,
        subagent_runner=runner,
        registry=active_registry,
    )
    session = _session_from_raw_messages(raw_messages, workspace_root)
    ctx = ToolContext(workspace_root=workspace_root, lsp_tool=active_lsp, subagent_runner=runner)
    loop = AgentLoop(
        config=config,
        registry=active_registry,
        ctx=ctx,
        client=client,
        max_turns=max_turns,
    )
    return await _consume_events(loop, session, stream_text=True)


async def _run_session_async(
    *,
    session: Session,
    config: Config,
    max_turns: int,
    lsp_tool_override: LSPTool | None,
    workspace_root: Path,
    registry: ToolRegistry,
) -> str | None:
    active_lsp = (
        lsp_tool_override if lsp_tool_override is not None else _get_lsp_tool(workspace_root)
    )
    client = _build_async_client(config)
    runner = _make_subagent_runner(
        client=client,
        max_turns=max_turns,
        config=config,
        lsp_tool=active_lsp,
        workspace_root=workspace_root,
        registry=registry,
    )
    ctx = ToolContext(workspace_root=workspace_root, lsp_tool=active_lsp, subagent_runner=runner)
    loop = AgentLoop(
        config=config,
        registry=registry,
        ctx=ctx,
        client=client,
        max_turns=max_turns,
    )
    return await _consume_events(loop, session, stream_text=True)


async def _consume_events(
    loop: AgentLoop,
    session: Session,
    *,
    stream_text: bool = False,
) -> str | None:
    final_content: str | None = None
    last_text_char: str | None = None
    async for event in loop.run(session):
        if stream_text and isinstance(event, TextDelta):
            _write_stdout(event.delta, flush=True)
            last_text_char = event.delta[-1] if event.delta else last_text_char
        elif (
            stream_text
            and last_text_char is not None
            and isinstance(event, (ToolCallStart, TurnComplete, TurnError))
        ):
            if last_text_char != "\n":
                _write_stdout("\n", flush=True)
            last_text_char = None
        _render_cli_event(event)
        if isinstance(event, TurnComplete):
            final_content = event.content
    if stream_text and session.turn_usage:
        _write_stderr_line(format_usage_summary(session.usage))
    return final_content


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


def _make_subagent_runner(
    *,
    client: AsyncOpenAI,
    max_turns: int,
    config: Config,
    lsp_tool: LSPTool | None,
    workspace_root: Path,
    registry: ToolRegistry,
):
    async def _runner(body: str) -> str | None:
        sub_session = _session_from_raw_messages(
            subagent_messages(body, workspace_root=workspace_root),
            workspace_root,
        )
        sub_ctx = ToolContext(
            workspace_root=workspace_root,
            lsp_tool=lsp_tool,
            subagent_runner=_runner,
        )
        sub_loop = AgentLoop(
            config=config,
            registry=registry,
            ctx=sub_ctx,
            client=client,
            max_turns=max_turns,
        )
        return await _consume_events(sub_loop, sub_session)

    return _runner


def _build_async_client(config: Config) -> AsyncOpenAI:
    api_key = config.resolve_api_key()
    return AsyncOpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.request_timeout_seconds,
        max_retries=0,
    )


def _get_lsp_tool(workspace_root: Path | None = None) -> LSPTool | None:
    global _LSP_INITIALIZED, _LSP_TOOL
    if _LSP_INITIALIZED:
        return _LSP_TOOL
    _LSP_INITIALIZED = True
    try:
        lsp_client = LSPClient.from_environment()
        if lsp_client is not None:
            _LSP_TOOL = LSPTool(lsp_client, workspace_root=workspace_root)
            logger.info("LSP client connected")
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        logger.warning("Error initializing LSP client: %s", e)
    return _LSP_TOOL


def _cli_overrides(args: Any) -> dict[str, Any]:
    return {
        "provider": getattr(args, "provider", None),
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
    }


def _session_from_raw_messages(
    messages: list[ChatCompletionMessageParam],
    workspace_root: Path,
) -> Session:
    session = Session(workspace_root=workspace_root)
    for raw in messages:
        data = cast(dict[str, Any], raw)
        role = cast(MessageRole, data["role"])
        raw_calls = data.get("tool_calls") or ()
        tool_calls = tuple(
            ToolCallRecord(
                id=str(tc["id"]),
                name=str(tc["function"]["name"]),
                arguments=str(tc["function"]["arguments"]),
                type=str(tc.get("type", "function")),
            )
            for tc in raw_calls
        )
        extras = {
            k: v
            for k, v in data.items()
            if k not in {"role", "content", "tool_calls", "tool_call_id"}
        }
        reasoning = (
            extras.get("reasoning_content")
            if isinstance(extras.get("reasoning_content"), str)
            else None
        )
        session.append_message(
            Message(
                role=role,
                content=data.get("content"),
                reasoning=reasoning,
                tool_calls=tool_calls,
                tool_call_id=data.get("tool_call_id"),
                provider_extras=extras,
            )
        )
    return session


def _execute_tool(
    name: str,
    raw_arguments: str,
    active_lsp: LSPTool | None = None,
    workspace_root: Path | None = None,
) -> str:
    resolved_root = (workspace_root or Path.cwd()).resolve()

    async def _lazy_runner(body: str) -> str | None:
        config = load_config()
        client = _build_async_client(config)
        runner = _make_subagent_runner(
            client=client,
            max_turns=DEFAULT_MAX_TURNS,
            config=config,
            lsp_tool=active_lsp,
            workspace_root=resolved_root,
            registry=_DEFAULT_REGISTRY,
        )
        return await runner(body)

    ctx = ToolContext(
        workspace_root=resolved_root,
        lsp_tool=active_lsp,
        subagent_runner=_lazy_runner,
    )
    return asyncio.run(_DEFAULT_REGISTRY.dispatch(name, raw_arguments, ctx))


def _load_skills(workspace_root: Path | None) -> dict[str, Skill]:
    return (
        identified_claude_skills()
        if workspace_root is None
        else identified_claude_skills(workspace_root=workspace_root)
    )


def _skills_system_messages(skills: dict[str, Skill]) -> list[ChatCompletionMessageParam]:
    section = format_skills_section(skills)
    if not section:
        return []
    return [{"role": "system", "content": section}]


def _build_system_messages(
    *,
    workspace_root: Path | None,
    registry: ToolRegistry | None,
    skills: dict[str, Skill],
    system_prompt: str | None,
    user_config_dir: Path | None,
    include_user_global: bool,
) -> list[ChatCompletionMessageParam]:
    if system_prompt is not None:
        return [{"role": "system", "content": system_prompt}, *_skills_system_messages(skills)]
    resolved_root = (workspace_root or Path.cwd()).resolve()
    active_registry = registry if registry is not None else _DEFAULT_REGISTRY
    assembled = build_system_prompt(
        workspace_root=resolved_root,
        registry=active_registry,
        skills=skills,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
    )
    return [{"role": "system", "content": assembled.render()}]


def _initialize_messages(
    content: str,
    workspace_root: Path | None = None,
    subagent_runner: Any = None,
    *,
    registry: ToolRegistry | None = None,
    system_prompt: str | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
) -> list[ChatCompletionMessageParam]:
    skills = _load_skills(workspace_root)
    system_messages = _build_system_messages(
        workspace_root=workspace_root,
        registry=registry,
        skills=skills,
        system_prompt=system_prompt,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
    )
    if skills:
        slash_commands = slash_commands_in_prompt(content, skills)
        if slash_commands:
            skill_details = [
                skills[cmd].skill_details(args, subagent_runner=subagent_runner)
                for cmd, args in slash_commands.items()
            ]
            return system_messages + [{"role": "user", "content": "\n".join(skill_details)}]

    return system_messages + [{"role": "user", "content": content}]


async def _initialize_messages_async(
    content: str,
    workspace_root: Path | None = None,
    subagent_runner: Any = None,
    *,
    registry: ToolRegistry | None = None,
    system_prompt: str | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
) -> list[ChatCompletionMessageParam]:
    skills = _load_skills(workspace_root)
    system_messages = _build_system_messages(
        workspace_root=workspace_root,
        registry=registry,
        skills=skills,
        system_prompt=system_prompt,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
    )
    if skills:
        slash_commands = slash_commands_in_prompt(content, skills)
        if slash_commands:
            skill_details = [
                await skills[cmd].resolve(args, subagent_runner=subagent_runner)
                for cmd, args in slash_commands.items()
            ]
            return system_messages + [{"role": "user", "content": "\n".join(skill_details)}]

    return system_messages + [{"role": "user", "content": content}]
