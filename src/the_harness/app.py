import asyncio
import sys
from pathlib import Path
from typing import Any, cast

from openai import APIError, OpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
)

from the_harness.config import Config, load_config
from the_harness.lsp.lsp_client import LSPClient
from the_harness.prompt.parser import slash_commands_in_prompt
from the_harness.session import (
    Message,
    MessageRole,
    Session,
    ToolCallRecord,
    to_openai_messages,
)
from the_harness.skills.skill import Skill
from the_harness.tools import (
    ToolContext,
    ToolRegistry,
    build_default_registry,
)
from the_harness.tools.lsp import LSPTool
from the_harness.utils.skill_utils import identified_claude_skills
from the_harness.utils.string_utils import truncate_output

SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent running a task on behalf of a parent agent. Complete the task "
    "using the available tools. Your final message is returned verbatim to the parent "
    "agent as the result, so end with a concise, self-contained answer."
)

_LSP_TOOL: LSPTool | None = None
_LSP_INITIALIZED = False
_DEFAULT_REGISTRY = build_default_registry()


def the_loop(
    args: Any,
    max_turns: int = 30,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
) -> str | None:
    """Run the chat completion loop until completion.

    Args:
        args: CLI namespace with ``p`` and optional ``provider``, ``model``, ``base_url``.
        max_turns: Maximum number of model round-trips.
        config: Optional pre-loaded config; loaded lazily with ``.env`` if omitted.
        lsp_tool_override: Optional pre-constructed ``LSPTool`` instance.
        workspace_root: Optional root directory for tools and skill discovery.
        registry: Optional ``ToolRegistry`` override.
    """
    resolved_config = config or load_config(cli_overrides=_cli_overrides(args), dotenv=True)
    resolved_root = (workspace_root or Path.cwd()).resolve()
    runner = _make_subagent_runner(
        max_turns=max_turns,
        config=resolved_config,
        lsp_tool_override=lsp_tool_override,
        workspace_root=resolved_root,
        registry=registry,
    )
    content = run_agent(
        _initialize_messages(args.p, workspace_root=workspace_root, subagent_runner=runner),
        max_turns=max_turns,
        config=resolved_config,
        lsp_tool_override=lsp_tool_override,
        workspace_root=resolved_root,
        registry=registry,
    )
    if content:
        print(content)
    return content


def run_agent(
    messages: list[ChatCompletionMessageParam] | Session,
    max_turns: int = 30,
    config: Config | None = None,
    lsp_tool_override: LSPTool | None = None,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
) -> str | None:
    """Run the agent loop over ``messages`` until the model stops requesting tools.

    This is used both for the main conversation and for forked skill subagents, each
    of which owns its own independent conversation state.

    Args:
        messages: Initial ``Session`` or list of OpenAI-compatible message dicts.
        max_turns: Maximum number of model round-trips before giving up.
        config: Optional pre-loaded configuration. When omitted, configuration is
            loaded lazily without side effects.
        lsp_tool_override: Optional pre-constructed ``LSPTool`` instance.
        workspace_root: Optional root directory for tool execution and skill discovery.
        registry: Optional ``ToolRegistry`` override.

    Returns:
        The final assistant message content, or ``None`` if the loop ends due to
        an API error, missing choices, or reaching ``max_turns``.

    Raises:
        ConfigError: If configuration is invalid or the required API key is missing.
    """
    resolved_config = config or load_config()
    resolved_root = (workspace_root or Path.cwd()).resolve()
    active_registry = registry or _DEFAULT_REGISTRY
    session = (
        messages
        if isinstance(messages, Session)
        else _session_from_raw_messages(messages, resolved_root)
    )
    api_key = resolved_config.resolve_api_key()
    active_lsp = (
        lsp_tool_override if lsp_tool_override is not None else _get_lsp_tool(resolved_root)
    )
    client = OpenAI(
        api_key=api_key,
        base_url=resolved_config.base_url,
        timeout=resolved_config.request_timeout_seconds,
    )
    runner = _make_subagent_runner(
        max_turns=max_turns,
        config=resolved_config,
        lsp_tool_override=active_lsp,
        workspace_root=resolved_root,
        registry=active_registry,
    )
    ctx = ToolContext(
        workspace_root=resolved_root,
        lsp_tool=active_lsp,
        subagent_runner=runner,
    )
    return _run_turns(client, resolved_config.model, session, max_turns, active_registry, ctx)


def subagent_messages(
    body: str, workspace_root: Path | None = None
) -> list[ChatCompletionMessageParam]:
    """Build the initial, isolated conversation for a forked skill subagent.

    Args:
        body: The rendered skill body, used as the sole user message.
        workspace_root: Optional root directory for discovering skills.

    Returns:
        System messages describing the subagent's role and available skills,
        followed by ``body`` as a user message.
    """
    skills = (
        identified_claude_skills()
        if workspace_root is None
        else identified_claude_skills(workspace_root=workspace_root)
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT}
    ]
    messages.extend(_skills_system_messages(skills))
    messages.append({"role": "user", "content": body})
    return messages


def _make_subagent_runner(
    *,
    max_turns: int,
    config: Config | None,
    lsp_tool_override: LSPTool | None,
    workspace_root: Path,
    registry: ToolRegistry | None,
):
    def _runner(body: str) -> str | None:
        return run_agent(
            subagent_messages(body, workspace_root=workspace_root),
            max_turns=max_turns,
            config=config,
            lsp_tool_override=lsp_tool_override,
            workspace_root=workspace_root,
            registry=registry,
        )

    return _runner


def _run_turns(
    client: OpenAI,
    model: str,
    session: Session,
    max_turns: int,
    registry: ToolRegistry,
    ctx: ToolContext,
) -> str | None:
    tools_catalog = registry.catalog()
    for _ in range(max_turns):
        _attach_new_diagnostics(session, ctx.lsp_tool)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=to_openai_messages(session),
                tools=tools_catalog,
            )
        except APIError as e:
            print(f"Error calling model: {e}", file=sys.stderr)
            return None

        if not response.choices:
            print("Error: no choices in response", file=sys.stderr)
            return None

        first_choice = response.choices[0]
        msg = first_choice.message
        _record_assistant_message(session, msg)
        if first_choice.finish_reason == "stop" or not msg.tool_calls:
            return msg.content

        _handle_tool_calls(msg.tool_calls, session, registry, ctx)

    print(f"Reached max turns ({max_turns}) without completion.", file=sys.stderr)
    return None


def _handle_tool_calls(
    tool_calls: list[Any],
    session: Session,
    registry: ToolRegistry,
    ctx: ToolContext,
) -> None:
    for tool_call in tool_calls:
        if tool_call.type == "function":
            name = tool_call.function.name
            raw_arguments = tool_call.function.arguments
            if isinstance(raw_arguments, str):
                print(f"[tool] {name} {truncate_output(raw_arguments)}", file=sys.stderr)
                result = asyncio.run(registry.dispatch(name, raw_arguments, ctx))
            else:
                print(f"[tool] {name} (invalid arguments)", file=sys.stderr)
                result = f"Error: arguments for tool '{name}' must be a JSON string"
        else:
            print(f"[tool] unsupported type {tool_call.type}", file=sys.stderr)
            result = f"Error: unsupported tool call type '{tool_call.type}'"

        print(result, file=sys.stderr)
        session.add_tool_message(tool_call.id, result)


def _get_lsp_tool(workspace_root: Path | None = None) -> LSPTool | None:
    global _LSP_INITIALIZED, _LSP_TOOL
    if _LSP_INITIALIZED:
        return _LSP_TOOL
    _LSP_INITIALIZED = True
    try:
        lsp_client = LSPClient.from_environment()
        if lsp_client is not None:
            _LSP_TOOL = LSPTool(lsp_client, workspace_root=workspace_root)
            print("LSP client connected", file=sys.stderr)
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        print(f"Error initializing LSP client: {e}", file=sys.stderr)
    return _LSP_TOOL


def _cli_overrides(args: Any) -> dict[str, Any]:
    return {
        "provider": getattr(args, "provider", None),
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
    }


def _attach_new_diagnostics(session: Session, active_lsp: LSPTool | None) -> None:
    if active_lsp is None:
        return
    latest_tool_message = next((m for m in reversed(session.messages) if m.role == "tool"), None)
    if latest_tool_message is None:
        return
    diagnostics = active_lsp.poll_diagnostics()
    if not diagnostics:
        return
    if isinstance(latest_tool_message.content, str):
        latest_tool_message.content = f"{latest_tool_message.content}\n\n{diagnostics}"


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


def _record_assistant_message(session: Session, msg: ChatCompletionMessage) -> Message:
    tool_calls = tuple(
        ToolCallRecord(
            id=tc.id,
            name=tc.function.name,
            arguments=tc.function.arguments,
            type=tc.type,
        )
        for tc in (msg.tool_calls or ())
        if isinstance(tc, ChatCompletionMessageFunctionToolCall)
    )
    extras = dict(msg.model_extra) if msg.model_extra else {}
    if msg.refusal:
        extras["refusal"] = msg.refusal
    reasoning = (
        extras.get("reasoning_content")
        if isinstance(extras.get("reasoning_content"), str)
        else None
    )
    return session.add_assistant_message(
        content=msg.content,
        tool_calls=tool_calls,
        reasoning=reasoning,
        provider_extras=extras,
    )


def _execute_tool(
    name: str,
    raw_arguments: str,
    active_lsp: LSPTool | None = None,
    workspace_root: Path | None = None,
) -> str:
    resolved_root = (workspace_root or Path.cwd()).resolve()
    runner = _make_subagent_runner(
        max_turns=30,
        config=None,
        lsp_tool_override=active_lsp,
        workspace_root=resolved_root,
        registry=_DEFAULT_REGISTRY,
    )
    ctx = ToolContext(
        workspace_root=resolved_root,
        lsp_tool=active_lsp,
        subagent_runner=runner,
    )
    return asyncio.run(_DEFAULT_REGISTRY.dispatch(name, raw_arguments, ctx))


def _skills_system_messages(skills: dict[str, Skill]) -> list[ChatCompletionMessageParam]:
    if not skills:
        return []
    skills_str = "\n".join([f"- {s.name}: {s.description}" for s in skills.values()])
    return [
        {
            "role": "system",
            "content": (
                f"You have access to the following skills:\n\n{skills_str}\n\n"
                "If a skill matches the user's request, call the Skill tool with its name "
                "and follow the instructions it returns."
            ),
        }
    ]


def _initialize_messages(
    content: str,
    workspace_root: Path | None = None,
    subagent_runner: Any = None,
) -> list[ChatCompletionMessageParam]:
    skills = (
        identified_claude_skills()
        if workspace_root is None
        else identified_claude_skills(workspace_root=workspace_root)
    )
    system_messages = _skills_system_messages(skills)
    if skills:
        slash_commands = slash_commands_in_prompt(content, skills)
        if slash_commands:
            skill_details = [
                skills[cmd].skill_details(args, subagent_runner=subagent_runner)
                for cmd, args in slash_commands.items()
            ]
            return system_messages + [{"role": "user", "content": "\n".join(skill_details)}]

    return system_messages + [{"role": "user", "content": content}]
