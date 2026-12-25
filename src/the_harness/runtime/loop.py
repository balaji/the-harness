from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from openai import APIError, AsyncOpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
)

from the_harness.config import Config
from the_harness.runtime.events import (
    AgentEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.session import (
    Message,
    Session,
    TokenUsage,
    ToolCallRecord,
    to_openai_messages,
)
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tools.lsp import LSPTool

DEFAULT_MAX_TURNS = 30


class AgentLoop:
    """Async event-yielding agent loop backed by an AsyncOpenAI-compatible client."""

    def __init__(
        self,
        config: Config,
        registry: ToolRegistry,
        ctx: ToolContext,
        client: AsyncOpenAI | Any | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> None:
        self._config = config
        self._registry = registry
        self._ctx = ctx
        self._client = client if client is not None else self._build_client(config)
        self._max_turns = max_turns

    async def run(
        self,
        session: Session,
        user_prompt: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run turns over ``session`` and yield typed runtime events."""
        if user_prompt is not None:
            session.add_user_message(user_prompt)

        tools_catalog = self._registry.catalog()
        for turn in range(1, self._max_turns + 1):
            yield TurnStart(turn=turn)
            _attach_new_diagnostics(session, self._ctx.lsp_tool)

            try:
                response = await self._client.chat.completions.create(
                    model=self._config.model,
                    messages=to_openai_messages(session),
                    tools=tools_catalog,
                )
            except APIError as exc:
                yield TurnError(
                    turn=turn,
                    message=f"Error calling model: {exc}",
                    cause=type(exc).__name__,
                )
                return

            if not response.choices:
                yield TurnError(turn=turn, message="Error: no choices in response")
                return

            token_usage = _extract_usage(response)
            if token_usage is not None:
                session.record_usage(token_usage)
                yield TurnUsage(turn=turn, usage=token_usage)

            first_choice = response.choices[0]
            msg = first_choice.message
            recorded = _record_assistant_message(session, msg)

            if recorded.reasoning:
                yield ReasoningDelta(turn=turn, delta=recorded.reasoning)
            if msg.content:
                yield TextDelta(turn=turn, delta=msg.content)

            if first_choice.finish_reason == "stop" or not msg.tool_calls:
                yield TurnComplete(
                    turn=turn,
                    content=msg.content,
                    finish_reason=first_choice.finish_reason,
                )
                return

            async for event in self._run_tool_calls(turn, msg.tool_calls, session):
                yield event

        yield TurnError(
            turn=self._max_turns,
            message=f"Reached max turns ({self._max_turns}) without completion.",
            cause="max_turns",
        )

    async def _run_tool_calls(
        self,
        turn: int,
        tool_calls: list[Any],
        session: Session,
    ) -> AsyncIterator[AgentEvent]:
        for tool_call in tool_calls:
            if tool_call.type != "function":
                name = tool_call.type
                raw_args = ""
                yield ToolCallStart(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=name,
                    arguments=raw_args,
                )
                result = f"Error: unsupported tool call type '{tool_call.type}'"
                session.add_tool_message(tool_call.id, result)
                yield ToolCallResult(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=name,
                    result=result,
                    is_error=True,
                )
                continue

            name = tool_call.function.name
            raw_arguments = tool_call.function.arguments
            if not isinstance(raw_arguments, str):
                yield ToolCallStart(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=name,
                    arguments="",
                )
                result = f"Error: arguments for tool '{name}' must be a JSON string"
                session.add_tool_message(tool_call.id, result)
                yield ToolCallResult(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=name,
                    result=result,
                    is_error=True,
                )
                continue

            yield ToolCallStart(
                turn=turn,
                tool_call_id=tool_call.id,
                name=name,
                arguments=raw_arguments,
            )
            result = await self._registry.dispatch(name, raw_arguments, self._ctx)
            session.add_tool_message(tool_call.id, result)
            yield ToolCallResult(
                turn=turn,
                tool_call_id=tool_call.id,
                name=name,
                result=result,
                is_error=result.startswith("Error:"),
            )

    @staticmethod
    def _build_client(config: Config) -> AsyncOpenAI:
        api_key = config.resolve_api_key()
        return AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.request_timeout_seconds,
        )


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


def _extract_usage(response: Any) -> TokenUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    return TokenUsage(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


def _record_assistant_message(session: Session, msg: ChatCompletionMessage) -> Message:
    tool_calls = tuple(
        ToolCallRecord(
            id=tc.id,
            name=tc.function.name,
            arguments=tc.function.arguments,
            type=tc.type,
            provider_extras=dict(tc.model_extra) if tc.model_extra else {},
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
