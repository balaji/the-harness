from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from openai import APIError, AsyncOpenAI

from the_harness.config import Config
from the_harness.runtime.events import (
    AgentEvent,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.runtime.streaming import StreamAccumulator
from the_harness.session import (
    Session,
    ToolCallRecord,
    to_openai_messages,
)
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tools.lsp import LSPTool

DEFAULT_MAX_TURNS = 30
_STREAM_OPTIONS: dict[str, bool] = {"include_usage": True}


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
        self._include_usage = True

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

            accumulator = StreamAccumulator(turn)
            try:
                stream = await self._open_stream(session, tools_catalog)
                async for chunk in stream:
                    for event in accumulator.add_chunk(chunk):
                        yield event
            except APIError as exc:
                yield TurnError(
                    turn=turn,
                    message=f"Error calling model: {exc}",
                    cause=type(exc).__name__,
                )
                return

            if not accumulator.saw_choice:
                yield TurnError(turn=turn, message="Error: no choices in response")
                return

            if accumulator.usage is not None:
                session.record_usage(accumulator.usage)
                yield TurnUsage(turn=turn, usage=accumulator.usage)

            recorded = accumulator.record_assistant_message(session)
            if not recorded.tool_calls:
                yield TurnComplete(
                    turn=turn,
                    content=recorded.content,
                    finish_reason=accumulator.finish_reason,
                )
                return

            async for event in self._run_tool_calls(turn, recorded.tool_calls, session):
                yield event

        yield TurnError(
            turn=self._max_turns,
            message=f"Reached max turns ({self._max_turns}) without completion.",
            cause="max_turns",
        )

    async def _open_stream(
        self,
        session: Session,
        tools_catalog: Any,
    ) -> AsyncIterator[Any]:
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": to_openai_messages(session),
            "tools": tools_catalog,
            "stream": True,
        }
        if self._include_usage:
            kwargs["stream_options"] = dict(_STREAM_OPTIONS)
        try:
            return await self._client.chat.completions.create(**kwargs)
        except APIError as exc:
            if self._include_usage and _is_stream_options_rejection(exc):
                self._include_usage = False
                kwargs.pop("stream_options", None)
                return await self._client.chat.completions.create(**kwargs)
            raise

    async def _run_tool_calls(
        self,
        turn: int,
        tool_calls: Sequence[ToolCallRecord],
        session: Session,
    ) -> AsyncIterator[AgentEvent]:
        for tool_call in tool_calls:
            if tool_call.type != "function":
                yield ToolCallStart(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=tool_call.type,
                    arguments="",
                )
                result = f"Error: unsupported tool call type '{tool_call.type}'"
                session.add_tool_message(tool_call.id, result)
                yield ToolCallResult(
                    turn=turn,
                    tool_call_id=tool_call.id,
                    name=tool_call.type,
                    result=result,
                    is_error=True,
                )
                continue

            yield ToolCallStart(
                turn=turn,
                tool_call_id=tool_call.id,
                name=tool_call.name,
                arguments=tool_call.arguments,
            )
            result = await self._registry.dispatch(tool_call.name, tool_call.arguments, self._ctx)
            session.add_tool_message(tool_call.id, result)
            yield ToolCallResult(
                turn=turn,
                tool_call_id=tool_call.id,
                name=tool_call.name,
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


def _is_stream_options_rejection(exc: APIError) -> bool:
    if getattr(exc, "status_code", None) != 400:
        return False
    message = str(exc).lower()
    return "stream_options" in message or "include_usage" in message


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
