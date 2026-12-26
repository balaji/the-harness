from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx2
from openai import APIError, AsyncOpenAI, OpenAIError

from the_harness.config import Config, ConfigError, ModelSpec
from the_harness.runtime.errors import is_retryable_error, normalize_api_error
from the_harness.runtime.events import (
    AgentEvent,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.runtime.pricing import attach_estimated_cost
from the_harness.runtime.retry import RetryPolicy
from the_harness.runtime.streaming import StreamAccumulator
from the_harness.session import Session, ToolCallRecord, to_openai_messages
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tools.lsp import LSPTool

DEFAULT_MAX_TURNS = 30
logger = logging.getLogger(__name__)
_STREAM_OPTIONS: dict[str, bool] = {"include_usage": True}
_RETRYABLE_EXC_TYPES = (OpenAIError, httpx2.HTTPError, TimeoutError, ConnectionError)


class AgentLoop:
    """Async event-yielding agent loop backed by an AsyncOpenAI-compatible client."""

    def __init__(
        self,
        config: Config,
        registry: ToolRegistry,
        ctx: ToolContext,
        client: AsyncOpenAI | Any | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._ctx = ctx
        self._client = client if client is not None else self._build_client(config)
        self._max_turns = max_turns
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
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

            outcome: list[AgentEvent | StreamAccumulator] = []
            async for item in self._stream_turn(turn, session, tools_catalog):
                if isinstance(item, StreamAccumulator):
                    outcome.append(item)
                else:
                    yield item
            if not outcome:
                return
            accumulator = outcome[0]
            assert isinstance(accumulator, StreamAccumulator)

            if not accumulator.saw_choice:
                yield TurnError(
                    turn=turn,
                    message="Error: no choices in response",
                    cause="empty_choices",
                )
                return

            if accumulator.usage is not None:
                turn_usage = attach_estimated_cost(accumulator.usage, self._resolve_model_spec())
                session.record_usage(turn_usage)
                yield TurnUsage(turn=turn, usage=turn_usage, cumulative=session.usage)

            recorded = accumulator.record_assistant_message(session)
            if not recorded.tool_calls:
                yield TurnComplete(
                    turn=turn,
                    content=recorded.content,
                    finish_reason=accumulator.finish_reason,
                    truncated=accumulator.finish_reason == "length",
                )
                return

            async for event in self._run_tool_calls(turn, recorded.tool_calls, session):
                yield event

        yield TurnError(
            turn=self._max_turns,
            message=f"Reached max turns ({self._max_turns}) without completion.",
            cause="max_turns",
        )

    async def _stream_turn(
        self,
        turn: int,
        session: Session,
        tools_catalog: Any,
    ) -> AsyncIterator[AgentEvent | StreamAccumulator]:
        max_retries = max(0, self._retry_policy.max_retries)
        for attempt in range(max_retries + 1):
            accumulator = StreamAccumulator(turn)
            try:
                stream = await self._open_stream(session, tools_catalog)
                async for chunk in stream:
                    for event in accumulator.add_chunk(chunk):
                        yield event
                yield accumulator
                return
            except _RETRYABLE_EXC_TYPES as exc:
                can_retry = (
                    attempt < max_retries
                    and not accumulator.has_emitted_output
                    and is_retryable_error(exc)
                )
                if not can_retry:
                    message, cause = normalize_api_error(
                        exc,
                        provider=self._config.provider,
                        attempts=attempt + 1,
                        secrets=self._known_secrets(),
                    )
                    yield TurnError(turn=turn, message=message, cause=cause)
                    return
                delay = self._retry_policy.compute_delay(attempt, exc)
                logger.info(
                    "Retrying turn %d (attempt %d/%d) after %s in %.2fs",
                    turn,
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    delay,
                )
                await self._retry_policy.sleep(delay)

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
                logger.debug(
                    "Provider rejected stream_options.include_usage; retrying without stream_options"
                )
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

    def _resolve_model_spec(self) -> ModelSpec | None:
        try:
            return self._config.active_model_spec()
        except ConfigError:
            return None

    def _known_secrets(self) -> tuple[str, ...]:
        api_key = getattr(self._client, "api_key", None)
        if isinstance(api_key, str) and api_key:
            return (api_key,)
        return ()

    @staticmethod
    def _build_client(config: Config) -> AsyncOpenAI:
        api_key = config.resolve_api_key()
        return AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.request_timeout_seconds,
            max_retries=0,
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
