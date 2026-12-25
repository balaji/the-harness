from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageParam

from the_harness.session.models import Message, Session, ToolCallRecord

_PROTECTED_ASSISTANT_KEYS: frozenset[str] = frozenset({"role", "content", "tool_calls"})
_PROTECTED_TOOL_CALL_KEYS: frozenset[str] = frozenset({"id", "type", "function"})


def to_openai_messages(
    session_or_messages: Session | Sequence[Message],
) -> list[ChatCompletionMessageParam]:
    """Project domain messages into API-ready OpenAI message params.

    Merges all system messages into at most one leading system message, normalizes
    ``content=None`` on assistant messages with tool calls, and preserves reasoning
    fields and provider-specific extras on assistant round-trips.
    """
    messages = (
        session_or_messages.messages
        if isinstance(session_or_messages, Session)
        else session_or_messages
    )
    system_parts: list[str] = []
    projected: list[ChatCompletionMessageParam] = []

    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
        elif msg.role == "assistant":
            projected.append(_project_assistant_message(msg))
        elif msg.role == "tool":
            projected.append(_project_tool_message(msg))
        else:
            projected.append(_project_user_message(msg))

    if system_parts:
        merged_system = cast(
            ChatCompletionMessageParam,
            {"role": "system", "content": "\n\n".join(system_parts)},
        )
        return [merged_system, *projected]
    return projected


def _project_user_message(msg: Message) -> ChatCompletionMessageParam:
    return cast(
        ChatCompletionMessageParam,
        {"role": "user", "content": "" if msg.content is None else msg.content},
    )


def _project_tool_message(msg: Message) -> ChatCompletionMessageParam:
    return cast(
        ChatCompletionMessageParam,
        {
            "role": "tool",
            "tool_call_id": msg.tool_call_id or "",
            "content": "" if msg.content is None else msg.content,
        },
    )


def _project_assistant_message(msg: Message) -> ChatCompletionMessageParam:
    param: dict[str, Any] = {
        "role": "assistant",
        "content": msg.content if msg.tool_calls else ("" if msg.content is None else msg.content),
    }
    if msg.tool_calls:
        param["tool_calls"] = [_project_tool_call(tc) for tc in msg.tool_calls]

    for key, value in msg.provider_extras.items():
        if key not in _PROTECTED_ASSISTANT_KEYS:
            param[key] = copy.deepcopy(value)

    if msg.reasoning is not None and "reasoning_content" not in param:
        param["reasoning_content"] = msg.reasoning

    return cast(ChatCompletionMessageParam, param)


def _project_tool_call(tool_call: ToolCallRecord) -> dict[str, Any]:
    projected: dict[str, Any] = {
        "id": tool_call.id,
        "type": tool_call.type,
        "function": {
            "name": tool_call.name,
            "arguments": tool_call.arguments,
        },
    }
    for key, value in tool_call.provider_extras.items():
        if key not in _PROTECTED_TOOL_CALL_KEYS:
            projected[key] = copy.deepcopy(value)
    return projected
