from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.runtime import (
    ToolCallResult,
    ToolCallStart,
    classify_execution_result,
    estimate_session_tokens,
    has_stale_turn_usage,
    is_compaction_ack,
    is_compaction_continuation,
    is_compaction_summary,
)
from the_harness.tui.compaction import COMPACTED_HISTORY_NOTICE
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import AssistantMessage, TranscriptNotice, UserMessage

if TYPE_CHECKING:
    from collections.abc import Iterable

    from the_harness.session import Message, Session
    from the_harness.tui.widgets import TranscriptView

_MISSING_TOOL_RESULT = "No result recorded (interrupted)"


def status_updates_for_session(session: Session) -> dict[str, int | float | None]:
    """Return status bar usage and cost fields derived from ``session``."""
    if has_stale_turn_usage(session):
        context_tokens = estimate_session_tokens(session)
    else:
        context_tokens = session.turn_usage[-1].input_tokens if session.turn_usage else 0
    return {
        "context_tokens": context_tokens,
        "estimated_cost": session.usage.estimated_cost,
    }


async def hydrate_transcript(
    transcript: TranscriptView,
    session: Session,
    *,
    secrets: Iterable[str] = (),
) -> None:
    """Clear ``transcript`` and render all persisted turns from ``session``."""
    await transcript.clear_entries()
    results_by_id = _index_tool_results(session.messages)
    secret_tuple = tuple(secrets)
    turn_index = 0
    for message in session.messages:
        if is_compaction_summary(message):
            await transcript.mount(
                TranscriptNotice(COMPACTED_HISTORY_NOTICE, classes="notice-info")
            )
        elif is_compaction_ack(message) or is_compaction_continuation(message):
            continue
        elif message.role == "user":
            image_summaries = tuple(img.format_summary() for img in message.images)
            await transcript.mount(UserMessage(message.text_content, images=image_summaries))
        elif message.role == "assistant":
            turn_index += 1
            await _mount_assistant_turn(
                transcript,
                message,
                turn=turn_index,
                results_by_id=results_by_id,
                secrets=secret_tuple,
            )
    transcript.follow_if_enabled(force=True)


def _index_tool_results(messages: Iterable[Message]) -> dict[str, str]:
    results: dict[str, str] = {}
    for message in messages:
        if message.role == "tool" and message.tool_call_id is not None:
            results[message.tool_call_id] = message.text_content
    return results


async def _mount_assistant_turn(
    transcript: TranscriptView,
    message: Message,
    *,
    turn: int,
    results_by_id: dict[str, str],
    secrets: tuple[str, ...],
) -> None:
    if message.reasoning or message.content:
        assistant = AssistantMessage(show_reasoning_elapsed=False)
        await transcript.mount(assistant)
        if message.reasoning:
            await assistant.append_reasoning(message.reasoning)
        if message.content:
            await assistant.append_text(message.content)
        await assistant.finalize()
    for tool_call in message.tool_calls:
        start = ToolCallStart(
            turn=turn,
            tool_call_id=tool_call.id,
            name=tool_call.name,
            arguments=tool_call.arguments,
        )
        card = ToolCard(start, secrets=secrets)
        result = _build_replayed_result(tool_call.id, tool_call.name, turn, results_by_id)
        card.complete(result, show_elapsed=False)
        await transcript.mount(card)


def _build_replayed_result(
    tool_call_id: str,
    tool_name: str,
    turn: int,
    results_by_id: dict[str, str],
) -> ToolCallResult:
    if tool_call_id not in results_by_id:
        return ToolCallResult(
            turn=turn,
            tool_call_id=tool_call_id,
            name=tool_name,
            result=_MISSING_TOOL_RESULT,
            is_error=True,
            status="error",
        )
    result_text = results_by_id[tool_call_id]
    is_error, status = classify_execution_result(tool_name, result_text)
    return ToolCallResult(
        turn=turn,
        tool_call_id=tool_call_id,
        name=tool_name,
        result=result_text,
        is_error=is_error,
        status=status,
    )
