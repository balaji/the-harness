from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.runtime.context_budget import ContextBudget, estimate_request_tokens
from the_harness.session import Message, to_openai_messages
from the_harness.utils.todos import TodoItem, format_todo_compaction_block

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.session import Session

COMPACTION_SECTIONS: tuple[str, ...] = (
    "Active User Goal & Constraints",
    "Architectural & Design Decisions",
    "Files Modified or Inspected",
    "Verification Status",
    "Active Tasks & Next Steps",
)
COMPACTION_EXTRA_KEY = "compaction"
COMPACTION_TURN_COUNT_KEY = "compaction_turn_count"
COMPACTION_CONTINUATION_PROMPT = (
    "Continue the active task from the compaction summary above without redoing completed steps."
)
SUMMARY_HEADER = (
    "[Conversation compacted] The earlier conversation was summarized to free context. "
    "Continue the work using this summary:"
)
SUMMARY_ACK = "Understood. I will continue from this summary of the earlier conversation."
TRUNCATION_MARKER = "\n\n[... middle of transcript truncated to fit the compaction request ...]\n\n"
TOOL_RESULT_CHAR_LIMIT = 2_000
TOOL_ARGS_CHAR_LIMIT = 1_000
_HEAD_SHARE = 0.25
_TAIL_SHARE = 0.3

_SECTION_HEADINGS = "\n".join(
    f"## {index}. {title}" for index, title in enumerate(COMPACTION_SECTIONS, start=1)
)
COMPACTION_SYSTEM_PROMPT = f"""You compress a coding assistant's conversation transcript into a \
structured continuation summary. Another instance of the assistant will continue the work using \
only its system prompt, this summary, and any messages that follow, so preserve every fact needed \
to continue without re-reading the transcript.

Respond in Markdown using exactly these level-2 headings, in this order:
{_SECTION_HEADINGS}

Rules:
- Under the goal section, restate the user's current objective and every explicit constraint or \
preference, verbatim where wording matters.
- Under the files section, list every file path that was created, modified, or inspected, using \
the exact paths from the transcript, and note what changed or what was learned.
- Under the verification section, record which tests, linters, or checks were run (exact commands \
when known) and their outcomes, including key failures. Write "None run" if none were run.
- Preserve exact identifiers, values, tokens, error messages, and decisions.
- If the transcript contains an earlier compaction summary, merge its still-relevant content.
- Write "None" for any section with nothing to report. Never invent facts.
- Be concise (at most about 1,200 words). Do not call tools."""


@dataclass(frozen=True)
class CompactionPlan:
    """Partition of session messages into kept system messages, summarized head, and kept tail."""

    system: list[Message]
    head: list[Message]
    tail: list[Message]


def tail_token_limit_for_budget(budget: ContextBudget | None, fallback_tokens: int) -> int:
    """Return the token allowance for retaining the latest user turn during compaction."""
    return int(budget.effective_limit * _TAIL_SHARE) if budget else fallback_tokens


def plan_compaction(
    messages: Sequence[Message],
    *,
    retain_tail: bool,
    tail_token_limit: int,
) -> CompactionPlan:
    """Split ``messages`` so the head is summarized and the latest user request may be kept."""
    system = [msg for msg in messages if msg.role == "system"]
    convo = [msg for msg in messages if msg.role != "system"]
    last_user = next(
        (
            idx
            for idx in range(len(convo) - 1, -1, -1)
            if convo[idx].role == "user"
            and not is_compaction_summary(convo[idx])
            and not is_compaction_continuation(convo[idx])
        ),
        None,
    )
    if not retain_tail:
        return CompactionPlan(system, convo, [])
    if last_user is None:
        return CompactionPlan(system, convo, [build_continuation_message()] if convo else [])
    head_before = convo[:last_user]
    tail = convo[last_user:]
    if head_before and estimate_request_tokens(to_openai_messages(tail)) <= tail_token_limit:
        return CompactionPlan(system, head_before, tail)
    if not convo[last_user + 1 :]:
        return CompactionPlan(system, head_before, [convo[last_user]])
    return CompactionPlan(system, convo, [build_continuation_message()])


def can_compact(
    messages: Sequence[Message],
    *,
    retain_tail: bool,
    tail_token_limit: int,
) -> bool:
    """Return whether ``messages`` has any non-system content eligible for summarization."""
    return bool(
        plan_compaction(messages, retain_tail=retain_tail, tail_token_limit=tail_token_limit).head
    )


def build_compaction_request(
    messages: Sequence[Message],
    *,
    focus: str | None = None,
    todos: Sequence[TodoItem] = (),
    max_chars: int,
) -> list[dict[str, Any]]:
    """Build the summarization request messages for ``messages`` with optional ``focus``."""
    transcript = render_transcript(messages, max_chars=max_chars)
    parts = [f"Summarize this transcript.\n\n<transcript>\n{transcript}\n</transcript>"]
    todo_block = format_todo_compaction_block(todos)
    if todo_block:
        parts.append(
            "The session has the following active todo list (it will be appended verbatim "
            "after your summary; keep Active Tasks & Next Steps consistent with it):\n\n"
            f"{todo_block}"
        )
    if focus:
        parts.append(
            "The user asked to emphasize the following when compacting; give it priority "
            f"and extra detail in the relevant sections: {focus}"
        )
    return [
        {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def render_transcript(messages: Sequence[Message], *, max_chars: int) -> str:
    """Render conversation messages as plain text bounded to roughly ``max_chars``."""
    tool_names = {tc.id: tc.name for msg in messages for tc in msg.tool_calls}
    blocks = [_render_message(msg, tool_names) for msg in messages]
    return _fit_text("\n\n".join(block for block in blocks if block), max_chars)


def merge_summary_with_todos(summary: str, todos: Sequence[TodoItem]) -> str:
    """Append active todo items verbatim to a compaction summary when present."""
    todo_block = format_todo_compaction_block(todos)
    if not todo_block or todo_block in summary:
        return summary
    return f"{summary.rstrip()}\n\n{todo_block}"


def build_summary_messages(
    summary: str,
    *,
    turn_usage_count: int | None = None,
) -> list[Message]:
    """Return the summary user message and assistant acknowledgement for a compacted view."""
    extras: dict[str, Any] = {COMPACTION_EXTRA_KEY: "summary"}
    if turn_usage_count is not None:
        extras[COMPACTION_TURN_COUNT_KEY] = turn_usage_count
    return [
        Message(
            role="user",
            content=f"{SUMMARY_HEADER}\n\n{summary}",
            provider_extras=extras,
        ),
        Message(role="assistant", content=SUMMARY_ACK),
    ]


def build_continuation_message() -> Message:
    """Return a synthetic user message directing continuation from a compaction summary."""
    return Message(
        role="user",
        content=COMPACTION_CONTINUATION_PROMPT,
        provider_extras={COMPACTION_EXTRA_KEY: "continuation"},
    )


def is_compaction_summary(message: Message) -> bool:
    """Return whether ``message`` is a compaction summary inserted by the harness."""
    return message.role == "user" and message.provider_extras.get(COMPACTION_EXTRA_KEY) == "summary"


def is_compaction_ack(message: Message) -> bool:
    """Return whether ``message`` is the assistant acknowledgement following a summary."""
    return message.role == "assistant" and not message.tool_calls and message.content == SUMMARY_ACK


def is_compaction_continuation(message: Message) -> bool:
    """Return whether ``message`` is a synthetic continuation prompt inserted by compaction."""
    return (
        message.role == "user"
        and message.provider_extras.get(COMPACTION_EXTRA_KEY) == "continuation"
    )


def has_stale_turn_usage(session: Session) -> bool:
    """Return whether ``session.turn_usage[-1]`` predates or equals the latest compaction."""
    summary_msg = next(
        (msg for msg in reversed(session.messages) if is_compaction_summary(msg)),
        None,
    )
    if summary_msg is None:
        return False
    recorded_count = summary_msg.provider_extras.get(COMPACTION_TURN_COUNT_KEY)
    if isinstance(recorded_count, int):
        return len(session.turn_usage) <= recorded_count
    last_assistant = next(
        (msg for msg in reversed(session.messages) if msg.role == "assistant"),
        None,
    )
    return last_assistant is not None and is_compaction_ack(last_assistant)


def _render_message(message: Message, tool_names: dict[str, str]) -> str:
    if (
        message.role == "system"
        or is_compaction_ack(message)
        or is_compaction_continuation(message)
    ):
        return ""
    if is_compaction_summary(message):
        return f"PREVIOUS COMPACTION SUMMARY:\n{message.text_content}"
    image_note = _format_image_note(message)
    if message.role == "user":
        body = message.text_content
        if image_note:
            body = f"{body}\n{image_note}" if body else image_note
        return f"USER:\n{body}"
    if message.role == "tool":
        name = tool_names.get(message.tool_call_id or "", "unknown")
        content = _truncate(message.text_content, TOOL_RESULT_CHAR_LIMIT)
        if image_note:
            content = f"{content}\n{image_note}" if content else image_note
        return f"TOOL RESULT ({name}):\n{content}"
    lines = ["ASSISTANT:"]
    if message.content:
        lines.append(message.content)
    lines.extend(
        f"[tool call] {tc.name} {_truncate(tc.arguments, TOOL_ARGS_CHAR_LIMIT)}"
        for tc in message.tool_calls
    )
    return "\n".join(lines)


def _format_image_note(message: Message) -> str:
    if not message.images:
        return ""
    summaries = ", ".join(img.format_summary() for img in message.images)
    return f"[attached images: {summaries}]"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [{len(text) - limit} more chars omitted]"


def _fit_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    budget = max_chars - len(TRUNCATION_MARKER)
    if budget <= 0:
        return text[-max_chars:] if max_chars > 0 else ""
    head = int(budget * _HEAD_SHARE)
    tail = budget - head
    return f"{text[:head]}{TRUNCATION_MARKER}{text[-tail:]}"
