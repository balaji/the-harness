from __future__ import annotations

from typing import TYPE_CHECKING, Any

from the_harness.session import Message

if TYPE_CHECKING:
    from collections.abc import Sequence

COMPACTION_SECTIONS: tuple[str, ...] = (
    "Active User Goal & Constraints",
    "Architectural & Design Decisions",
    "Files Modified or Inspected",
    "Verification Status",
    "Active Tasks & Next Steps",
)
COMPACTION_EXTRA_KEY = "compaction"
SUMMARY_HEADER = (
    "[Conversation compacted] The earlier conversation was summarized to free context. "
    "Continue the work using this summary:"
)
SUMMARY_ACK = "Understood. I will continue from this summary of the earlier conversation."
TRUNCATION_MARKER = "\n\n[... middle of transcript truncated to fit the compaction request ...]\n\n"
TOOL_RESULT_CHAR_LIMIT = 2_000
TOOL_ARGS_CHAR_LIMIT = 1_000
_HEAD_SHARE = 0.25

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


def build_compaction_request(
    messages: Sequence[Message],
    *,
    focus: str | None = None,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Build the summarization request messages for ``messages`` with optional ``focus``."""
    transcript = render_transcript(messages, max_chars=max_chars)
    parts = [f"Summarize this transcript.\n\n<transcript>\n{transcript}\n</transcript>"]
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


def build_summary_messages(summary: str) -> list[Message]:
    """Return the summary user message and assistant acknowledgement for a compacted view."""
    return [
        Message(
            role="user",
            content=f"{SUMMARY_HEADER}\n\n{summary}",
            provider_extras={COMPACTION_EXTRA_KEY: "summary"},
        ),
        Message(role="assistant", content=SUMMARY_ACK),
    ]


def is_compaction_summary(message: Message) -> bool:
    """Return whether ``message`` is a compaction summary inserted by the harness."""
    return message.role == "user" and message.provider_extras.get(COMPACTION_EXTRA_KEY) == "summary"


def is_compaction_ack(message: Message) -> bool:
    """Return whether ``message`` is the assistant acknowledgement following a summary."""
    return message.role == "assistant" and not message.tool_calls and message.content == SUMMARY_ACK


def _render_message(message: Message, tool_names: dict[str, str]) -> str:
    if message.role == "system" or is_compaction_ack(message):
        return ""
    if is_compaction_summary(message):
        return f"PREVIOUS COMPACTION SUMMARY:\n{message.content or ''}"
    if message.role == "user":
        return f"USER:\n{message.content or ''}"
    if message.role == "tool":
        name = tool_names.get(message.tool_call_id or "", "unknown")
        content = _truncate(message.content or "", TOOL_RESULT_CHAR_LIMIT)
        return f"TOOL RESULT ({name}):\n{content}"
    lines = ["ASSISTANT:"]
    if message.content:
        lines.append(message.content)
    lines.extend(
        f"[tool call] {tc.name} {_truncate(tc.arguments, TOOL_ARGS_CHAR_LIMIT)}"
        for tc in message.tool_calls
    )
    return "\n".join(lines)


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
