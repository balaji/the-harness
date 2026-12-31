from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from the_harness.runtime.compaction_prompt import (
    is_compaction_continuation,
    is_compaction_summary,
)
from the_harness.session.models import Message, Session, TokenUsage

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAX_PREVIEW_CHARS = 72


@dataclass(frozen=True)
class UserTurnEntry:
    """Metadata describing a single user-initiated turn inside a session transcript."""

    number: int
    message_index: int
    preview: str
    timestamp: str
    has_assistant_reply: bool


@dataclass(frozen=True)
class RewindOutcome:
    """Result of rewinding a session's message history through a target user turn."""

    target_turn: int
    removed_turns: int
    removed_messages: int
    previous_turns: int


def is_user_turn_message(message: Message) -> bool:
    """Return whether ``message`` represents a real user turn boundary."""
    return (
        message.role == "user"
        and not is_compaction_summary(message)
        and not is_compaction_continuation(message)
    )


def format_turn_preview(message: Message, *, max_length: int = _MAX_PREVIEW_CHARS) -> str:
    """Normalize a user turn message into a single-line preview string."""
    collapsed = " ".join(message.text_content.split())
    if not collapsed and message.images:
        collapsed = message.images[0].format_summary()
    if not collapsed:
        return "(empty prompt)"
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 3].rstrip()}..."


def list_user_turns(messages: Sequence[Message]) -> tuple[UserTurnEntry, ...]:
    """Return 1-based metadata entries for all user turns in ``messages``."""
    turn_indices = [idx for idx, msg in enumerate(messages) if is_user_turn_message(msg)]
    entries: list[UserTurnEntry] = []
    for pos, msg_idx in enumerate(turn_indices):
        end_idx = turn_indices[pos + 1] if pos + 1 < len(turn_indices) else len(messages)
        has_reply = any(msg.role == "assistant" for msg in messages[msg_idx + 1 : end_idx])
        msg = messages[msg_idx]
        entries.append(
            UserTurnEntry(
                number=pos + 1,
                message_index=msg_idx,
                preview=format_turn_preview(msg),
                timestamp=msg.timestamp,
                has_assistant_reply=has_reply,
            )
        )
    return tuple(entries)


def count_user_turns(messages: Sequence[Message]) -> int:
    """Return the number of user-initiated turns in ``messages``."""
    return sum(1 for msg in messages if is_user_turn_message(msg))


def parse_turn_argument(raw: str, *, command: str) -> int | None:
    """Parse an optional positive 1-based turn number argument, or return ``None``."""
    stripped = raw.strip()
    if not stripped:
        return None
    if not stripped.isdigit():
        raise ValueError(f"Usage: /{command} [turn] (turn must be a positive integer).")
    turn = int(stripped)
    if turn < 1:
        raise ValueError(f"Turn must be >= 1 for /{command}.")
    return turn


def slice_messages_through_turn(messages: Sequence[Message], turn: int) -> list[Message]:
    """Return deep-copied messages up through user ``turn`` (inclusive of its replies)."""
    turns = list_user_turns(messages)
    if not turns:
        raise ValueError("No user turns available in this session.")
    if turn < 1 or turn > len(turns):
        raise ValueError(f"Turn {turn} is out of range (1-{len(turns)}).")
    if turn == len(turns):
        return [_clone_message(msg) for msg in messages]
    end_index = turns[turn].message_index
    return [_clone_message(msg) for msg in messages[:end_index]]


def fork_session(session: Session, *, up_to_turn: int | None = None) -> Session:
    """Clone ``session`` into a new independent ``Session`` without mutating the original."""
    now = datetime.now(UTC).isoformat()
    turns = list_user_turns(session.messages)
    is_partial = up_to_turn is not None and up_to_turn < len(turns)
    if up_to_turn is None:
        cloned_messages = [_clone_message(msg) for msg in session.messages]
    else:
        cloned_messages = slice_messages_through_turn(session.messages, up_to_turn)

    if is_partial:
        usage, turn_usage, model_usage, model_turns = _slice_usage(session, cloned_messages)
    else:
        usage = session.usage
        turn_usage = list(session.turn_usage)
        model_usage = dict(session.model_usage)
        model_turns = dict(session.model_turns)

    return Session(
        workspace_root=session.workspace_root,
        created_at=now,
        updated_at=now,
        messages=cloned_messages,
        usage=usage,
        turn_usage=turn_usage,
        model_usage=model_usage,
        model_turns=model_turns,
        todos=list(session.todos),
    )


def rewind_session(session: Session, *, to_turn: int) -> RewindOutcome:
    """Truncate ``session.messages`` in place so history ends after user ``to_turn``."""
    turns = list_user_turns(session.messages)
    previous_turns = len(turns)
    previous_len = len(session.messages)
    rewound_messages = slice_messages_through_turn(session.messages, to_turn)
    session.messages = rewound_messages
    session.updated_at = datetime.now(UTC).isoformat()
    return RewindOutcome(
        target_turn=to_turn,
        removed_turns=previous_turns - to_turn,
        removed_messages=previous_len - len(rewound_messages),
        previous_turns=previous_turns,
    )


def _clone_message(message: Message) -> Message:
    return copy.deepcopy(message)


def _slice_usage(
    session: Session,
    sliced_messages: Sequence[Message],
) -> tuple[TokenUsage, list[TokenUsage], dict[str, TokenUsage], dict[str, int]]:
    total_assistant = sum(1 for msg in session.messages if msg.role == "assistant")
    sliced_assistant = sum(1 for msg in sliced_messages if msg.role == "assistant")
    if session.turn_usage and len(session.turn_usage) == total_assistant:
        sliced_turn_usage = list(session.turn_usage[:sliced_assistant])
        cumulative = TokenUsage()
        for entry in sliced_turn_usage:
            cumulative = cumulative + entry
        return cumulative, sliced_turn_usage, {}, {}
    return TokenUsage(), [], {}, {}
