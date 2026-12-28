from __future__ import annotations

import inspect
import logging
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx2
from openai import OpenAIError

from the_harness.runtime.compaction_prompt import (
    build_compaction_request,
    build_summary_messages,
    is_compaction_summary,
)
from the_harness.runtime.context_budget import (
    BYTES_PER_TOKEN,
    ContextBudget,
    estimate_request_tokens,
    resolve_context_budget,
)
from the_harness.runtime.errors import normalize_api_error
from the_harness.runtime.reasoning import ReasoningEffort, build_reasoning_request_kwargs
from the_harness.session import SessionStorageError, to_openai_messages

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence

    from the_harness.config import Config
    from the_harness.session import Message, Session

    CompactionApplier = Callable[[Session, list[Message], str], None]

AUTO_COMPACT_THRESHOLD = 0.85
NOTHING_TO_COMPACT = "Nothing to compact yet."
DEFAULT_REQUEST_CHAR_BUDGET = 400_000
_TAIL_SHARE = 0.3
_PROMPT_OVERHEAD_TOKENS = 1_000
_MIN_REQUEST_CHARS = 4_000
_API_ERRORS = (OpenAIError, httpx2.HTTPError, TimeoutError, ConnectionError)

logger = logging.getLogger(__name__)


class CompactionError(RuntimeError):
    """Raised when compaction cannot complete; the session is left unchanged."""


@dataclass(frozen=True)
class CompactionPlan:
    """Partition of session messages into kept system messages, summarized head, and kept tail."""

    system: list[Message]
    head: list[Message]
    tail: list[Message]


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of a successful compaction."""

    summary: str
    tokens_before: int
    tokens_after: int
    summarized_messages: int


def estimate_session_tokens(
    session: Session,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> int:
    """Estimate request input tokens for the full projected ``session`` history."""
    return estimate_request_tokens(to_openai_messages(session), tools=tools)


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
            if convo[idx].role == "user" and not is_compaction_summary(convo[idx])
        ),
        None,
    )
    if not retain_tail or last_user is None:
        return CompactionPlan(system, convo, [])
    head_before = convo[:last_user]
    tail = convo[last_user:]
    if head_before and estimate_request_tokens(to_openai_messages(tail)) <= tail_token_limit:
        return CompactionPlan(system, head_before, tail)
    return CompactionPlan(system, head_before + convo[last_user + 1 :], [convo[last_user]])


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


def replace_session_messages(session: Session, messages: list[Message], summary: str) -> None:
    """Default in-memory applier that swaps the active message window."""
    _ = summary
    session.messages = messages
    session.updated_at = datetime.now(UTC).isoformat()


class Compactor:
    """Summarizes older conversation turns into a structured continuation state."""

    def __init__(
        self,
        config: Config,
        client: Any,
        *,
        applier: CompactionApplier | None = None,
        safety_reserve_override: int | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        self._config = config
        self._client = client
        self._applier = applier if applier is not None else replace_session_messages
        self._safety_reserve_override = safety_reserve_override
        self._secrets = tuple(secrets)

    async def compact(
        self,
        session: Session,
        *,
        focus: str | None = None,
        retain_tail: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> CompactionResult:
        """Summarize ``session`` history and apply the compacted view, or raise on failure."""
        budget = self._budget()
        tokens_before = estimate_session_tokens(session, tools)
        tail_limit = tail_token_limit_for_budget(budget, tokens_before)
        plan = plan_compaction(
            session.messages, retain_tail=retain_tail, tail_token_limit=tail_limit
        )
        if not plan.head:
            raise CompactionError(NOTHING_TO_COMPACT)
        summary = await self._summarize(plan.head, focus=focus, budget=budget)
        new_messages = [*plan.system, *build_summary_messages(summary), *plan.tail]
        self._apply(session, new_messages, summary)
        tokens_after = estimate_session_tokens(session, tools)
        logger.info(
            "Compacted session %s: %d messages summarized (%d -> %d tokens)",
            session.id,
            len(plan.head),
            tokens_before,
            tokens_after,
        )
        return CompactionResult(summary, tokens_before, tokens_after, len(plan.head))

    def _budget(self) -> ContextBudget | None:
        return resolve_context_budget(
            self._config,
            self._config.active_model_spec(),
            safety_reserve_override=self._safety_reserve_override,
        )

    def _apply(self, session: Session, messages: list[Message], summary: str) -> None:
        original_messages = list(session.messages)
        original_updated_at = session.updated_at
        try:
            self._applier(session, messages, summary)
        except (OSError, SessionStorageError) as exc:
            session.messages = original_messages
            session.updated_at = original_updated_at
            raise CompactionError(f"Failed to persist compacted session: {exc}") from exc

    async def _summarize(
        self,
        head: Sequence[Message],
        *,
        focus: str | None,
        budget: ContextBudget | None,
    ) -> str:
        request = build_compaction_request(head, focus=focus, max_chars=_request_chars(budget))
        kwargs: dict[str, Any] = {"model": self._config.model, "messages": request, "stream": True}
        kwargs.update(
            build_reasoning_request_kwargs(
                self._config, ReasoningEffort.off, self._config.active_model_spec()
            )
        )
        try:
            stream = await self._client.chat.completions.create(**kwargs)
            parts = [text async for text in _iter_content(stream)]
        except _API_ERRORS as exc:
            message, _ = normalize_api_error(
                exc, provider=self._config.provider, secrets=self._secrets
            )
            raise CompactionError(message) from exc
        summary = "".join(parts).strip()
        if not summary:
            raise CompactionError("Compaction model returned an empty summary.")
        return summary


def _request_chars(budget: ContextBudget | None) -> int:
    if budget is None:
        return DEFAULT_REQUEST_CHAR_BUDGET
    usable_tokens = budget.effective_limit - _PROMPT_OVERHEAD_TOKENS
    return max(_MIN_REQUEST_CHARS, usable_tokens * BYTES_PER_TOKEN * 9 // 10)


async def _iter_content(stream: Any) -> AsyncIterator[str]:
    try:
        async for chunk in stream:
            for choice in getattr(chunk, "choices", None) or ():
                content = getattr(getattr(choice, "delta", None), "content", None)
                if isinstance(content, str):
                    yield content
    finally:
        for attr in ("close", "aclose"):
            method = getattr(stream, attr, None)
            if inspect.iscoroutinefunction(method):
                with suppress(Exception):
                    await method()
                break
