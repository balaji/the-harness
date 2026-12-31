from __future__ import annotations

import inspect
import logging
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx2
from openai import APIError, OpenAIError

from the_harness.runtime.compaction_prompt import (
    CompactionPlan,
    build_compaction_request,
    build_summary_messages,
    can_compact,
    merge_summary_with_todos,
    plan_compaction,
    tail_token_limit_for_budget,
)
from the_harness.runtime.context_budget import (
    BYTES_PER_TOKEN,
    ContextBudget,
    estimate_request_tokens,
    estimate_text_tokens,
    resolve_context_budget,
)
from the_harness.runtime.errors import is_retryable_error, normalize_api_error
from the_harness.runtime.pricing import attach_estimated_cost
from the_harness.runtime.reasoning import ReasoningEffort, build_reasoning_request_kwargs
from the_harness.runtime.retry import RetryPolicy
from the_harness.runtime.streaming import extract_chunk_usage
from the_harness.session import SessionStorageError, TokenUsage, to_openai_messages

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence

    from the_harness.config import Config
    from the_harness.session import Message, Session
    from the_harness.utils.todos import TodoItem

    CompactionApplier = Callable[[Session, list[Message], str], None]

AUTO_COMPACT_THRESHOLD = 0.85
NOTHING_TO_COMPACT = "Nothing to compact yet."
DEFAULT_REQUEST_CHAR_BUDGET = 400_000
_PROMPT_OVERHEAD_TOKENS = 1_000
_MIN_REQUEST_CHARS = 4_000
_STREAM_OPTIONS: dict[str, bool] = {"include_usage": True}
_API_ERRORS = (OpenAIError, httpx2.HTTPError, TimeoutError, ConnectionError)

__all__ = [
    "AUTO_COMPACT_THRESHOLD",
    "DEFAULT_REQUEST_CHAR_BUDGET",
    "NOTHING_TO_COMPACT",
    "CompactionApplier",
    "CompactionError",
    "CompactionPlan",
    "CompactionResult",
    "Compactor",
    "can_compact",
    "estimate_session_tokens",
    "plan_compaction",
    "replace_session_messages",
    "tail_token_limit_for_budget",
]

logger = logging.getLogger(__name__)


class CompactionError(RuntimeError):
    """Raised when compaction cannot complete; the session is left unchanged."""


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of a successful compaction."""

    summary: str
    tokens_before: int
    tokens_after: int
    summarized_messages: int
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class _SessionSnapshot:
    messages: list[Message]
    updated_at: str
    usage: TokenUsage
    turn_usage: list[TokenUsage]
    model_usage: dict[str, TokenUsage]
    model_turns: dict[str, int]

    @classmethod
    def capture(cls, session: Session) -> _SessionSnapshot:
        return cls(
            list(session.messages),
            session.updated_at,
            session.usage,
            list(session.turn_usage),
            dict(session.model_usage),
            dict(session.model_turns),
        )

    def restore(self, session: Session) -> None:
        session.messages = self.messages
        session.updated_at = self.updated_at
        session.usage = self.usage
        session.turn_usage = self.turn_usage
        session.model_usage = self.model_usage
        session.model_turns = self.model_turns


def estimate_session_tokens(
    session: Session,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> int:
    """Estimate request input tokens for the full projected ``session`` history."""
    return estimate_request_tokens(to_openai_messages(session), tools=tools)


def replace_session_messages(session: Session, messages: list[Message], summary: str) -> None:
    """Default in-memory applier that swaps the active message window."""
    _ = summary
    session.messages = messages
    session.updated_at = datetime.now(UTC).isoformat()


class Compactor:
    """Summarizes older conversation turns into a structured continuation state."""

    def __init__(  # noqa: PLR0913
        self,
        config: Config,
        client: Any,
        *,
        applier: CompactionApplier | None = None,
        safety_reserve_override: int | None = None,
        retry_policy: RetryPolicy | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        self._config = config
        self._client = client
        self._applier = applier if applier is not None else replace_session_messages
        self._safety_reserve_override = safety_reserve_override
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._secrets = tuple(secrets)
        self._include_usage = True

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
        summary, usage = await self._summarize(
            plan.head, focus=focus, budget=budget, todos=session.todos
        )
        effective_summary = merge_summary_with_todos(summary, session.todos)
        snapshot = _SessionSnapshot.capture(session)
        session.record_usage(usage, model_key=f"{self._config.provider}:{self._config.model}")
        summary_msgs = build_summary_messages(
            effective_summary,
            turn_usage_count=len(session.turn_usage),
        )
        self._apply(session, [*plan.system, *summary_msgs, *plan.tail], effective_summary, snapshot)
        tokens_after = estimate_session_tokens(session, tools)
        logger.info(
            "Compacted session %s: %d messages summarized (%d -> %d tokens)",
            session.id,
            len(plan.head),
            tokens_before,
            tokens_after,
        )
        return CompactionResult(
            effective_summary, tokens_before, tokens_after, len(plan.head), usage=usage
        )

    def _budget(self) -> ContextBudget | None:
        return resolve_context_budget(
            self._config,
            self._config.active_model_spec(),
            safety_reserve_override=self._safety_reserve_override,
        )

    def _apply(
        self, session: Session, messages: list[Message], summary: str, snapshot: _SessionSnapshot
    ) -> None:
        try:
            self._applier(session, messages, summary)
        except (OSError, SessionStorageError) as exc:
            snapshot.restore(session)
            raise CompactionError(f"Failed to persist compacted session: {exc}") from exc

    async def _summarize(
        self,
        head: Sequence[Message],
        *,
        focus: str | None,
        budget: ContextBudget | None,
        todos: Sequence[TodoItem] = (),
    ) -> tuple[str, TokenUsage]:
        request = build_compaction_request(
            head, focus=focus, todos=todos, max_chars=_request_chars(budget)
        )
        kwargs: dict[str, Any] = {"model": self._config.model, "messages": request, "stream": True}
        kwargs.update(
            build_reasoning_request_kwargs(
                self._config, ReasoningEffort.off, self._config.active_model_spec()
            )
        )
        max_retries = max(0, self._retry_policy.max_retries)
        for attempt in range(max_retries + 1):
            parts: list[str] = []
            try:
                usage = await self._stream_summary(kwargs, parts)
            except _API_ERRORS as exc:
                if attempt >= max_retries or parts or not is_retryable_error(exc):
                    msg, _ = normalize_api_error(
                        exc, provider=self._config.provider, secrets=self._secrets
                    )
                    raise CompactionError(msg) from exc
                delay = self._retry_policy.compute_delay(attempt, exc)
                logger.info(
                    "Retrying compaction (attempt %d/%d) in %.2fs", attempt + 1, max_retries, delay
                )
                await self._retry_policy.sleep(delay)
            else:
                summary = "".join(parts).strip()
                if not summary:
                    raise CompactionError("Compaction model returned an empty summary.")
                raw = usage or TokenUsage(
                    input_tokens=estimate_request_tokens(request),
                    output_tokens=estimate_text_tokens(summary),
                )
                return summary, attach_estimated_cost(raw, self._config.active_model_spec())
        raise AssertionError("Unreachable")

    async def _stream_summary(self, kwargs: dict[str, Any], parts: list[str]) -> TokenUsage | None:
        req = (
            dict(kwargs, stream_options=dict(_STREAM_OPTIONS))
            if self._include_usage
            else dict(kwargs)
        )
        try:
            stream = await self._client.chat.completions.create(**req)
        except APIError as exc:
            if not (self._include_usage and _is_stream_options_rejection(exc)):
                raise
            self._include_usage = False
            stream = await self._client.chat.completions.create(**kwargs)
        usage: TokenUsage | None = None
        async for chunk in _iter_chunks(stream):
            usage = extract_chunk_usage(chunk) or usage
            for choice in getattr(chunk, "choices", None) or ():
                content = getattr(getattr(choice, "delta", None), "content", None)
                if isinstance(content, str):
                    parts.append(content)
        return usage


def _is_stream_options_rejection(exc: APIError) -> bool:
    msg = str(exc).lower()
    return getattr(exc, "status_code", None) == 400 and (
        "stream_options" in msg or "include_usage" in msg
    )


def _request_chars(budget: ContextBudget | None) -> int:
    if budget is None:
        return DEFAULT_REQUEST_CHAR_BUDGET
    usable_tokens = budget.effective_limit - _PROMPT_OVERHEAD_TOKENS
    return max(_MIN_REQUEST_CHARS, usable_tokens * BYTES_PER_TOKEN * 9 // 10)


async def _iter_chunks(stream: Any) -> AsyncIterator[Any]:
    try:
        async for chunk in stream:
            yield chunk
    finally:
        for attr in ("close", "aclose"):
            method = getattr(stream, attr, None)
            if inspect.iscoroutinefunction(method):
                with suppress(Exception):
                    await method()
                break
