from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from the_harness.runtime.compaction import (
    CompactionError,
    Compactor,
    can_compact,
    estimate_session_tokens,
    tail_token_limit_for_budget,
)
from the_harness.runtime.compaction_prompt import is_compaction_ack
from the_harness.runtime.context_budget import (
    ContextBudget,
    ContextBudgetExceededError,
    prepare_request_messages,
    resolve_context_budget,
)
from the_harness.runtime.events import CompactionComplete, CompactionFailed, CompactionStart

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping, Sequence

    from the_harness.config import Config
    from the_harness.runtime.compaction import CompactionApplier
    from the_harness.runtime.events import AgentEvent
    from the_harness.session import Session

logger = logging.getLogger(__name__)


def auto_compact_limit(budget: ContextBudget, threshold: float) -> int:
    """Return the estimated input-token level at which auto-compaction triggers."""
    return int(budget.context_window * threshold)


class AutoCompactor:
    """Per-run state machine deciding when ``AgentLoop`` compacts before a turn."""

    def __init__(  # noqa: PLR0913
        self,
        config: Config,
        client: Any,
        *,
        threshold: float | None,
        applier: CompactionApplier | None = None,
        safety_reserve_override: int | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        if threshold is not None and (isinstance(threshold, bool) or not 0 < threshold <= 1):
            raise ValueError("auto_compact_threshold must be in (0, 1]")
        self._config = config
        self._threshold = threshold
        self._safety_reserve_override = safety_reserve_override
        self._compactor = Compactor(
            config,
            client,
            applier=applier,
            safety_reserve_override=safety_reserve_override,
            secrets=secrets,
        )
        self._active = threshold is not None
        self._observed_input_tokens = 0
        self._compacted_in_run = False

    def reset(self) -> None:
        """Re-enable auto-compaction (unless disabled) and forget usage at the start of a run."""
        self._active = self._threshold is not None
        self._observed_input_tokens = 0
        self._compacted_in_run = False

    def observe_input_tokens(self, input_tokens: int) -> None:
        """Record provider-reported prompt tokens as a lower bound for the next request."""
        self._observed_input_tokens = max(self._observed_input_tokens, input_tokens)

    async def maybe_compact(
        self,
        turn: int,
        session: Session,
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> AsyncIterator[AgentEvent]:
        """Compact ``session`` when usage nears the context window, yielding progress events."""
        budget = self._resolve_active_budget()
        if budget is None:
            return
        post_prune_tokens, overflowed = _probe_post_prune_tokens(session, tools, budget)
        limit = auto_compact_limit(budget, self._threshold)  # type: ignore[arg-type]
        observed = self._session_observed_tokens(session)
        if not overflowed and max(post_prune_tokens, observed) < limit:
            return
        tail_limit = tail_token_limit_for_budget(budget, post_prune_tokens)
        if not can_compact(session.messages, retain_tail=True, tail_token_limit=tail_limit):
            return
        tokens_before = max(estimate_session_tokens(session, tools), observed)
        yield CompactionStart(turn, "auto", tokens_before, budget.context_window)
        try:
            result = await self._compactor.compact(session, retain_tail=True, tools=tools)
        except CompactionError as exc:
            self._active = False
            logger.warning("Auto-compaction failed on turn %d: %s", turn, exc)
            yield CompactionFailed(turn, "auto", str(exc))
            return
        self._observed_input_tokens = 0
        self._compacted_in_run = True
        if result.tokens_after >= limit:
            self._active = False
            logger.warning(
                "Auto-compaction left %d tokens (limit %d); disabled for this run",
                result.tokens_after,
                limit,
            )
        yield CompactionComplete(
            turn, "auto", tokens_before, result.tokens_after, result.summarized_messages
        )

    def _resolve_active_budget(self) -> ContextBudget | None:
        if not self._active or self._threshold is None:
            return None
        budget = resolve_context_budget(
            self._config,
            self._config.active_model_spec(),
            safety_reserve_override=self._safety_reserve_override,
        )
        if budget is None:
            self._active = False
            logger.info(
                "Auto-compaction disabled: unknown context window for %s", self._config.model
            )
            return None
        if budget.effective_limit <= 0:
            self._active = False
            return None
        return budget

    def _session_observed_tokens(self, session: Session) -> int:
        if self._compacted_in_run or not session.turn_usage:
            return self._observed_input_tokens
        last_assistant = next(
            (msg for msg in reversed(session.messages) if msg.role == "assistant"),
            None,
        )
        if last_assistant is not None and is_compaction_ack(last_assistant):
            return self._observed_input_tokens
        return max(self._observed_input_tokens, session.turn_usage[-1].input_tokens)


def _probe_post_prune_tokens(
    session: Session,
    tools: Sequence[Mapping[str, Any]] | None,
    budget: ContextBudget,
) -> tuple[int, bool]:
    try:
        prepared = prepare_request_messages(session, tools=tools, budget=budget)
    except ContextBudgetExceededError as exc:
        return exc.estimated_tokens, True
    return prepared.estimated_input_tokens, False
