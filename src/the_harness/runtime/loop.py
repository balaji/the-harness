from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import httpx2
from openai import APIError, AsyncOpenAI, OpenAIError

from the_harness.config.hooks_models import HooksConfig
from the_harness.runtime.auto_compaction import AutoCompactor
from the_harness.runtime.compaction import AUTO_COMPACT_THRESHOLD
from the_harness.runtime.context_budget import (
    CONTEXT_OVERFLOW_CAUSE,
    ContextBudgetExceededError,
    PreparedRequest,
    estimate_assistant_output_tokens,
    prepare_request_messages,
    resolve_context_budget,
)
from the_harness.runtime.doom_loop import (
    DEFAULT_DOOM_LOOP_THRESHOLD,
    DOOM_LOOP_CAUSE,
    DoomLoopDetector,
    DoomLoopMatch,
    format_doom_loop_message,
)
from the_harness.runtime.errors import is_retryable_error, normalize_api_error
from the_harness.runtime.events import (
    AgentEvent,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.runtime.hooks import HookRunner
from the_harness.runtime.permissions import DEFAULT_PERMISSION_MODE, PermissionPolicy
from the_harness.runtime.pricing import attach_estimated_cost, is_model_priced
from the_harness.runtime.prompt_cache import (
    is_cache_control_rejection,
    messages_have_cache_control,
    resolve_prompt_cache_control,
    strip_cache_control,
)
from the_harness.runtime.reasoning import ReasoningEffort, build_reasoning_request_kwargs
from the_harness.runtime.retry import RetryPolicy
from the_harness.runtime.streaming import StreamAccumulator
from the_harness.runtime.telemetry import (
    ApiTelemetryScope,
    TelemetryError,
    elapsed_ms,
    extract_error_status_code,
    is_telemetry_enabled,
    optional_elapsed_ms,
)
from the_harness.runtime.tool_batching import (
    DEFAULT_MAX_TOOL_CONCURRENCY,
    run_tool_call_batches,
)
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, TokenUsage, ToolCallRecord
from the_harness.utils.images import ImageValidationError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from the_harness.config import Config, ModelSpec, TransportKind
    from the_harness.runtime.checkpoints import CheckpointStore
    from the_harness.runtime.compaction import CompactionApplier
    from the_harness.tools import ToolContext, ToolRegistry
    from the_harness.tools.lsp import LSPTool

SteeringCallback = Callable[[int, Session], Awaitable[bool]]

DEFAULT_MAX_TURNS = 100
CANCELLED_TOOL_RESULT = "Cancelled by user"
UNSUPPORTED_VISION_CAUSE = "unsupported_vision"
logger = logging.getLogger(__name__)
_STREAM_OPTIONS: dict[str, bool] = {"include_usage": True}
_RETRYABLE_EXC_TYPES = (OpenAIError, httpx2.HTTPError, TimeoutError, ConnectionError)


def session_has_images(session: Session) -> bool:
    """Return ``True`` when any message in ``session`` contains attached image blocks."""
    return any(msg.has_images for msg in session.messages)


def session_has_pending_images(session: Session) -> bool:
    """Return ``True`` when messages after the last assistant turn contain image blocks."""
    for msg in reversed(session.messages):
        if msg.role == "assistant":
            return False
        if msg.has_images:
            return True
    return False


def format_unsupported_vision_error(config: Config) -> str:
    """Format an actionable warning/error for sending images to a text-only model."""
    return (
        f"Active model '{config.provider}/{config.model}' does not support vision input "
        "(supports_vision=false). Switch to a vision-capable model with /model or remove "
        "image attachments before continuing."
    )


@dataclass(frozen=True)
class _TurnStreamOutcome:
    accumulator: StreamAccumulator
    prepared: PreparedRequest
    attempt_count: int = 1
    latency_ms: float = 0.0
    ttft_ms: float | None = None


class AgentLoop:
    """Async event-yielding agent loop backed by an AsyncOpenAI-compatible client."""

    def __init__(  # noqa: PLR0913
        self,
        config: Config,
        registry: ToolRegistry,
        ctx: ToolContext,
        *,
        client: AsyncOpenAI | Any | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_budget_usd: float | None = None,
        retry_policy: RetryPolicy | None = None,
        permission_policy: PermissionPolicy | None = None,
        reasoning_effort: ReasoningEffort = ReasoningEffort.off,
        context_safety_reserve: int | None = None,
        doom_loop_threshold: int = DEFAULT_DOOM_LOOP_THRESHOLD,
        max_tool_concurrency: int = DEFAULT_MAX_TOOL_CONCURRENCY,
        checkpoint_store: CheckpointStore | None = None,
        auto_compact_threshold: float | None = AUTO_COMPACT_THRESHOLD,
        compaction_applier: CompactionApplier | None = None,
        hook_runner: HookRunner | None = None,
        enable_session_hooks: bool = True,
        steering_callback: SteeringCallback | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if context_safety_reserve is not None and (
            isinstance(context_safety_reserve, bool)
            or not isinstance(context_safety_reserve, int)
            or context_safety_reserve <= 0
        ):
            raise ValueError("context_safety_reserve must be a positive integer")
        if (
            isinstance(max_tool_concurrency, bool)
            or not isinstance(max_tool_concurrency, int)
            or max_tool_concurrency <= 0
        ):
            raise ValueError("max_tool_concurrency must be a positive integer")
        DoomLoopDetector(doom_loop_threshold)
        self._config = config
        self._registry = registry
        self._ctx = ctx
        self._client = client if client is not None else self._build_client(config)
        self._max_turns = max_turns
        self._max_budget_usd = max_budget_usd
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._permission_policy = (
            permission_policy
            if permission_policy is not None
            else PermissionPolicy(mode=DEFAULT_PERMISSION_MODE)
        )
        self._reasoning_effort = reasoning_effort
        self._context_safety_reserve = context_safety_reserve
        self._doom_loop_threshold = doom_loop_threshold
        self._max_tool_concurrency = max_tool_concurrency
        self._checkpoint_store = checkpoint_store
        self._include_usage = True
        self._prompt_cache_enabled = True
        self._enable_session_hooks = enable_session_hooks
        self._steering_callback = steering_callback
        self._clock = clock
        self._hook_runner = (
            hook_runner if hook_runner is not None else self._build_default_hook_runner()
        )
        self._auto_compactor = AutoCompactor(
            config,
            self._client,
            threshold=auto_compact_threshold,
            applier=compaction_applier,
            safety_reserve_override=context_safety_reserve,
            retry_policy=self._retry_policy,
            secrets=self._known_secrets(),
        )

    @property
    def transport(self) -> TransportKind:
        """Return ``"openai_compat"`` for the native OpenAI-compatible loop."""
        return "openai_compat"

    @property
    def is_delegated(self) -> bool:
        """Return ``False`` because turns execute inside this process."""
        return False

    async def preflight(self) -> None:
        """No-op preflight hook for ``AgentBackend`` conformance."""

    async def aclose(self) -> None:
        """No-op async cleanup hook for ``AgentBackend`` conformance."""

    def close(self) -> None:
        """No-op sync cleanup hook for ``AgentBackend`` conformance."""

    @property
    def permission_policy(self) -> PermissionPolicy:
        """Return the active permission policy governing tool calls."""
        return self._permission_policy

    async def run(
        self,
        session: Session,
        user_prompt: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run turns over ``session`` and yield typed runtime events."""
        if user_prompt is not None:
            session.add_user_message(user_prompt)

        tools_catalog = self._registry.catalog()
        detector = DoomLoopDetector(self._doom_loop_threshold)
        self._auto_compactor.reset()
        if self._enable_session_hooks:
            await self._hook_runner.run_session_start(session, resumed=False, source="new")
        for turn in range(1, self._max_turns + 1):
            async with aclosing(
                self._run_single_turn(turn, session, tools_catalog, detector)
            ) as events:
                async for event in events:
                    yield event
                    if isinstance(event, (TurnComplete, TurnError)):
                        return

        yield TurnError(
            turn=self._max_turns,
            message=f"Reached max turns ({self._max_turns}) without completion.",
            cause="max_turns",
        )

    async def _run_single_turn(
        self,
        turn: int,
        session: Session,
        tools_catalog: Any,
        detector: DoomLoopDetector,
    ) -> AsyncIterator[AgentEvent]:
        yield TurnStart(turn=turn)
        await _attach_new_diagnostics(session, self._ctx.lsp_tool)
        await self._maybe_inject_steering(turn, session)
        async with aclosing(
            self._auto_compactor.maybe_compact(turn, session, tools_catalog)
        ) as compaction_events:
            async for compaction_event in compaction_events:
                yield compaction_event

        outcome: list[_TurnStreamOutcome] = []
        async with aclosing(self._stream_turn(turn, session, tools_catalog)) as stream_items:
            async for item in stream_items:
                if isinstance(item, _TurnStreamOutcome):
                    outcome.append(item)
                else:
                    yield item
        if not outcome:
            return
        stream_outcome = outcome[0]
        accumulator = stream_outcome.accumulator
        prepared = stream_outcome.prepared
        telemetry = self._telemetry_scope(session, turn)

        if not accumulator.saw_choice:
            error_message = "Error: no choices in response"
            telemetry.emit_turn(
                attempt_count=stream_outcome.attempt_count,
                latency_ms=stream_outcome.latency_ms,
                ttft_ms=stream_outcome.ttft_ms,
                status="error",
                error=TelemetryError(cause="empty_choices", message=error_message),
            )
            yield TurnError(
                turn=turn,
                message=error_message,
                cause="empty_choices",
            )
            return

        recorded = accumulator.record_assistant_message(session)
        usage_event = self._record_turn_usage(turn, accumulator, recorded, prepared, session)
        telemetry.emit_turn(
            attempt_count=stream_outcome.attempt_count,
            latency_ms=stream_outcome.latency_ms,
            ttft_ms=stream_outcome.ttft_ms,
            finish_reason=accumulator.finish_reason,
            usage=usage_event.usage,
            usage_estimated=accumulator.usage is None,
            status="ok",
        )
        yield usage_event

        terminal_event = self._terminal_event(turn, accumulator, session, recorded.tool_calls)
        if terminal_event is not None:
            if isinstance(terminal_event, TurnComplete) and self._enable_session_hooks:
                await self._hook_runner.run_turn_complete(session, terminal_event)
            yield terminal_event
            return

        async with aclosing(
            self._run_tool_calls(turn, recorded.tool_calls, session, detector)
        ) as events:
            async for event in events:
                yield event
                if isinstance(event, TurnError):
                    return

    async def _maybe_inject_steering(self, turn: int, session: Session) -> None:
        if turn > 1 and self._steering_callback is not None:
            await self._steering_callback(turn, session)

    def _record_turn_usage(
        self,
        turn: int,
        accumulator: StreamAccumulator,
        recorded: Any,
        prepared: PreparedRequest,
        session: Session,
    ) -> TurnUsage:
        turn_usage = self._resolve_turn_usage(turn, accumulator, recorded, prepared)
        model_key = f"{self._config.provider}:{self._config.model}"
        session.record_usage(turn_usage, model_key=model_key)
        self._auto_compactor.observe_input_tokens(turn_usage.input_tokens)
        return TurnUsage(turn=turn, usage=turn_usage, cumulative=session.usage)

    def _preflight_request(
        self,
        turn: int,
        session: Session,
        tools_catalog: Any,
    ) -> PreparedRequest | TurnError:
        model_spec = self._resolve_model_spec()
        supports_vision = bool(model_spec is not None and model_spec.supports_vision)
        strip_images = False
        if not supports_vision and session_has_pending_images(session):
            message = format_unsupported_vision_error(self._config)
            logger.warning("Blocked image request on turn %d: %s", turn, message)
            return TurnError(turn=turn, message=message, cause=UNSUPPORTED_VISION_CAUSE)
        if not supports_vision and session_has_images(session):
            logger.warning(
                "Replacing historical images with text placeholders for text-only model %s/%s on turn %d",
                self._config.provider,
                self._config.model,
                turn,
            )
            strip_images = True
        try:
            return self._prepare_request(session, tools_catalog, strip_images=strip_images)
        except ContextBudgetExceededError as exc:
            logger.warning("Context budget overflow on turn %d: %s", turn, exc)
            return TurnError(turn=turn, message=str(exc), cause=CONTEXT_OVERFLOW_CAUSE)
        except ImageValidationError as exc:
            logger.warning("Invalid image on turn %d: %s", turn, exc)
            return TurnError(turn=turn, message=str(exc), cause="invalid_image")

    async def _stream_turn(
        self,
        turn: int,
        session: Session,
        tools_catalog: Any,
    ) -> AsyncIterator[AgentEvent | _TurnStreamOutcome]:
        turn_start = self._clock()
        telemetry = self._telemetry_scope(session, turn)
        prepared = self._preflight_request(turn, session, tools_catalog)
        if isinstance(prepared, TurnError):
            telemetry.emit_turn(
                attempt_count=0,
                latency_ms=elapsed_ms(turn_start, self._clock()),
                ttft_ms=None,
                status="error",
                error=TelemetryError(cause=prepared.cause, message=prepared.message),
            )
            yield prepared
            return

        max_retries = max(0, self._retry_policy.max_retries)
        for attempt in range(max_retries + 1):
            attempt_start = self._clock()
            first_token_time: float | None = None
            accumulator = StreamAccumulator(turn)
            stream: Any = None
            try:
                stream = await self._open_stream(session, tools_catalog, prepared=prepared)
                async for chunk in stream:
                    events = accumulator.add_chunk(chunk)
                    if first_token_time is None and accumulator.has_received_token:
                        first_token_time = self._clock()
                    for event in events:
                        yield event
            except asyncio.CancelledError, GeneratorExit:
                await _close_stream(stream)
                raise
            except _RETRYABLE_EXC_TYPES as exc:
                attempt_end = self._clock()
                can_retry = (
                    attempt < max_retries
                    and not accumulator.has_emitted_output
                    and is_retryable_error(exc)
                )
                if not can_retry:
                    yield self._finish_stream_error(
                        telemetry=telemetry,
                        exc=exc,
                        attempt=attempt,
                        turn_start=turn_start,
                        attempt_start=attempt_start,
                        attempt_end=attempt_end,
                        first_token_time=first_token_time,
                    )
                    return
                delay = self._record_stream_retry(
                    telemetry=telemetry,
                    exc=exc,
                    attempt=attempt,
                    max_retries=max_retries,
                    attempt_start=attempt_start,
                    attempt_end=attempt_end,
                )
                await self._retry_policy.sleep(delay)
            else:
                stream_end = self._clock()
                yield _TurnStreamOutcome(
                    accumulator=accumulator,
                    prepared=prepared,
                    attempt_count=attempt + 1,
                    latency_ms=elapsed_ms(turn_start, stream_end),
                    ttft_ms=optional_elapsed_ms(attempt_start, first_token_time),
                )
                return

    def _telemetry_scope(self, session: Session, turn: int) -> ApiTelemetryScope:
        return ApiTelemetryScope(
            session_id=session.id,
            turn=turn,
            provider=self._config.provider,
            model=self._config.model,
            secrets=self._known_secrets(),
        )

    def _finish_stream_error(  # noqa: PLR0913
        self,
        *,
        telemetry: ApiTelemetryScope,
        exc: Exception,
        attempt: int,
        turn_start: float,
        attempt_start: float,
        attempt_end: float,
        first_token_time: float | None,
    ) -> TurnError:
        message, cause = normalize_api_error(
            exc,
            provider=self._config.provider,
            attempts=attempt + 1,
            secrets=telemetry.secrets,
        )
        telemetry.emit_turn(
            attempt_count=attempt + 1,
            latency_ms=elapsed_ms(turn_start, attempt_end),
            ttft_ms=optional_elapsed_ms(attempt_start, first_token_time),
            status="error",
            error=TelemetryError(
                cause=cause,
                message=message,
                status_code=extract_error_status_code(exc),
            ),
        )
        return TurnError(turn=telemetry.turn, message=message, cause=cause)

    def _record_stream_retry(  # noqa: PLR0913
        self,
        *,
        telemetry: ApiTelemetryScope,
        exc: Exception,
        attempt: int,
        max_retries: int,
        attempt_start: float,
        attempt_end: float,
    ) -> float:
        delay = self._retry_policy.compute_delay(attempt, exc)
        logger.info(
            "Retrying turn %d (attempt %d/%d) after %s in %.2fs",
            telemetry.turn,
            attempt + 1,
            max_retries,
            type(exc).__name__,
            delay,
        )
        if is_telemetry_enabled():
            message, cause = normalize_api_error(
                exc,
                provider=self._config.provider,
                attempts=attempt + 1,
                secrets=telemetry.secrets,
            )
            telemetry.emit_retry(
                attempt=attempt + 1,
                max_retries=max_retries,
                latency_ms=elapsed_ms(attempt_start, attempt_end),
                retry_delay_ms=round(max(0.0, delay) * 1000.0, 3),
                error=TelemetryError(
                    cause=cause,
                    message=message,
                    status_code=extract_error_status_code(exc),
                ),
            )
        return delay

    async def _open_stream(
        self,
        session: Session,
        tools_catalog: Any,
        *,
        prepared: PreparedRequest | None = None,
    ) -> AsyncIterator[Any]:
        active_prepared = (
            prepared if prepared is not None else self._prepare_request(session, tools_catalog)
        )
        messages = active_prepared.messages
        if not self._prompt_cache_enabled and messages_have_cache_control(messages):
            messages = strip_cache_control(messages)
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "stream": True,
        }
        if tools_catalog:
            kwargs["tools"] = tools_catalog
        if self._include_usage:
            kwargs["stream_options"] = dict(_STREAM_OPTIONS)
        kwargs.update(
            build_reasoning_request_kwargs(
                self._config,
                self._reasoning_effort,
                self._resolve_model_spec(),
            )
        )
        return await self._create_stream_with_fallbacks(kwargs)

    async def _create_stream_with_fallbacks(self, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
        for _ in range(3):
            try:
                return await self._client.chat.completions.create(**kwargs)
            except APIError as exc:
                if self._include_usage and _is_stream_options_rejection(exc):
                    logger.debug(
                        "Provider rejected stream_options.include_usage; retrying without stream_options"
                    )
                    self._include_usage = False
                    kwargs.pop("stream_options", None)
                    continue
                if (
                    self._prompt_cache_enabled
                    and messages_have_cache_control(kwargs["messages"])
                    and is_cache_control_rejection(exc)
                ):
                    logger.debug(
                        "Provider rejected prompt cache_control hints; retrying without cache_control"
                    )
                    self._prompt_cache_enabled = False
                    kwargs["messages"] = strip_cache_control(kwargs["messages"])
                    continue
                raise
        raise AssertionError("Unreachable compatibility retry loop exit")

    def _prepare_request(
        self,
        session: Session,
        tools_catalog: Any,
        *,
        strip_images: bool = False,
    ) -> PreparedRequest:
        budget = resolve_context_budget(
            self._config,
            self._resolve_model_spec(),
            safety_reserve_override=self._context_safety_reserve,
        )
        cache_control = (
            resolve_prompt_cache_control(self._config) if self._prompt_cache_enabled else None
        )
        return prepare_request_messages(
            session,
            tools=tools_catalog,
            budget=budget,
            max_image_bytes=self._config.max_image_bytes,
            strip_images=strip_images,
            cache_control=cache_control,
        )

    def _resolve_turn_usage(
        self,
        turn: int,
        accumulator: StreamAccumulator,
        recorded: Any,
        prepared: PreparedRequest,
    ) -> TokenUsage:
        if accumulator.usage is not None:
            raw_usage = accumulator.usage
        else:
            estimated_output = estimate_assistant_output_tokens(recorded)
            raw_usage = TokenUsage(
                input_tokens=prepared.estimated_input_tokens,
                output_tokens=estimated_output,
                cached_tokens=0,
            )
            logger.debug(
                "Using local token estimate for turn %d (input=%d output=%d)",
                turn,
                raw_usage.input_tokens,
                raw_usage.output_tokens,
            )
        return attach_estimated_cost(raw_usage, self._resolve_model_spec())

    async def _run_tool_calls(
        self,
        turn: int,
        tool_calls: Sequence[ToolCallRecord],
        session: Session,
        detector: DoomLoopDetector,
    ) -> AsyncIterator[AgentEvent]:
        model_spec = self._resolve_model_spec()
        call_ctx = replace(
            self._ctx,
            supports_vision=bool(model_spec is not None and model_spec.supports_vision),
            max_image_bytes=self._config.max_image_bytes,
        )
        exec_ctx = ToolExecutionContext(
            registry=self._registry,
            ctx=call_ctx,
            policy=self._permission_policy,
            session=session,
            checkpoint_store=self._checkpoint_store,
            hook_runner=self._hook_runner,
            secrets=self._known_secrets(),
            clock=self._clock,
        )
        async with aclosing(
            run_tool_call_batches(
                turn,
                tool_calls,
                exec_ctx,
                detector,
                max_concurrency=self._max_tool_concurrency,
                cancelled_result=CANCELLED_TOOL_RESULT,
                on_doom_loop=self._doom_loop_error,
            )
        ) as events:
            async for event in events:
                yield event

    def _doom_loop_error(self, turn: int, match: DoomLoopMatch) -> TurnError:
        logger.warning(
            "Doom loop detected on turn %d: tool=%s count=%d",
            turn,
            match.tool_name,
            match.count,
        )
        return TurnError(
            turn=turn,
            message=format_doom_loop_message(match, secrets=self._known_secrets()),
            cause=DOOM_LOOP_CAUSE,
        )

    def _terminal_event(
        self,
        turn: int,
        accumulator: StreamAccumulator,
        session: Session,
        tool_calls: Sequence[ToolCallRecord],
    ) -> TurnError | TurnComplete | None:
        budget_error = self._budget_error_event(turn, session)
        if budget_error is not None:
            return budget_error
        if not tool_calls:
            return TurnComplete(
                turn=turn,
                content=session.messages[-1].content,
                finish_reason=accumulator.finish_reason,
                truncated=accumulator.finish_reason == "length",
            )
        return None

    def _budget_error_event(self, turn: int, session: Session) -> TurnError | None:
        if self._max_budget_usd is None or not is_model_priced(self._resolve_model_spec()):
            return None
        cost = session.usage.estimated_cost
        if cost is None or cost < self._max_budget_usd:
            return None
        return TurnError(
            turn=turn,
            message=f"Reached max budget (${self._max_budget_usd:.6f}) at ${cost:.6f}.",
            cause="max_budget",
        )

    def _resolve_model_spec(self) -> ModelSpec | None:
        return self._config.active_model_spec()

    def _build_default_hook_runner(self) -> HookRunner:
        raw_hooks = getattr(self._config, "hooks", None)
        hooks_cfg = raw_hooks if isinstance(raw_hooks, HooksConfig) else HooksConfig()
        return HookRunner(
            hooks_cfg,
            self._ctx.workspace_root,
            get_provider_model=lambda: (
                str(getattr(self._config, "provider", "")),
                str(getattr(self._config, "model", "")),
            ),
            get_permission_mode=lambda: self._permission_policy.mode.value,
            get_secrets=self._known_secrets,
        )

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


async def _attach_new_diagnostics(session: Session, active_lsp: LSPTool | None) -> None:
    if active_lsp is None:
        return
    latest_tool_message = next((m for m in reversed(session.messages) if m.role == "tool"), None)
    if latest_tool_message is None:
        return
    try:
        diagnostics = await asyncio.to_thread(active_lsp.poll_diagnostics)
    except (OSError, RuntimeError) as exc:
        logger.warning("Failed polling LSP diagnostics: %s", exc)
        return
    if not diagnostics:
        return
    if isinstance(latest_tool_message.content, str):
        latest_tool_message.content = f"{latest_tool_message.content}\n\n{diagnostics}"


async def _close_stream(stream: Any) -> None:
    if stream is None:
        return
    for attr in ("close", "aclose"):
        method = getattr(stream, attr, None)
        if inspect.iscoroutinefunction(method):
            with suppress(Exception):
                await method()
            return
