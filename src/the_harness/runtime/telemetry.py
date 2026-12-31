from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from the_harness.utils.redaction import redact_value

if TYPE_CHECKING:
    from collections.abc import Iterable

    from the_harness.runtime.events import ToolCallStatus
    from the_harness.session.models import TokenUsage

TELEMETRY_SCHEMA_VERSION = 1
TELEMETRY_LOGGER_NAME = "the_harness.telemetry"
TELEMETRY_PAYLOAD_ATTR = "telemetry_payload"

PermissionDecisionLabel = Literal[
    "allow",
    "allow_once",
    "allow_session",
    "deny",
    "user_deny",
    "fail_closed_deny",
    "hook_deny",
    "skipped",
]

_telemetry_logger = logging.getLogger(TELEMETRY_LOGGER_NAME)


@dataclass(frozen=True)
class TelemetryError:
    """Normalized error metadata included in API telemetry records."""

    cause: str | None
    message: str
    status_code: int | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this error record to a JSON-compatible dictionary."""
        return {
            "cause": self.cause,
            "message": self.message,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class ApiTurnTelemetry:
    """Per-turn API request/response timing and token usage telemetry."""

    session_id: str
    turn: int
    provider: str
    model: str
    attempt_count: int
    latency_ms: float
    ttft_ms: float | None
    finish_reason: str | None
    usage: TokenUsage | None = None
    usage_estimated: bool = False
    status: Literal["ok", "error"] = "ok"
    error: TelemetryError | None = None
    timestamp: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this API turn event to a structured JSONL dictionary."""
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "event": "api_turn",
            "timestamp": self.timestamp or datetime.now(UTC).isoformat(),
            "session_id": self.session_id,
            "turn": self.turn,
            "provider": self.provider,
            "model": self.model,
            "attempt_count": self.attempt_count,
            "retries": max(0, self.attempt_count - 1),
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "finish_reason": self.finish_reason,
            "input_tokens": self.usage.input_tokens if self.usage is not None else None,
            "output_tokens": self.usage.output_tokens if self.usage is not None else None,
            "cached_tokens": self.usage.cached_tokens if self.usage is not None else None,
            "usage_estimated": self.usage_estimated,
            "status": self.status,
            "error": self.error.to_payload() if self.error is not None else None,
        }


@dataclass(frozen=True)
class ApiRetryTelemetry:
    """Per-retry API failure and backoff timing telemetry."""

    session_id: str
    turn: int
    provider: str
    model: str
    attempt: int
    max_retries: int
    latency_ms: float
    retry_delay_ms: float
    error: TelemetryError
    timestamp: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this API retry event to a structured JSONL dictionary."""
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "event": "api_retry",
            "timestamp": self.timestamp or datetime.now(UTC).isoformat(),
            "session_id": self.session_id,
            "turn": self.turn,
            "provider": self.provider,
            "model": self.model,
            "attempt": self.attempt,
            "max_retries": self.max_retries,
            "latency_ms": self.latency_ms,
            "retry_delay_ms": self.retry_delay_ms,
            "error": self.error.to_payload(),
        }


@dataclass(frozen=True)
class ToolCallTelemetry:
    """Per-tool execution timing, permission decision, and outcome telemetry."""

    session_id: str
    turn: int
    tool_call_id: str
    tool_name: str
    risk_tier: str | None
    permission_decision: PermissionDecisionLabel
    duration_ms: float
    status: ToolCallStatus
    is_error: bool
    timestamp: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this tool call event to a structured JSONL dictionary."""
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "event": "tool_call",
            "timestamp": self.timestamp or datetime.now(UTC).isoformat(),
            "session_id": self.session_id,
            "turn": self.turn,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "risk_tier": self.risk_tier,
            "permission_decision": self.permission_decision,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "is_error": self.is_error,
        }


@dataclass(frozen=True)
class ApiTelemetryScope:
    """Shared context for emitting API turn and retry telemetry within one turn."""

    session_id: str
    turn: int
    provider: str
    model: str
    secrets: tuple[str, ...] = ()

    def emit_turn(  # noqa: PLR0913
        self,
        *,
        attempt_count: int,
        latency_ms: float,
        ttft_ms: float | None,
        finish_reason: str | None = None,
        usage: TokenUsage | None = None,
        usage_estimated: bool = False,
        status: Literal["ok", "error"] = "ok",
        error: TelemetryError | None = None,
    ) -> None:
        """Emit an ``api_turn`` telemetry record bound to this turn scope."""
        emit_api_turn(
            ApiTurnTelemetry(
                session_id=self.session_id,
                turn=self.turn,
                provider=self.provider,
                model=self.model,
                attempt_count=attempt_count,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                finish_reason=finish_reason,
                usage=usage,
                usage_estimated=usage_estimated,
                status=status,
                error=error,
            ),
            secrets=self.secrets,
        )

    def emit_retry(
        self,
        *,
        attempt: int,
        max_retries: int,
        latency_ms: float,
        retry_delay_ms: float,
        error: TelemetryError,
    ) -> None:
        """Emit an ``api_retry`` telemetry record bound to this turn scope."""
        emit_api_retry(
            ApiRetryTelemetry(
                session_id=self.session_id,
                turn=self.turn,
                provider=self.provider,
                model=self.model,
                attempt=attempt,
                max_retries=max_retries,
                latency_ms=latency_ms,
                retry_delay_ms=retry_delay_ms,
                error=error,
            ),
            secrets=self.secrets,
        )


def elapsed_ms(start: float, end: float) -> float:
    """Return non-negative elapsed milliseconds rounded to three decimal places."""
    return round(max(0.0, (end - start) * 1000.0), 3)


def optional_elapsed_ms(start: float, end: float | None) -> float | None:
    """Return elapsed milliseconds when ``end`` is present, otherwise ``None``."""
    return None if end is None else elapsed_ms(start, end)


def extract_error_status_code(exc: BaseException) -> int | None:
    """Return an integer HTTP ``status_code`` from ``exc`` when available."""
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    return None


def is_telemetry_enabled() -> bool:
    """Return whether ``the_harness.telemetry`` accepts ``DEBUG`` records."""
    return _telemetry_logger.isEnabledFor(logging.DEBUG)


def emit_api_turn(record: ApiTurnTelemetry, *, secrets: Iterable[str] = ()) -> None:
    """Emit a redacted ``api_turn`` telemetry record when telemetry logging is enabled."""
    if not is_telemetry_enabled():
        return
    _emit_payload(record.to_payload(), secrets=secrets)


def emit_api_retry(record: ApiRetryTelemetry, *, secrets: Iterable[str] = ()) -> None:
    """Emit a redacted ``api_retry`` telemetry record when telemetry logging is enabled."""
    if not is_telemetry_enabled():
        return
    _emit_payload(record.to_payload(), secrets=secrets)


def emit_tool_call(record: ToolCallTelemetry, *, secrets: Iterable[str] = ()) -> None:
    """Emit a redacted ``tool_call`` telemetry record when telemetry logging is enabled."""
    if not is_telemetry_enabled():
        return
    _emit_payload(record.to_payload(), secrets=secrets)


def _emit_payload(payload: dict[str, Any], *, secrets: Iterable[str] = ()) -> None:
    redacted = redact_value(payload, secrets)
    event_name = redacted.get("event", "telemetry")
    _telemetry_logger.debug("%s", event_name, extra={TELEMETRY_PAYLOAD_ATTR: redacted})
