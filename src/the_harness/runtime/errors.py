from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any

import httpx2
from openai import APIConnectionError, APIStatusError, APITimeoutError

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
NON_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404})

_MIN_LITERAL_SECRET_LEN = 6
_BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]+")
_KEY_PREFIX_PATTERN = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{8,}\b")
_GOOGLE_KEY_PATTERN = re.compile(r"\bAIza[A-Za-z0-9_\-]{16,}\b")
_KV_SECRET_PATTERN = re.compile(
    r"(?i)((?:api[_-]?key|authorization|token)\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"
)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def is_retryable_error(exc: Exception) -> bool:
    """Return whether ``exc`` represents a transient, retryable provider error."""
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, (httpx2.TimeoutException, httpx2.TransportError)):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code in RETRYABLE_STATUS_CODES


def extract_retry_after(
    exc: Exception,
    *,
    now: Callable[[], float] = time.time,
) -> float | None:
    """Parse ``Retry-After`` or ``retry-after-ms`` headers into seconds, if valid."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    raw_after = _header_value(headers, "retry-after")
    if raw_after is not None:
        parsed = _parse_retry_after_value(raw_after, now)
        if parsed is not None:
            return parsed

    raw_ms = _header_value(headers, "retry-after-ms")
    if raw_ms is not None:
        parsed_ms = _parse_non_negative_float(raw_ms)
        if parsed_ms is not None:
            return parsed_ms / 1000.0
    return None


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace known secret values and common API key patterns with ``[REDACTED]``."""
    sanitized = text
    for secret in secrets:
        if isinstance(secret, str) and secret != "not-required":
            cleaned = secret.strip()
            if len(cleaned) >= _MIN_LITERAL_SECRET_LEN:
                sanitized = sanitized.replace(cleaned, "[REDACTED]")
    sanitized = _BEARER_PATTERN.sub(r"\1[REDACTED]", sanitized)
    sanitized = _KEY_PREFIX_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _GOOGLE_KEY_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _KV_SECRET_PATTERN.sub(r"\1[REDACTED]", sanitized)
    return sanitized


def normalize_api_error(
    exc: Exception,
    *,
    provider: str = "",
    attempts: int = 1,
    secrets: Iterable[str] = (),
) -> tuple[str, str]:
    """Convert an SDK or transport exception into ``(user_message, cause)``."""
    cause = type(exc).__name__
    status_code = getattr(exc, "status_code", None)
    detail = redact_secrets(_extract_detail(exc), secrets)
    label = f"provider '{provider}'" if provider else "provider"
    attempt_word = "attempt" if attempts == 1 else "attempts"

    message = _format_status_or_type(exc, status_code, detail, label, attempts, attempt_word)
    return redact_secrets(message, secrets), cause


def _format_status_or_type(
    exc: Exception,
    status_code: Any,
    detail: str,
    label: str,
    attempts: int,
    attempt_word: str,
) -> str:
    if isinstance(status_code, int):
        if status_code == 401:
            return f"Authentication failed (401) for {label}. Check your API key."
        if status_code == 403:
            return f"Access denied (403) for {label}. Verify your API key permissions."
        if status_code == 404:
            suffix = f": {detail}" if detail else ""
            return f"Model or endpoint not found (404) for {label}{suffix}"
        if status_code == 400:
            suffix = f": {detail}" if detail else ""
            return f"Bad request (400){suffix}"
        if status_code == 429:
            return f"Rate limited by {label} (429) after {attempts} {attempt_word}."
        if 500 <= status_code <= 599:
            return f"Provider server error ({status_code}) after {attempts} {attempt_word}."
        if isinstance(exc, APIStatusError):
            suffix = f": {detail}" if detail else ""
            return f"Error calling model (HTTP {status_code}){suffix}"

    if isinstance(exc, (APITimeoutError, httpx2.TimeoutException, TimeoutError)):
        return f"Request timed out after {attempts} {attempt_word}."
    if isinstance(exc, (APIConnectionError, httpx2.TransportError, ConnectionError)):
        suffix = f": {detail}" if detail else ""
        return (
            f"Connection error communicating with {label} after {attempts} {attempt_word}{suffix}"
        )
    if detail:
        return f"Error calling model: {detail}"
    return "Error calling model: unexpected error"


def _extract_detail(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and isinstance(err.get("message"), str):
            return _collapse_whitespace(err["message"])
        if isinstance(body.get("message"), str):
            return _collapse_whitespace(body["message"])
    raw_message = getattr(exc, "message", None)
    if isinstance(raw_message, str) and raw_message.strip():
        return _collapse_whitespace(raw_message)
    return _collapse_whitespace(str(exc))


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def _header_value(headers: Any, name: str) -> str | None:
    target = name.lower()
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == target and isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    return stripped
    return None


def _parse_retry_after_value(raw: str, now: Callable[[], float]) -> float | None:
    seconds = _parse_non_negative_float(raw)
    if seconds is not None:
        return seconds
    try:
        dt = parsedate_to_datetime(raw)
    except TypeError, ValueError, IndexError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return max(0.0, dt.timestamp() - now())


def _parse_non_negative_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value
