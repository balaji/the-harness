from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

_MIN_LITERAL_SECRET_LEN = 6
_NO_AUTH_PLACEHOLDER = "not-required"
_BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]+")
_KEY_PREFIX_PATTERN = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{8,}\b")
_GOOGLE_KEY_PATTERN = re.compile(r"\bAIza[A-Za-z0-9_\-]{16,}\b")
_GITHUB_TOKEN_PATTERN = re.compile(r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}\b")
_AWS_ACCESS_KEY_PATTERN = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_SLACK_TOKEN_PATTERN = re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")
_KV_SECRET_PATTERN = re.compile(
    r"(?i)((?:api[_-]?key|authorization|token|secret|password)['\"]?\s*[:=]\s*)"
    r"(?:'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"|([^'\"\s,;}{]+))"
)
_NON_SECRET_LITERALS: frozenset[str] = frozenset({"null", "true", "false", "[redacted]"})


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace known secret values and common API key patterns with ``[REDACTED]``."""
    sanitized = text
    for secret in secrets:
        if isinstance(secret, str) and secret != _NO_AUTH_PLACEHOLDER:
            cleaned = secret.strip()
            if len(cleaned) >= _MIN_LITERAL_SECRET_LEN:
                sanitized = sanitized.replace(cleaned, "[REDACTED]")
    sanitized = _BEARER_PATTERN.sub(r"\1[REDACTED]", sanitized)
    sanitized = _KEY_PREFIX_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _GOOGLE_KEY_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _GITHUB_TOKEN_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _AWS_ACCESS_KEY_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _SLACK_TOKEN_PATTERN.sub("[REDACTED]", sanitized)
    return _KV_SECRET_PATTERN.sub(_redact_kv_match, sanitized)


def _redact_kv_match(match: re.Match[str]) -> str:
    prefix = match.group(1)
    single_quoted, double_quoted, unquoted = match.group(2), match.group(3), match.group(4)
    if single_quoted is not None:
        if not single_quoted or single_quoted.lower() in _NON_SECRET_LITERALS:
            return match.group(0)
        return f"{prefix}'[REDACTED]'"
    if double_quoted is not None:
        if not double_quoted or double_quoted.lower() in _NON_SECRET_LITERALS:
            return match.group(0)
        return f'{prefix}"[REDACTED]"'
    if unquoted is None or unquoted.lower() in _NON_SECRET_LITERALS:
        return match.group(0)
    return f"{prefix}[REDACTED]"
