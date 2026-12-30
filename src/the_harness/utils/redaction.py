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
    r"(?i)((?:api[_-]?key|authorization|token|secret|password)\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"
)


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
    return _KV_SECRET_PATTERN.sub(r"\1[REDACTED]", sanitized)
