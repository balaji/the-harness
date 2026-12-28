from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from the_harness.runtime.errors import redact_secrets
from the_harness.utils.text import truncate_output

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_DOOM_LOOP_THRESHOLD = 3
DOOM_LOOP_CAUSE = "doom_loop"
SKIPPED_DOOM_LOOP_RESULT = "Skipped: doom loop detected."
_MAX_ARG_PREVIEW_CHARS = 120


@dataclass(frozen=True)
class DoomLoopMatch:
    """Details captured when consecutive identical failing tool calls reach the threshold."""

    tool_name: str
    arguments: str
    count: int


class DoomLoopDetector:
    """Tracks consecutive identical failing tool calls to stop stuck agent loops."""

    def __init__(self, threshold: int = DEFAULT_DOOM_LOOP_THRESHOLD) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold <= 0:
            raise ValueError("doom_loop_threshold must be a positive integer")
        self._threshold = threshold
        self._last_key: tuple[str, str] | None = None
        self._streak = 0

    @property
    def threshold(self) -> int:
        """Return the consecutive failure threshold that triggers doom-loop stopping."""
        return self._threshold

    def record(self, tool_name: str, arguments: str, *, failed: bool) -> DoomLoopMatch | None:
        """Record one tool call outcome and return a match once the threshold is reached."""
        if not failed:
            self._reset()
            return None
        key = _normalize_tool_call_key(tool_name, arguments)
        if key == self._last_key:
            self._streak += 1
        else:
            self._last_key = key
            self._streak = 1
        if self._streak >= self._threshold:
            return DoomLoopMatch(tool_name=key[0], arguments=arguments, count=self._streak)
        return None

    def _reset(self) -> None:
        self._last_key = None
        self._streak = 0


def format_doom_loop_message(
    match: DoomLoopMatch,
    *,
    secrets: Iterable[str] = (),
) -> str:
    """Format an actionable, secret-redacted error message for a detected doom loop."""
    raw_preview = " ".join(match.arguments.split()) or "{}"
    redacted = redact_secrets(raw_preview, secrets)
    preview = truncate_output(redacted, max_chars=_MAX_ARG_PREVIEW_CHARS)
    return (
        f"Stopped due to doom loop: tool '{match.tool_name}' failed {match.count} "
        f"consecutive times with identical arguments ({preview}). "
        "Rephrase the task or inspect the error before retrying."
    )


def _normalize_tool_call_key(tool_name: str, arguments: str) -> tuple[str, str]:
    normalized_name = tool_name.strip()
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError, TypeError:
        normalized_args = arguments.strip()
    else:
        normalized_args = json.dumps(
            parsed,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    return normalized_name, normalized_args
