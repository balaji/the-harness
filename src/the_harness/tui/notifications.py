from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Literal

from the_harness.utils.redaction import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from the_harness.config import NotificationsConfig

logger = logging.getLogger(__name__)

NotificationKind = Literal["complete", "error"]

DEFAULT_NOTIFICATION_TITLE = "the-harness"
MAX_NOTIFICATION_TITLE_LENGTH = 64
MAX_NOTIFICATION_BODY_LENGTH = 200

_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)")
_C1_OSC_RE = re.compile(r"\x9d[^\x07\x9c\x1b]*(?:\x07|\x9c|\x1b\\|$)")
_DCS_RE = re.compile(r"\x1b[PX^_][\s\S]*?(?:\x1b\\|\x07|$)")
_C1_DCS_RE = re.compile(r"[\x90\x98\x9e\x9f][\s\S]*?(?:\x9c|\x1b\\|\x07|$)")
_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_C1_CSI_RE = re.compile(r"\x9b[0-?]*[ -/]*[@-~]")
_ESC_SINGLE_RE = re.compile(r"\x1b[@-Z\\-_]")
_LINE_BREAK_RE = re.compile(r"[\r\n\t\v\f\u2028\u2029]+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")

_OSC777_TERM_PROGRAMS: frozenset[str] = frozenset({"ghostty", "wezterm", "contour", "rio", "rex"})
_OSC777_TERM_PREFIXES: tuple[str, ...] = ("rxvt", "foot")


class TerminalNotifier:
    """Emits gated, sanitized bell and OSC 9/777 end-of-turn terminal notifications."""

    def __init__(
        self,
        config: NotificationsConfig,
        *,
        bell: Callable[[], None],
        write: Callable[[str], None],
        env: Mapping[str, str] | None = None,
        title: str = DEFAULT_NOTIFICATION_TITLE,
    ) -> None:
        self._config = config
        self._bell = bell
        self._write = write
        self._env = os.environ if env is None else env
        self._title = title

    def notify(
        self,
        kind: NotificationKind,
        *,
        elapsed_seconds: float,
        focused: bool,
        message: str = "",
        secrets: Iterable[str] = (),
    ) -> bool:
        """Emit configured terminal notifications when focus and duration gates pass."""
        if not self._should_notify(elapsed_seconds=elapsed_seconds, focused=focused):
            return False
        body = format_turn_notification_body(
            kind,
            message=message,
            elapsed_seconds=elapsed_seconds,
            secrets=secrets,
        )
        emitted = False
        if self._config.bell:
            emitted = self._safe_emit_bell() or emitted
        if self._config.osc:
            sequence = select_osc_sequence(self._title, body, env=self._env)
            if sequence:
                emitted = self._safe_emit_osc(sequence) or emitted
        return emitted

    def _should_notify(self, *, elapsed_seconds: float, focused: bool) -> bool:
        if not self._config.enabled:
            return False
        if not self._config.bell and not self._config.osc:
            return False
        if self._config.only_when_unfocused and focused:
            return False
        return max(0.0, elapsed_seconds) >= self._config.min_duration_seconds

    def _safe_emit_bell(self) -> bool:
        try:
            self._bell()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to emit terminal bell notification: %s", exc)
            return False
        return True

    def _safe_emit_osc(self, sequence: str) -> bool:
        try:
            self._write(sequence)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to emit OSC terminal notification: %s", exc)
            return False
        return True


def sanitize_notification_text(
    text: str,
    *,
    max_length: int = MAX_NOTIFICATION_BODY_LENGTH,
    strip_semicolons: bool = False,
) -> str:
    """Strip ANSI/OSC/control sequences, collapse whitespace, and bound length."""
    cleaned = _strip_control_sequences(text)
    if strip_semicolons:
        cleaned = cleaned.replace(";", " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_length > 0 and len(cleaned) > max_length:
        if max_length == 1:
            return "…"
        return f"{cleaned[: max_length - 1].rstrip()}…"
    return cleaned


def format_turn_notification_body(
    kind: NotificationKind,
    *,
    message: str = "",
    elapsed_seconds: float = 0.0,
    secrets: Iterable[str] = (),
) -> str:
    """Build a redacted, sanitized body string for a completed or failed turn."""
    if kind == "complete":
        if elapsed_seconds >= 1.0:
            return f"Turn complete ({elapsed_seconds:.1f}s)"
        return "Turn complete"
    stripped = _strip_control_sequences(message) if message else ""
    redacted = redact_secrets(stripped, secrets) if stripped else ""
    detail = sanitize_notification_text(redacted, max_length=MAX_NOTIFICATION_BODY_LENGTH - 13)
    if detail:
        return f"Turn failed: {detail}"
    return "Turn failed"


def format_osc9_notification(
    message: str,
    *,
    max_length: int = MAX_NOTIFICATION_BODY_LENGTH,
) -> str:
    """Format a sanitized OSC 9 terminal notification sequence."""
    payload = sanitize_notification_text(message, max_length=max_length)
    if not payload:
        return ""
    return f"\x1b]9;{payload}\x07"


def format_osc777_notification(title: str, body: str) -> str:
    """Format a sanitized OSC 777 terminal notification sequence."""
    safe_title = sanitize_notification_text(
        title,
        max_length=MAX_NOTIFICATION_TITLE_LENGTH,
        strip_semicolons=True,
    )
    safe_body = sanitize_notification_text(body, max_length=MAX_NOTIFICATION_BODY_LENGTH)
    if not safe_body:
        return ""
    return f"\x1b]777;notify;{safe_title or DEFAULT_NOTIFICATION_TITLE};{safe_body}\x07"


def wrap_terminal_passthrough(sequence: str, env: Mapping[str, str]) -> str:
    """Wrap an escape sequence in tmux or GNU screen DCS passthrough framing when active."""
    if not sequence:
        return ""
    if env.get("TMUX"):
        return f"\x1bPtmux;{sequence.replace('\x1b', '\x1b\x1b')}\x1b\\"
    term = env.get("TERM", "").strip().lower()
    if env.get("STY") or term.startswith("screen"):
        return f"\x1bP{sequence.replace('\x1b', '\x1b\x1b')}\x1b\\"
    return sequence


def select_osc_sequence(
    title: str,
    body: str,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Choose a single OSC 777 or OSC 9 sequence for the active terminal environment."""
    resolved_env = os.environ if env is None else env
    if _prefers_osc777(resolved_env):
        raw = format_osc777_notification(title, body)
    else:
        safe_title = sanitize_notification_text(title, max_length=MAX_NOTIFICATION_TITLE_LENGTH)
        safe_body = sanitize_notification_text(body, max_length=MAX_NOTIFICATION_BODY_LENGTH)
        combined = f"{safe_title}: {safe_body}" if safe_title and safe_body else safe_body
        raw = format_osc9_notification(
            combined,
            max_length=MAX_NOTIFICATION_TITLE_LENGTH + 2 + MAX_NOTIFICATION_BODY_LENGTH,
        )
    return wrap_terminal_passthrough(raw, resolved_env)


def _strip_control_sequences(text: str) -> str:
    cleaned = _OSC_RE.sub("", text)
    cleaned = _C1_OSC_RE.sub("", cleaned)
    cleaned = _DCS_RE.sub("", cleaned)
    cleaned = _C1_DCS_RE.sub("", cleaned)
    cleaned = _CSI_RE.sub("", cleaned)
    cleaned = _C1_CSI_RE.sub("", cleaned)
    cleaned = _ESC_SINGLE_RE.sub("", cleaned)
    cleaned = _LINE_BREAK_RE.sub(" ", cleaned)
    return _CONTROL_RE.sub("", cleaned)


def _prefers_osc777(env: Mapping[str, str]) -> bool:
    term_program = env.get("TERM_PROGRAM", "").strip().lower()
    if term_program in _OSC777_TERM_PROGRAMS:
        return True
    if env.get("GHOSTTY_RESOURCES_DIR") or env.get("WEZTERM_EXECUTABLE") or env.get("REX_BLOCK"):
        return True
    term = env.get("TERM", "").strip().lower()
    return term.startswith(_OSC777_TERM_PREFIXES)
