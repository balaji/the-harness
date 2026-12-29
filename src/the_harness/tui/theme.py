from __future__ import annotations

import os
import re
import select
import sys
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal

from textual.theme import Theme

try:
    import termios
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from textual.app import App

TerminalThemeMode = Literal["dark", "light"]

DARK_THEME_NAME = "harness-dark"
LIGHT_THEME_NAME = "harness-light"

_THEME_ENV_VAR = "THE_HARNESS_THEME"
_COLORFGBG_ENV_VAR = "COLORFGBG"
_OSC11_QUERY = b"\x1b]11;?\x07"
_OSC11_RE = re.compile(r"\x1b\]11;rgb:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})")
_OSC11_TIMEOUT_SECONDS = 0.08
_OSC11_MAX_BYTES = 128
_LIGHT_LUMINANCE_THRESHOLD = 0.5
_DARK_ANSI_BG_INDICES: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5, 6, 8})
_LIGHT_ANSI_BG_INDICES: frozenset[int] = frozenset({7, 9, 10, 11, 12, 13, 14, 15})

HARNESS_DARK_THEME = Theme(
    name=DARK_THEME_NAME,
    primary="#58A6FF",
    secondary="#56D4DD",
    warning="#D29922",
    error="#F85149",
    success="#3FB950",
    accent="#79C0FF",
    foreground="ansi_default",
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    boost="ansi_default",
    dark=True,
    ansi=True,
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "text": "ansi_default",
        "text-muted": "#8B949E",
        "text-disabled": "#6E7681",
        "scrollbar": "#484F58",
        "scrollbar-hover": "#6E7681",
        "scrollbar-active": "#58A6FF",
        "border": "#58A6FF",
        "border-blurred": "#484F58",
        "block-cursor-foreground": "#58A6FF",
        "block-cursor-background": "transparent",
        "block-cursor-text-style": "bold reverse",
        "block-cursor-blurred-foreground": "#58A6FF",
        "block-cursor-blurred-background": "transparent",
        "block-cursor-blurred-text-style": "bold reverse",
        "input-cursor-foreground": "ansi_default",
        "input-cursor-background": "ansi_default",
        "input-cursor-text-style": "reverse",
        "markdown-h1-color": "#79C0FF",
        "markdown-h2-color": "#58A6FF",
        "markdown-h3-color": "#56D4DD",
        "markdown-h4-color": "#D2A8FF",
        "markdown-h5-color": "#56D4DD",
        "markdown-h6-color": "#8B949E",
    },
)

HARNESS_LIGHT_THEME = Theme(
    name=LIGHT_THEME_NAME,
    primary="#0969DA",
    secondary="#0B7285",
    warning="#9A6700",
    error="#CF222E",
    success="#1A7F37",
    accent="#0550AE",
    foreground="ansi_default",
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    boost="ansi_default",
    dark=False,
    ansi=True,
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "text": "ansi_default",
        "text-muted": "#57606A",
        "text-disabled": "#6E7781",
        "scrollbar": "#8C959F",
        "scrollbar-hover": "#57606A",
        "scrollbar-active": "#0969DA",
        "border": "#0969DA",
        "border-blurred": "#8C959F",
        "block-cursor-foreground": "#0969DA",
        "block-cursor-background": "transparent",
        "block-cursor-text-style": "bold reverse",
        "block-cursor-blurred-foreground": "#0969DA",
        "block-cursor-blurred-background": "transparent",
        "block-cursor-blurred-text-style": "bold reverse",
        "input-cursor-foreground": "ansi_default",
        "input-cursor-background": "ansi_default",
        "input-cursor-text-style": "reverse",
        "markdown-h1-color": "#0550AE",
        "markdown-h2-color": "#0969DA",
        "markdown-h3-color": "#0B7285",
        "markdown-h4-color": "#8250DF",
        "markdown-h5-color": "#0B7285",
        "markdown-h6-color": "#57606A",
    },
)


def parse_osc11_response(raw: str) -> TerminalThemeMode | None:
    """Parse an OSC 11 ``rgb:R/G/B`` response into ``'light'`` or ``'dark'``."""
    match = _OSC11_RE.search(raw)
    if match is None:
        return None
    channels = [_normalize_hex_channel(group) for group in match.groups()]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return "light" if luminance >= _LIGHT_LUMINANCE_THRESHOLD else "dark"


def parse_colorfgbg(raw: str) -> TerminalThemeMode | None:
    """Parse a ``COLORFGBG`` env value (e.g. ``'0;15'``) into ``'light'`` or ``'dark'``."""
    parts = [part.strip() for part in raw.split(";") if part.strip()]
    if not parts:
        return None
    try:
        bg_index = int(parts[-1])
    except ValueError:
        return None
    if bg_index in _DARK_ANSI_BG_INDICES:
        return "dark"
    if bg_index in _LIGHT_ANSI_BG_INDICES:
        return "light"
    return None


def detect_terminal_theme(
    *,
    env: Mapping[str, str] | None = None,
    query_osc11: Callable[[], str | None] | None = None,
) -> TerminalThemeMode:
    """Detect terminal theme via env override, OSC 11 query, ``COLORFGBG``, or dark fallback."""
    resolved_env = os.environ if env is None else env
    override = resolved_env.get(_THEME_ENV_VAR, "").strip().lower()
    if override in {"light", "dark"}:
        return override  # type: ignore[return-value]

    osc_reader = _query_osc11_background if query_osc11 is None else query_osc11
    osc_response = osc_reader()
    if osc_response:
        detected = parse_osc11_response(osc_response)
        if detected is not None:
            return detected

    colorfgbg = resolved_env.get(_COLORFGBG_ENV_VAR, "")
    if colorfgbg:
        detected = parse_colorfgbg(colorfgbg)
        if detected is not None:
            return detected

    return "dark"


def apply_terminal_theme(
    app: App[Any],
    *,
    theme_mode: TerminalThemeMode | None = None,
    theme_detector: Callable[[], TerminalThemeMode] = detect_terminal_theme,
) -> str:
    """Register harness text-only themes on ``app`` and activate light or dark mode."""
    app.register_theme(HARNESS_DARK_THEME)
    app.register_theme(HARNESS_LIGHT_THEME)
    mode = theme_detector() if theme_mode is None else theme_mode
    theme_name = LIGHT_THEME_NAME if mode == "light" else DARK_THEME_NAME
    app.theme = theme_name
    return theme_name


def _normalize_hex_channel(raw_hex: str) -> float:
    scale = (16 ** len(raw_hex)) - 1
    return int(raw_hex, 16) / scale


def _query_osc11_background(timeout_seconds: float = _OSC11_TIMEOUT_SECONDS) -> str | None:
    if termios is None or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    try:
        stdin_fd = sys.stdin.fileno()
        stdout_fd = sys.stdout.fileno()
        saved = termios.tcgetattr(stdin_fd)
    except OSError, ValueError, termios.error:
        return None

    try:
        _configure_noncanonical(stdin_fd, saved)
        os.write(stdout_fd, _OSC11_QUERY)
        raw = _read_osc11_reply(stdin_fd, timeout_seconds)
        return raw.decode("ascii", errors="ignore") or None
    except OSError, ValueError, termios.error:
        return None
    finally:
        with suppress(OSError, termios.error):
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, saved)


def _configure_noncanonical(stdin_fd: int, saved: list[Any]) -> None:
    assert termios is not None
    attrs = [item[:] if isinstance(item, list) else item for item in saved]
    attrs[3] &= ~(termios.ECHO | termios.ICANON)
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(stdin_fd, termios.TCSADRAIN, attrs)


def _read_osc11_reply(stdin_fd: int, timeout_seconds: float) -> bytes:
    deadline = time.monotonic() + timeout_seconds
    buf = bytearray()
    while len(buf) < _OSC11_MAX_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready, _, _ = select.select([stdin_fd], [], [], remaining)
        if not ready:
            break
        chunk = os.read(stdin_fd, _OSC11_MAX_BYTES - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
        if b"\x07" in buf or b"\x1b\\" in buf:
            break
    return bytes(buf)
