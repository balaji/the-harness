from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.timer import Timer

EXIT_CONFIRM_WINDOW_SECONDS = 1.5
EXIT_HINT_MESSAGE = "Press Ctrl+C again to exit"


class ExitConfirmGuard:
    """Tracks double-Ctrl+C confirmation state and its hint timer."""

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        set_timer: Callable[[float, Callable[[], None]], Timer],
        show_hint: Callable[[str], None],
        clear_hint: Callable[[], None],
    ) -> None:
        self._clock = clock
        self._set_timer = set_timer
        self._show_hint = show_hint
        self._clear_hint = clear_hint
        self._last_ctrl_c_at: float | None = None
        self._hint_timer: Timer | None = None

    def register_ctrl_c(self) -> bool:
        """Return ``True`` when Ctrl+C falls inside the confirmation window."""
        now = self._clock()
        if (
            self._last_ctrl_c_at is not None
            and (now - self._last_ctrl_c_at) <= EXIT_CONFIRM_WINDOW_SECONDS
        ):
            self.reset()
            return True
        self._last_ctrl_c_at = now
        self.stop_timer()
        self._show_hint(EXIT_HINT_MESSAGE)
        self._hint_timer = self._set_timer(EXIT_CONFIRM_WINDOW_SECONDS, self.reset)
        return False

    def reset(self) -> None:
        """Disarm the exit confirmation window and clear any displayed hint."""
        self._last_ctrl_c_at = None
        self.stop_timer()
        self._clear_hint()

    def stop_timer(self) -> None:
        """Stop the pending hint-clear timer if one is active."""
        if self._hint_timer is None:
            return
        self._hint_timer.stop()
        self._hint_timer = None
