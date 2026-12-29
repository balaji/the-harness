from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from the_harness.tui.widgets import TranscriptView


async def mount_notice(
    transcript: TranscriptView,
    message: str,
    css_class: str,
    *,
    force: bool = True,
) -> None:
    """Mount a ``TranscriptNotice`` and scroll it into view.

    ``force`` restores auto-follow before scrolling; pass ``False`` to leave a transcript the
    user scrolled away from parked where it is.
    """
    await transcript.mount(TranscriptNotice(message, classes=css_class))
    transcript.follow_if_enabled(force=force)
