from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.config import ConfigError
from the_harness.runtime import (
    NOTHING_TO_COMPACT,
    CompactionComplete,
    CompactionError,
    CompactionFailed,
    CompactionStart,
)
from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from collections.abc import Callable

    from the_harness.harness import Harness
    from the_harness.session import Session
    from the_harness.tui.status import StatusBar
    from the_harness.tui.widgets import TranscriptView

COMPACTED_HISTORY_NOTICE = (
    "Earlier conversation was compacted into a summary; "
    "the full transcript is preserved in session history."
)


def format_compaction_start(event: CompactionStart, *, focus: str | None = None) -> str:
    """Format the progress notice shown while compaction runs."""
    if event.trigger == "auto":
        detail = f"~{event.tokens_before:,} tokens"
        if event.context_window:
            percent = event.tokens_before / event.context_window * 100
            detail += f", {percent:.0f}% of {event.context_window:,} context window"
        return f"Context nearly full ({detail}); auto-compacting conversation…"
    suffix = f" (focus: {focus})" if focus else ""
    return f"Compacting conversation{suffix}…"


def format_compaction_complete(event: CompactionComplete) -> str:
    """Format the notice shown after the active message window was compacted."""
    label = "Auto-compacted" if event.trigger == "auto" else "Compacted"
    return (
        f"{label} conversation: {event.summarized_messages} message(s) summarized; "
        f"context ~{event.tokens_before:,} → ~{event.tokens_after:,} tokens. "
        "Full transcript preserved in session history."
    )


def format_compaction_failed(event: CompactionFailed) -> tuple[str, str]:
    """Return ``(notice_text, css_class)`` for a non-fatal compaction failure."""
    if event.message == NOTHING_TO_COMPACT:
        return (NOTHING_TO_COMPACT, "notice-info")
    return (
        f"[warning] Compaction failed: {event.message} Conversation left unchanged.",
        "notice-warning",
    )


async def run_manual_compaction(  # noqa: PLR0913
    harness: Harness,
    session: Session,
    focus: str | None,
    *,
    transcript: TranscriptView,
    status_bar: StatusBar,
    is_mounted: Callable[[], bool] = lambda: True,
) -> None:
    """Run ``/compact [focus]``, mounting progress/result notices and refreshing ``ctx:``."""
    start = CompactionStart(0, "manual", 0, status_bar.snapshot.context_window)
    await _mount_notice(transcript, format_compaction_start(start, focus=focus), "notice-info")
    try:
        result = await harness.compact_session(session, focus=focus)
    except (CompactionError, ConfigError) as exc:
        if not is_mounted():
            return
        text, css_class = format_compaction_failed(CompactionFailed(0, "manual", str(exc)))
        await _mount_notice(transcript, text, css_class)
        return
    if not is_mounted():
        return
    complete = CompactionComplete(
        0, "manual", result.tokens_before, result.tokens_after, result.summarized_messages
    )
    await _mount_notice(transcript, format_compaction_complete(complete), "notice-info")
    status_bar.update_fields(
        context_tokens=result.tokens_after,
        estimated_cost=session.usage.estimated_cost,
    )


async def _mount_notice(transcript: TranscriptView, text: str, css_class: str) -> None:
    await transcript.mount(TranscriptNotice(text, classes=css_class))
    transcript.follow_if_enabled(force=True)
