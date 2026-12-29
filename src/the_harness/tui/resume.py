from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from the_harness.session import SessionStorageError
from the_harness.tui.notices import mount_notice

if TYPE_CHECKING:
    from collections.abc import Callable

    from the_harness.harness import Harness
    from the_harness.session import Session, SessionSummary
    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.widgets import TranscriptView

NO_SAVED_SESSIONS_NOTICE = "No saved sessions found for this workspace."


async def list_saved_sessions(
    harness: Harness,
    *,
    transcript: TranscriptView,
    composer: PromptComposer,
    is_mounted: Callable[[], bool] = lambda: True,
) -> tuple[SessionSummary, ...]:
    """Return saved summaries, reporting load failures or an empty store in the transcript."""
    try:
        summaries = await asyncio.to_thread(
            harness.session_store.list_sessions,
            harness.workspace_root,
        )
    except (OSError, SessionStorageError) as exc:
        if not is_mounted():
            return ()
        await _report_and_refocus(
            transcript,
            composer,
            f"[error] Failed to list saved sessions: {exc}",
            "notice-error",
        )
        return ()
    if not is_mounted():
        return ()
    if not summaries:
        await _report_and_refocus(
            transcript,
            composer,
            NO_SAVED_SESSIONS_NOTICE,
            "notice-info",
        )
        return ()
    return tuple(summaries)


async def load_picked_session(
    harness: Harness,
    session_id: str,
    *,
    transcript: TranscriptView,
    composer: PromptComposer,
    is_mounted: Callable[[], bool] = lambda: True,
) -> Session | None:
    """Load a session chosen in the picker, reporting failure in the transcript."""
    try:
        return await asyncio.to_thread(
            harness.session_store.load_session,
            harness.workspace_root,
            session_id,
        )
    except (OSError, SessionStorageError) as exc:
        if not is_mounted():
            return None
        await _report_and_refocus(
            transcript,
            composer,
            f"[error] Failed to load session '{session_id}': {exc}",
            "notice-error",
        )
        return None


async def _report_and_refocus(
    transcript: TranscriptView,
    composer: PromptComposer,
    message: str,
    css_class: str,
) -> None:
    await mount_notice(transcript, message, css_class)
    composer.focus_input()
