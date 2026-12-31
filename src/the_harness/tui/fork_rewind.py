from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from the_harness.runtime import (
    RewindOutcome,
    UndoResult,
    list_user_turns,
    parse_turn_argument,
)
from the_harness.session import SessionStorageError
from the_harness.tui.notices import mount_notice
from the_harness.utils.files import display_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from the_harness.harness import Harness
    from the_harness.runtime import UserTurnEntry
    from the_harness.session import Session
    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.widgets import TranscriptView

NO_TURNS_TO_REWIND_NOTICE = "No user turns to rewind in this session."
_ROLLBACK_FLAG = "--rollback"


def parse_rewind_args(args: str) -> tuple[int | None, bool]:
    """Parse ``/rewind [turn] [--rollback]`` into ``(turn, rollback_files)``."""
    tokens = args.split()
    rollback_files = False
    turn_tokens: list[str] = []
    for token in tokens:
        if token == _ROLLBACK_FLAG:
            rollback_files = True
        else:
            turn_tokens.append(token)
    if len(turn_tokens) > 1:
        raise ValueError("Usage: /rewind [turn] [--rollback]")
    turn = parse_turn_argument(turn_tokens[0], command="rewind") if turn_tokens else None
    return turn, rollback_files


def format_fork_notice(
    original_id: str,
    forked_id: str,
    *,
    up_to_turn: int | None = None,
) -> str:
    """Return a concise transcript notice describing a completed session fork."""
    if up_to_turn is not None:
        return (
            f"Forked session {original_id[:8]} through turn {up_to_turn} "
            f"-> {forked_id[:8]} (active)."
        )
    return f"Forked session {original_id[:8]} -> {forked_id[:8]} (active)."


def format_rewind_notice(
    outcome: RewindOutcome,
    undo_result: UndoResult | None,
    workspace_root: Path,
) -> tuple[str, str]:
    """Return ``(message, css_class)`` describing a rewind operation."""
    if outcome.removed_turns == 0:
        header = f"Already at turn {outcome.target_turn}."
    else:
        noun = "turn" if outcome.removed_turns == 1 else "turns"
        header = f"Rewound to turn {outcome.target_turn} (removed {outcome.removed_turns} {noun})."
    lines = [header]
    css_class = "notice-info"
    if undo_result is not None:
        if undo_result.restored:
            paths = ", ".join(display_path(p, workspace_root) for p in undo_result.restored)
            lines.append(f"Restored: {paths}")
        if undo_result.deleted:
            paths = ", ".join(display_path(p, workspace_root) for p in undo_result.deleted)
            lines.append(f"Deleted: {paths}")
        if undo_result.errors:
            lines.append(f"[error] Failed to roll back: {'; '.join(undo_result.errors)}")
            css_class = "notice-error"
    return ("\n".join(lines), css_class)


async def run_fork_command(  # noqa: PLR0913
    harness: Harness,
    session: Session | None,
    args: str,
    *,
    transcript: TranscriptView,
    composer: PromptComposer,
    is_mounted: Callable[[], bool] = lambda: True,
) -> tuple[Session, int | None] | None:
    """Validate arguments and persist a forked copy of ``session``."""
    if session is None:
        await _report_and_refocus(transcript, composer, "No active session to fork.", "notice-info")
        return None
    try:
        up_to_turn = parse_turn_argument(args, command="fork")
        forked = await asyncio.to_thread(
            harness.fork_session,
            session,
            up_to_turn=up_to_turn,
        )
    except (ValueError, OSError, SessionStorageError) as exc:
        if is_mounted():
            await _report_and_refocus(transcript, composer, f"[error] {exc}", "notice-error")
        return None
    if not is_mounted():
        return None
    return forked, up_to_turn


def build_rewind_picker_data(
    harness: Harness,
    session: Session | None,
) -> tuple[tuple[UserTurnEntry, ...], dict[int, int]]:
    """Collect turn entries and after-turn checkpoint counts for ``RewindPicker``."""
    if session is None:
        return (), {}
    turns = list_user_turns(session.messages)
    checkpoints_map = {
        entry.number: harness.checkpoints_after_turn(entry.number) for entry in turns
    }
    return turns, checkpoints_map


async def run_rewind_to_turn(  # noqa: PLR0913
    harness: Harness,
    session: Session,
    turn: int,
    *,
    rollback_files: bool,
    transcript: TranscriptView,
    composer: PromptComposer,
    forget_created_files: Callable[[Iterable[Path]], None],
    refresh_git_branch: Callable[[], None],
    is_mounted: Callable[[], bool] = lambda: True,
) -> tuple[RewindOutcome, UndoResult | None] | None:
    """Execute a rewind through ``turn``, persist it, and optionally roll back files."""
    try:
        outcome, undo_result = await asyncio.to_thread(
            harness.rewind_session,
            session,
            to_turn=turn,
            rollback_files=rollback_files,
        )
    except (ValueError, OSError, SessionStorageError) as exc:
        if is_mounted():
            await _report_and_refocus(transcript, composer, f"[error] {exc}", "notice-error")
        return None
    if not is_mounted():
        return None
    if undo_result is not None and undo_result.deleted:
        forget_created_files(undo_result.deleted)
    if undo_result is not None and undo_result.changed_paths:
        refresh_git_branch()
    return outcome, undo_result


async def _report_and_refocus(
    transcript: TranscriptView,
    composer: PromptComposer,
    message: str,
    css_class: str,
) -> None:
    await mount_notice(transcript, message, css_class)
    composer.focus_input()
