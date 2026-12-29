from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from textual.css.query import NoMatches

from the_harness.tui.notices import mount_notice
from the_harness.utils.files import display_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from the_harness.harness import Harness
    from the_harness.runtime import UndoResult
    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.widgets import TranscriptView


def format_undo_notice(
    result: UndoResult | None,
    workspace_root: Path,
    remaining: int,
) -> tuple[str, str]:
    """Return ``(message, css_class)`` describing an ``UndoResult``."""
    if result is None:
        return ("Nothing to undo.", "notice-info")
    lines: list[str] = []
    if result.restored:
        paths = ", ".join(display_path(p, workspace_root) for p in result.restored)
        lines.append(f"Restored: {paths}")
    if result.deleted:
        paths = ", ".join(display_path(p, workspace_root) for p in result.deleted)
        lines.append(f"Deleted: {paths}")
    if result.errors:
        lines.append(f"[error] Failed to undo: {'; '.join(result.errors)}")
    if not lines:
        return ("Nothing changed.", "notice-info")
    suffix = f" ({remaining} checkpoint{'s' if remaining != 1 else ''} remaining)"
    lines[0] = f"Undid last turn{suffix}.\n{lines[0]}"
    notice_class = "notice-error" if result.errors else "notice-info"
    return ("\n".join(lines), notice_class)


async def run_undo_command(  # noqa: PLR0913
    harness: Harness,
    *,
    transcript: TranscriptView,
    composer: PromptComposer,
    forget_created_files: Callable[[Iterable[Path]], None],
    refresh_git_branch: Callable[[], None],
    is_mounted: Callable[[], bool] = lambda: True,
) -> None:
    """Run ``/undo``, restoring the last turn's checkpoint and reporting the rolled-back paths."""
    composer.set_busy(busy=True, label="Undoing last turn...")
    try:
        result = await asyncio.to_thread(harness.undo_last_turn)
        if not is_mounted():
            return
        if result is not None and result.deleted:
            forget_created_files(result.deleted)
        message, css_class = format_undo_notice(
            result,
            harness.workspace_root,
            harness.checkpoint_depth,
        )
        if result is None and harness.config.is_cli_backend:
            message = (
                "Nothing to undo (file checkpoints are not recorded for delegated CLI backends; "
                "use /diff or git to review changes)."
            )
        await mount_notice(transcript, message, css_class)
        refresh_git_branch()
    finally:
        if is_mounted():
            with suppress(NoMatches):
                composer.set_busy(busy=False)
                composer.focus_input()
