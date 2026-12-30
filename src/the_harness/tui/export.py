from __future__ import annotations

import asyncio
import os
import re
import shlex
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from textual.css.query import NoMatches

from the_harness.tui.export_format import (
    EXPORT_FORMAT_ID,
    EXPORT_SCHEMA_VERSION,
    build_export_payload,
    format_transcript_json,
    format_transcript_markdown,
)
from the_harness.tui.notices import mount_notice
from the_harness.utils.files import atomic_write_text, display_path, is_sensitive_path
from the_harness.utils.redaction import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from the_harness.config import Config
    from the_harness.harness import Harness
    from the_harness.session import Session
    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.event_controller import RecordedTurnError
    from the_harness.tui.widgets import TranscriptView

EXPORT_FILE_MODE = 0o600
ExportFormat = Literal["md", "json"]
VALID_EXPORT_FORMATS: frozenset[str] = frozenset({"md", "json"})

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_USAGE_HINT = "Usage: /export [md|json] [path]"

__all__ = [
    "EXPORT_FILE_MODE",
    "EXPORT_FORMAT_ID",
    "EXPORT_SCHEMA_VERSION",
    "VALID_EXPORT_FORMATS",
    "ExportError",
    "ExportFormat",
    "ExportRequest",
    "ExportResult",
    "build_export_payload",
    "default_export_path",
    "export_session_transcript",
    "format_transcript_json",
    "format_transcript_markdown",
    "parse_export_args",
    "resolve_export_path",
    "run_export_command",
]


class ExportError(ValueError):
    """Raised when transcript export arguments, destination path, or write fail."""


@dataclass(frozen=True)
class ExportRequest:
    """Parsed arguments for the ``/export`` slash command."""

    fmt: ExportFormat
    raw_path: str | None = None


@dataclass(frozen=True)
class ExportResult:
    """Outcome metadata returned after writing an exported transcript."""

    fmt: ExportFormat
    path: Path
    display_path: str
    bytes_written: int


def parse_export_args(raw_args: str) -> ExportRequest:
    """Parse ``/export [md|json] [path]`` arguments into an ``ExportRequest``."""
    try:
        tokens = shlex.split(raw_args)
    except ValueError as exc:
        raise ExportError(f"Invalid arguments: {exc}. {_USAGE_HINT}") from exc
    if not tokens:
        return ExportRequest(fmt="md", raw_path=None)
    if len(tokens) > 2:
        raise ExportError(f"Too many arguments. {_USAGE_HINT}")
    raw_fmt = tokens[0].lower()
    if raw_fmt not in VALID_EXPORT_FORMATS:
        raise ExportError(
            f"Unsupported export format '{tokens[0]}'. Expected 'md' or 'json'. {_USAGE_HINT}"
        )
    fmt: ExportFormat = "md" if raw_fmt == "md" else "json"
    if len(tokens) == 1:
        return ExportRequest(fmt=fmt, raw_path=None)
    if not tokens[1].strip():
        raise ExportError(f"Export path cannot be empty. {_USAGE_HINT}")
    return ExportRequest(fmt=fmt, raw_path=tokens[1])


def default_export_path(session_id: str, fmt: ExportFormat, workspace_root: Path) -> Path:
    """Return the default workspace-safe export filename for ``session_id``."""
    stem = _SAFE_STEM_RE.sub("_", session_id).lstrip("._-") or "session"
    return workspace_root.resolve() / f"{stem}.{fmt}"


def resolve_export_path(
    request: ExportRequest,
    *,
    session_id: str,
    workspace_root: Path,
    forbidden_dirs: Sequence[Path] = (),
) -> Path:
    """Resolve and validate the export destination without creating directories."""
    unexpanded = _build_unexpanded_target(request, session_id, workspace_root)
    if unexpanded.is_symlink():
        raise ExportError(f"Refusing to overwrite symlink: {request.raw_path or unexpanded.name}")
    target = unexpanded.resolve()
    shown = display_path(target, workspace_root)
    _validate_export_target(target, shown, forbidden_dirs)
    return target


def export_session_transcript(  # noqa: PLR0913
    request: ExportRequest,
    *,
    session: Session,
    config: Config,
    workspace_root: Path,
    secrets: Iterable[str] = (),
    turn_errors: Sequence[RecordedTurnError] = (),
    forbidden_dirs: Sequence[Path] = (),
) -> ExportResult:
    """Render and atomically write a redacted session transcript to disk."""
    secret_tuple = tuple(secrets)
    target = resolve_export_path(
        request,
        session_id=session.id,
        workspace_root=workspace_root,
        forbidden_dirs=forbidden_dirs,
    )
    shown = display_path(target, workspace_root)
    if request.fmt == "json":
        content = format_transcript_json(
            session, config, secrets=secret_tuple, turn_errors=turn_errors
        )
    else:
        content = format_transcript_markdown(
            session, config, secrets=secret_tuple, turn_errors=turn_errors
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, content, EXPORT_FILE_MODE)
    except OSError as exc:
        detail = redact_secrets(str(exc), secret_tuple)
        raise ExportError(f"Failed to write export to '{shown}': {detail}") from exc
    return ExportResult(
        fmt=request.fmt,
        path=target,
        display_path=shown,
        bytes_written=len(content.encode("utf-8")),
    )


async def run_export_command(  # noqa: PLR0913
    harness: Harness,
    raw_args: str,
    *,
    ensure_session: Callable[[], Awaitable[Session]],
    turn_errors: Sequence[RecordedTurnError],
    transcript: TranscriptView,
    composer: PromptComposer,
    is_mounted: Callable[[], bool] = lambda: True,
) -> None:
    """Run ``/export [md|json] [path]`` and report the result or error notice."""
    composer.set_busy(busy=True, label="Exporting transcript...")
    try:
        try:
            request = parse_export_args(raw_args)
            session = await ensure_session()
            if not is_mounted():
                return
            result = await asyncio.to_thread(
                export_session_transcript,
                request,
                session=session,
                config=harness.config,
                workspace_root=harness.workspace_root,
                secrets=harness.known_secrets(),
                turn_errors=tuple(turn_errors),
                forbidden_dirs=(harness.session_store.base_dir,),
            )
        except ExportError as exc:
            if is_mounted():
                await mount_notice(transcript, f"[error] {exc}", "notice-error")
            return
        if is_mounted():
            await mount_notice(
                transcript,
                f"Exported {result.fmt.upper()} transcript to {result.display_path}",
                "notice-info",
            )
    finally:
        if is_mounted():
            with suppress(NoMatches):
                composer.set_busy(busy=False)
                composer.focus_input()


def _build_unexpanded_target(
    request: ExportRequest,
    session_id: str,
    workspace_root: Path,
) -> Path:
    if request.raw_path is None:
        return default_export_path(session_id, request.fmt, workspace_root)
    if request.raw_path.endswith(("/", os.sep)):
        raise ExportError(f"Cannot export to directory '{request.raw_path}': provide a file path.")
    expanded = Path(request.raw_path).expanduser()
    return expanded if expanded.is_absolute() else workspace_root / expanded


def _validate_export_target(
    target: Path,
    shown: str,
    forbidden_dirs: Sequence[Path],
) -> None:
    if is_sensitive_path(target):
        raise ExportError(f"Refusing to write export to sensitive path: {shown}")
    if ".git" in target.parts:
        raise ExportError(f"Refusing to write export inside .git directory: {shown}")
    for forbidden in forbidden_dirs:
        if target.is_relative_to(forbidden.resolve()):
            raise ExportError(
                f"Refusing to write export inside internal storage directory: {shown}"
            )
    if target.exists() and target.is_dir():
        raise ExportError(f"Cannot export to directory '{shown}': provide a file path.")
    if target.exists():
        raise ExportError(
            f"Refusing to overwrite existing file '{shown}'. "
            "Choose a different path or remove the existing file."
        )
