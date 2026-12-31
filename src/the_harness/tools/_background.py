from __future__ import annotations

import asyncio
import codecs
import logging
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from the_harness.utils.redaction import redact_secrets
from the_harness.utils.shell import (
    READ_CHUNK_SIZE,
    close_process_transport,
    is_process_group_alive,
    terminate_process_group,
    terminate_process_groups_sync,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

BackgroundTaskStatus = Literal["running", "completed", "failed", "killed", "timed_out"]

DEFAULT_MAX_BUFFER_CHARS = 256_000
DEFAULT_MAX_TASKS = 32
DEFAULT_MAX_ACTIVE_TASKS = 16
DEFAULT_LOG_LIMIT_CHARS = 16_000
DEFAULT_KILL_GRACE_SECONDS = 2.0
_EVICT_LINE_LOOKAHEAD = 256

logger = logging.getLogger(__name__)


class BackgroundTaskError(Exception):
    """Raised when a background task cannot be started, found, or read."""


@dataclass(frozen=True)
class BackgroundTaskInfo:
    """Immutable status snapshot for a background shell task."""

    task_id: str
    command: str
    cwd: Path
    pid: int | None
    status: BackgroundTaskStatus
    returncode: int | None
    elapsed_seconds: float
    total_chars: int
    base_offset: int
    read_cursor: int


@dataclass(frozen=True)
class BackgroundLogSlice:
    """Bounded, redacted slice of a background task's combined output buffer."""

    info: BackgroundTaskInfo
    output: str
    start_offset: int
    next_offset: int
    dropped_chars: int
    has_more: bool


@dataclass
class _TaskRecord:
    task_id: str
    command: str
    cwd: Path
    proc: asyncio.subprocess.Process
    max_buffer_chars: int
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    status: BackgroundTaskStatus = "running"
    returncode: int | None = None
    settled_buffer: str = ""
    pending_line: str = ""
    base_offset: int = 0
    read_cursor: int = 0
    io_tasks: list[asyncio.Task[None]] = field(default_factory=list)
    monitor_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    stopping: bool = False

    def append(self, text: str, secrets: tuple[str, ...]) -> None:
        if not text:
            return
        self.pending_line += text
        if "\n" in self.pending_line:
            completed, tail = self.pending_line.rsplit("\n", 1)
            self.settled_buffer += redact_secrets(f"{completed}\n", secrets)
            self.pending_line = tail
        elif len(self.pending_line) > self.max_buffer_chars:
            redacted = redact_secrets(self.pending_line, secrets)
            if len(redacted) > self.max_buffer_chars:
                overflow = len(redacted) - self.max_buffer_chars
                self.settled_buffer += redacted[:overflow]
                self.pending_line = redacted[overflow:]
            else:
                self.pending_line = redacted
        self._evict_if_needed()

    def flush_pending(self, secrets: tuple[str, ...]) -> None:
        if self.pending_line:
            self.settled_buffer += redact_secrets(self.pending_line, secrets)
            self.pending_line = ""
            self._evict_if_needed()

    def total_chars(self, secrets: tuple[str, ...] = ()) -> int:
        return (
            self.base_offset
            + len(self.settled_buffer)
            + len(redact_secrets(self.pending_line, secrets))
        )

    def elapsed_seconds(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)

    def snapshot(self, secrets: tuple[str, ...]) -> BackgroundTaskInfo:
        return BackgroundTaskInfo(
            task_id=self.task_id,
            command=redact_secrets(self.command, secrets),
            cwd=self.cwd,
            pid=self.proc.pid,
            status=self.status,
            returncode=self.returncode,
            elapsed_seconds=self.elapsed_seconds(),
            total_chars=self.total_chars(secrets),
            base_offset=self.base_offset,
            read_cursor=self.read_cursor,
        )

    def _evict_if_needed(self) -> None:
        total_len = len(self.settled_buffer) + len(self.pending_line)
        if total_len <= self.max_buffer_chars:
            return
        overflow = total_len - self.max_buffer_chars
        if overflow <= len(self.settled_buffer):
            cut = self._line_aligned_cut(overflow)
            self.settled_buffer = self.settled_buffer[cut:]
            self.base_offset += cut
            return
        dropped = len(self.settled_buffer)
        self.settled_buffer = ""
        remaining = overflow - dropped
        self.pending_line = self.pending_line[remaining:]
        self.base_offset += dropped + remaining

    def _line_aligned_cut(self, overflow: int) -> int:
        search_end = min(len(self.settled_buffer), overflow + _EVICT_LINE_LOOKAHEAD)
        newline_idx = self.settled_buffer.find("\n", overflow, search_end)
        if newline_idx != -1:
            return newline_idx + 1
        return overflow


class BackgroundTaskManager:
    """Tracks background shell processes, bounded log buffers, and cleanup."""

    def __init__(
        self,
        *,
        get_secrets: Callable[[], Iterable[str]] = tuple,
        max_buffer_chars: int = DEFAULT_MAX_BUFFER_CHARS,
        max_tasks: int = DEFAULT_MAX_TASKS,
        max_active_tasks: int = DEFAULT_MAX_ACTIVE_TASKS,
        kill_grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
    ) -> None:
        self._get_secrets = get_secrets
        self._max_buffer_chars = max_buffer_chars
        self._max_tasks = max_tasks
        self._max_active_tasks = max_active_tasks
        self._kill_grace_seconds = kill_grace_seconds
        self._tasks: dict[str, _TaskRecord] = {}
        self._next_id = 1

    async def start(
        self,
        command: str,
        cwd: Path,
        *,
        timeout_seconds: float | None = None,
        argv: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> BackgroundTaskInfo:
        """Spawn ``command`` (or ``argv``) in a new process group and begin capturing output."""
        self._refresh_statuses()
        self._enforce_limits()
        proc_env = dict(env) if env is not None else None
        try:
            if argv is not None:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(cwd),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=proc_env,
                    start_new_session=True,
                )
            else:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(cwd),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=proc_env,
                    start_new_session=True,
                )
        except (OSError, ValueError) as exc:
            raise BackgroundTaskError(f"Failed to start background task: {exc}") from exc

        task_id = f"bg-{self._next_id}"
        self._next_id += 1
        record = _TaskRecord(
            task_id=task_id,
            command=command,
            cwd=cwd,
            proc=proc,
            max_buffer_chars=self._max_buffer_chars,
        )
        record.io_tasks = [asyncio.create_task(self._read_stream(record, proc.stdout))]
        record.monitor_task = asyncio.create_task(self._monitor(record, timeout_seconds))
        self._tasks[task_id] = record
        logger.info("Started background task %s (pid=%s)", task_id, proc.pid)
        return record.snapshot(self._secrets())

    def list_tasks(self) -> list[BackgroundTaskInfo]:
        """Return snapshots for all tracked background tasks in creation order."""
        self._refresh_statuses()
        secrets = self._secrets()
        return [record.snapshot(secrets) for record in self._tasks.values()]

    def read_output(
        self,
        task_id: str,
        *,
        offset: int | None = None,
        limit: int = DEFAULT_LOG_LIMIT_CHARS,
    ) -> BackgroundLogSlice:
        """Read a bounded, redacted slice from ``task_id``'s output buffer."""
        record = self._require_task(task_id)
        self._refresh_status(record)
        secrets = self._secrets()
        pending_redacted = redact_secrets(record.pending_line, secrets)
        combined = record.settled_buffer + pending_redacted
        total = record.base_offset + len(combined)

        requested = record.read_cursor if offset is None else max(0, offset)
        dropped = max(0, record.base_offset - requested)
        start_abs = min(max(requested, record.base_offset), total)
        end_abs = min(start_abs + max(1, limit), total)

        rel_start = start_abs - record.base_offset
        rel_end = end_abs - record.base_offset
        output = combined[rel_start:rel_end]
        if offset is None:
            record.read_cursor = end_abs
        has_more = end_abs < total
        return BackgroundLogSlice(
            info=record.snapshot(secrets),
            output=output,
            start_offset=start_abs,
            next_offset=end_abs,
            dropped_chars=dropped,
            has_more=has_more,
        )

    async def stop(self, task_id: str) -> tuple[BackgroundTaskInfo, bool]:
        """Terminate ``task_id``'s process group; return ``(info, was_running)``."""
        record = self._require_task(task_id)
        self._refresh_status(record)
        if record.stop_task is not None:
            if not record.stop_task.done():
                await asyncio.shield(record.stop_task)
            return record.snapshot(self._secrets()), False
        if record.status != "running":
            return record.snapshot(self._secrets()), False
        await self._terminate_record(record, status="killed")
        return record.snapshot(self._secrets()), True

    async def aclose(self) -> None:
        """Asynchronously terminate all surviving background task process groups."""
        targets = [record for record in self._tasks.values() if _needs_cleanup(record)]
        if not targets:
            return
        logger.info("Terminating %d surviving background task(s)", len(targets))
        await asyncio.gather(
            *(self._terminate_record(record, status="killed") for record in targets),
            return_exceptions=True,
        )

    def close(self) -> None:
        """Synchronously terminate surviving process groups as a shutdown backstop."""
        self._refresh_statuses()
        targets = [record for record in self._tasks.values() if _needs_cleanup(record)]
        if not targets:
            return
        pids = [record.proc.pid for record in targets if record.proc.pid is not None]
        logger.info("Synchronously terminating %d surviving background task(s)", len(pids))
        reap = not _has_running_event_loop()
        terminate_process_groups_sync(
            pids,
            grace_seconds=min(self._kill_grace_seconds, 1.0) if reap else 0.0,
            reap=reap,
        )
        now = time.monotonic()
        secrets = self._secrets()
        for record in targets:
            record.stopping = False
            if record.status == "running":
                record.status = "killed"
            record.returncode = record.proc.returncode
            if record.ended_at is None:
                record.ended_at = now
            record.flush_pending(secrets)
            for task in (*record.io_tasks, record.monitor_task, record.stop_task):
                if task is not None and not task.done():
                    task.cancel()
            close_process_transport(record.proc)

    def _require_task(self, task_id: str) -> _TaskRecord:
        record = self._tasks.get(task_id)
        if record is None:
            raise BackgroundTaskError(f"Unknown background task ID: '{task_id}'")
        return record

    def _secrets(self) -> tuple[str, ...]:
        return tuple(self._get_secrets())

    def _enforce_limits(self) -> None:
        active = sum(1 for record in self._tasks.values() if record.status == "running")
        if active >= self._max_active_tasks:
            raise BackgroundTaskError(
                f"Maximum active background tasks reached ({self._max_active_tasks}). "
                "Stop a running task before starting another."
            )
        while len(self._tasks) >= self._max_tasks:
            evict_id = next(
                (tid for tid, rec in self._tasks.items() if rec.status != "running"),
                None,
            )
            if evict_id is None:
                break
            del self._tasks[evict_id]

    def _refresh_statuses(self) -> None:
        for record in self._tasks.values():
            self._refresh_status(record)

    def _refresh_status(self, record: _TaskRecord) -> None:
        if record.status != "running" or record.stopping:
            return
        if not all(task.done() for task in record.io_tasks):
            return
        returncode = record.proc.returncode
        if returncode is not None:
            self._finalize_record(record, status="completed" if returncode == 0 else "failed")

    def _finalize_record(self, record: _TaskRecord, *, status: BackgroundTaskStatus) -> None:
        record.status = status
        record.returncode = record.proc.returncode
        record.ended_at = time.monotonic()
        record.flush_pending(self._secrets())

    async def _read_stream(
        self,
        record: _TaskRecord,
        reader: asyncio.StreamReader | None,
    ) -> None:
        if reader is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            data = await reader.read(READ_CHUNK_SIZE)
            if not data:
                tail = decoder.decode(b"", final=True)
                if tail:
                    record.append(tail, self._secrets())
                break
            text = decoder.decode(data, final=False)
            if text:
                record.append(text, self._secrets())

    async def _monitor(self, record: _TaskRecord, timeout_seconds: float | None) -> None:
        try:
            if timeout_seconds is not None:
                async with asyncio.timeout(timeout_seconds):
                    await asyncio.gather(*record.io_tasks, record.proc.wait())
            else:
                await asyncio.gather(*record.io_tasks, record.proc.wait())
        except TimeoutError:
            if record.stop_task is None and record.status == "running":
                await self._terminate_record(record, status="timed_out")
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background task %s monitor error: %s", record.task_id, exc)
            if not record.stopping and record.status == "running":
                self._finalize_record(record, status="failed")
            return
        finally:
            if not record.stopping and record.stop_task is None:
                close_process_transport(record.proc)

        if not record.stopping and record.status == "running":
            status: BackgroundTaskStatus = "completed" if record.proc.returncode == 0 else "failed"
            self._finalize_record(record, status=status)

    async def _terminate_record(
        self,
        record: _TaskRecord,
        *,
        status: BackgroundTaskStatus,
    ) -> None:
        if record.stop_task is not None:
            if not record.stop_task.done():
                await asyncio.shield(record.stop_task)
            return
        if record.status != "running":
            return
        record.stopping = True
        current = asyncio.current_task()
        monitor = record.monitor_task
        if monitor is not None and monitor is not current:
            monitor.cancel()

        async def _run_stop() -> None:
            terminated = False
            try:
                await terminate_process_group(
                    record.proc, *record.io_tasks, grace_seconds=self._kill_grace_seconds
                )
                terminated = True
                if monitor is not None and monitor is not current:
                    with suppress(asyncio.CancelledError, Exception):
                        await monitor
            finally:
                if (
                    terminated
                    or record.proc.pid is None
                    or not is_process_group_alive(record.proc.pid)
                ):
                    self._finalize_record(record, status=status)
                    record.stopping = False
                    logger.info("Stopped background task %s (status=%s)", record.task_id, status)

        record.stop_task = asyncio.create_task(_run_stop())
        await asyncio.shield(record.stop_task)


def _needs_cleanup(record: _TaskRecord) -> bool:
    return (
        record.status == "running"
        or record.stopping
        or (record.stop_task is not None and not record.stop_task.done())
    )


def _has_running_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
