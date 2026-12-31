from __future__ import annotations

import asyncio
import codecs
import inspect
import os
import signal
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

DEFAULT_SHELL_TIMEOUT = 60
READ_CHUNK_SIZE = 4096
KILL_WAIT_SECONDS = 5.0
SYNC_KILL_POLL_SECONDS = 0.05

type ShellStreamName = Literal["stdout", "stderr"]
type ShellOutputCallback = Callable[[ShellStreamName, str], Awaitable[None] | None]


@dataclass(frozen=True)
class ShellExecutionResult:
    """Captured result from executing a shell command in a new process group."""

    stdout: str
    stderr: str
    returncode: int | None
    error: str | None = None
    timed_out: bool = False


async def run_shell_process(  # noqa: PLR0913
    command: str,
    cwd: Path,
    timeout_seconds: float = DEFAULT_SHELL_TIMEOUT,
    on_output: ShellOutputCallback | None = None,
    *,
    stdin_data: str | bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> ShellExecutionResult:
    """Run ``command`` asynchronously with output streaming and process-group cleanup."""
    stdin_mode = asyncio.subprocess.PIPE if stdin_data is not None else None
    proc_env = dict(env) if env is not None else None
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdin=stdin_mode,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return ShellExecutionResult(stdout="", stderr="", returncode=None, error=str(exc))
    return await _capture_process(proc, timeout_seconds, on_output, stdin_data=stdin_data)


async def run_exec_process(  # noqa: PLR0913
    argv: Sequence[str],
    cwd: Path,
    timeout_seconds: float = DEFAULT_SHELL_TIMEOUT,
    on_output: ShellOutputCallback | None = None,
    *,
    stdin_data: str | bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> ShellExecutionResult:
    """Run ``argv`` directly without a shell, with output streaming and process-group cleanup."""
    stdin_mode = asyncio.subprocess.PIPE if stdin_data is not None else None
    proc_env = dict(env) if env is not None else None
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdin=stdin_mode,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return ShellExecutionResult(stdout="", stderr="", returncode=None, error=str(exc))
    return await _capture_process(proc, timeout_seconds, on_output, stdin_data=stdin_data)


async def _capture_process(
    proc: asyncio.subprocess.Process,
    timeout_seconds: float,
    on_output: ShellOutputCallback | None,
    *,
    stdin_data: str | bytes | None = None,
) -> ShellExecutionResult:
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    io_tasks: list[asyncio.Task[None]] = [
        asyncio.create_task(_read_stream(proc.stdout, "stdout", stdout_chunks, on_output)),
        asyncio.create_task(_read_stream(proc.stderr, "stderr", stderr_chunks, on_output)),
    ]
    if stdin_data is not None:
        payload = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
        io_tasks.append(asyncio.create_task(_write_stdin(proc.stdin, payload)))

    error, timed_out = await _await_process(proc, io_tasks, timeout_seconds)
    return ShellExecutionResult(
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
        returncode=proc.returncode,
        error=error,
        timed_out=timed_out,
    )


def combine_shell_streams(stdout: str, stderr: str) -> str:
    """Join ``stdout`` and ``stderr`` with a single newline separator when both are non-empty."""
    if stdout and stderr:
        separator = "" if stdout.endswith("\n") else "\n"
        return f"{stdout}{separator}{stderr}"
    return stdout or stderr


async def terminate_process_group(
    proc: asyncio.subprocess.Process,
    *io_tasks: asyncio.Task[None],
    grace_seconds: float = 0.0,
) -> None:
    """Terminate ``proc``'s process group, optionally escalating ``SIGTERM`` to ``SIGKILL``."""
    pid = proc.pid
    if pid is not None and (proc.returncode is None or is_process_group_alive(pid)):
        if grace_seconds > 0:
            _signal_process_group(proc, signal.SIGTERM)
            await _wait_for_group_exit(proc, pid, grace_seconds)
        if proc.returncode is None or is_process_group_alive(pid):
            _signal_process_group(proc, signal.SIGKILL)

    for task in io_tasks:
        task.cancel()

    try:
        await asyncio.shield(
            asyncio.wait_for(
                asyncio.gather(*io_tasks, proc.wait(), return_exceptions=True),
                timeout=KILL_WAIT_SECONDS,
            )
        )
        if pid is not None:
            await asyncio.shield(_wait_for_group_exit(proc, pid, KILL_WAIT_SECONDS))
    except TimeoutError, asyncio.CancelledError:
        pass
    finally:
        _close_process_transport(proc)


def terminate_process_groups_sync(
    pids: list[int],
    *,
    grace_seconds: float = 1.0,
    reap: bool = False,
) -> None:
    """Synchronously send ``SIGTERM`` then ``SIGKILL`` to each live process group ID."""
    live = [pid for pid in pids if is_process_group_alive(pid)]
    if not live:
        return
    for pid in live:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGTERM)

    deadline = time.monotonic() + max(0.0, grace_seconds)
    while live and time.monotonic() < deadline:
        time.sleep(SYNC_KILL_POLL_SECONDS)
        if reap:
            _reap_pids_nonblocking(live)
        live = [pid for pid in live if is_process_group_alive(pid)]

    for pid in live:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)

    if reap and live:
        reap_deadline = time.monotonic() + 0.5
        remaining = list(live)
        while remaining and time.monotonic() < reap_deadline:
            _reap_pids_nonblocking(remaining)
            remaining = [pid for pid in remaining if is_process_group_alive(pid)]
            if remaining:
                time.sleep(SYNC_KILL_POLL_SECONDS)


def close_process_transport(proc: asyncio.subprocess.Process) -> None:
    """Close an asyncio subprocess transport if present."""
    _close_process_transport(proc)


def is_process_group_alive(pid: int) -> bool:
    """Return ``True`` when the process group for ``pid`` still has a live member."""
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


async def _await_process(
    proc: asyncio.subprocess.Process,
    io_tasks: list[asyncio.Task[None]],
    timeout_seconds: float,
) -> tuple[str | None, bool]:
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.gather(*io_tasks, proc.wait())
    except TimeoutError:
        await terminate_process_group(proc, *io_tasks)
        return (f"command timed out after {timeout_seconds}s", True)
    except asyncio.CancelledError:
        await terminate_process_group(proc, *io_tasks)
        raise
    except OSError as exc:
        await terminate_process_group(proc, *io_tasks)
        return (str(exc), False)
    except BaseException:
        await terminate_process_group(proc, *io_tasks)
        raise
    return (None, False)


async def _write_stdin(writer: asyncio.StreamWriter | None, payload: bytes) -> None:
    if writer is None:
        return
    try:
        writer.write(payload)
        await writer.drain()
    except BrokenPipeError, ConnectionResetError, OSError:
        pass
    finally:
        writer.close()
        with suppress(BrokenPipeError, ConnectionResetError, OSError):
            await writer.wait_closed()


async def _read_stream(
    reader: asyncio.StreamReader | None,
    stream_name: ShellStreamName,
    chunks: list[str],
    on_output: ShellOutputCallback | None,
) -> None:
    if reader is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        data = await reader.read(READ_CHUNK_SIZE)
        if not data:
            tail = decoder.decode(b"", final=True)
            if tail:
                chunks.append(tail)
                await _emit_output(on_output, stream_name, tail)
            break
        text = decoder.decode(data, final=False)
        if text:
            chunks.append(text)
            await _emit_output(on_output, stream_name, text)


async def _emit_output(
    callback: ShellOutputCallback | None,
    stream: ShellStreamName,
    chunk: str,
) -> None:
    if callback is None:
        return
    result = callback(stream, chunk)
    if inspect.isawaitable(result):
        await result


async def _wait_for_group_exit(
    proc: asyncio.subprocess.Process,
    pid: int,
    grace_seconds: float,
) -> None:
    deadline = time.monotonic() + max(0.0, grace_seconds)
    if proc.returncode is None:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            with suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=remaining)
    while is_process_group_alive(pid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(SYNC_KILL_POLL_SECONDS, remaining))


def _reap_pids_nonblocking(pids: list[int]) -> set[int]:
    reaped: set[int] = set()
    for pid in pids:
        try:
            done_pid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError, OSError:
            reaped.add(pid)
        else:
            if done_pid == pid:
                reaped.add(pid)
    return reaped


def _signal_process_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.send_signal(sig)


def _close_process_transport(proc: asyncio.subprocess.Process) -> None:
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with suppress(RuntimeError, OSError):
            transport.close()
