from __future__ import annotations

import asyncio
import codecs
import inspect
import os
import signal
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

DEFAULT_SHELL_TIMEOUT = 60
READ_CHUNK_SIZE = 4096
KILL_WAIT_SECONDS = 5.0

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


async def run_shell_process(
    command: str,
    cwd: Path,
    timeout_seconds: int = DEFAULT_SHELL_TIMEOUT,
    on_output: ShellOutputCallback | None = None,
) -> ShellExecutionResult:
    """Run ``command`` asynchronously with output streaming and process-group cleanup."""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return ShellExecutionResult(stdout="", stderr="", returncode=None, error=str(exc))

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    stdout_task = asyncio.create_task(_read_stream(proc.stdout, "stdout", stdout_chunks, on_output))
    stderr_task = asyncio.create_task(_read_stream(proc.stderr, "stderr", stderr_chunks, on_output))

    error, timed_out = await _await_process(proc, stdout_task, stderr_task, timeout_seconds)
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


async def _await_process(
    proc: asyncio.subprocess.Process,
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    timeout_seconds: int,
) -> tuple[str | None, bool]:
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.gather(stdout_task, stderr_task, proc.wait())
    except TimeoutError:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        return (f"command timed out after {timeout_seconds}s", True)
    except asyncio.CancelledError:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        raise
    except OSError as exc:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        return (str(exc), False)
    except BaseException:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        raise
    return (None, False)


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


async def _terminate_process_group(
    proc: asyncio.subprocess.Process,
    *reader_tasks: asyncio.Task[None],
) -> None:
    if proc.pid is not None and proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()

    for task in reader_tasks:
        task.cancel()

    try:
        await asyncio.shield(
            asyncio.wait_for(
                asyncio.gather(*reader_tasks, proc.wait(), return_exceptions=True),
                timeout=KILL_WAIT_SECONDS,
            )
        )
    except TimeoutError, asyncio.CancelledError:
        pass
    finally:
        _close_process_transport(proc)


def _close_process_transport(proc: asyncio.subprocess.Process) -> None:
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        transport.close()
