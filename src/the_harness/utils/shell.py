from __future__ import annotations

import asyncio
import codecs
import inspect
import os
import signal
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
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


async def _await_process(
    proc: asyncio.subprocess.Process,
    io_tasks: list[asyncio.Task[None]],
    timeout_seconds: float,
) -> tuple[str | None, bool]:
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.gather(*io_tasks, proc.wait())
    except TimeoutError:
        await _terminate_process_group(proc, *io_tasks)
        return (f"command timed out after {timeout_seconds}s", True)
    except asyncio.CancelledError:
        await _terminate_process_group(proc, *io_tasks)
        raise
    except OSError as exc:
        await _terminate_process_group(proc, *io_tasks)
        return (str(exc), False)
    except BaseException:
        await _terminate_process_group(proc, *io_tasks)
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


async def _terminate_process_group(
    proc: asyncio.subprocess.Process,
    *io_tasks: asyncio.Task[None],
) -> None:
    if proc.pid is not None and proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()

    for task in io_tasks:
        task.cancel()

    try:
        await asyncio.shield(
            asyncio.wait_for(
                asyncio.gather(*io_tasks, proc.wait(), return_exceptions=True),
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
