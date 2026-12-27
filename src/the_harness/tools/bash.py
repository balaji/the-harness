import asyncio
import codecs
import inspect
import os
import signal
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.utils.text import (
    MAX_OUTPUT_CHARS,
    optional_str,
    require_str,
    truncate_output,
)

if TYPE_CHECKING:
    from the_harness.tools.protocol import (
        RiskTier,
        ToolContext,
        ToolOutputCallback,
        ToolOutputStream,
    )

DEFAULT_BASH_TIMEOUT = 60
MAX_BASH_TIMEOUT = 600
READ_CHUNK_SIZE = 4096
KILL_WAIT_SECONDS = 5.0
SPILL_FILE_PREFIX = "the-harness-bash-"
SPILL_FILE_SUFFIX = ".log"


class BashTool:
    """Tool that executes shell commands asynchronously with streaming output."""

    name: str = "Bash"
    description: str = "Execute a shell command"
    risk_tier: RiskTier = "execute"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "timeout": {
                "type": "integer",
                "description": (
                    f"Optional timeout in seconds "
                    f"(default {DEFAULT_BASH_TIMEOUT}, max {MAX_BASH_TIMEOUT})"
                ),
            },
            "cwd": {
                "type": "string",
                "description": (
                    "Optional working directory relative to the workspace root "
                    "or an absolute path (defaults to workspace root)"
                ),
            },
        },
    }

    def __init__(
        self,
        timeout: int = DEFAULT_BASH_TIMEOUT,
        max_timeout: int = MAX_BASH_TIMEOUT,
        max_output_chars: int = MAX_OUTPUT_CHARS,
    ) -> None:
        self._timeout = timeout
        self._max_timeout = max_timeout
        self._max_output_chars = max_output_chars

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute ``command`` asynchronously in ``cwd`` with optional output streaming."""
        command = require_str(args, "command")
        if not command.strip():
            return "Error: command argument is required"

        timeout, timeout_error = self._resolve_timeout(args)
        if timeout_error is not None:
            return timeout_error
        assert timeout is not None

        cwd, cwd_error = self._resolve_cwd(args, ctx.workspace_root)
        if cwd_error is not None:
            return cwd_error
        assert cwd is not None

        return await self._run_command(
            command, cwd, timeout, ctx.on_tool_output, ctx.allowed_read_paths
        )

    def _resolve_timeout(self, args: dict[str, Any]) -> tuple[int | None, str | None]:
        raw = args.get("timeout")
        if raw is None:
            effective = self._timeout
        elif isinstance(raw, bool) or not isinstance(raw, int):
            return None, "Error: timeout must be an integer"
        else:
            effective = raw

        if effective <= 0:
            return None, "Error: timeout must be a positive integer"
        return min(effective, self._max_timeout), None

    def _resolve_cwd(
        self,
        args: dict[str, Any],
        workspace_root: Path,
    ) -> tuple[Path | None, str | None]:
        raw_cwd = optional_str(args, "cwd")
        if raw_cwd is None:
            target = workspace_root
        elif not raw_cwd.strip():
            return None, "Error: cwd must not be empty"
        else:
            target = workspace_root / Path(raw_cwd).expanduser()

        if not target.exists():
            return None, f"Error: working directory does not exist: {target}"
        if not target.is_dir():
            return None, f"Error: working directory is not a directory: {target}"
        return target, None

    async def _run_command(
        self,
        command: str,
        cwd: Path,
        timeout_seconds: int,
        on_tool_output: ToolOutputCallback | None,
        allowed_read_paths: set[Path],
    ) -> str:
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except (OSError, ValueError) as e:
            return f"Error executing command: {e}"

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        stdout_task = asyncio.create_task(
            _read_stream(proc.stdout, "stdout", stdout_chunks, on_tool_output)
        )
        stderr_task = asyncio.create_task(
            _read_stream(proc.stderr, "stderr", stderr_chunks, on_tool_output)
        )

        error = await _await_process(proc, stdout_task, stderr_task, timeout_seconds)
        if error is not None:
            return error

        combined = _combine_streams("".join(stdout_chunks), "".join(stderr_chunks))
        return self._format_result(combined, proc.returncode, allowed_read_paths)

    def _format_result(
        self, output: str, returncode: int | None, allowed_read_paths: set[Path]
    ) -> str:
        if output:
            formatted, spill_path = _spill_and_truncate(output, self._max_output_chars)
            if spill_path is not None:
                allowed_read_paths.add(spill_path)
        else:
            formatted = ""
        if returncode is not None and returncode != 0:
            return (
                f"Command exited with code {returncode}: {formatted}".strip()
                if formatted
                else f"Command exited with code {returncode}"
            )
        return formatted or "(no output)"


async def _await_process(
    proc: asyncio.subprocess.Process,
    stdout_task: asyncio.Task[None],
    stderr_task: asyncio.Task[None],
    timeout_seconds: int,
) -> str | None:
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.gather(stdout_task, stderr_task, proc.wait())
    except TimeoutError:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        return f"Error: command timed out after {timeout_seconds}s"
    except asyncio.CancelledError:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        raise
    except OSError as e:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        return f"Error executing command: {e}"
    except BaseException:
        await _terminate_process_group(proc, stdout_task, stderr_task)
        raise
    return None


async def _read_stream(
    reader: asyncio.StreamReader | None,
    stream_name: ToolOutputStream,
    chunks: list[str],
    on_tool_output: ToolOutputCallback | None,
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
                await _emit_output(on_tool_output, stream_name, tail)
            break
        text = decoder.decode(data, final=False)
        if text:
            chunks.append(text)
            await _emit_output(on_tool_output, stream_name, text)


async def _emit_output(
    callback: ToolOutputCallback | None,
    stream: ToolOutputStream,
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


def _combine_streams(stdout: str, stderr: str) -> str:
    if stdout and stderr:
        separator = "" if stdout.endswith("\n") else "\n"
        return f"{stdout}{separator}{stderr}"
    return stdout or stderr


def _spill_and_truncate(output: str, max_chars: int) -> tuple[str, Path | None]:
    if len(output) <= max_chars:
        return output, None
    preview = truncate_output(output, max_chars=max_chars)
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=SPILL_FILE_PREFIX,
            suffix=SPILL_FILE_SUFFIX,
            delete=False,
        ) as spill_file:
            spill_file.write(output)
            spill_path = spill_file.name
    except OSError as e:
        return f"{preview}\n\n[Failed to save full output to temp file: {e}]", None
    return (
        f"{preview}\n\n"
        f"[Full output ({len(output)} chars) saved to {spill_path}. Use Read to inspect.]"
    ), Path(spill_path).resolve()
