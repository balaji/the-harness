import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._background import BackgroundTaskError
from the_harness.utils.shell import (
    DEFAULT_SHELL_TIMEOUT,
    combine_shell_streams,
    run_shell_process,
)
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
    )

DEFAULT_BASH_TIMEOUT = DEFAULT_SHELL_TIMEOUT
MAX_BASH_TIMEOUT = 600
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
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "Optional boolean. When true, launch the command in the background "
                    "without blocking and return a task ID. Inspect with TaskOutput "
                    "and terminate with TaskStop."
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

        run_in_background, bg_error = _resolve_run_in_background(args)
        if bg_error is not None:
            return bg_error

        cwd, cwd_error = self._resolve_cwd(args, ctx.workspace_root)
        if cwd_error is not None:
            return cwd_error
        assert cwd is not None

        if run_in_background:
            bg_timeout = timeout if args.get("timeout") is not None else None
            return await self._start_background(command, cwd, bg_timeout, ctx)

        return await self._run_command(
            command, cwd, timeout, ctx.on_tool_output, ctx.allowed_read_paths
        )

    async def _start_background(
        self,
        command: str,
        cwd: Path,
        timeout_seconds: int | None,
        ctx: ToolContext,
    ) -> str:
        manager = ctx.background_tasks
        if manager is None:
            return "Error: background tasks are not available in this context"
        try:
            info = await manager.start(command, cwd, timeout_seconds=timeout_seconds)
        except BackgroundTaskError as exc:
            return f"Error: {exc}"
        return (
            f"Started background task {info.task_id} (pid {info.pid}, status: {info.status})\n"
            f"Command: {info.command}\n"
            f'Use TaskOutput(task_id="{info.task_id}") to read incremental output '
            "or TaskOutput() to list all tasks.\n"
            f'Use TaskStop(task_id="{info.task_id}") to terminate it.'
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
        result = await run_shell_process(command, cwd, timeout_seconds, on_tool_output)
        if result.timed_out:
            return f"Error: {result.error or f'command timed out after {timeout_seconds}s'}"
        if result.error is not None:
            return f"Error executing command: {result.error}"

        combined = combine_shell_streams(result.stdout, result.stderr)
        return self._format_result(combined, result.returncode, allowed_read_paths)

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


def _resolve_run_in_background(args: dict[str, Any]) -> tuple[bool, str | None]:
    raw = args.get("run_in_background")
    if raw is None:
        return False, None
    if not isinstance(raw, bool):
        return False, "Error: run_in_background must be a boolean"
    return raw, None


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
