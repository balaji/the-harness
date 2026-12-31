import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._background import BackgroundTaskError
from the_harness.tools._sandbox import SandboxResolution, prepare_sandbox_execution
from the_harness.utils.shell import (
    DEFAULT_SHELL_TIMEOUT,
    combine_shell_streams,
    run_exec_process,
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
            "unsandboxed": {
                "type": "boolean",
                "description": (
                    "Optional boolean. When OS sandboxing is enabled, set true to request "
                    "running this single command outside the sandbox. Requires explicit "
                    "per-command approval."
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
        parsed, error = self._parse_execute_args(args, ctx.workspace_root)
        if error is not None or parsed is None:
            return error or "Error: invalid Bash arguments"
        command, timeout, cwd, run_in_background, unsandboxed = parsed

        sandbox = (
            SandboxResolution(argv=None)
            if unsandboxed or not ctx.sandbox.enabled
            else prepare_sandbox_execution(command, ctx.workspace_root, cwd, ctx.sandbox)
        )
        if sandbox.error is not None:
            return sandbox.error

        if run_in_background:
            bg_timeout = timeout if args.get("timeout") is not None else None
            return await self._start_background(command, cwd, bg_timeout, ctx, sandbox)

        return await self._run_command(
            command,
            cwd,
            timeout,
            ctx.on_tool_output,
            ctx.allowed_read_paths,
            sandbox=sandbox,
        )

    def _parse_execute_args(
        self,
        args: dict[str, Any],
        workspace_root: Path,
    ) -> tuple[tuple[str, int, Path, bool, bool] | None, str | None]:
        command = require_str(args, "command")
        if not command.strip():
            return None, "Error: command argument is required"
        timeout, timeout_error = self._resolve_timeout(args)
        if timeout_error is not None or timeout is None:
            return None, timeout_error or "Error: invalid timeout"
        run_in_background, bg_error = _resolve_bool_arg(args, "run_in_background")
        if bg_error is not None:
            return None, bg_error
        unsandboxed, unsandboxed_error = _resolve_bool_arg(args, "unsandboxed")
        if unsandboxed_error is not None:
            return None, unsandboxed_error
        cwd, cwd_error = self._resolve_cwd(args, workspace_root)
        if cwd_error is not None or cwd is None:
            return None, cwd_error or "Error: invalid cwd"
        return (command, timeout, cwd, run_in_background, unsandboxed), None

    async def _start_background(
        self,
        command: str,
        cwd: Path,
        timeout_seconds: int | None,
        ctx: ToolContext,
        sandbox: SandboxResolution,
    ) -> str:
        manager = ctx.background_tasks
        if manager is None:
            return "Error: background tasks are not available in this context"
        try:
            info = await manager.start(
                command,
                cwd,
                timeout_seconds=timeout_seconds,
                argv=sandbox.argv,
                env=sandbox.env,
            )
        except BackgroundTaskError as exc:
            return f"Error: {exc}"
        message = (
            f"Started background task {info.task_id} (pid {info.pid}, status: {info.status})\n"
            f"Command: {info.command}\n"
            f'Use TaskOutput(task_id="{info.task_id}") to read incremental output '
            "or TaskOutput() to list all tasks.\n"
            f'Use TaskStop(task_id="{info.task_id}") to terminate it.'
        )
        return f"{sandbox.warning}\n{message}" if sandbox.warning else message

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

    async def _run_command(  # noqa: PLR0913
        self,
        command: str,
        cwd: Path,
        timeout_seconds: int,
        on_tool_output: ToolOutputCallback | None,
        allowed_read_paths: set[Path],
        *,
        sandbox: SandboxResolution,
    ) -> str:
        if sandbox.argv is not None:
            result = await run_exec_process(
                sandbox.argv, cwd, timeout_seconds, on_tool_output, env=sandbox.env
            )
        else:
            result = await run_shell_process(
                command, cwd, timeout_seconds, on_tool_output, env=sandbox.env
            )
        if result.timed_out:
            return f"Error: {result.error or f'command timed out after {timeout_seconds}s'}"
        if result.error is not None:
            return f"Error executing command: {result.error}"

        combined = combine_shell_streams(result.stdout, result.stderr)
        formatted = self._format_result(combined, result.returncode, allowed_read_paths)
        return f"{sandbox.warning}\n{formatted}" if sandbox.warning else formatted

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


def _resolve_bool_arg(args: dict[str, Any], name: str) -> tuple[bool, str | None]:
    raw = args.get(name)
    if raw is None:
        return False, None
    if not isinstance(raw, bool):
        return False, f"Error: {name} must be a boolean"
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
