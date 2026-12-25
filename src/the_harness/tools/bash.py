import asyncio
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools.protocol import RiskTier, ToolContext
from the_harness.utils.string_utils import require_str, truncate_output

DEFAULT_BASH_TIMEOUT = 60


class BashTool:
    """Tool that executes shell commands."""

    name: str = "Bash"
    description: str = "Execute a shell command"
    risk_tier: RiskTier = "execute"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {"type": "string", "description": "The command to execute"},
        },
    }

    def __init__(self, timeout: int = DEFAULT_BASH_TIMEOUT) -> None:
        self._timeout = timeout

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute ``command`` with ``ctx.workspace_root`` as the working directory."""
        command = require_str(args, "command")
        if not command:
            return "Error: command argument is required"
        return await asyncio.to_thread(self._run_command, command, ctx.workspace_root)

    def _run_command(self, command: str, cwd: Path) -> str:
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            return f"Error executing command: {e}"

        try:
            stdout, stderr = proc.communicate(timeout=self._timeout)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            return f"Error: command timed out after {self._timeout}s"
        except (OSError, subprocess.SubprocessError, UnicodeError) as e:
            _kill_process_group(proc)
            return f"Error executing command: {e}"

        output = stdout or ""
        if stderr:
            output = f"{output}\n{stderr}".strip() if output else stderr
        output = truncate_output(output)
        if proc.returncode != 0:
            return (
                f"Command exited with code {proc.returncode}: {output}".strip()
                if output
                else f"Command exited with code {proc.returncode}"
            )
        return output or "(no output)"


def _close_pipes(proc: subprocess.Popen[str]) -> None:
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None and not stream.closed:
            stream.close()


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.pid is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    finally:
        _close_pipes(proc)
