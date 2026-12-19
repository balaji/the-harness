import os
import signal
import subprocess

from the_harness.utils.string_utils import truncate_output

DEFAULT_BASH_TIMEOUT = 60


def exec(command: str | None, timeout: int = DEFAULT_BASH_TIMEOUT) -> str:
    """Execute a shell command and return its combined stdout/stderr output.

    Args:
        command: Shell command string to execute.
        timeout: Maximum execution time in seconds before the process group is killed.

    Returns:
        The truncated command output, ``"(no output)"`` if empty with exit code 0,
        or an error message describing why execution failed or timed out.
    """
    if not isinstance(command, str) or not command:
        return "Error: command argument is required"

    try:
        proc = subprocess.Popen(
            command,
            shell=True,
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
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        return f"Error: command timed out after {timeout}s"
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
