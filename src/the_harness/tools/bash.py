import subprocess

from the_harness.tools.tool_utils import truncate_output

DEFAULT_BASH_TIMEOUT = 60


def exec(command: str | None, timeout: int = DEFAULT_BASH_TIMEOUT) -> str:
    if not command:
        return "Error: command argument is required"

    try:
        result = subprocess.run(
            command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout
        if result.stderr:
            output = f"{output}\n{result.stderr}".strip() if output else result.stderr
        output = truncate_output(output)
        if result.returncode != 0:
            return (
                f"Command exited with code {result.returncode}: {output}".strip()
                if output
                else f"Command exited with code {result.returncode}"
            )
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"
    except (OSError, subprocess.SubprocessError) as e:
        return f"Error executing command: {e}"
