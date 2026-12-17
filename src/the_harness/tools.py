import sys
import subprocess


def read_tool(file_path: str | None) -> str:
    if not file_path:
        print("No file_path argument provided in tool call", file=sys.stderr)
        return ""
    try:
        with open(file_path, "r") as f:
            file_contents = f.read()
        return file_contents
    except Exception as e:
        print(f"Error reading file {file_path}: {e}", file=sys.stderr)
        return ""


def write_tool(file_path: str | None, contents: str | None) -> int:
    if not file_path:
        print("No file_path argument provided in tool call", file=sys.stderr)
        return -1

    if not contents:
        print("No contents argument provided in tool call", file=sys.stderr)
        return -1

    try:
        with open(file_path, "+w") as f:
            res = f.write(contents)
        return res
    except Exception as e:
        print(f"Error writing file {file_path}: {e}", file=sys.stderr)
        return -1


def bash(command: str | None) -> str:
    if not command:
        print("No command argument provided in tool call", file=sys.stderr)
        return ""

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
        )
        output = result.stdout
        if result.stderr:
            output = f"{output}\n{result.stderr}".strip() if output else result.stderr
        if result.returncode != 0:
            return (
                f"Command exited with code {result.returncode}: {output}".strip()
                if output
                else f"Command exited with code {result.returncode}"
            )
        return output
    except Exception as e:
        print(f"Error executing command {command}: {e}", file=sys.stderr)
        return f"Error executing command: {e}"
