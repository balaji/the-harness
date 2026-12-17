from the_harness.tools.tool_utils import truncate_output


def exec(file_path: str | None) -> str:
    if not file_path:
        return "Error: file_path argument is required"
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return truncate_output(f.read())
    except OSError as e:
        return f"Error reading file {file_path}: {e}"
