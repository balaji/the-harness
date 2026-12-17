from the_harness.utils import MAX_READ_BYTES, preview_from_bytes


def exec(file_path: str | None) -> str:
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"
    try:
        with open(file_path, "rb") as f:
            raw = f.read(MAX_READ_BYTES + 1)
        return preview_from_bytes(raw)
    except OSError as e:
        return f"Error reading file {file_path}: {e}"
