from the_harness.utils.string_utils import MAX_READ_BYTES, preview_from_bytes


def exec(file_path: str | None) -> str:
    """Read a file and return a UTF-8 preview capped by size and character limits.

    Args:
        file_path: Path to the file to read.

    Returns:
        The decoded (and possibly truncated) file preview, or an error message.
    """
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"
    try:
        with open(file_path, "rb") as f:
            raw = f.read(MAX_READ_BYTES + 1)
        return preview_from_bytes(raw)
    except OSError as e:
        return f"Error reading file {file_path}: {e}"
