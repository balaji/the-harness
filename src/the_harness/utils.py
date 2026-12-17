from typing import Any

MAX_READ_BYTES = 1_000_000
MAX_OUTPUT_CHARS = 20_000


class StringRequiredException(Exception):
    pass


def truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    head, tail = text[:half], text[-half:]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n\n... [{omitted} more chars] ...\n\n{tail}"


def preview_from_bytes(raw: bytes) -> str:
    truncated_file = len(raw) > MAX_READ_BYTES
    text = raw[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    if truncated_file:
        text += f"\n\n... [file truncated after {MAX_READ_BYTES} bytes] ..."
    return truncate_output(text)


def require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise StringRequiredException(f"Error: {key} must be a string")
    return value
