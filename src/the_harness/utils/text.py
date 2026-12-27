import re
from typing import Any

MAX_READ_BYTES = 1_000_000
MAX_OUTPUT_CHARS = 20_000
ARGUMENT_NAME_PATTERN = re.compile(r"^[A-Za-z_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?$")


class StringRequiredError(Exception):
    """Raised when a tool argument is present with a non-string value."""


class MandatoryArgMissingError(Exception):
    """Raised when a required tool argument is missing or ``None``."""


def validate_argument_names(arguments: tuple[str, ...]) -> None:
    """Validate that skill argument names are unique valid identifiers.

    Args:
        arguments: Tuple of declared argument names to validate.

    Raises:
        ValueError: If any name is invalid or duplicated.
    """
    seen: set[str] = set()
    for arg in arguments:
        if not isinstance(arg, str) or not ARGUMENT_NAME_PATTERN.match(arg):
            raise ValueError(f"Invalid argument name: {arg!r}")
        if arg in seen:
            raise ValueError(f"Duplicate argument name: {arg!r}")
        seen.add(arg)


def truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Truncate text longer than ``max_chars`` by keeping the head and tail.

    Args:
        text: Input string to potentially truncate.
        max_chars: Maximum number of characters to retain before inserting an ellipsis marker.

    Returns:
        The original string if within ``max_chars``, otherwise a shortened string
        with an omission notice in the middle.
    """
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    head, tail = text[:half], text[-half:]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n\n... [{omitted} more chars] ...\n\n{tail}"


def preview_from_bytes(raw: bytes) -> str:
    """Decode raw bytes into a UTF-8 preview truncated by byte and character limits.

    Args:
        raw: Bytes read from a file.

    Returns:
        A UTF-8 string with replacement characters for invalid bytes, annotated if
        the input exceeded ``MAX_READ_BYTES``, and passed through ``truncate_output``.
    """
    truncated_file = len(raw) > MAX_READ_BYTES
    text = raw[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    if truncated_file:
        text += f"\n\n... [file truncated after {MAX_READ_BYTES} bytes] ..."
    return truncate_output(text)


def optional_str(args: dict[str, Any], key: str) -> str | None:
    """Return an optional string value for ``key`` from ``args``."""
    value = args.get(key)
    if value is not None and not isinstance(value, str):
        raise StringRequiredError(f"Error: {key} must be a string")
    return value


def require_str(args: dict[str, Any], key: str) -> str:
    """Return a string value for ``key`` from ``args`` or raise an exception.

    Args:
        args: Mapping of tool argument names to parsed values.
        key: Required argument key.

    Returns:
        The string value stored under ``key``.

    Raises:
        StringRequiredError: If ``key`` is present and its value is not a ``str``.
        MandatoryArgMissingError: If ``key`` is missing or its value is ``None``.
    """
    value = optional_str(args, key)
    if value is None:
        raise MandatoryArgMissingError(f"Error: argument {key} is not found")
    return value
