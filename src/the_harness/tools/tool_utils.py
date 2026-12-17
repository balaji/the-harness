MAX_OUTPUT_CHARS = 20_000


def truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return f"{text[:half]}\n\n... [{omitted} characters truncated] ...\n\n{text[-half:]}"
