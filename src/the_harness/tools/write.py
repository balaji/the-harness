import os


def exec(file_path: str | None, contents: str | None) -> str:
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"

    if not isinstance(contents, str):
        return "Error: content argument is required"

    try:
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            written = f.write(contents)
        return f"Wrote {written} characters to {file_path}"
    except OSError as e:
        return f"Error writing file {file_path}: {e}"
