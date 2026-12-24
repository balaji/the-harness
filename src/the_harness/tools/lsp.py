import os
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from the_harness.lsp.lsp_client import LSPClient
from the_harness.tools.read import exec as read_tool


def exec(client: LSPClient | None, file_name: str, line: int, character: int) -> str:
    """Find the definition of the symbol at a position via the LSP server.

    Args:
        client: The LSP client, or None if no server is available.
        file_name: Path to the file, absolute or relative to the agent's
            working directory.
        line: 1-based line number.
        character: 1-based character offset.

    Returns:
        The definition location(s) as 1-based file:line:character text,
        or an empty string if no client.
    """
    if client:
        file_path = resolve_path(file_name)
        file_uri = file_path.as_uri()
        lang = client.extension_to_language[file_path.suffix]
        client.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": file_uri,
                    "languageId": lang,
                    "version": 1,
                    "text": read_tool(str(file_path)),
                }
            },
        )
        response = client.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": file_uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )
        return format_definition(response)
    return ""


def resolve_path(file_name: str) -> Path:
    """Resolve a file name against the agent's working directory.

    Args:
        file_name: Absolute path, or path relative to the working directory.

    Returns:
        The absolute, normalized path.
    """
    return (Path.cwd() / Path(file_name).expanduser()).resolve()


def format_definition(result: dict | list | None) -> str:
    """Convert a textDocument/definition response into model-facing text.

    Handles a single Location, a list of Locations, or a list of
    LocationLinks. Positions are converted from 0-based to 1-based.

    Args:
        response: The parsed JSON result of the definition request.

    Returns:
        One line per location, e.g. "pricing.py:1:5 (line 1, character 5)",
        or a message when no definition was found.
    """
    if not result:
        return "No definition found"
    locations = result if isinstance(result, list) else [result]
    out = []
    for loc in locations:
        # Location has uri/range; LocationLink has targetUri/targetSelectionRange
        target_uri = loc.get("uri") or loc["targetUri"]
        rng = loc.get("range") or loc["targetSelectionRange"]
        path = os.path.relpath(unquote(urlparse(target_uri).path))
        out.append(f"{path}:{rng['start']['line'] + 1}:{rng['start']['character'] + 1}")
    return "\n".join(out)


def _uri_to_display_path(uri: str) -> str:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return uri
    path = Path(url2pathname(parsed.path))
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)
