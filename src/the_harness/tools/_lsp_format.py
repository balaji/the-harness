from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

if TYPE_CHECKING:
    from collections.abc import Mapping

MAX_HOVER_CHARS = 4_000
MAX_DIAGNOSTICS_PER_FILE = 50
MAX_SYMBOLS = 200

_SEVERITY_LABELS: dict[int, str] = {
    1: "Error",
    2: "Warning",
    3: "Info",
    4: "Hint",
}

_SYMBOL_KINDS: dict[int, str] = {
    1: "File",
    2: "Module",
    3: "Namespace",
    4: "Package",
    5: "Class",
    6: "Method",
    7: "Property",
    8: "Field",
    9: "Constructor",
    10: "Enum",
    11: "Interface",
    12: "Function",
    13: "Variable",
    14: "Constant",
    15: "String",
    16: "Number",
    17: "Boolean",
    18: "Array",
    19: "Object",
    20: "Key",
    21: "Null",
    22: "EnumMember",
    23: "Struct",
    24: "Event",
    25: "Operator",
    26: "TypeParameter",
}


def uri_to_relative_path(uri: str, workspace_root: Path) -> str:
    """Convert a ``file://`` URI to a path relative to ``workspace_root``."""
    raw_path = unquote(urlparse(uri).path)
    path = Path(raw_path)
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    try:
        return resolved.relative_to(workspace_root, walk_up=True).as_posix()
    except ValueError:
        return resolved.as_posix()


def format_locations(result: Any, workspace_root: Path, *, empty_message: str) -> str:
    """Format LSP ``Location`` or ``LocationLink`` results into 1-based lines."""
    if not result:
        return empty_message
    locations = result if isinstance(result, list) else [result]
    out: list[str] = []
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        target_uri = loc.get("uri") or loc.get("targetUri")
        rng = loc.get("range") or loc.get("targetSelectionRange") or loc.get("targetRange")
        if not isinstance(target_uri, str) or not isinstance(rng, dict):
            continue
        start = rng.get("start")
        if not isinstance(start, dict):
            continue
        path = uri_to_relative_path(target_uri, workspace_root)
        line = int(start.get("line", 0)) + 1
        character = int(start.get("character", 0)) + 1
        out.append(f"{path}:{line}:{character}")
    return "\n".join(out) if out else empty_message


def format_workspace_symbols(result: Any, workspace_root: Path) -> str:
    """Format ``workspace/symbol`` results as bounded workspace-relative locations."""
    if not isinstance(result, list) or not result:
        return "No workspace symbols found"
    lines: list[str] = []
    for sym in result:
        if len(lines) > MAX_SYMBOLS:
            break
        rendered = _format_workspace_symbol(sym, workspace_root)
        if rendered:
            lines.append(rendered)
    if not lines:
        return "No workspace symbols found"
    if len(lines) > MAX_SYMBOLS:
        omitted = len(lines) - MAX_SYMBOLS
        lines = [*lines[:MAX_SYMBOLS], f"... ({omitted} more symbols omitted)"]
    return "\n".join(lines)


def format_call_hierarchy_items(result: Any, workspace_root: Path) -> str:
    """Format ``prepareCallHierarchy`` items (single item, list, or null)."""
    items = _as_call_hierarchy_items(result)
    lines = [
        rendered
        for item in items[: MAX_SYMBOLS + 1]
        if (rendered := format_call_hierarchy_item(item, workspace_root))
    ]
    if not lines:
        return "No call hierarchy item found"
    if len(lines) > MAX_SYMBOLS:
        omitted = len(lines) - MAX_SYMBOLS
        lines = [*lines[:MAX_SYMBOLS], f"... ({omitted} more call items omitted)"]
    return "\n".join(lines)


def format_incoming_calls(result: Any, workspace_root: Path) -> str:
    """Format ``callHierarchy/incomingCalls`` entries."""
    return _format_call_entries(
        result,
        workspace_root,
        item_key="from",
        empty_message="No incoming calls found",
    )


def format_outgoing_calls(result: Any, workspace_root: Path) -> str:
    """Format ``callHierarchy/outgoingCalls`` entries."""
    return _format_call_entries(
        result,
        workspace_root,
        item_key="to",
        empty_message="No outgoing calls found",
    )


def format_call_hierarchy_item(item: Any, workspace_root: Path) -> str:
    """Format a single ``CallHierarchyItem`` as ``Kind name (detail) - path:line:char``."""
    if not isinstance(item, dict):
        return ""
    name = item.get("name", "")
    kind = _SYMBOL_KINDS.get(int(item.get("kind", 0)), "Symbol")
    detail = item.get("detail")
    suffix = f" ({detail})" if isinstance(detail, str) and detail else ""
    location = _format_item_location(item, workspace_root)
    if not location:
        return ""
    return f"{kind} {name}{suffix} - {location}"


def format_hover(result: Any) -> str:
    """Format an LSP ``Hover`` response into concise model-facing text."""
    if not isinstance(result, dict):
        return "No hover information found"
    contents = result.get("contents")
    rendered = _render_hover_contents(contents).strip()
    if not rendered:
        return "No hover information found"
    if len(rendered) > MAX_HOVER_CHARS:
        return rendered[: MAX_HOVER_CHARS - 1] + "…"
    return rendered


def format_document_symbols(result: Any) -> str:
    """Format hierarchical ``DocumentSymbol[]`` or flat ``SymbolInformation[]``."""
    if not isinstance(result, list) or not result:
        return "No symbols found"
    lines: list[str] = []
    first = result[0]
    if isinstance(first, dict) and "range" in first:
        _format_hierarchical_symbols(result, lines, depth=0)
    else:
        _format_flat_symbols(result, lines)
    if not lines:
        return "No symbols found"
    if len(lines) > MAX_SYMBOLS:
        omitted = len(lines) - MAX_SYMBOLS
        lines = [*lines[:MAX_SYMBOLS], f"... ({omitted} more symbols omitted)"]
    return "\n".join(lines)


def format_diagnostics(
    diagnostics_by_uri: Mapping[str, list[dict[str, Any]]],
    workspace_root: Path,
    *,
    max_per_file: int = MAX_DIAGNOSTICS_PER_FILE,
) -> str:
    """Format ``textDocument/publishDiagnostics`` entries into ``<new-diagnostics>``."""
    sections: list[str] = []
    for uri, diagnostics in diagnostics_by_uri.items():
        if not diagnostics:
            continue
        path = uri_to_relative_path(uri, workspace_root)
        lines = [f"{path}:"]
        shown = diagnostics[:max_per_file]
        lines.extend(_format_single_diagnostic(diagnostic) for diagnostic in shown)
        omitted = len(diagnostics) - len(shown)
        if omitted > 0:
            lines.append(f"  ... ({omitted} more diagnostics omitted)")
        sections.append("\n".join(lines))
    if not sections:
        return ""
    body = "\n\n".join(sections)
    return (
        "<new-diagnostics>The following new diagnostic issues were detected:\n\n"
        f"{body}</new-diagnostics>"
    )


def _format_workspace_symbol(sym: Any, workspace_root: Path) -> str:
    if not isinstance(sym, dict):
        return ""
    name = sym.get("name", "")
    kind = _SYMBOL_KINDS.get(int(sym.get("kind", 0)), "Symbol")
    container = sym.get("containerName")
    qualified = f"{container}.{name}" if isinstance(container, str) and container else name
    location = sym.get("location")
    if not isinstance(location, dict):
        return ""
    uri = location.get("uri")
    rng = location.get("range")
    if not isinstance(uri, str) or not isinstance(rng, dict):
        return ""
    start = rng.get("start")
    if not isinstance(start, dict):
        return ""
    path = uri_to_relative_path(uri, workspace_root)
    line = int(start.get("line", 0)) + 1
    character = int(start.get("character", 0)) + 1
    return f"{kind} {qualified} - {path}:{line}:{character}"


def _as_call_hierarchy_items(result: Any) -> list[Any]:
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return [result]
    return []


def _format_item_location(item: dict[str, Any], workspace_root: Path) -> str:
    uri = item.get("uri")
    rng = item.get("selectionRange") or item.get("range")
    if not isinstance(uri, str) or not isinstance(rng, dict):
        return ""
    start = rng.get("start")
    if not isinstance(start, dict):
        return ""
    path = uri_to_relative_path(uri, workspace_root)
    line = int(start.get("line", 0)) + 1
    character = int(start.get("character", 0)) + 1
    return f"{path}:{line}:{character}"


def _format_call_entries(
    result: Any,
    workspace_root: Path,
    *,
    item_key: str,
    empty_message: str,
) -> str:
    if not isinstance(result, list) or not result:
        return empty_message
    lines: list[str] = []
    for entry in result:
        if len(lines) > MAX_SYMBOLS:
            break
        if not isinstance(entry, dict):
            continue
        rendered = format_call_hierarchy_item(entry.get(item_key), workspace_root)
        if rendered:
            lines.append(rendered)
    if not lines:
        return empty_message
    if len(lines) > MAX_SYMBOLS:
        omitted = len(lines) - MAX_SYMBOLS
        lines = [*lines[:MAX_SYMBOLS], f"... ({omitted} more calls omitted)"]
    return "\n".join(lines)


def _render_hover_contents(contents: Any) -> str:
    if isinstance(contents, str):
        return contents
    if isinstance(contents, dict):
        value = contents.get("value")
        if not isinstance(value, str):
            return ""
        language = contents.get("language")
        if isinstance(language, str) and language:
            return f"```{language}\n{value}\n```"
        return value
    if isinstance(contents, list):
        parts = [_render_hover_contents(item).strip() for item in contents]
        return "\n\n".join(part for part in parts if part)
    return ""


def _format_hierarchical_symbols(
    symbols: list[Any],
    lines: list[str],
    *,
    depth: int,
) -> None:
    indent = "  " * depth
    for sym in symbols:
        if len(lines) >= MAX_SYMBOLS + 1 or not isinstance(sym, dict):
            return
        name = sym.get("name", "")
        kind = _SYMBOL_KINDS.get(int(sym.get("kind", 0)), "Symbol")
        detail = sym.get("detail")
        suffix = f" ({detail})" if isinstance(detail, str) and detail else ""
        span = _format_symbol_span(sym.get("range"))
        lines.append(f"{indent}{kind} {name}{suffix}{span}")
        children = sym.get("children")
        if isinstance(children, list) and children:
            _format_hierarchical_symbols(children, lines, depth=depth + 1)


def _format_flat_symbols(symbols: list[Any], lines: list[str]) -> None:
    for sym in symbols:
        if len(lines) >= MAX_SYMBOLS + 1 or not isinstance(sym, dict):
            return
        name = sym.get("name", "")
        kind = _SYMBOL_KINDS.get(int(sym.get("kind", 0)), "Symbol")
        container = sym.get("containerName")
        qualified = f"{container}.{name}" if isinstance(container, str) and container else name
        location = sym.get("location")
        rng = location.get("range") if isinstance(location, dict) else None
        span = _format_symbol_span(rng)
        lines.append(f"{kind} {qualified}{span}")


def _format_symbol_span(rng: Any) -> str:
    if not isinstance(rng, dict):
        return ""
    start = rng.get("start")
    end = rng.get("end")
    if not isinstance(start, dict):
        return ""
    start_line = int(start.get("line", 0)) + 1
    if isinstance(end, dict):
        end_line = int(end.get("line", start_line - 1)) + 1
        if end_line != start_line:
            return f" [L{start_line}-{end_line}]"
    return f" [L{start_line}]"


def _format_single_diagnostic(diagnostic: dict[str, Any]) -> str:
    rng = diagnostic.get("range") or {}
    start = rng.get("start") or {}
    line = int(start.get("line", 0)) + 1
    character = int(start.get("character", 0)) + 1
    severity = _SEVERITY_LABELS.get(diagnostic.get("severity"))  # type: ignore[arg-type]
    tag = f" [{severity}]" if severity else ""
    message = str(diagnostic.get("message", "")).strip()
    return f"  [Line {line}:{character}]{tag} {message}"
