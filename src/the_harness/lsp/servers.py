from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class LSPServerSpec:
    """Launch specification and language mappings for a stdio LSP server."""

    name: str
    commands: tuple[tuple[str, ...], ...]
    extension_to_language: dict[str, str]
    initialization_options: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


DEFAULT_LSP_SERVERS: dict[str, LSPServerSpec] = {
    "python": LSPServerSpec(
        name="python",
        commands=(
            ("basedpyright-langserver", "--stdio"),
            ("pyright-langserver", "--stdio"),
            ("pylsp",),
        ),
        extension_to_language={".py": "python", ".pyi": "python"},
    ),
    "typescript": LSPServerSpec(
        name="typescript",
        commands=(("typescript-language-server", "--stdio"),),
        extension_to_language={
            ".ts": "typescript",
            ".mts": "typescript",
            ".cts": "typescript",
            ".tsx": "typescriptreact",
            ".js": "javascript",
            ".mjs": "javascript",
            ".cjs": "javascript",
            ".jsx": "javascriptreact",
        },
    ),
    "rust": LSPServerSpec(
        name="rust",
        commands=(("rust-analyzer",),),
        extension_to_language={".rs": "rust"},
    ),
    "go": LSPServerSpec(
        name="go",
        commands=(("gopls",),),
        extension_to_language={".go": "go"},
    ),
    "clangd": LSPServerSpec(
        name="clangd",
        commands=(("clangd",),),
        extension_to_language={
            ".c": "c",
            ".h": "c",
            ".cpp": "cpp",
            ".cc": "cpp",
            ".cxx": "cpp",
            ".hpp": "cpp",
            ".hh": "cpp",
            ".hxx": "cpp",
        },
    ),
}


def resolve_command(commands: tuple[tuple[str, ...], ...]) -> tuple[str, ...] | None:
    """Return the first runnable command argv tuple from ``commands``, or ``None``."""
    for candidate in commands:
        if not candidate:
            continue
        executable = candidate[0]
        if os.sep in executable or (os.altsep is not None and os.altsep in executable):
            path = Path(executable).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return (str(path), *candidate[1:])
        else:
            found = shutil.which(executable)
            if found is not None:
                return (found, *candidate[1:])
    return None


def build_server_specs(
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, LSPServerSpec]:
    """Merge optional per-server override mappings onto ``DEFAULT_LSP_SERVERS``."""
    specs = {name: _clone_spec(spec) for name, spec in DEFAULT_LSP_SERVERS.items()}
    if not overrides:
        return specs
    for name, raw in overrides.items():
        base = specs.get(name)
        merged = _apply_override(name, base, raw)
        if merged is not None:
            specs[name] = merged
    return specs


def _clone_spec(spec: LSPServerSpec) -> LSPServerSpec:
    return LSPServerSpec(
        name=spec.name,
        commands=spec.commands,
        extension_to_language=dict(spec.extension_to_language),
        initialization_options=dict(spec.initialization_options),
        enabled=spec.enabled,
    )


def _apply_override(
    name: str,
    base: LSPServerSpec | None,
    raw: Mapping[str, Any],
) -> LSPServerSpec | None:
    enabled = base.enabled if base is not None else True
    if raw.get("enabled") is not None:
        enabled = bool(raw["enabled"])
    commands = _merge_commands(base, raw.get("command"))
    ext_map = _merge_extension_map(
        base,
        extensions=raw.get("extensions"),
        language_id=raw.get("language_id"),
        extension_to_language=raw.get("extension_to_language"),
    )
    init_options = dict(base.initialization_options) if base is not None else {}
    raw_init = raw.get("initialization_options")
    if isinstance(raw_init, dict):
        init_options.update(raw_init)
    if base is None and not commands:
        raise ValueError(f"Custom LSP server '{name}' requires a 'command'")
    if base is None and not ext_map:
        raise ValueError(
            f"Custom LSP server '{name}' requires 'extension_to_language' or 'extensions'"
        )
    return LSPServerSpec(
        name=name,
        commands=commands,
        extension_to_language=ext_map,
        initialization_options=init_options,
        enabled=enabled,
    )


def _merge_commands(base: LSPServerSpec | None, raw_command: Any) -> tuple[tuple[str, ...], ...]:
    if raw_command is None:
        return base.commands if base is not None else ()
    return (tuple(str(part) for part in raw_command),)


def _merge_extension_map(
    base: LSPServerSpec | None,
    *,
    extensions: Any,
    language_id: Any,
    extension_to_language: Any,
) -> dict[str, str]:
    ext_map = dict(base.extension_to_language) if base is not None else {}
    if isinstance(extension_to_language, dict):
        for ext, lang in extension_to_language.items():
            ext_map[_normalize_ext(str(ext))] = str(lang)
    if extensions is not None:
        lang_override = str(language_id) if language_id else None
        for raw_ext in extensions:
            ext = _normalize_ext(str(raw_ext))
            if lang_override is not None:
                ext_map[ext] = lang_override
            elif ext not in ext_map:
                ext_map[ext] = ext.lstrip(".")
    return ext_map


def _normalize_ext(ext: str) -> str:
    lowered = ext.strip().lower()
    return lowered if lowered.startswith(".") else f".{lowered}"
