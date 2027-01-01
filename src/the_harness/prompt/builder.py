from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from the_harness.prompt.environment import WorkspaceEnvironment, collect_workspace_environment
from the_harness.prompt.instructions import (
    DEFAULT_MAX_FILE_CHARS,
    DEFAULT_MAX_TOTAL_CHARS,
    InstructionFile,
    LoadedInstructions,
    load_instructions,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from the_harness.skills.skill import Skill
    from the_harness.tools.registry import ToolRegistry

_CORE_INSTRUCTIONS = (
    "You are a coding assistant working in the user's local workspace.\n\n"
    "## Core Guidelines\n"
    "- Inspect relevant files and context before editing; do not guess file contents or APIs.\n"
    "- Make minimal, focused changes that follow repository conventions and avoid unrelated refactors.\n"
    "- Verify changes by running the appropriate tests, checks, or commands when available, and report results accurately.\n"
    "- Treat instruction sections below as ordered outermost-to-innermost: more specific project instructions override broader user or parent-directory instructions when they conflict.\n"
    "- Do not re-read instruction files already included below unless the user asks or you need to check for external modifications.\n"
    "- Keep responses concise, accurate, and grounded in observed tool outputs."
)


@dataclass(frozen=True)
class SystemPrompt:
    """Assembled system prompt separated into deterministic static and dynamic parts."""

    static_prefix: str
    dynamic_context: str
    workspace: WorkspaceEnvironment
    instructions: LoadedInstructions

    def render(self) -> str:
        """Render the full system prompt with the static prefix strictly first."""
        parts = [part for part in (self.static_prefix, self.dynamic_context) if part]
        return "\n\n".join(parts)


def build_static_prefix(tool_names: Iterable[str] = ()) -> str:
    """Build the cache-friendly static prefix with sorted registered tool guidance."""
    sorted_tools = sorted(set(tool_names))
    tool_set = set(sorted_tools)
    registered_line = ", ".join(sorted_tools) if sorted_tools else "(none)"
    lines = [_CORE_INSTRUCTIONS, "", "## Tools", f"Registered tools: {registered_line}"]
    lines.extend(_tool_guidance_lines(tool_set))
    return "\n".join(lines)


def format_workspace_section(workspace: WorkspaceEnvironment) -> str:
    """Format session-scoped host, workspace root, and optional git metadata."""
    lines = [
        "## Workspace Environment",
        f"- OS: {workspace.os_info}",
        f"- Shell: {workspace.shell}",
        f"- Workspace root: {workspace.workspace_root}",
    ]
    if workspace.git_root is not None and workspace.git_root != workspace.workspace_root:
        lines.append(f"- Git root: {workspace.git_root}")
    if workspace.git_branch is not None:
        if isinstance(workspace.git_dirty, bool):
            status = "dirty" if workspace.git_dirty else "clean"
            lines.append(f"- Git branch: {workspace.git_branch} ({status})")
        else:
            lines.append(f"- Git branch: {workspace.git_branch}")
    return "\n".join(lines)


def format_instructions_section(
    instructions: LoadedInstructions,
    *,
    workspace_root: Path | None = None,
    git_root: Path | None = None,
) -> str:
    """Format loaded user and project instruction files in precedence order."""
    if not instructions.files and not instructions.omitted_paths:
        return ""
    lines = [
        "## Instructions",
        "Loaded outermost-to-innermost (later entries override earlier ones on conflict):",
    ]
    base_dir = (
        git_root.resolve()
        if git_root is not None
        else (workspace_root.resolve() if workspace_root is not None else None)
    )
    for entry in instructions.files:
        heading = _instruction_heading(entry, base_dir)
        lines.extend(["", f"### {heading}", entry.content])
    if instructions.omitted_paths:
        omitted = ", ".join(str(path) for path in instructions.omitted_paths)
        lines.extend(
            [
                "",
                (
                    "[Truncated: omitted instruction file(s) due to total limit of "
                    f"{instructions.max_total_chars} characters: {omitted}]"
                ),
            ]
        )
    return "\n".join(lines)


def format_skills_section(skills: Mapping[str, Skill]) -> str:
    """Format available skills deterministically while preserving prompt wording."""
    if not skills:
        return ""
    sorted_skills = sorted(skills.values(), key=lambda item: item.name)
    skills_str = "\n".join(f"- {s.name}: {s.description}" for s in sorted_skills)
    return (
        f"You have access to the following skills:\n\n{skills_str}\n\n"
        "If a skill matches the user's request, call the Skill tool with its name "
        "and follow the instructions it returns."
    )


def build_system_prompt(  # noqa: PLR0913
    *,
    workspace_root: Path | None = None,
    registry: ToolRegistry | None = None,
    skills: Mapping[str, Skill] | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
    extra_files: Sequence[Path] = (),
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
    workspace_env: WorkspaceEnvironment | None = None,
    instructions: LoadedInstructions | None = None,
) -> SystemPrompt:
    """Assemble the complete static-first system prompt for a session."""
    workspace = workspace_env or collect_workspace_environment(workspace_root)
    loaded_instructions = (
        instructions
        if instructions is not None
        else load_instructions(
            workspace.workspace_root,
            git_root=workspace.git_root,
            resolve_git_root=False,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            extra_files=extra_files,
            max_file_chars=max_file_chars,
            max_total_chars=max_total_chars,
        )
    )
    tool_names = [tool.name for tool in registry] if registry is not None else ()
    static_prefix = build_static_prefix(tool_names)
    dynamic_context = _build_dynamic_context(workspace, loaded_instructions, skills)
    return SystemPrompt(static_prefix, dynamic_context, workspace, loaded_instructions)


def _build_dynamic_context(
    workspace: WorkspaceEnvironment,
    instructions: LoadedInstructions,
    skills: Mapping[str, Skill] | None,
) -> str:
    parts = [
        format_workspace_section(workspace),
        format_instructions_section(
            instructions,
            workspace_root=workspace.workspace_root,
            git_root=workspace.git_root,
        ),
        format_skills_section(skills) if skills else "",
    ]
    return "\n\n".join(part for part in parts if part)


def _tool_guidance_lines(tool_set: set[str]) -> list[str]:
    lines: list[str] = []
    if "Read" in tool_set:
        lines.append(
            "- Prefer `Read` over shell `cat`/`head`/`tail`; use `offset` and `limit` for large files."
        )
    lines.extend(_edit_write_guidance(tool_set))
    lines.extend(_glob_grep_guidance(tool_set))
    if "LSP" in tool_set:
        lines.append(
            "- Use `LSP` for definitions, references, hover info, and diagnostics when available."
        )
    if "Bash" in tool_set:
        lines.append(
            "- Use `Bash` for tests, builds, git, and commands not covered by dedicated tools; avoid destructive commands unless requested."
        )
    if "TaskOutput" in tool_set or "TaskStop" in tool_set:
        lines.append(
            "- For long-running commands (dev servers, watchers, large test suites), pass `run_in_background: true` to `Bash`, inspect status and incremental logs with `TaskOutput`, and terminate them with `TaskStop`."
        )
    if "Skill" in tool_set:
        lines.append("- Use `Skill` when a listed skill matches the user's request.")
    lines.extend(_extra_tool_guidance(tool_set))
    return lines


def _extra_tool_guidance(tool_set: set[str]) -> list[str]:
    lines: list[str] = []
    if "Subagent" in tool_set:
        lines.append(
            '- Use `Subagent` to delegate focused research or bounded subtasks in an isolated context when you want a concise answer without filling the main conversation; pass `allowed_tools` (e.g. `["Read", "Glob", "Grep", "LSP"]`) for read-only exploration.'
        )
    if "AskQuestion" in tool_set:
        lines.append(
            "- Use `AskQuestion` when requirements are genuinely ambiguous and you need the user to choose among options or supply missing details before proceeding."
        )
    if "Todo" in tool_set:
        lines.append(
            "- Use `Todo` to maintain an ordered checklist (`pending`, `in_progress`, `done`) for multi-step tasks and update statuses as you progress."
        )
    if "WebFetch" in tool_set:
        lines.append(
            "- Prefer `WebFetch` over shell `curl`/`wget` to read public HTTP/HTTPS URLs as Markdown."
        )
    if "WebSearch" in tool_set:
        lines.append(
            "- Use `WebSearch` to look up online documentation or recent information when configured."
        )
    if any(name.startswith("mcp__") for name in tool_set):
        lines.append(
            "- External MCP tools are namespaced as `mcp__<server>__<tool>`; use them when they match the user's request and follow their declared schemas."
        )
    return lines


def _edit_write_guidance(tool_set: set[str]) -> list[str]:
    match ("Edit" in tool_set, "Write" in tool_set):
        case (True, True):
            return [
                "- Prefer `Edit` for targeted changes to existing files (read first) and `Write` for new files or full rewrites."
            ]
        case (True, False):
            return ["- Use `Edit` for targeted changes to existing files after reading them."]
        case (False, True):
            return ["- Use `Write` to create new files or perform full rewrites."]
        case _:
            return []


def _glob_grep_guidance(tool_set: set[str]) -> list[str]:
    match ("Glob" in tool_set, "Grep" in tool_set):
        case (True, True):
            return [
                "- Prefer `Glob` for file matching and `Grep` for content search over shell `find`/`grep`."
            ]
        case (True, False):
            return ["- Prefer `Glob` for file matching over shell `find`."]
        case (False, True):
            return ["- Prefer `Grep` for content search over shell `grep`."]
        case _:
            return []


def _instruction_heading(entry: InstructionFile, base_dir: Path | None) -> str:
    if entry.scope == "user":
        return f"User Global Instructions ({entry.path})"
    if base_dir is not None:
        try:
            rel = entry.path.resolve().relative_to(base_dir).as_posix()
        except ValueError:
            pass
        else:
            return f"Project Instructions ({rel})"
    return f"Project Instructions ({entry.path})"
