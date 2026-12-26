from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from the_harness.tools.lsp import LSPTool

RiskTier = Literal["read_only", "write", "execute"]
ToolOutputStream = Literal["stdout", "stderr"]
ToolOutputCallback = Callable[[ToolOutputStream, str], Awaitable[None] | None]
SubagentRunner = Callable[[str], Awaitable[str | None]]


@dataclass(frozen=True)
class FileSnapshot:
    """Recorded filesystem metadata and content hash for stale-read detection."""

    mtime_ns: int
    size: int
    sha256: str


@dataclass
class ToolContext:
    """Runtime dependencies passed to every tool execution."""

    workspace_root: Path = field(default_factory=Path.cwd)
    lsp_tool: LSPTool | None = None
    subagent_runner: SubagentRunner | None = None
    on_tool_output: ToolOutputCallback | None = None
    file_snapshots: dict[Path, FileSnapshot] = field(default_factory=dict)


class Tool(Protocol):
    """Unified interface for agent-callable tools."""

    name: str
    description: str
    parameters: dict[str, Any]
    risk_tier: RiskTier

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute the tool with parsed arguments and runtime context."""
        ...
