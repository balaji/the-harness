from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from the_harness.skills.skill import AsyncSubagentRunner as SubagentRunner
from the_harness.tools._sandbox import SandboxSpec
from the_harness.utils.files import FileSnapshot
from the_harness.utils.images import DEFAULT_MAX_IMAGE_BYTES, ImagePayload
from the_harness.utils.todos import TodoItem

if TYPE_CHECKING:
    from the_harness.tools._background import BackgroundTaskManager
    from the_harness.tools._web_search_providers import WebSearchProvider
    from the_harness.tools.lsp import LSPTool
    from the_harness.tools.user_input import UserInputCallback

RiskTier = Literal["read_only", "write", "execute"]
ToolOutputStream = Literal["stdout", "stderr"]
ToolOutputCallback = Callable[[ToolOutputStream, str], Awaitable[None] | None]
TodoUpdateCallback = Callable[[tuple[TodoItem, ...]], Awaitable[None] | None]

__all__ = [
    "FileSnapshot",
    "RiskTier",
    "SubagentRunner",
    "TodoUpdateCallback",
    "Tool",
    "ToolContext",
    "ToolOutputCallback",
    "ToolOutputStream",
]


@dataclass
class ToolContext:
    """Runtime dependencies passed to every tool execution."""

    workspace_root: Path = field(default_factory=Path.cwd)
    lsp_tool: LSPTool | None = None
    web_search_provider: WebSearchProvider | None = None
    background_tasks: BackgroundTaskManager | None = None
    subagent_runner: SubagentRunner | None = None
    on_tool_output: ToolOutputCallback | None = None
    user_input_callback: UserInputCallback | None = None
    todos: list[TodoItem] = field(default_factory=list)
    on_todo_update: TodoUpdateCallback | None = None
    file_snapshots: dict[Path, FileSnapshot] = field(default_factory=dict)
    allowed_read_paths: set[Path] = field(default_factory=set)
    supports_vision: bool = True
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    result_images: list[ImagePayload] = field(default_factory=list)
    user_config_dir: Path | None = None
    include_user_global: bool = True
    extra_skill_dirs: tuple[Path, ...] = ()
    sandbox: SandboxSpec = field(default_factory=SandboxSpec)


class Tool(Protocol):
    """Unified interface for agent-callable tools."""

    name: str
    description: str
    parameters: dict[str, Any]
    risk_tier: RiskTier

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute the tool with parsed arguments and runtime context."""
        ...
