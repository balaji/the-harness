from typing import TYPE_CHECKING

from the_harness.tools._background import (
    BackgroundLogSlice,
    BackgroundTaskError,
    BackgroundTaskInfo,
    BackgroundTaskManager,
    BackgroundTaskStatus,
)
from the_harness.tools._sandbox import (
    SANDBOX_WARNING_PREFIX,
    SandboxMissingBinaryPolicy,
    SandboxResolution,
    SandboxSpec,
    build_bwrap_args,
    build_seatbelt_profile,
    prepare_sandbox_execution,
)
from the_harness.tools._web_search_providers import (
    SearchResult,
    WebSearchProvider,
    WebSearchUnavailableError,
    build_web_search_provider,
)
from the_harness.tools.ask_question import AskQuestionTool
from the_harness.tools.background import TaskOutputTool, TaskStopTool
from the_harness.tools.bash import BashTool
from the_harness.tools.edit import EditTool
from the_harness.tools.glob import GlobTool
from the_harness.tools.grep import GrepTool
from the_harness.tools.lsp import LSPDispatchTool
from the_harness.tools.mcp import MCPTool, build_mcp_tools
from the_harness.tools.protocol import (
    FileSnapshot,
    RiskTier,
    SubagentRunner,
    TodoUpdateCallback,
    Tool,
    ToolContext,
    ToolOutputCallback,
    ToolOutputStream,
)
from the_harness.tools.read import ReadTool
from the_harness.tools.registry import ToolRegistry
from the_harness.tools.skill import SkillTool
from the_harness.tools.subagent import (
    DEFAULT_SUBAGENT_MAX_TURNS,
    MAX_SUBAGENT_TURNS,
    SubagentTool,
)
from the_harness.tools.todo import TodoTool
from the_harness.tools.web_fetch import WebFetchTool
from the_harness.tools.web_search import WebSearchTool
from the_harness.tools.write import WriteTool

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionToolUnionParam


def build_default_registry() -> ToolRegistry:
    """Create a ``ToolRegistry`` populated with the built-in harness tools."""
    return ToolRegistry(
        [
            ReadTool(),
            WriteTool(),
            EditTool(),
            GlobTool(),
            GrepTool(),
            BashTool(),
            TaskOutputTool(),
            TaskStopTool(),
            SkillTool(),
            SubagentTool(),
            LSPDispatchTool(),
            WebFetchTool(),
            WebSearchTool(),
            AskQuestionTool(),
            TodoTool(),
        ]
    )


TOOLS_CATALOG: list[ChatCompletionToolUnionParam] = build_default_registry().catalog()

__all__ = [
    "DEFAULT_SUBAGENT_MAX_TURNS",
    "MAX_SUBAGENT_TURNS",
    "SANDBOX_WARNING_PREFIX",
    "TOOLS_CATALOG",
    "AskQuestionTool",
    "BackgroundLogSlice",
    "BackgroundTaskError",
    "BackgroundTaskInfo",
    "BackgroundTaskManager",
    "BackgroundTaskStatus",
    "FileSnapshot",
    "MCPTool",
    "RiskTier",
    "SandboxMissingBinaryPolicy",
    "SandboxResolution",
    "SandboxSpec",
    "SearchResult",
    "SubagentRunner",
    "SubagentTool",
    "TaskOutputTool",
    "TaskStopTool",
    "TodoTool",
    "TodoUpdateCallback",
    "Tool",
    "ToolContext",
    "ToolOutputCallback",
    "ToolOutputStream",
    "ToolRegistry",
    "WebFetchTool",
    "WebSearchProvider",
    "WebSearchTool",
    "WebSearchUnavailableError",
    "build_bwrap_args",
    "build_default_registry",
    "build_mcp_tools",
    "build_seatbelt_profile",
    "build_web_search_provider",
    "prepare_sandbox_execution",
]
