from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools.protocol import RiskTier, SubagentRunner, ToolContext
from the_harness.utils.skill_utils import identified_claude_skills
from the_harness.utils.string_utils import optional_str, require_str


class SkillTool:
    """Tool that loads a skill or runs a forked skill via ``ctx.subagent_runner``."""

    name: str = "Skill"
    description: str = (
        "Load a skill's instructions into the conversation. Skills that run in a "
        "forked context are executed by a subagent and return its output instead."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string", "description": "The name of the skill to use"},
            "args": {"type": "string", "description": "Optional arguments for the skill"},
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Resolve and execute the named skill relative to ``ctx.workspace_root``."""
        name = require_str(args, "name")
        raw_args = optional_str(args, "args")
        return exec(
            name,
            raw_args,
            workspace_root=ctx.workspace_root,
            subagent_runner=ctx.subagent_runner,
        )


def exec(
    name: str,
    args: str | None,
    workspace_root: Path | None = None,
    subagent_runner: SubagentRunner | None = None,
) -> str:
    """Load and render a named skill, delegating forked skills to ``subagent_runner``."""
    skills = identified_claude_skills(workspace_root=workspace_root)
    if name in skills:
        arguments = args if args else ""
        return skills[name].skill_details(arguments, subagent_runner=subagent_runner)

    return f"Error: skill with {name} not found"
