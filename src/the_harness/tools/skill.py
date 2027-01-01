from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.skills.loader import identified_claude_skills
from the_harness.utils.text import optional_str, require_str

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext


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
        skills = identified_claude_skills(
            workspace_root=ctx.workspace_root,
            user_config_dir=ctx.user_config_dir,
            include_user_global=ctx.include_user_global,
            extra_dirs=ctx.extra_skill_dirs,
        )
        if name in skills:
            arguments = raw_args or ""
            return await skills[name].resolve(arguments, subagent_runner=ctx.subagent_runner)
        return f"Error: skill with {name} not found"
