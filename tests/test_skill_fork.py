import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.skills.loader import identified_claude_skills
from the_harness.skills.skill import Skill
from the_harness.tools.protocol import ToolContext


class TestSkillFork:
    def _skill(self, body: str, context: str = "") -> Skill:
        return Skill(
            name="demo", description="demo", path=Path("SKILL.md"), body=body, context=context
        )

    def test_rejects_invalid_context(self) -> None:
        with pytest.raises(ValueError, match="Invalid skill context"):
            self._skill("body", context="spawn")

    def test_inline_skill_returns_body(self) -> None:
        calls: list[str] = []
        assert (
            self._skill("do $ARGUMENTS").skill_details("it", subagent_runner=calls.append)
            == "do it"
        )
        assert calls == []

    def test_forked_skill_runs_body_via_subagent_runner(self) -> None:
        seen: list[str] = []

        def fake_runner(body: str) -> str:
            seen.append(body)
            return "sub output"

        result = self._skill("do $ARGUMENTS", context="fork").skill_details(
            "it", subagent_runner=fake_runner
        )

        assert result == "sub output"
        assert seen == ["do it"]

    def test_forked_skill_reports_missing_subagent_runner(self) -> None:
        result = self._skill("body", context="fork").skill_details("")
        assert "not configured" in result

    def test_forked_skill_reports_incomplete_subagent(self) -> None:
        result = self._skill("body", context="fork").skill_details(
            "", subagent_runner=lambda _: None
        )

        assert "did not complete" in result

    def test_subagent_messages_include_skills_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "helper"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: helper\ndescription: helps\n---\nbody\n", encoding="utf-8"
        )
        monkeypatch.setattr(
            harness_module, "identified_claude_skills", lambda: identified_claude_skills(tmp_path)
        )

        messages = app.subagent_messages("task")

        assert [m["role"] for m in messages] == ["system", "system", "user"]
        assert messages[0]["content"] == harness_module.SUBAGENT_SYSTEM_PROMPT
        assert "- helper: helps" in messages[1]["content"]
        assert messages[2]["content"] == "task"

    def test_forked_skill_uses_agent_loop(self, tmp_path: Path, mock_api_key: None) -> None:
        skill_dir = tmp_path / ".claude" / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: demo\ncontext: fork\n---\nsummarize\n",
            encoding="utf-8",
        )

        async def _stream():
            delta = SimpleNamespace(
                content="forked done", tool_calls=None, refusal=None, model_extra=None
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            create = AsyncMock(return_value=_stream())
            mock_client.return_value.chat.completions.create = create
            config = load_config()
            client = harness_module.build_async_client(config)
            harness = harness_module.Harness(
                config=config,
                workspace_root=tmp_path,
                registry=harness_module._DEFAULT_REGISTRY,
                max_turns=harness_module.DEFAULT_MAX_TURNS,
            )
            runner = harness.make_subagent_runner(client=client)
            ctx = ToolContext(workspace_root=tmp_path, subagent_runner=runner)
            result = asyncio.run(
                harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "demo"}', ctx)
            )

        assert result == "forked done"
        messages = create.call_args.kwargs["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert harness_module.SUBAGENT_SYSTEM_PROMPT in messages[0]["content"]
        assert "- demo: demo" in messages[0]["content"]
        assert messages[-1] == {"role": "user", "content": "summarize"}

    def test_loads_context_from_frontmatter(self, tmp_path: Path) -> None:
        specs = {
            "forked": "context: fork\n",
            "blank": "context:\n",
            "omitted": "",
            "invalid": "context: spawn\n",
            "non_str": "context: [fork]\n",
        }
        for name, line in specs.items():
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: d\n{line}---\nbody\n", encoding="utf-8"
            )

        skills = identified_claude_skills(tmp_path)

        assert sorted(skills) == ["blank", "forked", "omitted"]
        assert skills["forked"].is_forked() is True
        assert skills["blank"].context == ""
        assert skills["omitted"].context == ""
