from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletionMessage

from the_harness import app
from the_harness.skills.skill import Skill
from the_harness.utils.skill_utils import identified_claude_skills


class TestSkillFork:
    def _skill(self, body: str, context: str = "") -> Skill:
        return Skill(
            name="demo", description="demo", path=Path("SKILL.md"), body=body, context=context
        )

    def test_rejects_invalid_context(self) -> None:
        with pytest.raises(ValueError):
            self._skill("body", context="spawn")

    def test_inline_skill_returns_body(self) -> None:
        with patch.object(app, "run_agent") as run_agent:
            assert self._skill("do $ARGUMENTS").skill_details("it") == "do it"
        run_agent.assert_not_called()

    def test_forked_skill_runs_body_in_fresh_conversation(self) -> None:
        with patch.object(app, "run_agent", return_value="sub output") as run_agent:
            result = self._skill("do $ARGUMENTS", context="fork").skill_details("it")

        assert result == "sub output"
        run_agent.assert_called_once()
        messages = run_agent.call_args.args[0]
        assert messages[0] == {"role": "system", "content": app.SUBAGENT_SYSTEM_PROMPT}
        assert [m["role"] for m in messages[1:-1]] == ["system"] * (len(messages) - 2)
        assert messages[-1] == {"role": "user", "content": "do it"}

    def test_forked_skill_reports_incomplete_subagent(self) -> None:
        with patch.object(app, "run_agent", return_value=None):
            result = self._skill("body", context="fork").skill_details("")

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
            app, "identified_claude_skills", lambda: identified_claude_skills(tmp_path)
        )

        messages = app.subagent_messages("task")

        assert [m["role"] for m in messages] == ["system", "system", "user"]
        assert messages[0]["content"] == app.SUBAGENT_SYSTEM_PROMPT
        assert "- helper: helps" in messages[1]["content"]
        assert messages[2]["content"] == "task"

    def test_subagent_messages_include_skills_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "helper"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: helper\ndescription: helps\n---\nbody\n", encoding="utf-8"
        )
        monkeypatch.setattr(app, "identified_claude_skills", lambda: identified_claude_skills(tmp_path))

        messages = app.subagent_messages("task")

        assert [m["role"] for m in messages] == ["system", "system", "user"]
        assert messages[0]["content"] == app.SUBAGENT_SYSTEM_PROMPT
        assert "- helper: helps" in messages[1]["content"]
        assert messages[2]["content"] == "task"

    def test_forked_skill_uses_agent_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        done = ChatCompletionMessage(role="assistant", content="forked done")
        monkeypatch.setattr(app, "API_KEY", "test-key")
        monkeypatch.setattr(app, "identified_claude_skills", dict)
        monkeypatch.setattr(app, "identified_claude_skills", lambda: {})
        with patch.object(app, "OpenAI") as mock_client:
            create = mock_client.return_value.chat.completions.create
            create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=done)]
            )
            result = self._skill("summarize", context="fork").skill_details("")

        assert result == "forked done"
        assert create.call_args.kwargs["messages"] == [
            {"role": "system", "content": app.SUBAGENT_SYSTEM_PROMPT},
            {"role": "user", "content": "summarize"},
        ]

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
