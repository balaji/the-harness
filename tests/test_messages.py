import asyncio
from pathlib import Path

import pytest

from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.skills.loader import identified_claude_skills


class TestMessages:
    @pytest.fixture(autouse=True)
    def _isolate_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = load_config(
            cwd=Path("/nonexistent/workspace"),
            user_config_path=Path("/nonexistent/user.toml"),
            project_config_path=Path("/nonexistent/project.toml"),
            env={"OPENROUTER_API_KEY": "test-key"},
        )
        monkeypatch.setattr(harness_module, "load_config", lambda **_kwargs: cfg)

    def _use_skills(self, monkeypatch: pytest.MonkeyPatch, skills_dir: Path) -> None:
        monkeypatch.setattr(
            harness_module,
            "identified_claude_skills",
            lambda: identified_claude_skills(skills_dir),
        )

    def test_slash_command_inserts_body_before_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nfollow these steps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(harness_module.Harness().initialize_messages("/demo /demo now"))

        assert [message["role"] for message in messages] == ["system", "user"]
        assert "## Core Guidelines" in messages[0]["content"]
        assert (
            "You have access to the following skills:\n\n- demo: does things\n\n"
            "If a skill matches the user's request, call the Skill tool with its name "
            "and follow the instructions it returns."
        ) in messages[0]["content"]
        assert messages[1]["content"] == "follow these steps\n\nARGUMENTS: now"

    def test_non_leading_slash_command_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nfollow these steps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        prompt = "please /demo now"
        messages = asyncio.run(harness_module.Harness().initialize_messages(prompt))

        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == prompt

    def test_empty_body_is_still_attached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "empty"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: empty\ndescription: no steps\n---\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(harness_module.Harness().initialize_messages("/empty"))

        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == ""

    def test_paths_and_unknown_commands_add_no_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nsteps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        for prompt in ("read /tmp/foo and /missing", "/missing hello"):
            messages = asyncio.run(harness_module.Harness().initialize_messages(prompt))
            assert [message["role"] for message in messages] == ["system", "user"]
            assert messages[1]["content"] == prompt

    def test_stacked_slash_commands_share_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("first", "second", "third"):
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} skill\n---\n{name}: $ARGUMENTS\n",
                encoding="utf-8",
            )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(
            harness_module.Harness().initialize_messages("/first /second /third shared context")
        )

        assert messages[1]["content"] == (
            "first: shared context\nsecond: shared context\nthird: shared context"
        )

    def test_later_slash_command_is_treated_as_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("first", "second"):
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} skill\n---\n{name}: $ARGUMENTS\n",
                encoding="utf-8",
            )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(
            harness_module.Harness().initialize_messages("/first some context /second")
        )

        assert messages[1]["content"] == "first: some context /second"

    def test_unknown_leading_slash_token_stays_in_arguments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: demo skill\n---\ndemo: $ARGUMENTS\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(harness_module.Harness().initialize_messages("/demo /missing hello"))
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == "demo: /missing hello"

        ignored = asyncio.run(harness_module.Harness().initialize_messages("/missing /demo hello"))
        assert [message["role"] for message in ignored] == ["system", "user"]
        assert ignored[1]["content"] == "/missing /demo hello"

    def test_skill_without_placeholder_appends_arguments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "fix-issue"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: fix-issue\ndescription: fixes an issue\n---\nFix the issue carefully.\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        with_args = asyncio.run(harness_module.Harness().initialize_messages("/fix-issue 123"))
        assert [message["role"] for message in with_args] == ["system", "user"]
        assert with_args[1]["content"] == "Fix the issue carefully.\n\nARGUMENTS: 123"

        without_args = asyncio.run(harness_module.Harness().initialize_messages("/fix-issue"))
        assert [message["role"] for message in without_args] == ["system", "user"]
        assert without_args[1]["content"] == "Fix the issue carefully."

    def test_named_arguments_skill_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "greet"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: greet\n"
            "description: greet user\n"
            "arguments: [name, age]\n"
            "---\n"
            "Hello $name, age $age ($0 / $ARGUMENTS)\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(harness_module.Harness().initialize_messages("/greet Alice 30"))

        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == "Hello Alice, age 30 ($0 / $ARGUMENTS)"

    def test_stacked_named_and_positional_skills(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        greet_dir = tmp_path / "greet"
        greet_dir.mkdir()
        (greet_dir / "SKILL.md").write_text(
            "---\nname: greet\ndescription: greet\narguments: [name, age]\n---\n$name is $age\n",
            encoding="utf-8",
        )
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        (log_dir / "SKILL.md").write_text(
            "---\nname: log\ndescription: log\n---\nlog: $ARGUMENTS\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = asyncio.run(harness_module.Harness().initialize_messages("/greet /log Alice 30"))

        assert messages[1]["content"] == "Alice is 30\nlog: Alice 30"
