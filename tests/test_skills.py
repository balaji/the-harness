from typing import TYPE_CHECKING

from the_harness.skills.loader import default_user_skills_dir, identified_claude_skills

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestSkills:
    def test_loads_valid_skills_and_skips_broken_ones(self, tmp_path: Path) -> None:
        good = tmp_path / "good"
        good.mkdir()
        skill_file = good / "SKILL.md"
        skill_file.write_text(
            "---\nname: demo\ndescription: does things\n---\nbody\n",
            encoding="utf-8",
        )
        broken = tmp_path / "broken"
        broken.mkdir()
        (broken / "SKILL.md").write_text("---\n: :\n---\n", encoding="utf-8")
        skipped = tmp_path / "nameless"
        skipped.mkdir()
        (skipped / "SKILL.md").write_text(
            "---\nname: 1\ndescription: nope\n---\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert list(skills) == ["demo"]
        assert skills["demo"].name == "demo"
        assert skills["demo"].description == "does things"
        assert skills["demo"].path == skill_file
        assert skills["demo"].body == "body"

    def test_keeps_empty_body(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "empty"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: empty\ndescription: no steps\n---\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert skills["empty"].body == ""

    def test_loads_named_arguments_from_frontmatter(self, tmp_path: Path) -> None:
        inline = tmp_path / "inline"
        inline.mkdir()
        (inline / "SKILL.md").write_text(
            "---\nname: inline\ndescription: inline args\narguments: [name, age]\n---\nhi\n",
            encoding="utf-8",
        )
        block = tmp_path / "block"
        block.mkdir()
        (block / "SKILL.md").write_text(
            "---\n"
            "name: block\n"
            "description: block args\n"
            "arguments:\n"
            "  - first_name\n"
            "  - file-path\n"
            "---\n"
            "hi\n",
            encoding="utf-8",
        )
        empty_list = tmp_path / "empty_list"
        empty_list.mkdir()
        (empty_list / "SKILL.md").write_text(
            "---\nname: empty_list\ndescription: empty list\narguments: []\n---\nhi\n",
            encoding="utf-8",
        )
        null_args = tmp_path / "null_args"
        null_args.mkdir()
        (null_args / "SKILL.md").write_text(
            "---\nname: null_args\ndescription: null args\narguments:\n---\nhi\n",
            encoding="utf-8",
        )
        omitted = tmp_path / "omitted"
        omitted.mkdir()
        (omitted / "SKILL.md").write_text(
            "---\nname: omitted\ndescription: omitted args\n---\nhi\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert skills["inline"].arguments == ("name", "age")
        assert skills["block"].arguments == ("first_name", "file-path")
        assert skills["empty_list"].arguments == ()
        assert skills["null_args"].arguments == ()
        assert skills["omitted"].arguments == ()

    def test_skips_skills_with_invalid_arguments(self, tmp_path: Path) -> None:
        valid = tmp_path / "valid"
        valid.mkdir()
        (valid / "SKILL.md").write_text(
            "---\nname: valid\ndescription: valid skill\narguments: [name]\n---\nhi $name\n",
            encoding="utf-8",
        )

        invalid_specs = {
            "non_list": "arguments: name",
            "non_str": "arguments: [name, 123]",
            "empty_str": 'arguments: [""]',
            "numeric": 'arguments: ["0"]',
            "whitespace": 'arguments: ["foo bar"]',
            "leading_hyphen": 'arguments: ["-a"]',
            "trailing_hyphen": 'arguments: ["a-"]',
            "duplicate": "arguments: [name, name]",
        }
        for folder, arg_line in invalid_specs.items():
            skill_dir = tmp_path / folder
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {folder}\ndescription: invalid\n{arg_line}\n---\nbody\n",
                encoding="utf-8",
            )

        skills = identified_claude_skills(tmp_path)

        assert list(skills) == ["valid"]

    def test_discovers_skills_from_agents_dir(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / ".agents" / "skills" / "agent-skill"
        skill_dir.mkdir(parents=True)
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(
            "---\nname: agent-skill\ndescription: from agents\n---\nbody\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(workspace_root=tmp_path)

        assert list(skills) == ["agent-skill"]
        assert skills["agent-skill"].path == skill_file

    def test_merges_claude_and_agents_skills_with_agents_precedence(self, tmp_path: Path) -> None:
        for base, name, desc in (
            (".claude/skills", "only-claude", "claude only"),
            (".claude/skills", "shared", "from claude"),
            (".agents/skills", "only-agents", "agents only"),
            (".agents/skills", "shared", "from agents"),
        ):
            skill_dir = tmp_path / base / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\n{desc}\n",
                encoding="utf-8",
            )

        skills = identified_claude_skills(workspace_root=tmp_path)

        assert sorted(skills) == ["only-agents", "only-claude", "shared"]
        assert skills["shared"].description == "from agents"
        assert skills["shared"].body == "from agents"

    def test_discovers_user_global_skills_with_lowest_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home"
        workspace = tmp_path / "repo"
        global_root = fake_home / ".config" / "the-harness" / "skills"
        for root, name, desc in (
            (global_root, "only-global", "global only"),
            (global_root, "shared-claude", "from global"),
            (global_root, "shared-all", "from global"),
            (workspace / ".claude" / "skills", "shared-claude", "from claude"),
            (workspace / ".claude" / "skills", "shared-all", "from claude"),
            (workspace / ".agents" / "skills", "shared-all", "from agents"),
        ):
            skill_dir = root / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\n{desc}\n",
                encoding="utf-8",
            )

        monkeypatch.setattr("pathlib.Path.home", classmethod(lambda _cls: fake_home))
        assert default_user_skills_dir() == global_root

        skills = identified_claude_skills(workspace_root=workspace)

        assert sorted(skills) == ["only-global", "shared-all", "shared-claude"]
        assert skills["only-global"].description == "global only"
        assert skills["shared-claude"].description == "from claude"
        assert skills["shared-all"].description == "from agents"

        no_global = identified_claude_skills(workspace_root=workspace, include_user_global=False)
        assert sorted(no_global) == ["shared-all", "shared-claude"]

        explicit_only = identified_claude_skills(workspace / ".claude" / "skills")
        assert sorted(explicit_only) == ["shared-all", "shared-claude"]

    def test_loads_global_skills_from_user_config_dir_override(self, tmp_path: Path) -> None:
        user_config_dir = tmp_path / "user-cfg"
        workspace = tmp_path / "repo"
        global_dir = user_config_dir / "skills" / "personal"
        global_dir.mkdir(parents=True)
        (global_dir / "SKILL.md").write_text(
            "---\nname: personal\ndescription: personal skill\n---\nhi\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(
            workspace_root=workspace,
            user_config_dir=user_config_dir,
        )

        assert list(skills) == ["personal"]

    def test_loads_valid_allowed_tools_and_model_frontmatter(self, tmp_path: Path) -> None:
        specs = {
            "inline": "allowed-tools: [Read, Grep, Read]\nmodel: openai:gpt-4o\n",
            "block": "allowed-tools:\n  - Read\n  - Glob\nmodel: anthropic/claude-haiku-4.5\n",
            "empty_list": "allowed-tools: []\n",
            "null_fields": "allowed-tools:\nmodel:\n",
            "omitted": "",
        }
        for name, extra in specs.items():
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: desc\n{extra}---\nbody\n",
                encoding="utf-8",
            )

        skills = identified_claude_skills(tmp_path)

        assert skills["inline"].allowed_tools == ("Read", "Grep")
        assert skills["inline"].model == "openai:gpt-4o"
        assert skills["block"].allowed_tools == ("Read", "Glob")
        assert skills["block"].model == "anthropic/claude-haiku-4.5"
        assert skills["empty_list"].allowed_tools == ()
        assert skills["empty_list"].model is None
        assert skills["null_fields"].allowed_tools is None
        assert skills["null_fields"].model is None
        assert skills["omitted"].allowed_tools is None
        assert skills["omitted"].model is None

    def test_skips_skills_with_invalid_allowed_tools_or_model(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        valid = tmp_path / "valid"
        valid.mkdir()
        (valid / "SKILL.md").write_text(
            "---\nname: valid\ndescription: valid\nallowed-tools: [Read]\nmodel: gpt-4o\n---\nok\n",
            encoding="utf-8",
        )
        invalid_specs = {
            "tools_str": "allowed-tools: Read",
            "tools_non_str": "allowed-tools: [Read, 123]",
            "tools_empty": 'allowed-tools: [""]',
            "tools_space": 'allowed-tools: ["Read File"]',
            "model_int": "model: 123",
            "model_list": "model: [gpt-4o]",
            "model_empty": 'model: ""',
            "model_blank": 'model: "   "',
            "model_space": 'model: "gpt 4o"',
        }
        for folder, line in invalid_specs.items():
            skill_dir = tmp_path / folder
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {folder}\ndescription: invalid\n{line}\n---\nbody\n",
                encoding="utf-8",
            )

        with caplog.at_level("WARNING", logger="the_harness.skills.loader"):
            skills = identified_claude_skills(tmp_path)

        assert list(skills) == ["valid"]
        assert len(caplog.records) == len(invalid_specs)
