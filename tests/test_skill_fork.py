import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from evals.harness import _make_subagent_runner as eval_make_subagent_runner
from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.skills.loader import identified_claude_skills
from the_harness.skills.skill import Skill, SubagentOptions
from the_harness.tools.protocol import ToolContext
from the_harness.tools.registry import ToolRegistry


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
        monkeypatch.setattr(
            harness_module,
            "load_config",
            lambda **_kwargs: load_config(
                cwd=tmp_path,
                user_config_path=Path("/nonexistent/user.toml"),
                project_config_path=Path("/nonexistent/project.toml"),
                env={"OPENROUTER_API_KEY": "test-key"},
            ),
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
            config = load_config(cwd=tmp_path)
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

    def test_skill_validates_allowed_tools_and_model(self) -> None:
        with pytest.raises(ValueError, match="allowed-tools"):
            Skill(
                name="bad",
                description="bad",
                path=Path("SKILL.md"),
                body="body",
                allowed_tools=("Read File",),
            )
        with pytest.raises(ValueError, match="skill model"):
            Skill(
                name="bad",
                description="bad",
                path=Path("SKILL.md"),
                body="body",
                model="gpt 4o",
            )

    def test_forked_skill_passes_subagent_options(self) -> None:
        captured: list[tuple[str, SubagentOptions | None]] = []

        async def _runner(body: str, *, options: SubagentOptions | None = None) -> str:
            captured.append((body, options))
            return "ok"

        skill = Skill(
            name="audit",
            description="audit",
            path=Path("SKILL.md"),
            body="check repo",
            context="fork",
            allowed_tools=("Read", "Grep"),
            model="openai:gpt-4o",
        )

        result = asyncio.run(skill.resolve("", subagent_runner=_runner))

        assert result == "ok"
        assert captured == [
            ("check repo", SubagentOptions(allowed_tools=("Read", "Grep"), model="openai:gpt-4o"))
        ]

    def test_inline_skill_prepends_allowed_tools_notice(self) -> None:
        skill = Skill(
            name="readonly",
            description="readonly",
            path=Path("SKILL.md"),
            body="inspect files",
            allowed_tools=("Read", "Glob"),
        )
        assert asyncio.run(skill.resolve("")) == (
            "Allowed tools for this skill: Read, Glob\n\ninspect files"
        )
        empty = Skill(
            name="notools",
            description="notools",
            path=Path("SKILL.md"),
            body="answer directly",
            allowed_tools=(),
        )
        assert asyncio.run(empty.resolve("")) == (
            "Allowed tools for this skill: (none)\n\nanswer directly"
        )

    def test_forked_skill_enforces_allowed_tools_and_omits_empty_catalog(
        self, tmp_path: Path, mock_api_key: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        skills_root = tmp_path / ".claude" / "skills"
        restricted_dir = skills_root / "only-read"
        restricted_dir.mkdir(parents=True)
        (restricted_dir / "SKILL.md").write_text(
            "---\nname: only-read\ndescription: d\ncontext: fork\n"
            "allowed-tools: [Read, NonExistent]\n---\ninspect\n",
            encoding="utf-8",
        )
        none_dir = skills_root / "no-tools"
        none_dir.mkdir(parents=True)
        (none_dir / "SKILL.md").write_text(
            "---\nname: no-tools\ndescription: d\ncontext: fork\nallowed-tools: []\n---\nanswer\n",
            encoding="utf-8",
        )

        async def _text_stream(text: str):
            delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            create = AsyncMock(
                side_effect=[_text_stream("read only done"), _text_stream("no tools done")]
            )
            mock_client.return_value.chat.completions.create = create
            config = load_config(cwd=tmp_path)
            client = harness_module.build_async_client(config)
            harness = harness_module.Harness(
                config=config,
                workspace_root=tmp_path,
                registry=harness_module._DEFAULT_REGISTRY,
            )
            runner = harness.make_subagent_runner(client=client, include_user_global=False)
            ctx = ToolContext(
                workspace_root=tmp_path,
                subagent_runner=runner,
                include_user_global=False,
            )
            with caplog.at_level("WARNING", logger="the_harness.harness"):
                res_read = asyncio.run(
                    harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "only-read"}', ctx)
                )
            res_none = asyncio.run(
                harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "no-tools"}', ctx)
            )

        assert res_read == "read only done"
        assert res_none == "no tools done"
        first_tools = [t["function"]["name"] for t in create.call_args_list[0].kwargs["tools"]]
        assert first_tools == ["Read"]
        assert "NonExistent" in caplog.text
        assert "tools" not in create.call_args_list[1].kwargs

    def test_nested_forked_skill_cannot_widen_allowed_tools(
        self, tmp_path: Path, mock_api_key: None
    ) -> None:
        skills_root = tmp_path / ".claude" / "skills"
        for name, tools, body in (
            ("parent", "[Read, Skill]", "call child"),
            ("child", "[Read, Write, Bash]", "child body"),
        ):
            skill_dir = skills_root / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: d\ncontext: fork\n"
                f"allowed-tools: {tools}\n---\n{body}\n",
                encoding="utf-8",
            )

        async def _tool_stream(call_id: str, name: str, args_json: str):
            tc = SimpleNamespace(
                index=0,
                id=call_id,
                function=SimpleNamespace(name=name, arguments=args_json),
            )
            delta = SimpleNamespace(content=None, tool_calls=[tc], refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")],
                usage=None,
            )

        async def _text_stream(text: str):
            delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            create = AsyncMock(
                side_effect=[
                    _tool_stream("c1", "Skill", '{"name": "child"}'),
                    _text_stream("child done"),
                    _text_stream("parent done"),
                ]
            )
            mock_client.return_value.chat.completions.create = create
            config = load_config(cwd=tmp_path)
            client = harness_module.build_async_client(config)
            harness = harness_module.Harness(
                config=config,
                workspace_root=tmp_path,
                registry=harness_module._DEFAULT_REGISTRY,
            )
            runner = harness.make_subagent_runner(client=client, include_user_global=False)
            ctx = ToolContext(
                workspace_root=tmp_path,
                subagent_runner=runner,
                include_user_global=False,
            )
            result = asyncio.run(
                harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "parent"}', ctx)
            )

        assert result == "parent done"
        parent_tools = [t["function"]["name"] for t in create.call_args_list[0].kwargs["tools"]]
        child_tools = [t["function"]["name"] for t in create.call_args_list[1].kwargs["tools"]]
        assert sorted(parent_tools) == ["Read", "Skill"]
        assert child_tools == ["Read"]

    def test_forked_skill_model_override_same_and_cross_provider(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
        skills_root = tmp_path / ".claude" / "skills"
        for name, model in (
            ("same-provider", "openrouter:override/model"),
            ("cross-provider", "openai:gpt-4o-mini"),
            ("cli-backend", "agy:default"),
            ("bad-provider", "nope:model"),
        ):
            skill_dir = skills_root / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: d\ncontext: fork\nmodel: {model}\n---\ntask\n",
                encoding="utf-8",
            )

        async def _text_stream(text: str):
            delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        base_create = AsyncMock(return_value=_text_stream("same done"))
        base_client = SimpleNamespace(
            api_key="or-key",
            chat=SimpleNamespace(completions=SimpleNamespace(create=base_create)),
            close=AsyncMock(),
        )
        cross_create = AsyncMock(return_value=_text_stream("cross done"))
        cross_close = AsyncMock()
        created_configs: list[tuple[str, str]] = []

        def _factory(cfg):
            created_configs.append((cfg.provider, cfg.model))
            return SimpleNamespace(
                api_key="oa-key",
                chat=SimpleNamespace(completions=SimpleNamespace(create=cross_create)),
                close=cross_close,
            )

        config = load_config(
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={"OPENROUTER_API_KEY": "or-key", "OPENAI_API_KEY": "oa-key"},
            cli_overrides={"provider": "openrouter"},
        )
        harness = harness_module.Harness(
            config=config,
            workspace_root=tmp_path,
            registry=harness_module._DEFAULT_REGISTRY,
            client=base_client,  # type: ignore[arg-type]
            client_factory=_factory,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(
            client=base_client,  # type: ignore[arg-type]
            include_user_global=False,
        )
        ctx = ToolContext(
            workspace_root=tmp_path,
            subagent_runner=runner,
            include_user_global=False,
        )

        same_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "same-provider"}', ctx)
        )
        cross_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "cross-provider"}', ctx)
        )
        cli_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "cli-backend"}', ctx)
        )
        bad_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "bad-provider"}', ctx)
        )

        assert same_res == "same done"
        assert base_create.call_args.kwargs["model"] == "override/model"
        assert cross_res == "cross done"
        assert created_configs == [("openai", "gpt-4o-mini")]
        assert cross_create.call_args.kwargs["model"] == "gpt-4o-mini"
        cross_close.assert_awaited_once()
        assert "CLI backend" in cli_res
        assert "invalid skill model override" in bad_res

    def test_prompt_skill_registry_intersects_inline_allowed_tools(self, tmp_path: Path) -> None:
        skills = {
            "a": Skill(
                name="a",
                description="a",
                path=tmp_path / "a.md",
                body="a",
                allowed_tools=("Read", "Grep", "Glob"),
            ),
            "b": Skill(
                name="b",
                description="b",
                path=tmp_path / "b.md",
                body="b",
                allowed_tools=("Grep", "Bash"),
            ),
            "forked": Skill(
                name="forked",
                description="f",
                path=tmp_path / "f.md",
                body="f",
                context="fork",
                allowed_tools=("Read",),
            ),
        }
        base = ToolRegistry(harness_module._DEFAULT_REGISTRY)
        filtered = harness_module._prompt_skill_registry("/a /b /forked go", skills, base)
        assert [t.name for t in filtered] == ["Grep"]

        forked_only = harness_module._prompt_skill_registry("/forked go", skills, base)
        assert forked_only is base

    def test_run_prompt_inline_allowed_tools_restricts_nested_forked_skill(
        self, tmp_path: Path
    ) -> None:
        skills_root = tmp_path / ".claude" / "skills"
        for name, extra, body in (
            ("inline-ro", "allowed-tools: [Read, Skill]\n", "delegate to child-fork"),
            ("child-fork", "context: fork\nallowed-tools: [Read, Write, Bash]\n", "child body"),
        ):
            skill_dir = skills_root / name
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: d\n{extra}---\n{body}\n",
                encoding="utf-8",
            )

        async def _tool_stream(call_id: str, name: str, args_json: str):
            tc = SimpleNamespace(
                index=0,
                id=call_id,
                function=SimpleNamespace(name=name, arguments=args_json),
            )
            delta = SimpleNamespace(content=None, tool_calls=[tc], refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")],
                usage=None,
            )

        async def _text_stream(text: str):
            delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        create = AsyncMock(
            side_effect=[
                _tool_stream("c1", "Skill", '{"name": "child-fork"}'),
                _text_stream("child done"),
                _text_stream("parent done"),
            ]
        )
        client = SimpleNamespace(
            api_key="test-key",
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=AsyncMock(),
        )
        config = load_config(
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={"OPENROUTER_API_KEY": "test-key"},
            cli_overrides={"provider": "openrouter"},
        )
        harness = harness_module.Harness(
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(harness_module._DEFAULT_REGISTRY),
            client=client,  # type: ignore[arg-type]
        )

        result = asyncio.run(harness.run_prompt("/inline-ro go", include_user_global=False))

        assert result == "parent done"
        parent_tools = [t["function"]["name"] for t in create.call_args_list[0].kwargs["tools"]]
        child_tools = [t["function"]["name"] for t in create.call_args_list[1].kwargs["tools"]]
        assert sorted(parent_tools) == ["Read", "Skill"]
        assert child_tools == ["Read"]

    def test_run_prompt_loads_skills_once_no_duplicate_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        bad_dir = tmp_path / ".claude" / "skills" / "broken"
        bad_dir.mkdir(parents=True)
        (bad_dir / "SKILL.md").write_text(
            "---\nname: broken\ndescription: d\nallowed-tools: Read\n---\nbody\n",
            encoding="utf-8",
        )

        async def _text_stream(text: str):
            delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        create = AsyncMock(return_value=_text_stream("ok"))
        client = SimpleNamespace(
            api_key="test-key",
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=AsyncMock(),
        )
        config = load_config(
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={"OPENROUTER_API_KEY": "test-key"},
            cli_overrides={"provider": "openrouter"},
        )
        harness = harness_module.Harness(
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(harness_module._DEFAULT_REGISTRY),
            client=client,  # type: ignore[arg-type]
        )

        with caplog.at_level("WARNING", logger="the_harness.skills.loader"):
            result = asyncio.run(harness.run_prompt("hello", include_user_global=False))

        assert result == "ok"
        assert sum("Invalid allowed-tools" in rec.message for rec in caplog.records) == 1

    def test_cross_provider_override_missing_api_key_returns_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        skill_dir = tmp_path / ".claude" / "skills" / "cross-missing-key"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: cross-missing-key\ndescription: d\ncontext: fork\n"
            "model: openai:gpt-4o-mini\n---\ntask\n",
            encoding="utf-8",
        )
        base_client = SimpleNamespace(
            api_key="or-key",
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
            close=AsyncMock(),
        )
        config = load_config(
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={"OPENROUTER_API_KEY": "or-key"},
            cli_overrides={"provider": "openrouter"},
        )
        harness = harness_module.Harness(
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(harness_module._DEFAULT_REGISTRY),
            client=base_client,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(
            client=base_client,  # type: ignore[arg-type]
            include_user_global=False,
        )
        ctx = ToolContext(
            workspace_root=tmp_path,
            subagent_runner=runner,
            include_user_global=False,
        )
        harness_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch("Skill", '{"name": "cross-missing-key"}', ctx)
        )
        assert harness_res.startswith("Error: invalid skill model override 'openai:gpt-4o-mini':")

        eval_runner = eval_make_subagent_runner(
            client=base_client,  # type: ignore[arg-type]
            max_turns=3,
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(harness_module._DEFAULT_REGISTRY),
            subagent_runs=[],
            include_user_global=False,
        )
        eval_ctx = ToolContext(
            workspace_root=tmp_path,
            subagent_runner=eval_runner,
            include_user_global=False,
        )
        eval_res = asyncio.run(
            harness_module._DEFAULT_REGISTRY.dispatch(
                "Skill", '{"name": "cross-missing-key"}', eval_ctx
            )
        )
        assert eval_res.startswith("Error: invalid skill model override 'openai:gpt-4o-mini':")
