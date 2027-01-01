import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock, patch

from evals.harness import _build_session
from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.prompt import (
    WorkspaceEnvironment,
    build_static_prefix,
    build_system_prompt,
    format_skills_section,
)
from the_harness.runtime import AgentLoop
from the_harness.session import to_openai_messages
from the_harness.skills.skill import Skill
from the_harness.tools import ToolContext, ToolRegistry, build_default_registry

if TYPE_CHECKING:
    import pytest


class _StubTool:
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["secret_param_name"],
        "properties": {"secret_param_name": {"type": "string"}},
    }

    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"Stub {name}"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return ""


def _stream_text(text: str) -> Any:
    async def _gen() -> Any:
        delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
            usage=None,
        )

    return _gen()


class TestPromptBuilder:
    def test_static_prefix_is_deterministic_across_order_and_context(self, tmp_path: Path) -> None:
        ws_a = tmp_path / "a"
        ws_b = tmp_path / "b"
        ws_a.mkdir()
        ws_b.mkdir()
        (ws_a / "AGENTS.md").write_text("ALPHA RULE", encoding="utf-8")
        (ws_b / "AGENTS.md").write_text("BETA RULE", encoding="utf-8")

        reg_1 = ToolRegistry([_StubTool("Write"), _StubTool("Read"), _StubTool("Bash")])
        reg_2 = ToolRegistry([_StubTool("Bash"), _StubTool("Write"), _StubTool("Read")])
        skill = Skill(name="demo", description="demo skill", path=Path("SKILL.md"), body="body")

        prompt_a = build_system_prompt(
            workspace_root=ws_a,
            registry=reg_1,
            skills={"demo": skill},
            include_user_global=False,
            workspace_env=WorkspaceEnvironment(
                os_info="Darwin 24 (arm64)",
                shell="/bin/zsh",
                workspace_root=ws_a.resolve(),
                git_branch="main",
                git_dirty=False,
            ),
        )
        prompt_b = build_system_prompt(
            workspace_root=ws_b,
            registry=reg_2,
            skills={},
            include_user_global=False,
            workspace_env=WorkspaceEnvironment(
                os_info="Linux 6.1 (x86_64)",
                shell="/bin/bash",
                workspace_root=ws_b.resolve(),
                git_branch="feature/x",
                git_dirty=True,
            ),
        )

        assert prompt_a.static_prefix == prompt_b.static_prefix
        assert prompt_a.render().startswith(prompt_a.static_prefix)
        assert "Registered tools: Bash, Read, Write" in prompt_a.static_prefix
        assert "secret_param_name" not in prompt_a.static_prefix
        assert '"properties"' not in prompt_a.static_prefix
        assert '"required"' not in prompt_a.static_prefix
        assert prompt_a.render().index(prompt_a.static_prefix) < prompt_a.render().index(
            "## Workspace Environment"
        )
        assert "Git branch: main (clean)" in prompt_a.dynamic_context
        assert "Git branch: feature/x (dirty)" in prompt_b.dynamic_context

    def test_empty_tools_and_omitted_git_metadata(self, tmp_path: Path) -> None:
        prefix = build_static_prefix(())
        assert "Registered tools: (none)" in prefix

        prompt = build_system_prompt(
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            include_user_global=False,
            workspace_env=WorkspaceEnvironment(
                os_info="Linux",
                shell="/bin/sh",
                workspace_root=tmp_path.resolve(),
            ),
        )
        rendered = prompt.render()
        assert "Git branch:" not in rendered
        assert "Git root:" not in rendered

    def test_skills_listing_is_sorted_and_preserved(self, tmp_path: Path) -> None:
        skills = {
            "zeta": Skill(name="zeta", description="last", path=Path("z"), body=""),
            "alpha": Skill(name="alpha", description="first", path=Path("a"), body=""),
        }
        section = format_skills_section(skills)
        assert section == (
            "You have access to the following skills:\n\n"
            "- alpha: first\n"
            "- zeta: last\n\n"
            "If a skill matches the user's request, call the Skill tool with its name "
            "and follow the instructions it returns."
        )

        prompt = build_system_prompt(
            workspace_root=tmp_path,
            registry=build_default_registry(),
            skills=skills,
            include_user_global=False,
        )
        assert section in prompt.render()


class TestSessionAndEvalWiring:
    def test_create_session_multi_turn_reuses_single_system_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "AGENTS.md").write_text("RULE-ONCE", encoding="utf-8")
        build_calls = 0
        real_builder = harness_module.build_system_prompt

        def counting_builder(*args: Any, **kwargs: Any) -> Any:
            nonlocal build_calls
            build_calls += 1
            return real_builder(*args, **kwargs)

        monkeypatch.setattr(harness_module, "build_system_prompt", counting_builder)
        config = load_config(
            cwd=tmp_path,
            env={"OPENROUTER_API_KEY": "test-key"},
            user_config_path=Path("/nonexistent/user.toml"),
            project_config_path=Path("/nonexistent/project.toml"),
        )
        monkeypatch.setattr(harness_module, "load_config", lambda **_kwargs: config)

        session = app.create_session(
            workspace_root=tmp_path,
            registry=build_default_registry(),
            include_user_global=False,
        )
        assert build_calls == 1

        create_mock = AsyncMock(side_effect=[_stream_text("reply 1"), _stream_text("reply 2")])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
        )
        loop = AgentLoop(
            config, ToolRegistry(), ToolContext(workspace_root=tmp_path), client=client
        )

        async def _run_two_turns() -> None:
            _ = [e async for e in loop.run(session, "first")]
            _ = [e async for e in loop.run(session, "second")]

        asyncio.run(_run_two_turns())

        assert build_calls == 1
        assert [m.role for m in session.messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        projected = to_openai_messages(session)
        assert [m["role"] for m in projected] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert projected[0]["content"].count("RULE-ONCE") == 1

    def test_the_loop_sends_assembled_system_prompt(
        self, tmp_path: Path, mock_api_key: None
    ) -> None:
        (tmp_path / "AGENTS.md").write_text("PROJECT-SENTINEL-123", encoding="utf-8")
        config = load_config(
            env={},
            user_config_path=Path("/nonexistent/user.toml"),
            project_config_path=Path("/nonexistent/project.toml"),
        )

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            create = AsyncMock(return_value=_stream_text("ok"))
            mock_client.return_value.chat.completions.create = create
            app.the_loop(
                argparse.Namespace(p="hello"),
                config=config,
                workspace_root=tmp_path,
            )

        messages = create.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "## Core Guidelines" in messages[0]["content"]
        assert "Registered tools:" in messages[0]["content"]
        assert "PROJECT-SENTINEL-123" in messages[0]["content"]

    def test_eval_build_session_override_and_default_assembly(self, tmp_path: Path) -> None:
        (tmp_path / "AGENTS.md").write_text("EVAL-AGENTS-MARKER", encoding="utf-8")
        skill_dir = tmp_path / ".claude" / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: demo desc\n---\nbody\n", encoding="utf-8"
        )
        registry = build_default_registry()

        async def _noop_runner(body: str) -> str | None:
            return None

        default_session = asyncio.run(
            _build_session(
                prompt="hi",
                workspace_root=tmp_path,
                registry=registry,
                system_prompt=None,
                enable_skills=True,
                subagent_runner=_noop_runner,
            )
        )
        default_projected = to_openai_messages(default_session)
        assert default_projected[0]["role"] == "system"
        assert "EVAL-AGENTS-MARKER" in default_projected[0]["content"]
        assert "- demo: demo desc" in default_projected[0]["content"]

        override_with_skills = asyncio.run(
            _build_session(
                prompt="hi",
                workspace_root=tmp_path,
                registry=registry,
                system_prompt="CUSTOM SYSTEM",
                enable_skills=True,
                subagent_runner=_noop_runner,
            )
        )
        override_projected = to_openai_messages(override_with_skills)
        assert [m["role"] for m in override_projected] == ["system", "user"]
        assert "CUSTOM SYSTEM" in override_projected[0]["content"]
        assert "- demo: demo desc" in override_projected[0]["content"]
        assert "EVAL-AGENTS-MARKER" not in override_projected[0]["content"]

        override_no_skills = asyncio.run(
            _build_session(
                prompt="hi",
                workspace_root=tmp_path,
                registry=registry,
                system_prompt="ONLY CUSTOM",
                enable_skills=False,
                subagent_runner=_noop_runner,
            )
        )
        assert to_openai_messages(override_no_skills) == [
            {"role": "system", "content": "ONLY CUSTOM"},
            {"role": "user", "content": "hi"},
        ]
