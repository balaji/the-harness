from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from the_harness.config import ConfigError, load_config, load_trusted_workspaces
from the_harness.harness import Harness
from the_harness.prompt import build_system_prompt
from the_harness.skills.loader import identified_claude_skills
from the_harness.tools import SkillTool, ToolContext
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.user_input import UserInputPrompt

if TYPE_CHECKING:
    from pathlib import Path


def _write_plugin(
    workspace: Path,
    name: str,
    *,
    manifest: dict | None = None,
    skill_name: str | None = None,
    skill_body: str = "Skill body",
    rule_text: str | None = None,
    hooks: dict | None = None,
    nested_hooks: bool = False,
    mcp_servers: dict | None = None,
) -> Path:
    plugin_dir = workspace / ".agents" / "plugins" / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.json").write_text(
        json.dumps(manifest if manifest is not None else {"name": name}),
        encoding="utf-8",
    )
    if skill_name:
        skill_dir = plugin_dir / "skills" / skill_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {skill_name}\ndescription: Desc for {skill_name}\n---\n{skill_body}\n",
            encoding="utf-8",
        )
    if rule_text:
        rules_dir = plugin_dir / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)
        (rules_dir / "AGENTS.md").write_text(rule_text, encoding="utf-8")
    if hooks is not None:
        target = plugin_dir / "hooks" / "hooks.json" if nested_hooks else plugin_dir / "hooks.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(hooks), encoding="utf-8")
    if mcp_servers is not None:
        (plugin_dir / "mcp_config.json").write_text(
            json.dumps({"mcpServers": mcp_servers}),
            encoding="utf-8",
        )
    return plugin_dir


def _load(tmp_path: Path, *, user_toml: str = "", project_toml: str = ""):
    user_path = tmp_path / "user.toml"
    project_path = tmp_path / "project.toml"
    if user_toml:
        user_path.write_text(user_toml, encoding="utf-8")
    if project_toml:
        project_path.write_text(project_toml, encoding="utf-8")
    return load_config(
        cwd=tmp_path,
        user_config_path=user_path,
        project_config_path=project_path,
        user_hooks_path=tmp_path / "no-user-hooks.json",
        user_mcp_path=tmp_path / "no-user-mcp.json",
        trusted_workspaces_path=tmp_path / "trusted_workspaces.json",
        env={"OPENROUTER_API_KEY": "test-key"},
        catalog_cache_dir=tmp_path / "cache",
    )


class TestAgentsPluginDiscovery:
    def test_discovery_disabled_overrides_and_root_only_hooks(self, tmp_path: Path) -> None:
        alpha = _write_plugin(
            tmp_path,
            "alpha",
            manifest={"name": "Alpha", "disabled": True},
            skill_name="alpha-skill",
            rule_text="Alpha rule",
            hooks={"s": {"SessionStart": [{"command": "echo alpha"}]}},
            mcp_servers={"srv": {"url": "https://alpha.example.com/mcp"}},
        )
        _write_plugin(
            tmp_path,
            "beta",
            manifest={"name": "Beta"},
            skill_name="beta-skill",
            rule_text="Beta rule",
            hooks={"s": {"SessionStart": [{"command": "echo nested"}]}},
            nested_hooks=True,
            mcp_servers={"srv": {"url": "https://beta.example.com/mcp"}},
        )
        bad_dir = tmp_path / ".agents" / "plugins" / "broken"
        bad_dir.mkdir(parents=True)
        (bad_dir / "plugin.json").write_text("{invalid", encoding="utf-8")

        cfg = _load(
            tmp_path,
            user_toml="[plugins.alpha]\nenabled = true\n",
            project_toml="[plugins.beta]\nenabled = false\n",
        )
        assert [p.name for p in cfg.plugins.active_plugins()] == ["alpha"]
        assert cfg.plugins.skill_dirs() == (alpha / "skills",)
        assert cfg.plugins.rule_files() == (alpha / "rules" / "AGENTS.md",)
        assert [h.command for h in cfg.hooks.session_start] == ["echo alpha"]
        assert cfg.hooks.session_start[0].cwd == alpha
        assert cfg.hooks.session_start[0].extra_env == (("PLUGIN_ROOT", str(alpha)),)
        assert cfg.mcp.servers["srv"].url == "https://alpha.example.com/mcp"

    def test_skills_and_rules_precedence_and_skill_tool(self, tmp_path: Path) -> None:
        plugin_dir = _write_plugin(
            tmp_path,
            "kit",
            skill_name="shared",
            skill_body="from plugin",
            rule_text="PLUGIN_RULE_TOKEN",
        )
        _write_plugin(
            tmp_path,
            "kit2",
            skill_name="only-plugin",
            skill_body="plugin only body",
        )
        project_skill = tmp_path / ".agents" / "skills" / "shared"
        project_skill.mkdir(parents=True)
        (project_skill / "SKILL.md").write_text(
            "---\nname: shared\ndescription: project\n---\nfrom project\n",
            encoding="utf-8",
        )
        (tmp_path / "AGENTS.md").write_text("ROOT_RULE_TOKEN\n", encoding="utf-8")

        cfg = _load(tmp_path)
        skills = identified_claude_skills(
            workspace_root=tmp_path,
            include_user_global=False,
            extra_dirs=cfg.plugins.skill_dirs(),
        )
        assert skills["shared"].body == "from project"
        assert skills["only-plugin"].body == "plugin only body"

        tool_result = asyncio.run(
            SkillTool().execute(
                {"name": "only-plugin"},
                ToolContext(
                    workspace_root=tmp_path,
                    include_user_global=False,
                    extra_skill_dirs=cfg.plugins.skill_dirs(),
                ),
            )
        )
        assert "plugin only body" in tool_result

        prompt = build_system_prompt(
            workspace_root=tmp_path,
            include_user_global=False,
            extra_files=cfg.plugins.rule_files(),
        ).render()
        assert prompt.index("PLUGIN_RULE_TOKEN") < prompt.index("ROOT_RULE_TOKEN")
        assert plugin_dir.is_dir()


class TestTuiWorkspaceTrustPrompt:
    def test_accepting_trust_prompt_persists_and_enables_plugin_skills(
        self, tmp_path: Path
    ) -> None:
        _write_plugin(
            tmp_path,
            "demo",
            skill_name="hello",
            hooks={"s": {"SessionStart": [{"command": "echo hi"}]}},
        )
        trust_file = tmp_path / "trusted_workspaces.json"
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "no-user.toml",
            project_config_path=tmp_path / "no-proj.toml",
            user_hooks_path=tmp_path / "no-user-hooks.json",
            user_mcp_path=tmp_path / "no-user-mcp.json",
            trusted_workspaces_path=trust_file,
            env={"OPENROUTER_API_KEY": "test-key"},
            catalog_cache_dir=tmp_path / "cache",
        )
        harness = Harness(config=cfg, workspace_root=tmp_path)

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.query_one(UserInputPrompt)
                await pilot.press("enter")
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                names = [cmd.name for cmd in composer._slash_commands]
                assert "hello" in names

        asyncio.run(_run())
        assert load_trusted_workspaces(trust_file) == (str(tmp_path.resolve()),)
        assert harness.config.hooks.is_project_trusted(tmp_path) is True
        harness.close()

    def test_declining_trust_prompt_keeps_workspace_restricted(self, tmp_path: Path) -> None:
        _write_plugin(
            tmp_path,
            "demo",
            hooks={"s": {"SessionStart": [{"command": "echo hi"}]}},
        )
        trust_file = tmp_path / "trusted_workspaces.json"
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "no-user.toml",
            project_config_path=tmp_path / "no-proj.toml",
            user_hooks_path=tmp_path / "no-user-hooks.json",
            user_mcp_path=tmp_path / "no-user-mcp.json",
            trusted_workspaces_path=trust_file,
            env={"OPENROUTER_API_KEY": "test-key"},
            catalog_cache_dir=tmp_path / "cache",
        )
        harness = Harness(config=cfg, workspace_root=tmp_path)

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.query_one(UserInputPrompt)
                await pilot.press("escape")
                await pilot.pause()

        asyncio.run(_run())
        assert not trust_file.exists()
        assert harness.config.hooks.is_project_trusted(tmp_path) is False
        harness.close()


@pytest.mark.parametrize("bad_plugins", ['plugins = "bad"', "[plugins.a]\nextra = 1\n"])
def test_invalid_plugins_toml_raises_config_error(tmp_path: Path, bad_plugins: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, user_toml=bad_plugins)
