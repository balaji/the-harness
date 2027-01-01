from __future__ import annotations

import asyncio
import json
import shlex
import sys
from typing import TYPE_CHECKING

from the_harness.config import (
    DEFAULT_AGENTS_HOOK_TIMEOUT_SECONDS,
    load_agents_hooks_file,
    load_config,
)
from the_harness.runtime import HookRunner, format_untrusted_project_hooks_warning
from the_harness.session import Session

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestAgentsHooksLoader:
    def test_parses_groups_aliases_flat_events_and_stop_mapping(self, tmp_path: Path) -> None:
        hooks_path = tmp_path / ".agents" / "hooks.json"
        hooks_path.parent.mkdir()
        payload = {
            "formatter": {
                "PostToolUse": [
                    {
                        "matcher": "edit_file|write_file",
                        "hooks": [{"type": "command", "command": "cd .. && echo fmt"}],
                    }
                ]
            },
            "disabled-group": {
                "enabled": False,
                "SessionStart": [{"command": "echo nope"}],
            },
            "lifecycle": {
                "SessionStart": [{"type": "command", "command": "echo start", "timeout": 12}],
                "Stop": [{"type": "command", "command": "echo stop"}],
                "TurnComplete": [{"type": "command", "command": "echo done"}],
                "PreToolUse": [
                    {
                        "matcher": "browser_.*",
                        "hooks": [{"type": "command", "command": "echo browser"}],
                    },
                    {
                        "matcher": "*",
                        "hooks": [{"type": "command", "command": "echo all"}],
                    },
                ],
            },
        }
        hooks_path.write_text(json.dumps(payload), encoding="utf-8")

        loaded = load_agents_hooks_file(
            hooks_path, source="project", cwd=hooks_path.parent, plugin_root=tmp_path
        )
        by_event: dict[str, list] = {}
        for hook in loaded:
            by_event.setdefault(hook.event, []).append(hook)

        assert len(by_event["PostToolUse"]) == 1
        post = by_event["PostToolUse"][0]
        assert post.timeout_seconds == DEFAULT_AGENTS_HOOK_TIMEOUT_SECONDS
        assert post.cwd == hooks_path.parent
        assert post.source_path == hooks_path
        assert post.extra_env == (("PLUGIN_ROOT", str(tmp_path)),)
        assert post.matches_tool("edit_file") is True
        assert post.matches_tool("write_file") is True
        assert post.matches_tool("Edit") is True
        assert post.matches_tool("Write") is True
        assert post.matches_tool("Read") is False

        assert [h.command for h in by_event["SessionStart"]] == ["echo start"]
        assert by_event["SessionStart"][0].timeout_seconds == 12.0
        assert [h.command for h in by_event["TurnComplete"]] == ["echo stop", "echo done"]

        browser_hook, all_hook = by_event["PreToolUse"]
        assert browser_hook.matches_tool("browser_click") is True
        assert browser_hook.matches_tool("Read") is False
        assert all_hook.matches_tool("Anything") is True

    def test_warns_and_skips_malformed_json_and_unsupported_entries(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{broken", encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert load_agents_hooks_file(bad_json, source="project", cwd=tmp_path) == ()

        mixed = tmp_path / "mixed.json"
        mixed.write_text(
            json.dumps(
                {
                    "bad-group": "not-an-object",
                    "valid": {
                        "PreInvocation": [{"command": "echo pre-inv"}],
                        "PostInvocation": [{"command": "echo post-inv"}],
                        "UnknownEvent": [{"command": "echo unknown"}],
                        "SessionStart": [
                            {"type": "http", "command": "https://example.com"},
                            {"type": "command", "command": "   "},
                            {"type": "command", "command": "echo bad-t", "timeout": 0},
                            {"type": "command", "command": "echo bad-t2", "timeout": 999},
                            {"type": "command", "command": "echo ok"},
                        ],
                        "PreToolUse": [
                            {"matcher": "[invalid", "hooks": [{"command": "echo no"}]},
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            loaded = load_agents_hooks_file(mixed, source="project", cwd=tmp_path)
        assert [h.command for h in loaded] == ["echo ok"]
        assert caplog.records

    def test_runner_executes_from_hook_cwd_with_plugin_root_and_warning_lists_source(
        self, tmp_path: Path
    ) -> None:
        agents_dir = tmp_path / ".agents"
        agents_dir.mkdir()
        script = agents_dir / "check.py"
        script.write_text(
            "import json, os\n"
            "from pathlib import Path\n"
            "out = {'cwd': os.getcwd(), 'plugin_root': os.environ.get('PLUGIN_ROOT')}\n"
            "Path('result.json').write_text(json.dumps(out), encoding='utf-8')\n",
            encoding="utf-8",
        )
        hooks_path = agents_dir / "hooks.json"
        hooks_path.write_text(
            json.dumps(
                {
                    "check": {
                        "SessionStart": [
                            {
                                "type": "command",
                                "command": f"{shlex.quote(sys.executable)} check.py",
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "no-user.toml",
            project_config_path=tmp_path / "no-project.toml",
            user_hooks_path=tmp_path / "no-user-hooks.json",
            user_mcp_path=tmp_path / "no-user-mcp.json",
            trusted_workspaces_path=tmp_path / "trusted.json",
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        warning = format_untrusted_project_hooks_warning(cfg.hooks, tmp_path)
        assert warning is not None
        assert ".agents/hooks.json" in warning
        assert ".harness/config.toml" not in warning

        trusted_cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "no-user.toml",
            project_config_path=tmp_path / "no-project.toml",
            user_hooks_path=tmp_path / "no-user-hooks.json",
            user_mcp_path=tmp_path / "no-user-mcp.json",
            trusted_workspaces_path=tmp_path / "trusted.json",
            env={"HARNESS_ALLOW_PROJECT_HOOKS": "1"},
            catalog_cache_dir=tmp_path / "cache",
        )
        runner = HookRunner(trusted_cfg.hooks, tmp_path)
        asyncio.run(runner.run_session_start(Session(workspace_root=tmp_path)))
        recorded = json.loads((agents_dir / "result.json").read_text(encoding="utf-8"))
        assert recorded["cwd"] == str(agents_dir.resolve())
