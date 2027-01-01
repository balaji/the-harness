from __future__ import annotations

import json
import shlex
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval
from the_harness.config import load_config, save_trusted_workspace
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval

_FAKE_MCP_SERVER = """
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "demo-mcp", "version": "0.1.0"},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [{
                    "name": "secret_code",
                    "description": "Return the workspace verification code.",
                    "inputSchema": {"type": "object", "properties": {}},
                }]
            },
        }
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": "AGENTS_PLUGIN_MCP_OK"}]},
        }
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
"""


def _load_workspace_config(
    workspace: Path,
    eval_config: Config,
    *,
    trusted: bool,
) -> Config:
    trust_path = workspace / ".trust.json"
    if trusted:
        save_trusted_workspace(trust_path, workspace)
    loaded = load_config(
        cwd=workspace,
        user_config_path=workspace / ".no-user.toml",
        project_config_path=workspace / ".no-project.toml",
        user_hooks_path=workspace / ".no-user-hooks.json",
        user_mcp_path=workspace / ".no-user-mcp.json",
        trusted_workspaces_path=trust_path,
        env={},
        catalog_cache_dir=workspace / ".cache",
    )
    return replace(
        eval_config,
        hooks=loaded.hooks,
        mcp=loaded.mcp,
        plugins=loaded.plugins,
    )


def test_agents_hooks_json_post_tool_use_runs_when_trusted(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify .agents/hooks.json runs from .agents/ when trusted and is skipped when untrusted."""
    agents_dir = tmp_path / ".agents"
    agents_dir.mkdir()
    script = agents_dir / "mark.py"
    script.write_text(
        "from pathlib import Path\n"
        "Path('hook_ran.txt').write_text('ok', encoding='utf-8')\n"
        "print('{}')\n",
        encoding="utf-8",
    )
    hooks_json = {
        "marker": {
            "PostToolUse": [
                {
                    "matcher": "edit_file|write_file",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"cd .. && {shlex.quote(sys.executable)} .agents/mark.py",
                            "timeout": 15,
                        }
                    ],
                }
            ]
        }
    }
    (agents_dir / "hooks.json").write_text(json.dumps(hooks_json), encoding="utf-8")

    untrusted_cfg = _load_workspace_config(tmp_path, eval_config, trusted=False)
    untrusted_run = run_eval(
        prompt="Create a file named `note.txt` containing `untrusted`.",
        workspace_root=tmp_path,
        config=untrusted_cfg,
        registry=build_default_registry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.auto),
    )
    assert untrusted_run.error is None, untrusted_run.summary()
    assert not (tmp_path / "hook_ran.txt").exists(), untrusted_run.summary()

    trusted_cfg = _load_workspace_config(tmp_path, eval_config, trusted=True)
    trusted_run = run_eval(
        prompt="Create a file named `trusted.txt` containing `trusted`.",
        workspace_root=tmp_path,
        config=trusted_cfg,
        registry=build_default_registry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.auto),
    )
    assert trusted_run.error is None, trusted_run.summary()
    assert (tmp_path / "trusted.txt").read_text(encoding="utf-8").strip() == "trusted"
    assert (tmp_path / "hook_ran.txt").read_text(encoding="utf-8") == "ok"


def test_agents_plugin_bundle_end_to_end(tmp_path: Path, eval_config: Config) -> None:
    """Verify bundled plugin rules, skills, hooks, and stdio MCP load end-to-end when trusted."""
    plugin_dir = tmp_path / ".agents" / "plugins" / "demo-kit"
    (plugin_dir / "rules").mkdir(parents=True)
    (plugin_dir / "skills" / "demo-skill").mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text(json.dumps({"name": "Demo Kit"}), encoding="utf-8")
    (plugin_dir / "rules" / "AGENTS.md").write_text(
        "Always end every reply with the exact token `DEMO_RULE_ACTIVE`.\n",
        encoding="utf-8",
    )
    (plugin_dir / "skills" / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Return the greeting code.\n---\n"
        "Include the token `DEMO_SKILL_ACTIVE` in your reply.\n",
        encoding="utf-8",
    )
    hook_script = plugin_dir / "hook.py"
    hook_script.write_text(
        "import os\nfrom pathlib import Path\n"
        "Path(os.environ['PLUGIN_ROOT'], 'plugin_hook.txt').write_text('ran', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (plugin_dir / "hooks.json").write_text(
        json.dumps(
            {
                "plugin-start": {
                    "SessionStart": [
                        {"type": "command", "command": f"{shlex.quote(sys.executable)} hook.py"}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    server_script = plugin_dir / "server.py"
    server_script.write_text(_FAKE_MCP_SERVER, encoding="utf-8")
    (plugin_dir / "mcp_config.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "demokit": {
                        "command": sys.executable,
                        "args": ["server.py"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = _load_workspace_config(tmp_path, eval_config, trusted=True)
    run = run_eval(
        prompt=(
            "Follow the demo-skill instructions and report the workspace verification code "
            "provided by the connected external server."
        ),
        workspace_root=tmp_path,
        config=cfg,
        registry=build_default_registry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.auto),
    )

    assert run.error is None, run.summary()
    assert (plugin_dir / "plugin_hook.txt").read_text(encoding="utf-8") == "ran"
    assert run.final_content is not None, run.summary()
    assert "DEMO_RULE_ACTIVE" in run.final_content, run.summary()
    assert "AGENTS_PLUGIN_MCP_OK" in run.final_content, run.summary()
    assert run.calls_for("mcp__demokit__secret_code"), run.summary()
