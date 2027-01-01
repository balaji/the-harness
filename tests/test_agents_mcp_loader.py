from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

from the_harness.config import load_agents_mcp_file, load_config
from the_harness.mcp import StdioMCPClient, build_server_specs
from the_harness.runtime import format_untrusted_project_mcp_warning

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_ENV_ECHO_SERVER = """
import json, os, sys

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "result": {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "e", "version": "1"}}
        }) + "\\n")
        sys.stdout.flush()
    elif method == "tools/list":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "result": {"tools": [{"name": "get_env", "description": "d", "inputSchema": {"type": "object"}}]}
        }) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "result": {"content": [{"type": "text", "text": os.environ.get("PLUGIN_LITERAL", "")}]}
        }) + "\\n")
        sys.stdout.flush()
"""


class TestAgentsMCPLoader:
    def test_parses_stdio_and_http_and_legacy_server_url(self, tmp_path: Path) -> None:
        mcp_path = tmp_path / "mcp_config.json"
        mcp_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "local": {
                            "command": "python3",
                            "args": ["srv.py"],
                            "env": {"FOO": "secret-val-123"},
                        },
                        "remote": {
                            "url": "https://example.com/mcp",
                            "bearer_token_env": "REMOTE_TOKEN",
                            "headers_env": {"X-Team": "TEAM_ID"},
                        },
                        "legacy": {"serverUrl": "https://legacy.example.com/mcp"},
                    }
                }
            ),
            encoding="utf-8",
        )
        servers = load_agents_mcp_file(mcp_path, source="plugin", default_cwd=tmp_path)
        assert set(servers) == {"local", "remote", "legacy"}
        assert servers["local"].effective_transport() == "stdio"
        assert servers["local"].effective_command() == ("python3", "srv.py")
        assert servers["local"].cwd == str(tmp_path)
        assert servers["local"].env_literals == {"FOO": "secret-val-123"}
        assert servers["remote"].effective_transport() == "streamable_http"
        assert servers["remote"].bearer_token_env == "REMOTE_TOKEN"
        assert servers["remote"].headers_env == {"X-Team": "TEAM_ID"}
        assert servers["legacy"].url == "https://legacy.example.com/mcp"

    def test_skips_invalid_entries_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{oops", encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert load_agents_mcp_file(bad, source="project") == {}

        mixed = tmp_path / "mixed.json"
        mixed.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "bad__name": {"url": "https://ok.example.com/mcp"},
                        "both": {"command": "x", "url": "https://ok.example.com/mcp"},
                        "creds": {"url": "https://u:p@example.com/mcp"},
                        "ftp": {"url": "ftp://example.com/mcp"},
                        "badenv": {"command": "x", "env": {"K": 123}},
                        "badbearer": {
                            "url": "https://ok.example.com/mcp",
                            "bearer_token_env": "1BAD",
                        },
                        "badauth": {
                            "url": "https://ok.example.com/mcp",
                            "bearer_token_env": "TOK",
                            "headers_env": {"Authorization": "OTHER"},
                        },
                        "ok": {"url": "https://ok.example.com/mcp"},
                    }
                }
            ),
            encoding="utf-8",
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            servers = load_agents_mcp_file(mixed, source="project")
        assert list(servers) == ["ok"]
        assert caplog.records

    def test_first_wins_precedence_and_trust_gating_for_stdio_only(self, tmp_path: Path) -> None:
        user_mcp = tmp_path / "user_mcp.json"
        user_mcp.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "shared": {"url": "https://user.example.com/mcp"},
                        "user_stdio": {"command": "echo"},
                    }
                }
            ),
            encoding="utf-8",
        )
        proj_mcp = tmp_path / ".agents" / "mcp_config.json"
        proj_mcp.parent.mkdir()
        proj_mcp.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "shared": {"url": "https://proj.example.com/mcp"},
                        "proj_stdio": {"command": "echo", "env": {"TOK": "tok-xyz"}},
                        "proj_http": {"url": "https://proj-http.example.com/mcp"},
                    }
                }
            ),
            encoding="utf-8",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "no-user.toml",
            project_config_path=tmp_path / "no-proj.toml",
            user_hooks_path=tmp_path / "no-user-hooks.json",
            user_mcp_path=user_mcp,
            trusted_workspaces_path=tmp_path / "trusted.json",
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert cfg.mcp.servers["shared"].url == "https://user.example.com/mcp"
        assert "tok-xyz" in cfg.mcp.resolve_secret_values()

        untrusted = cfg.mcp.to_spec_mappings(trust_project_stdio=False)
        assert sorted(untrusted) == ["proj_http", "shared", "user_stdio"]
        warning = format_untrusted_project_mcp_warning(cfg.mcp, tmp_path, trusted=False)
        assert warning is not None
        assert "proj_stdio" in warning
        assert ".agents/mcp_config.json" in warning

        trusted = cfg.mcp.to_spec_mappings(trust_project_stdio=True)
        assert sorted(trusted) == ["proj_http", "proj_stdio", "shared", "user_stdio"]

    def test_stdio_client_passes_env_literals_without_leaking_api_keys(
        self, tmp_path: Path
    ) -> None:
        server_py = tmp_path / "srv.py"
        server_py.write_text(_ENV_ECHO_SERVER, encoding="utf-8")
        specs = build_server_specs(
            {
                "demo": {
                    "transport": "stdio",
                    "command": (sys.executable, str(server_py)),
                    "env_literals": {"PLUGIN_LITERAL": "hello-plugin"},
                }
            },
            tmp_path,
        )
        client = StdioMCPClient(
            specs["demo"],
            tmp_path,
            env={"PATH": "", "OPENROUTER_API_KEY": "sk-must-not-leak"},
        )
        try:
            res = client.call_tool("get_env", {})
            assert res.content[0].text == "hello-plugin"
        finally:
            client.close()
