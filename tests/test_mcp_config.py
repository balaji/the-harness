from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from the_harness.config import (
    DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
    ConfigError,
    load_config,
)

if TYPE_CHECKING:
    from pathlib import Path


def _load(
    tmp_path: Path,
    *,
    user_toml: str = "",
    project_toml: str = "",
    env: dict[str, str] | None = None,
):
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
        env=env or {},
        catalog_cache_dir=tmp_path / "cache",
    )


class TestMCPLayering:
    def test_defaults_when_mcp_table_omitted(self, tmp_path: Path) -> None:
        config = _load(tmp_path)
        assert config.mcp.enabled is True
        assert config.mcp.request_timeout_seconds == DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS
        assert config.mcp.startup_timeout_seconds == DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS
        assert config.mcp.servers == {}

    def test_stdio_and_http_servers_layered_across_user_and_project(self, tmp_path: Path) -> None:
        user_toml = """
[mcp]
request_timeout_seconds = 20

[mcp.servers.files]
command = ["npx", "-y", "server-fs"]
env_vars = ["FS_ROOT"]

[mcp.servers.remote]
transport = "http"
url = "https://mcp.example.com/v1"
headers_env = { "X-Team" = "TEAM_ID" }
bearer_token_env = "REMOTE_TOKEN"
"""
        project_toml = """
[mcp.servers.files]
args = ["/tmp/work"]
env_vars = { EXTRA = "EXTRA_HOST" }

[mcp.servers.disabled_srv]
command = "echo"
enabled = false
"""
        config = _load(
            tmp_path,
            user_toml=user_toml,
            project_toml=project_toml,
            env={"REMOTE_TOKEN": "tok-secret-123", "FS_ROOT": "/data"},
        )
        assert config.mcp.request_timeout_seconds == 20.0
        files = config.mcp.servers["files"]
        assert files.effective_transport() == "stdio"
        assert files.effective_command() == ("npx", "-y", "server-fs", "/tmp/work")
        assert files.env_vars == {"FS_ROOT": "FS_ROOT", "EXTRA": "EXTRA_HOST"}
        remote = config.mcp.servers["remote"]
        assert remote.effective_transport() == "streamable_http"
        assert remote.url == "https://mcp.example.com/v1"
        assert remote.headers_env == {"X-Team": "TEAM_ID"}
        assert remote.bearer_token_env == "REMOTE_TOKEN"
        mappings = config.mcp.to_spec_mappings()
        assert sorted(mappings) == ["files", "remote"]
        assert config.mcp.resolve_secret_values({"REMOTE_TOKEN": "tok-secret-123"}) == (
            "tok-secret-123",
        )

    def test_project_can_disable_user_server(self, tmp_path: Path) -> None:
        config = _load(
            tmp_path,
            user_toml='[mcp.servers.demo]\ncommand = "demo-mcp"\n',
            project_toml="[mcp.servers.demo]\nenabled = false\n",
        )
        assert config.mcp.to_spec_mappings() == {}

    def test_switching_transport_across_layers_resets_incompatible_fields(
        self, tmp_path: Path
    ) -> None:
        config = _load(
            tmp_path,
            user_toml=(
                '[mcp.servers.srv]\ncommand = "demo-mcp"\nargs = ["--stdio"]\nenv_vars = ["FOO"]\n'
            ),
            project_toml='[mcp.servers.srv]\nurl = "https://example.com/mcp"\n',
        )
        srv = config.mcp.servers["srv"]
        assert srv.effective_transport() == "streamable_http"
        assert srv.command is None
        assert srv.args is None
        assert srv.env_vars is None
        assert srv.url == "https://example.com/mcp"

    @pytest.mark.parametrize(
        ("raw", "expected"), [("true", True), ("1", True), ("false", False), ("0", False)]
    )
    def test_env_override_enabled(
        self,
        tmp_path: Path,
        raw: str,
        expected: bool,  # noqa: FBT001
    ) -> None:
        config = _load(tmp_path, env={"HARNESS_MCP_ENABLED": raw})
        assert config.mcp.enabled is expected

    def test_env_override_invalid_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="HARNESS_MCP_ENABLED"):
            _load(tmp_path, env={"HARNESS_MCP_ENABLED": "maybe"})


class TestMCPValidationAndSecrets:
    @pytest.mark.parametrize(
        "body",
        [
            '[mcp]\napi_key = "sk-bad"\n',
            '[mcp]\ntoken = "bad"\n',
            '[mcp.servers.s]\ncommand = "x"\napi_key = "sk-bad"\n',
            '[mcp.servers.s]\ncommand = "x"\ntoken = "bad"\n',
            '[mcp.servers.s]\ncommand = "x"\nsecret = "bad"\n',
            '[mcp.servers.s]\ncommand = "x"\npassword = "bad"\n',
            '[mcp.servers.s]\nurl = "https://example.com"\nbearer_token = "bad"\n',
            '[mcp.servers.s]\nurl = "https://example.com"\nauthorization = "Bearer bad"\n',
            '[mcp.servers.s]\ncommand = "x"\n[mcp.servers.s.env]\nFOO = "bar"\n',
            '[mcp.servers.s]\nurl = "https://example.com"\n[mcp.servers.s.headers]\nX-Key = "val"\n',
            '[mcp.servers.s]\nurl = "https://user:pass@example.com/mcp"\n',
        ],
    )
    def test_rejects_embedded_secrets_and_raw_maps(self, tmp_path: Path, body: str) -> None:
        with pytest.raises(ConfigError):
            _load(tmp_path, project_toml=body)

    @pytest.mark.parametrize("name", ["bad__name", "-leading", "has space", "a/b"])
    def test_rejects_invalid_server_names(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(ConfigError, match="Invalid MCP server name"):
            _load(tmp_path, project_toml=f'[mcp.servers."{name}"]\ncommand = "x"\n')

    @pytest.mark.parametrize(
        "body",
        [
            "[mcp]\nunknown = true\n",
            '[mcp.servers.s]\ncommand = "x"\nunknown = true\n',
            '[mcp.servers.s]\ntransport = "sse"\nurl = "https://example.com"\n',
            '[mcp.servers.s]\ncommand = "x"\nurl = "https://example.com"\n',
            '[mcp.servers.s]\ntransport = "stdio"\nurl = "https://example.com"\n',
            '[mcp.servers.s]\ntransport = "streamable_http"\ncommand = "x"\n',
            (
                '[mcp.servers.s]\nurl = "https://example.com"\n'
                'bearer_token_env = "TOK"\n'
                'headers_env = { Authorization = "OTHER" }\n'
            ),
            "[mcp]\nrequest_timeout_seconds = -1\n",
            "[mcp]\nstartup_timeout_seconds = 0\n",
            '[mcp.servers.s]\nurl = "ftp://example.com/mcp"\n',
        ],
    )
    def test_rejects_invalid_fields_and_cross_field_conflicts(
        self, tmp_path: Path, body: str
    ) -> None:
        with pytest.raises(ConfigError):
            _load(tmp_path, project_toml=body)


class TestPermissionToolRulesConfig:
    def test_allow_and_deny_tools_layer_additively(self, tmp_path: Path) -> None:
        config = _load(
            tmp_path,
            user_toml='[permissions]\nallow_tools = ["mcp__docs__*"]\n',
            project_toml=(
                '[permissions]\nallow_tools = ["mcp__calc__add"]\ndeny_tools = ["mcp__calc__rm"]\n'
            ),
        )
        assert config.permission_rules.allow_tools == ("mcp__docs__*", "mcp__calc__add")
        assert config.permission_rules.deny_tools == ("mcp__calc__rm",)
        assert bool(config.permission_rules) is True
