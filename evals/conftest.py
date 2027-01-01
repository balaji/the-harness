from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv

from the_harness.config import Config, ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register CLI flags to override the eval provider or model."""
    parser.addoption(
        "--eval-provider",
        action="store",
        default=None,
        help="Override configured LLM provider for eval tests.",
    )
    parser.addoption(
        "--eval-model",
        action="store",
        default=None,
        help="Override configured LLM model for eval tests.",
    )


@pytest.fixture(scope="session")
def eval_config(request: pytest.FixtureRequest) -> Config:
    """Load the project config for live evals, skipping if the API key is absent."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    cli_overrides: dict[str, Any] = {
        "provider": request.config.getoption("--eval-provider"),
        "model": request.config.getoption("--eval-model"),
    }
    config = load_config(cwd=REPO_ROOT, cli_overrides=cli_overrides)
    try:
        config.resolve_api_key()
    except ConfigError as exc:
        pytest.skip(str(exc))
    return _strip_repo_project_config(config)


def _strip_repo_project_config(config: Config) -> Config:
    """Drop repo-derived project hooks/MCP/plugins so evals run in isolated workspaces.

    ``eval_config`` is loaded from the repository root, so it carries the repo's own
    ``.agents/hooks.json`` and ``.agents/mcp_config.json``. Evals execute in throwaway
    ``tmp_path`` workspaces, where those project sources are untrusted and would pop the
    TUI workspace-trust prompt (stealing focus) or leak repo hooks into assertions.
    """
    hooks = replace(
        config.hooks,
        pre_tool_use=tuple(h for h in config.hooks.pre_tool_use if h.source != "project"),
        post_tool_use=tuple(h for h in config.hooks.post_tool_use if h.source != "project"),
        session_start=tuple(h for h in config.hooks.session_start if h.source != "project"),
        turn_complete=tuple(h for h in config.hooks.turn_complete if h.source != "project"),
    )
    mcp = replace(
        config.mcp,
        servers={
            name: server
            for name, server in config.mcp.servers.items()
            if getattr(server, "source", "user") == "user"
        },
    )
    plugins = replace(config.plugins, discovered=())
    return replace(config, hooks=hooks, mcp=mcp, plugins=plugins)
