import pytest

from the_harness.config.models import Config


@pytest.fixture
def mock_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub Config.resolve_api_key for unit tests that mock the LLM client."""
    monkeypatch.setattr(Config, "resolve_api_key", lambda self, env=None: "test-key")


@pytest.fixture(autouse=True)
def _isolate_session_storage(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default local session storage away from the user's home directory."""
    sessions_dir = tmp_path_factory.mktemp("sessions")
    monkeypatch.setattr(
        "the_harness.session.storage._resolve_default_base_dir",
        lambda: sessions_dir,
    )


@pytest.fixture(autouse=True)
def _isolate_catalog_cache(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default model catalog cache away from the user's home directory."""
    cache_dir = tmp_path_factory.mktemp("model_catalog_cache")
    monkeypatch.setattr(
        "the_harness.config.catalog._resolve_default_cache_dir",
        lambda: cache_dir,
    )
    monkeypatch.setattr(
        "the_harness.app.start_background_catalog_refresh",
        lambda _config, **_kwargs: None,
    )


@pytest.fixture(autouse=True)
def _isolate_user_json_configs(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default user JSON hook, MCP, and trust files away from home."""
    cfg_dir = tmp_path_factory.mktemp("user_json_config")
    monkeypatch.setattr("the_harness.config.loader.USER_HOOKS_PATH", cfg_dir / "hooks.json")
    monkeypatch.setattr("the_harness.config.loader.USER_MCP_PATH", cfg_dir / "mcp_config.json")
    monkeypatch.setattr(
        "the_harness.config.loader.USER_TRUSTED_WORKSPACES_PATH",
        cfg_dir / "trusted_workspaces.json",
    )
