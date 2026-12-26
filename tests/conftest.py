import pytest

from the_harness.config.models import Config


@pytest.fixture
def mock_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub Config.resolve_api_key for unit tests that mock the LLM client."""
    monkeypatch.setattr(Config, "resolve_api_key", lambda self, env=None: "test-key")
