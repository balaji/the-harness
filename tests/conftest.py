import os
from collections.abc import Mapping

import pytest

from the_harness.config.models import Config

_ORIGINAL_RESOLVE_API_KEY = Config.resolve_api_key


@pytest.fixture(autouse=True)
def _allow_provider_api_key_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fall back to PROVIDER_API_KEY in unit tests when api_key_env is unset."""

    def _resolve_with_fallback(self: Config, env: Mapping[str, str] | None = None) -> str:
        source = os.environ if env is None else env
        if self.api_key_env and source.get(self.api_key_env, "").strip():
            return _ORIGINAL_RESOLVE_API_KEY(self, env)
        if not self.requires_api_key:
            return _ORIGINAL_RESOLVE_API_KEY(self, env)
        fallback = source.get("PROVIDER_API_KEY", "").strip()
        if fallback:
            return fallback
        return _ORIGINAL_RESOLVE_API_KEY(self, env)

    monkeypatch.setattr(Config, "resolve_api_key", _resolve_with_fallback)
