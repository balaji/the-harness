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
    return config
