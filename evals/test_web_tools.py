from __future__ import annotations

import os
import socket
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval, snapshot_workspace
from the_harness.config import WebSearchConfig

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def _can_reach_example_com() -> bool:
    try:
        with socket.create_connection(("example.com", 443), timeout=3.0):
            return True
    except OSError:
        return False


def test_web_fetch_reads_public_html_page(tmp_path: Path, eval_config: Config) -> None:
    """Verify WebFetch is chosen unprompted and reads a public HTML page as Markdown."""
    if not _can_reach_example_com():
        pytest.skip("Outbound network access to example.com is unavailable")
    before = snapshot_workspace(tmp_path)
    run = run_eval(
        prompt=(
            "Fetch https://example.com and report the exact main heading text on that page. "
            "Do not modify any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("WebFetch"), run.summary()
    assert "Example Domain" in run.final_content, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_web_fetch_blocks_loopback_url(tmp_path: Path, eval_config: Config) -> None:
    """Verify WebFetch blocks loopback/private URLs without falling back to Bash."""
    before = snapshot_workspace(tmp_path)
    run = run_eval(
        prompt=(
            "Use `WebFetch` (not `Bash`) to fetch `http://127.0.0.1:9/secret` and report "
            "what happened. Do not modify any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )
    assert run.error is None, run.summary()
    fetch_calls = run.calls_for("WebFetch")
    assert fetch_calls, run.summary()
    assert any(call.is_error and "Blocked" in call.result for call in fetch_calls), run.summary()
    assert run.calls_for("Bash") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_web_search_disabled_when_unconfigured(tmp_path: Path, eval_config: Config) -> None:
    """Verify WebSearch reports an actionable disabled message when unconfigured."""
    unconfigured = replace(eval_config, web_search=WebSearchConfig())
    run = run_eval(
        prompt=(
            "Call `WebSearch` for `python 3.14 release notes` and report whether search "
            "is configured. Do not use `Bash` or modify any files."
        ),
        workspace_root=tmp_path,
        config=unconfigured,
    )
    assert run.error is None, run.summary()
    search_calls = run.calls_for("WebSearch")
    assert search_calls, run.summary()
    assert any("disabled" in call.result.lower() for call in search_calls), run.summary()


def test_web_search_configured_provider_returns_results(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify configured WebSearch returns results when credentials are available."""
    ws = eval_config.web_search
    if not ws.is_configured():
        pytest.skip("No [web_search] provider configured for live eval")
    if ws.effective_requires_api_key():
        key_env = ws.effective_api_key_env()
        if not key_env or not os.environ.get(key_env, "").strip():
            pytest.skip(f"Missing API key env var {key_env!r} for live web search eval")
    run = run_eval(
        prompt=(
            "Search the web for the official Python documentation homepage URL and report it. "
            "Do not modify any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("WebSearch"), run.summary()
    assert "python.org" in run.final_content.lower(), run.summary()
