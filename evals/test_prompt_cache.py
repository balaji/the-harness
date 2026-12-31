from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval
from the_harness.runtime import cache_hit_ratio, format_cost_report, format_usage_summary

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_multi_turn_cache_telemetry(tmp_path: Path, eval_config: Config) -> None:
    """Verify multi-turn execution with cache hints records valid cache hit ratio telemetry."""
    target = tmp_path / "memo.txt"
    target.write_text("CACHE-TOKEN-42\n", encoding="utf-8")

    run = run_eval(
        prompt="Read memo.txt and reply with the exact token inside it. Do not modify any files.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert "CACHE-TOKEN-42" in run.final_content, run.summary()
    assert run.turns >= 2, run.summary()
    assert run.usage.input_tokens > 0, run.summary()
    assert sum(u.cached_tokens for u in run.turn_usage) == run.usage.cached_tokens

    ratio = cache_hit_ratio(run.usage)
    assert ratio is not None
    assert 0.0 <= ratio <= 1.0

    usage_summary = format_usage_summary(run.usage)
    assert "cache_hit=" in usage_summary
    cost_report = format_cost_report(run.session, eval_config)
    assert "cache hit ratio:" in cost_report
