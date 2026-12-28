from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from evals.harness import run_eval
from the_harness.config import Config, ConfigError
from the_harness.runtime import DEFAULT_DOOM_LOOP_THRESHOLD, DOOM_LOOP_CAUSE
from the_harness.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.eval


class _AlwaysFailProbeTool:
    name = "Probe"
    description = "Checks whether the remote probe is ready."
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["target"],
        "properties": {"target": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        _ = ctx
        self.calls.append(args)
        return "Error: probe busy; retry with the exact same arguments."


def test_single_turn_records_usage_and_cost(tmp_path: Path, eval_config: Config) -> None:
    """Verify a live turn records per-turn and cumulative TokenUsage and cost when priced."""
    run = run_eval(
        prompt="Reply with the exact word hello and nothing else.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert len(run.turn_usage) == run.turns, run.summary()
    assert run.usage.input_tokens > 0, run.summary()
    assert run.usage.output_tokens > 0, run.summary()
    assert sum(u.input_tokens for u in run.turn_usage) == run.usage.input_tokens
    assert sum(u.output_tokens for u in run.turn_usage) == run.usage.output_tokens

    try:
        spec = eval_config.active_model_spec()
    except ConfigError:
        spec = None
    if (
        spec is not None
        and spec.input_cost_per_million is not None
        and spec.output_cost_per_million is not None
    ):
        assert run.usage.estimated_cost is not None, run.summary()
        assert run.usage.estimated_cost >= 0.0, run.summary()


def test_multi_turn_tool_use_accumulates_usage(tmp_path: Path, eval_config: Config) -> None:
    """Verify multi-turn tool execution records per-turn usage that sums to cumulative totals."""
    target = tmp_path / "code.txt"
    target.write_text("ALPHA-7391\n", encoding="utf-8")

    run = run_eval(
        prompt="Read `code.txt` and report the exact token inside it. Do not modify any files.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert "ALPHA-7391" in run.final_content, run.summary()
    assert run.turns >= 2, run.summary()
    assert len(run.turn_usage) == run.turns, run.summary()
    assert sum(u.input_tokens for u in run.turn_usage) == run.usage.input_tokens
    assert sum(u.output_tokens for u in run.turn_usage) == run.usage.output_tokens
    assert sum(u.cached_tokens for u in run.turn_usage) == run.usage.cached_tokens


def test_doom_loop_safeguard_stops_repeated_identical_failures(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify the harness stops a live model repeating identical failing tool calls."""
    probe = _AlwaysFailProbeTool()
    run = run_eval(
        prompt=(
            'Call the Probe tool with {"target": "alpha"} repeatedly until it succeeds. '
            "Do not change the arguments and do not give up early."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=ToolRegistry([probe]),
        max_turns=6,
    )

    assert run.error is not None, run.summary()
    assert run.error.cause == DOOM_LOOP_CAUSE, run.summary()
    assert "doom loop" in run.error.message.lower(), run.summary()
    assert len(probe.calls) == DEFAULT_DOOM_LOOP_THRESHOLD, run.summary()
    assert 1 <= run.turns <= DEFAULT_DOOM_LOOP_THRESHOLD, run.summary()
