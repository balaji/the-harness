from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval, snapshot_workspace
from the_harness.config import Config, ConfigError, ModelSpec
from the_harness.prompt import build_system_prompt
from the_harness.runtime import CONTEXT_OVERFLOW_CAUSE, estimate_request_tokens
from the_harness.runtime.context_budget import STALE_TOOL_STUB_PREFIX
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.eval


def _with_constrained_model(
    config: Config,
    *,
    context_window: int,
    safety_reserve: int,
) -> Config:
    try:
        base_spec = config.active_model_spec()
        spec = replace(
            base_spec,
            context_window=context_window,
            context_safety_reserve=safety_reserve,
        )
    except ConfigError:
        spec = ModelSpec(
            id=config.model,
            provider=config.provider,
            context_window=context_window,
            context_safety_reserve=safety_reserve,
        )
    models = dict(config.models)
    models[f"{config.provider}:{config.model}"] = spec
    return replace(config, models=models, context_safety_reserve=safety_reserve)


def _padded_file(header: str, footer: str, *, line_count: int = 200) -> str:
    body = [
        f"LOG_ENTRY_{idx:04d} status=ok payload=padding_text_for_context_budget"
        for idx in range(line_count)
    ]
    return "\n".join([header, *body, footer, ""])


def test_multi_turn_prunes_stale_tool_output_under_constrained_budget(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify multi-turn execution prunes stale tool outputs while returning both codes."""
    step1 = tmp_path / "step1.txt"
    step2 = tmp_path / "step2.txt"
    step1.write_text(
        _padded_file("FIRST_CODE=ORBIT-4192", "NEXT_FILE=step2.txt"),
        encoding="utf-8",
    )
    step2.write_text(
        _padded_file("SECOND_HEADER=start", "SECOND_CODE=QUARTZ-8831"),
        encoding="utf-8",
    )
    before = snapshot_workspace(tmp_path)

    prompt = (
        "Inspect the complete contents of step1.txt to retrieve FIRST_CODE and the next "
        "file's name, then inspect the complete contents of that second file to retrieve "
        "SECOND_CODE. Reply with both exact codes and do not modify any files."
    )
    registry = build_default_registry()
    system_prompt = build_system_prompt(
        workspace_root=tmp_path,
        registry=registry,
        include_user_global=False,
    ).render()
    base_tokens = estimate_request_tokens(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        tools=registry.catalog(),
    )
    safety_reserve = 1_500
    constrained = _with_constrained_model(
        eval_config,
        context_window=base_tokens + 6_000 + safety_reserve,
        safety_reserve=safety_reserve,
    )

    run = run_eval(
        prompt=prompt,
        workspace_root=tmp_path,
        config=constrained,
        registry=registry,
        system_prompt=system_prompt,
        enable_skills=False,
        include_user_global=False,
        context_safety_reserve=safety_reserve,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert "ORBIT-4192" in run.final_content, run.summary()
    assert "QUARTZ-8831" in run.final_content, run.summary()
    assert run.turns >= 3, run.summary()
    assert len(run.tool_calls) >= 2, run.summary()
    assert len(run.turn_usage) == run.turns, run.summary()
    assert all(entry.input_tokens > 0 for entry in run.turn_usage), run.summary()

    saw_pruned_stub = False
    for request_messages in run.projected_requests:
        assistant_call_ids = {
            tc["id"]
            for msg in request_messages
            if msg.get("role") == "assistant"
            for tc in (msg.get("tool_calls") or ())
        }
        for msg in request_messages:
            if msg.get("role") == "tool":
                assert msg.get("tool_call_id") in assistant_call_ids, run.summary()
                content = msg.get("content")
                if isinstance(content, str) and content.startswith(STALE_TOOL_STUB_PREFIX):
                    saw_pruned_stub = True
    assert saw_pruned_stub, "Expected at least one outbound request with a pruned tool stub"

    assert not any(
        isinstance(msg.content, str) and msg.content.startswith(STALE_TOOL_STUB_PREFIX)
        for msg in run.messages
    )
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_overflow_terminates_cleanly_before_api_call(tmp_path: Path, eval_config: Config) -> None:
    """Verify unrecoverable context overflow emits TurnError before calling the API."""
    constrained = _with_constrained_model(
        eval_config,
        context_window=500,
        safety_reserve=400,
    )

    run = run_eval(
        prompt="Summarize this workspace.",
        workspace_root=tmp_path,
        config=constrained,
        enable_skills=False,
        include_user_global=False,
        context_safety_reserve=400,
    )

    assert run.error is not None, run.summary()
    assert run.error.cause == CONTEXT_OVERFLOW_CAUSE, run.summary()
    assert run.projected_requests == (), run.summary()
