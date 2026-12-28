from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval, snapshot_workspace
from the_harness.config import Config, ConfigError, ModelSpec
from the_harness.harness import Harness
from the_harness.prompt import build_system_prompt
from the_harness.runtime import (
    CompactionComplete,
    CompactionStart,
    PermissionMode,
    PermissionPolicy,
    estimate_request_tokens,
    is_compaction_summary,
)
from the_harness.session import SessionStore
from the_harness.tools import build_default_registry
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.widgets import AssistantMessage, TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.eval


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 60.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    step = 0.1
    while composer.is_busy or elapsed < 0.2:
        await asyncio.sleep(step)
        elapsed += step
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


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
        f"ENTRY_{idx:04d} status=ok note=padding_payload_for_compaction_verification"
        for idx in range(line_count)
    ]
    return "\n".join([header, *body, footer, ""])


def test_tui_manual_compact_preserves_context_and_raw_transcript(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    eval_config: Config,
) -> None:
    """Verify /compact [focus] summarizes history, updates ctx, and keeps raw transcript."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    service_py = src_dir / "service.py"
    service_py.write_text(
        _padded_file('RELEASE_TAG = "NOVA-7319"', "TIMEOUT_SECONDS = 42", line_count=180),
        encoding="utf-8",
    )
    before = snapshot_workspace(tmp_path)
    sessions_dir = tmp_path_factory.mktemp("compaction_eval_sessions")
    store = SessionStore(sessions_dir)

    async def _run() -> None:
        harness = Harness(
            config=eval_config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            session_store=store,
        )
        app = HarnessTuiApp(harness, include_user_global=False)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(
                PromptComposer.Submitted(
                    "Inspect src/service.py, note its release tag and timeout constraint, "
                    "and summarize briefly without modifying any files."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assert app.session is not None
            tokens_before = app.status_snapshot.context_tokens
            raw_before = len(app.session.messages)
            assert tokens_before > 0

            composer.post_message(
                PromptComposer.Submitted(
                    "/compact preserve release tag, timeout constraint, and inspected file paths"
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            notices = [str(n.render()) for n in app.query(TranscriptNotice)]
            assert any("Compacted conversation:" in text for text in notices), notices
            assert any(is_compaction_summary(m) for m in app.session.messages)
            assert app.status_snapshot.context_tokens < tokens_before
            raw_persisted = store.load_raw_messages(tmp_path, app.session.id)
            assert len(raw_persisted) >= raw_before

            composer.post_message(
                PromptComposer.Submitted(
                    "Without re-reading any files, what were the exact release tag, "
                    "timeout value, and inspected file path?"
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            reply = assistants[-1].text
            assert "NOVA-7319" in reply, reply
            assert "42" in reply, reply
            assert "service.py" in reply, reply

    asyncio.run(_run())
    assert snapshot_workspace(tmp_path) == before


def test_auto_compaction_triggers_and_preserves_multi_step_recall(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify automatic compaction triggers near 85% context and preserves exact recall."""
    part1 = tmp_path / "part1.txt"
    part2 = tmp_path / "part2.txt"
    part1_text = _padded_file("ALPHA_CODE=CEDAR-6042", "NEXT_FILE=part2.txt", line_count=220)
    part1.write_text(part1_text, encoding="utf-8")
    part2.write_text("BETA_CODE=MAPLE-9518\n", encoding="utf-8")
    before = snapshot_workspace(tmp_path)

    prompt = (
        "Inspect the complete contents of part1.txt to retrieve ALPHA_CODE and the next "
        "file's name, then inspect that next file to retrieve BETA_CODE. Reply with both "
        "exact codes and do not modify any files."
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
    part1_tokens = estimate_request_tokens([{"role": "tool", "content": part1_text}])
    # Size window so Turn 2 (base + part1) crosses 85% while staying under effective_limit.
    safety_reserve = 500
    context_window = int((base_tokens + part1_tokens) / 0.88)
    constrained = _with_constrained_model(
        eval_config,
        context_window=context_window,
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
    assert any(isinstance(e, CompactionStart) and e.trigger == "auto" for e in run.events), (
        run.summary()
    )
    assert any(isinstance(e, CompactionComplete) and e.trigger == "auto" for e in run.events), (
        run.summary()
    )
    assert "CEDAR-6042" in run.final_content, run.summary()
    assert "MAPLE-9518" in run.final_content, run.summary()
    assert len(run.calls_for("Read")) >= 2, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
