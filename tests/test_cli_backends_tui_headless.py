from __future__ import annotations

import asyncio
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from the_harness.app import run_tui, the_loop
from the_harness.config import Config, ProviderProfile, SelectionStore
from the_harness.harness import Harness
from the_harness.headless import EXIT_ERROR, EXIT_INVALID_ARGS, EXIT_PERMISSION_DENIED
from the_harness.runtime import CompactionError, PermissionMode, PermissionPolicy
from the_harness.session import Session, SessionStore
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.reasoning_picker import ReasoningPicker
from the_harness.tui.session_picker import SessionPicker
from the_harness.tui.status import StatusBar, StatusSnapshot, format_status_bar
from the_harness.tui.widgets import TranscriptNotice, TranscriptView

FAKE_AGY = Path(__file__).resolve().parent / "fake_agy_acp.py"


def _make_agy_config(tmp_path: Path) -> Config:
    return Config(
        provider="agy",
        model="default",
        base_url="",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={
            "agy": ProviderProfile(
                name="agy",
                transport="agy_acp",
                requires_api_key=False,
                command=(sys.executable, str(FAKE_AGY)),
            ),
            "openrouter": ProviderProfile(
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                default_model="test/model",
                api_key_env="OPENROUTER_API_KEY",
                requires_api_key=True,
            ),
        },
    )


class TestCliBackendsHeadlessAndTui:
    def test_headless_text_json_stream_json_and_denied_exit_code(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)

        # JSON mode with --max-budget-usd warning
        args_json = Namespace(
            p="hello world",
            output_format="json",
            permission_mode="ask",
            max_turns=10,
            max_budget_usd=2.0,
            verbose=False,
            debug=False,
            log_file=None,
        )
        the_loop(args_json, config=cfg, workspace_root=tmp_path, exit_on_nonzero=True)
        out, err = capsys.readouterr()
        payload = json.loads(out)
        assert payload["stop_reason"] == "end_turn"
        assert "hello world" in payload["result"]
        assert "--max-budget-usd" in err

        # Denied approval fails closed with exit code 5
        args_deny = Namespace(
            p='USE_TOOL:run_command execute {"command":"echo hi"} SUPPRESS_DENY_RESULT',
            output_format="text",
            permission_mode="ask",
            max_turns=10,
            max_budget_usd=None,
            verbose=False,
            debug=False,
            log_file=None,
        )
        with pytest.raises(SystemExit) as exc_info:
            the_loop(args_deny, config=cfg, workspace_root=tmp_path, exit_on_nonzero=True)
        assert exc_info.value.code == EXIT_PERMISSION_DENIED

        # Preflight auth failure exits with EXIT_ERROR
        monkeypatch.setenv("FAKE_AGY_AUTH", "logged_out")
        with pytest.raises(SystemExit) as preflight_exc:
            the_loop(args_json, config=cfg, workspace_root=tmp_path, exit_on_nonzero=True)
        assert preflight_exc.value.code == EXIT_ERROR
        assert "agy login" in capsys.readouterr().err

    def test_status_bar_renders_plan_for_cli_backend(self, tmp_path: Path) -> None:
        api_snap = StatusSnapshot(
            model="m",
            provider="openrouter",
            workspace_root=tmp_path,
            permission_mode=PermissionMode.ask,
        )
        assert "cost:—" in format_status_bar(api_snap)

        cli_snap = StatusSnapshot(
            model="default",
            provider="agy",
            workspace_root=tmp_path,
            permission_mode=PermissionMode.ask,
            is_cli_backend=True,
            billing_label="subscription",
        )
        rendered = format_status_bar(cli_snap)
        assert "plan:subscription" in rendered
        assert "effort:default" in rendered
        assert "cost:" not in rendered
        assert "reasoning:" not in rendered

        hidden_snap = StatusSnapshot(
            model="gemini-pro-orchestrator",
            provider="agy",
            workspace_root=tmp_path,
            permission_mode=PermissionMode.ask,
            is_cli_backend=True,
            billing_label="subscription",
            effort_supported=False,
        )
        assert "effort:" not in format_status_bar(hidden_snap)

    def test_tui_streaming_status_compact_and_switch_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(
                config=cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                session_store=store,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                status = app.query_one("#status-bar", StatusBar)
                assert status.snapshot.is_cli_backend is True
                assert "plan:subscription" in format_status_bar(status.snapshot)
                assert "effort:default" in str(status.render())

                # Compact raises clear delegated message
                assert app.session is not None
                with pytest.raises(CompactionError, match="managed natively"):
                    await harness.compact_session(app.session)

                # Submit turn and wait for completion so composer is idle before /model
                composer = app.query_one("#composer", PromptComposer)
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "tui hi", "images": ()})()
                )
                for _ in range(100):
                    await pilot.pause(0.05)
                    if (
                        not composer.is_busy
                        and app.session is not None
                        and app.session.backend_session_id == "agy-sess-456"
                    ):
                        break
                assert not composer.is_busy
                assert app.session is not None
                assert app.session.backend_session_id == "agy-sess-456"
                assert "effort:high" in str(status.render())
                transcript = app.query_one("#transcript", TranscriptView)
                assert len(transcript.children) >= 2

                # Assert /model backend-switch guard in TUI
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/model openrouter:test/model", "images": ()})()
                )
                await pilot.pause()
                assert harness.config.provider == "agy"
                notices = [str(w.render()) for w in transcript.query(TranscriptNotice)]
                assert any("Cannot switch backends mid-conversation" in n for n in notices)

                # Assert /resume rejects incompatible saved session without losing active session
                active_session_id = app.session.id
                incompatible = Session(
                    workspace_root=tmp_path,
                    backend_transport="agy_acp",
                    backend_provider="missing-agy",
                    backend_session_id="sess-x",
                )
                incompatible.add_user_message("old")
                store.save_session(incompatible)
                await app.on_session_picker_selected(SessionPicker.Selected(incompatible.id))
                await pilot.pause()
                assert app.session.id == active_session_id
                notices = [str(w.render()) for w in transcript.query(TranscriptNotice)]
                assert any("not configured in this workspace" in n for n in notices)

        asyncio.run(_run())

    def test_run_tui_rejects_incompatible_resumed_session(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")
        bad_session = Session(
            workspace_root=tmp_path,
            backend_transport="agy_acp",
            backend_provider="other-workspace-agy",
            backend_session_id="sess-other",
        )
        store.save_session(bad_session)
        args = Namespace(
            continue_session=True,
            resume=False,
            permission_mode="ask",
            max_turns=10,
            verbose=False,
            debug=False,
            log_file=None,
        )
        with pytest.raises(SystemExit) as exc_info:
            run_tui(
                args,
                config=cfg,
                workspace_root=tmp_path,
                session_store=store,
            )
        assert exc_info.value.code == EXIT_INVALID_ARGS
        assert "not configured in this workspace" in capsys.readouterr().err

    def test_tui_cli_effort_discovery_and_cycling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(
                config=cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                session_store=store,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                status = app.query_one("#status-bar", StatusBar)
                composer = app.query_one("#composer", PromptComposer)
                assert "effort:default" in str(status.render())

                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "tui hi", "images": ()})()
                )
                for _ in range(100):
                    await pilot.pause(0.05)
                    if (
                        not composer.is_busy
                        and app.session is not None
                        and app.session.backend_session_id == "agy-sess-456"
                    ):
                        break
                assert "effort:high" in str(status.render())

                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort off", "images": ()})()
                )
                await pilot.pause()
                assert "effort:high" in str(status.render())
                transcript = app.query_one("#transcript", TranscriptView)
                notices = [str(w.render()) for w in transcript.query(TranscriptNotice)]
                assert any("not supported by agy/default" in n for n in notices)

                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort medium", "images": ()})()
                )
                await pilot.pause()
                assert "effort:medium" in str(status.render())
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert "effort:high" in str(status.render())
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert "effort:xhigh" in str(status.render())

                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "LIVE_USAGE", "images": ()})()
                )
                for _ in range(100):
                    await pilot.pause(0.05)
                    if not composer.is_busy and "1,048,576" in str(status.render()):
                        break
                rendered = str(status.render())
                assert "ctx:14,223/1,048,576 (1.4%)" in rendered
                assert "effort:low" in rendered

        asyncio.run(_run())

    def test_tui_cli_effort_and_model_survive_restart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        selection = SelectionStore(tmp_path / "selection.json")

        async def _run() -> None:
            harness = Harness(
                config=cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                session_store=SessionStore(base_dir=tmp_path / "sessions"),
                selection_store=selection,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort medium", "images": ()})()
                )
                await pilot.pause()

        asyncio.run(_run())

        restored = Harness(
            config=cfg,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            session_store=SessionStore(base_dir=tmp_path / "sessions"),
            selection_store=selection,
        )
        restored.restore_persisted_selection()
        assert restored.reasoning_effort.value == "medium"
        assert restored.effort_status()[0] == "medium"

    def test_tui_cli_effort_picker_probes_before_first_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(
                config=cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                session_store=store,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                status = app.query_one("#status-bar", StatusBar)
                assert "effort:default" in str(status.render())

                # Running /effort before turn 1 connects agy acp and loads exact model options
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort", "images": ()})()
                )
                await pilot.pause()
                assert "effort:high" in str(status.render())
                picker = app.query_one(ReasoningPicker)
                header = str(picker.query_one("#reasoning-picker-header").render())
                assert "agy/default" in header
                option_list = picker.query_one("#reasoning-picker-list")
                assert [opt.id for opt in option_list.options] == [
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                ]
                labels = [str(opt.prompt) for opt in option_list.options]
                assert any(
                    "high" in lbl and "default" in lbl and "current" in lbl for lbl in labels
                )
                await pilot.press("escape")
                await pilot.pause()

                # Switching to medium keeps high labeled as (default) and marks medium (current)
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort medium", "images": ()})()
                )
                await pilot.pause()
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort", "images": ()})()
                )
                await pilot.pause()
                option_list = app.query_one(ReasoningPicker).query_one("#reasoning-picker-list")
                labels = [str(opt.prompt) for opt in option_list.options]
                assert any("high" in lbl and "(default)" in lbl for lbl in labels)
                assert any("medium" in lbl and "(current)" in lbl for lbl in labels)

        asyncio.run(_run())

    def test_tui_cli_effort_arg_before_first_turn_probes_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_agy_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(
                config=cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                session_store=store,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                status = app.query_one("#status-bar", StatusBar)
                # Pre-connect /effort xhigh probes live options and succeeds (xhigh is advertised)
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort xhigh", "images": ()})()
                )
                await pilot.pause()
                assert "effort:xhigh" in str(status.render())

                # /effort off is rejected cleanly against the live advertised options
                await app.on_prompt_composer_submitted(
                    type("_Sub", (), {"text": "/effort off", "images": ()})()
                )
                await pilot.pause()
                assert "effort:xhigh" in str(status.render())
                transcript = app.query_one("#transcript", TranscriptView)
                notices = [str(w.render()) for w in transcript.query(TranscriptNotice)]
                assert any("not supported by agy/default" in n for n in notices)

        asyncio.run(_run())
