from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

import the_harness
from tests.tui_support import make_config
from the_harness import _build_parser, app, main
from the_harness.session import Session, SessionStore, TokenUsage

if TYPE_CHECKING:
    from pathlib import Path


class TestCliDispatch:
    def test_parser_makes_prompt_optional_and_forwards_flags(self) -> None:
        parser = _build_parser()

        tui_args = parser.parse_args([])
        assert tui_args.p is None
        assert tui_args.provider is None
        assert tui_args.model is None
        assert tui_args.base_url is None
        assert tui_args.permission_mode == "auto"
        assert tui_args.verbose is False
        assert tui_args.debug is False
        assert tui_args.log_file is None
        assert tui_args.trace_file is None

        flagged = parser.parse_args(
            [
                "--provider",
                "openai",
                "--model",
                "gpt-4o",
                "--base-url",
                "https://example.test/v1",
                "--permission-mode",
                "plan",
                "-v",
                "--debug",
                "--log-file",
                "/tmp/th.log",
                "--trace-file",
                "/tmp/th-trace.jsonl",
            ]
        )
        assert flagged.p is None
        assert flagged.provider == "openai"
        assert flagged.model == "gpt-4o"
        assert flagged.base_url == "https://example.test/v1"
        assert flagged.permission_mode == "plan"
        assert flagged.verbose is True
        assert flagged.debug is True
        assert flagged.log_file == "/tmp/th.log"
        assert flagged.trace_file == "/tmp/th-trace.jsonl"

    def test_parser_does_not_expose_quiet_flag(self) -> None:
        parser = _build_parser()
        help_text = parser.format_help()
        assert "--quiet" not in help_text
        assert "-q," not in help_text
        with pytest.raises(SystemExit):
            parser.parse_args(["--quiet"])

    def test_main_configures_logging_precedence_and_log_file(self) -> None:
        with (
            patch.object(the_harness, "the_loop"),
            patch.object(the_harness, "configure_logging") as mock_cfg,
        ):
            main(["-p", "hi", "--verbose", "--debug", "--log-file", "/tmp/debug.log"])

        mock_cfg.assert_called_once_with(level=10, log_file="/tmp/debug.log", trace_file=None)

    def test_main_forwards_trace_file(self) -> None:
        with (
            patch.object(the_harness, "the_loop"),
            patch.object(the_harness, "configure_logging") as mock_cfg,
        ):
            main(["-p", "hi", "--trace-file", "/tmp/trace.jsonl"])

        mock_cfg.assert_called_once_with(level=30, log_file=None, trace_file="/tmp/trace.jsonl")

    def test_main_exits_code_2_when_trace_file_unwritable(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with (
            patch.object(the_harness, "the_loop") as mock_loop,
            patch.object(
                the_harness, "configure_logging", side_effect=OSError("Permission denied")
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(["-p", "hi", "--trace-file", "/no/such/trace.jsonl"])

        assert exc_info.value.code == 2
        mock_loop.assert_not_called()
        assert "Unable to open trace file" in capsys.readouterr().err

    def test_main_exits_code_2_when_log_file_unwritable(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with (
            patch.object(the_harness, "the_loop") as mock_loop,
            patch.object(
                the_harness, "configure_logging", side_effect=OSError("Permission denied")
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(["-p", "hi", "--log-file", "/no/such/path.log"])

        assert exc_info.value.code == 2
        mock_loop.assert_not_called()
        assert "Unable to open log file" in capsys.readouterr().err

    def test_prompt_flag_dispatches_to_headless_even_on_non_tty(self) -> None:
        with (
            patch.object(the_harness.sys.stdin, "isatty", return_value=False),
            patch.object(the_harness.sys.stdout, "isatty", return_value=False),
            patch.object(the_harness, "the_loop") as mock_loop,
            patch.object(the_harness, "run_tui") as mock_tui,
            patch.object(the_harness, "configure_logging"),
        ):
            main(
                [
                    "-p",
                    "hello",
                    "--provider",
                    "openai",
                    "--model",
                    "gpt-4o",
                    "--base-url",
                    "https://example.test/v1",
                    "--permission-mode",
                    "auto_edit",
                ]
            )

        mock_loop.assert_called_once()
        mock_tui.assert_not_called()
        args = mock_loop.call_args.args[0]
        assert args.p == "hello"
        assert args.provider == "openai"
        assert args.model == "gpt-4o"
        assert args.base_url == "https://example.test/v1"
        assert args.permission_mode == "auto_edit"

    def test_no_prompt_on_tty_dispatches_to_tui_with_flags(self) -> None:
        with (
            patch.object(the_harness.sys.stdin, "isatty", return_value=True),
            patch.object(the_harness.sys.stdout, "isatty", return_value=True),
            patch.object(the_harness, "the_loop") as mock_loop,
            patch.object(the_harness, "run_tui") as mock_tui,
            patch.object(the_harness, "configure_logging"),
        ):
            main(
                [
                    "--provider",
                    "openrouter",
                    "--model",
                    "anthropic/claude-haiku-4.5",
                    "--base-url",
                    "https://example.test/v1",
                    "--permission-mode",
                    "auto",
                ]
            )

        mock_tui.assert_called_once()
        mock_loop.assert_not_called()
        args = mock_tui.call_args.args[0]
        assert args.p is None
        assert args.provider == "openrouter"
        assert args.model == "anthropic/claude-haiku-4.5"
        assert args.base_url == "https://example.test/v1"
        assert args.permission_mode == "auto"

    @pytest.mark.parametrize(
        ("stdin_tty", "stdout_tty"),
        [(False, False), (False, True), (True, False)],
    )
    def test_no_prompt_on_non_tty_exits_with_error(
        self,
        *,
        stdin_tty: bool,
        stdout_tty: bool,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with (
            patch.object(the_harness.sys.stdin, "isatty", return_value=stdin_tty),
            patch.object(the_harness.sys.stdout, "isatty", return_value=stdout_tty),
            patch.object(the_harness, "the_loop") as mock_loop,
            patch.object(the_harness, "run_tui") as mock_tui,
            patch.object(the_harness, "configure_logging"),
            pytest.raises(SystemExit) as exc_info,
        ):
            main([])

        assert exc_info.value.code == 2
        mock_loop.assert_not_called()
        mock_tui.assert_not_called()
        stderr = capsys.readouterr().err
        assert "TTY" in stderr
        assert "-p" in stderr

    def test_run_tui_forwards_cli_config_and_permission_mode(self) -> None:
        args = _build_parser().parse_args(
            [
                "--provider",
                "openai",
                "--model",
                "gpt-4o",
                "--base-url",
                "https://example.test/v1",
                "--permission-mode",
                "plan",
            ]
        )
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness
                captured["session"] = session

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "load_config") as mock_load_config,
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            mock_load_config.return_value = object()
            app.run_tui(args)

        mock_load_config.assert_called_once_with(
            cli_overrides={
                "provider": "openai",
                "model": "gpt-4o",
                "base_url": "https://example.test/v1",
                "sandbox": None,
            },
            dotenv=True,
        )
        assert captured["ran"] is True
        assert captured["session"] is None
        harness = captured["harness"]
        assert harness.permission_policy.mode.value == "plan"  # type: ignore[attr-defined]

    def test_run_tui_forwards_and_validates_max_turns(self) -> None:
        args = _build_parser().parse_args(["--max-turns", "7"])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness
                captured["session"] = session

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "load_config", return_value=object()),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(args)

        assert captured["ran"] is True
        assert captured["harness"].max_turns == 7  # type: ignore[attr-defined]

    @pytest.mark.parametrize("bad_turns", ["0", "-2"])
    def test_run_tui_rejects_non_positive_max_turns(
        self,
        bad_turns: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["--max-turns", bad_turns])
        with (
            patch.object(app, "is_logging_configured", return_value=True),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.run_tui(args)

        assert exc_info.value.code == 2
        assert "--max-turns" in capsys.readouterr().err

    def test_max_turns_help_mentions_tui_and_headless(self) -> None:
        help_text = _build_parser().format_help()
        assert "headless" in help_text
        assert "TUI" in help_text

    def test_parser_supports_continue_and_resume_flags(self) -> None:
        parser = _build_parser()
        default_args = parser.parse_args([])
        assert default_args.continue_session is False
        assert default_args.resume is False

        assert parser.parse_args(["-c"]).continue_session is True
        assert parser.parse_args(["--continue"]).continue_session is True
        assert parser.parse_args(["-r"]).resume is True
        assert parser.parse_args(["--resume"]).resume is True

    @pytest.mark.parametrize("flags", [["-c", "-r"], ["--continue", "--resume"]])
    def test_continue_and_resume_are_mutually_exclusive(
        self,
        flags: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            main(flags)
        assert exc_info.value.code == 2
        assert "not allowed" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["-c", "-r"])
    def test_continue_and_resume_reject_prompt_flag(
        self,
        flag: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with (
            patch.object(the_harness, "configure_logging"),
            pytest.raises(SystemExit) as exc_info,
        ):
            main(["-p", "hi", flag])
        assert exc_info.value.code == 2
        assert "cannot be used with -p" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["-c", "-r"])
    def test_continue_and_resume_require_tty(
        self,
        flag: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with (
            patch.object(the_harness.sys.stdin, "isatty", return_value=False),
            patch.object(the_harness.sys.stdout, "isatty", return_value=True),
            patch.object(the_harness, "configure_logging"),
            patch.object(the_harness, "run_tui") as mock_tui,
            pytest.raises(SystemExit) as exc_info,
        ):
            main([flag])
        assert exc_info.value.code == 2
        mock_tui.assert_not_called()
        assert "TTY" in capsys.readouterr().err

    def test_run_tui_forwards_explicit_session(self, tmp_path: Path) -> None:
        args = _build_parser().parse_args([])
        explicit = Session(id="explicit-session", workspace_root=tmp_path)
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness
                captured["session"] = session

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(
                args,
                session=explicit,
                config=make_config(),
                workspace_root=tmp_path,
            )

        assert captured["ran"] is True
        assert captured["session"] is explicit

    def test_run_tui_continue_loads_latest_session_for_workspace(self, tmp_path: Path) -> None:
        workspace = tmp_path / "repo"
        other = tmp_path / "other"
        workspace.mkdir()
        other.mkdir()
        store = SessionStore(tmp_path / "sessions")

        older = Session(
            id="older",
            workspace_root=workspace,
            created_at="2026-01-01T10:00:00+00:00",
            updated_at="2026-01-01T10:00:00+00:00",
        )
        older.add_user_message("Old question", timestamp="2026-01-01T10:00:00+00:00")
        store.save_session(older)

        latest = Session(
            id="latest",
            workspace_root=workspace,
            created_at="2026-01-02T10:00:00+00:00",
            updated_at="2026-01-02T10:00:00+00:00",
        )
        latest.add_user_message("Latest question", timestamp="2026-01-02T10:00:00+00:00")
        latest.add_assistant_message("Latest answer", timestamp="2026-01-02T10:01:00+00:00")
        latest.record_usage(TokenUsage(input_tokens=120, output_tokens=30, estimated_cost=0.005))
        store.save_session(latest)

        unrelated = Session(
            id="unrelated",
            workspace_root=other,
            created_at="2026-01-03T10:00:00+00:00",
            updated_at="2026-01-03T10:00:00+00:00",
        )
        unrelated.add_user_message("Other workspace", timestamp="2026-01-03T10:00:00+00:00")
        store.save_session(unrelated)

        args = _build_parser().parse_args(["-c"])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["session"] = session

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )

        assert captured["ran"] is True
        loaded = captured["session"]
        assert isinstance(loaded, Session)
        assert loaded.id == "latest"
        assert loaded.usage.estimated_cost == pytest.approx(0.005)

    def test_run_tui_continue_errors_when_no_saved_session(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        workspace = tmp_path / "empty-repo"
        workspace.mkdir()
        store = SessionStore(tmp_path / "sessions")
        args = _build_parser().parse_args(["-c"])
        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "HarnessTuiApp") as mock_tui,
            pytest.raises(SystemExit) as exc_info,
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )
        assert exc_info.value.code == 2
        mock_tui.assert_not_called()
        assert "No saved session" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["-c", "-r"])
    def test_run_tui_session_flags_error_when_list_sessions_fails(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        flag: str,
    ) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        store = SessionStore(tmp_path / "sessions")
        args = _build_parser().parse_args([flag])
        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(store, "list_sessions", side_effect=OSError("permission denied")),
            patch.object(app, "HarnessTuiApp") as mock_tui,
            pytest.raises(SystemExit) as exc_info,
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )
        assert exc_info.value.code == 2
        mock_tui.assert_not_called()
        assert "Unable to list saved sessions" in capsys.readouterr().err

    def test_run_tui_resume_errors_when_no_saved_sessions(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        workspace = tmp_path / "empty-repo"
        workspace.mkdir()
        store = SessionStore(tmp_path / "sessions")
        args = _build_parser().parse_args(["-r"])
        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "HarnessTuiApp") as mock_tui,
            pytest.raises(SystemExit) as exc_info,
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )
        assert exc_info.value.code == 2
        mock_tui.assert_not_called()
        assert "No saved sessions" in capsys.readouterr().err

    def test_run_tui_resume_selects_and_loads_session(self, tmp_path: Path) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        store = SessionStore(tmp_path / "sessions")
        saved = Session(id="pick-me", workspace_root=workspace)
        saved.add_user_message("Pick this session")
        store.save_session(saved)

        args = _build_parser().parse_args(["-r"])
        captured: dict[str, object] = {}

        class _FakePickerApp:
            def __init__(self, summaries, *, workspace_root) -> None:
                captured["summaries"] = summaries
                captured["workspace_root"] = workspace_root

            def run(self) -> str | None:
                return "pick-me"

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["session"] = session

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "SessionPickerApp", _FakePickerApp),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )

        assert captured["ran"] is True
        assert captured["workspace_root"] == workspace.resolve()
        assert isinstance(captured["session"], Session)
        assert captured["session"].id == "pick-me"

    def test_run_tui_resume_cancel_exits_cleanly_without_launching_tui(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        store = SessionStore(tmp_path / "sessions")
        saved = Session(id="s1", workspace_root=workspace)
        saved.add_user_message("Hello")
        store.save_session(saved)

        args = _build_parser().parse_args(["-r"])

        class _FakePickerApp:
            def __init__(self, summaries, *, workspace_root) -> None:
                pass

            def run(self) -> str | None:
                return None

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "SessionPickerApp", _FakePickerApp),
            patch.object(app, "HarnessTuiApp") as mock_tui,
        ):
            app.run_tui(
                args,
                session_store=store,
                config=make_config(),
                workspace_root=workspace,
            )

        mock_tui.assert_not_called()


class TestStartupSelectionRestore:
    def test_run_tui_restores_persisted_model_and_effort(self, tmp_path: Path) -> None:
        selection_path = tmp_path / "selection.json"
        selection_path.write_text(
            json.dumps(
                {
                    "shared": {
                        "provider": "openrouter",
                        "model": "openai/gpt-4o-mini",
                        "effort": "high",
                    }
                }
            ),
            encoding="utf-8",
        )
        args = _build_parser().parse_args([])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(
                app, "load_config", return_value=replace(make_config(), explicit_selection=False)
            ),
            patch.object(app, "USER_SELECTION_PATH", selection_path),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(args)

        harness = captured["harness"]
        assert harness.config.model == "openai/gpt-4o-mini"  # type: ignore[attr-defined]
        assert harness.reasoning_effort.value == "high"  # type: ignore[attr-defined]

    def test_run_tui_does_not_restore_when_config_is_injected(self, tmp_path: Path) -> None:
        selection_path = tmp_path / "selection.json"
        selection_path.write_text(
            json.dumps({"shared": {"provider": "openrouter", "model": "injected/model"}}),
            encoding="utf-8",
        )
        args = _build_parser().parse_args([])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "USER_SELECTION_PATH", selection_path),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(args, config=make_config())

        harness = captured["harness"]
        assert harness.config.model == "anthropic/claude-haiku-4.5"  # type: ignore[attr-defined]

    def test_run_tui_does_not_override_explicit_cli_model_or_provider(self, tmp_path: Path) -> None:
        selection_path = tmp_path / "selection.json"
        selection_path.write_text(
            json.dumps({"shared": {"provider": "openrouter", "model": "stale/model"}}),
            encoding="utf-8",
        )
        args = _build_parser().parse_args(["--model", "openai/gpt-4o-mini"])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness

            def run(self) -> None:
                captured["ran"] = True

        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(
                app, "load_config", return_value=replace(make_config(), explicit_selection=False)
            ),
            patch.object(app, "USER_SELECTION_PATH", selection_path),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(args)

        harness = captured["harness"]
        assert harness.config.model == "anthropic/claude-haiku-4.5"  # type: ignore[attr-defined]

    def test_run_tui_does_not_override_config_with_explicit_selection(self, tmp_path: Path) -> None:
        selection_path = tmp_path / "selection.json"
        selection_path.write_text(
            json.dumps({"shared": {"provider": "openrouter", "model": "stale/model"}}),
            encoding="utf-8",
        )
        args = _build_parser().parse_args([])
        captured: dict[str, object] = {}

        class _FakeTuiApp:
            def __init__(self, harness, *, session=None) -> None:
                captured["harness"] = harness

            def run(self) -> None:
                captured["ran"] = True

        cfg = replace(make_config(), explicit_selection=True)
        with (
            patch.object(app, "is_logging_configured", return_value=True),
            patch.object(app, "load_config", return_value=cfg),
            patch.object(app, "USER_SELECTION_PATH", selection_path),
            patch.object(app, "HarnessTuiApp", _FakeTuiApp),
        ):
            app.run_tui(args)

        harness = captured["harness"]
        assert harness.config.model == "anthropic/claude-haiku-4.5"  # type: ignore[attr-defined]

    def test_init_headless_harness_respects_explicit_selection(self, tmp_path: Path) -> None:
        selection_path = tmp_path / "selection.json"
        selection_path.write_text(
            json.dumps({"shared": {"provider": "openrouter", "model": "stale/model"}}),
            encoding="utf-8",
        )
        args = _build_parser().parse_args(["-p", "hi"])
        cfg = replace(make_config(), explicit_selection=True)
        with patch.object(app, "USER_SELECTION_PATH", selection_path):
            harness = app._init_headless_harness(
                args,
                config=None,
                resolved_config=cfg,
                workspace_root=tmp_path,
                registry=None,
                resolved_turns=5,
                resolved_budget=None,
                permission_policy=None,
                lsp_tool_override=None,
            )
        assert harness.config.model == "anthropic/claude-haiku-4.5"
