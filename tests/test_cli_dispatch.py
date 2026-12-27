from __future__ import annotations

from unittest.mock import patch

import pytest

import the_harness
from the_harness import _build_parser, app, main


class TestCliDispatch:
    def test_parser_makes_prompt_optional_and_forwards_flags(self) -> None:
        parser = _build_parser()

        tui_args = parser.parse_args([])
        assert tui_args.p is None
        assert tui_args.provider is None
        assert tui_args.model is None
        assert tui_args.base_url is None
        assert tui_args.permission_mode == "ask"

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
            ]
        )
        assert flagged.p is None
        assert flagged.provider == "openai"
        assert flagged.model == "gpt-4o"
        assert flagged.base_url == "https://example.test/v1"
        assert flagged.permission_mode == "plan"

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
                    "full_auto",
                ]
            )

        mock_tui.assert_called_once()
        mock_loop.assert_not_called()
        args = mock_tui.call_args.args[0]
        assert args.p is None
        assert args.provider == "openrouter"
        assert args.model == "anthropic/claude-haiku-4.5"
        assert args.base_url == "https://example.test/v1"
        assert args.permission_mode == "full_auto"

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
            def __init__(self, harness) -> None:
                captured["harness"] = harness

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
            },
            dotenv=True,
        )
        assert captured["ran"] is True
        harness = captured["harness"]
        assert harness.permission_policy.mode.value == "plan"  # type: ignore[attr-defined]
