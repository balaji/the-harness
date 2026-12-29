from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from tests.tui_support import FakeStreamClient, make_config
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.session import SessionSummary, TokenUsage
from the_harness.tools import ToolRegistry
from the_harness.tui import (
    DARK_THEME_NAME,
    LIGHT_THEME_NAME,
    HarnessTuiApp,
    SessionPickerApp,
    detect_terminal_theme,
)
from the_harness.tui.theme import parse_colorfgbg, parse_osc11_response

if TYPE_CHECKING:
    from pathlib import Path


def _build_tui_app(tmp_path: Path, mode: str) -> HarnessTuiApp:
    harness = Harness(
        config=make_config(),
        workspace_root=tmp_path,
        registry=ToolRegistry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        client=FakeStreamClient([]),
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
        theme_detector=lambda: mode,  # type: ignore[arg-type, return-value]
    )


class TestTerminalThemeDetection:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("\x1b]11;rgb:ffff/ffff/ffff\x07", "light"),
            ("\x1b]11;rgb:ff/ff/ff\x1b\\", "light"),
            ("\x1b]11;rgb:0000/0000/0000\x07", "dark"),
            ("\x1b]11;rgb:1e1e/1e1e/1e1e\x1b\\", "dark"),
            ("\x1b]11;rgb:d000/d000/d000\x07", "light"),
            ("\x1b]11;rgb:4000/4000/4000\x07", "dark"),
            ("", None),
            ("garbage", None),
        ],
    )
    def test_parse_osc11_response(self, raw: str, expected: str | None) -> None:
        assert parse_osc11_response(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("15;0", "dark"),
            ("0;15", "light"),
            ("7;default;0", "dark"),
            ("0;7", "light"),
            ("invalid", None),
            ("15;99", None),
            ("", None),
        ],
    )
    def test_parse_colorfgbg(self, raw: str, expected: str | None) -> None:
        assert parse_colorfgbg(raw) == expected

    def test_detection_precedence(self) -> None:
        assert (
            detect_terminal_theme(
                env={"THE_HARNESS_THEME": "light", "COLORFGBG": "15;0"},
                query_osc11=lambda: "\x1b]11;rgb:0000/0000/0000\x07",
            )
            == "light"
        )
        assert (
            detect_terminal_theme(
                env={"COLORFGBG": "0;15"},
                query_osc11=lambda: "\x1b]11;rgb:0000/0000/0000\x07",
            )
            == "dark"
        )
        assert (
            detect_terminal_theme(
                env={"COLORFGBG": "0;15"},
                query_osc11=lambda: None,
            )
            == "light"
        )
        assert detect_terminal_theme(env={}, query_osc11=lambda: None) == "dark"


class TestAdaptiveThemePilot:
    @pytest.mark.parametrize(
        ("mode", "expected_theme", "is_dark", "expected_primary"),
        [
            ("light", LIGHT_THEME_NAME, False, "#0969da"),
            ("dark", DARK_THEME_NAME, True, "#58a6ff"),
        ],
    )
    def test_harness_tui_applies_text_only_adaptive_theme(
        self,
        tmp_path: Path,
        mode: str,
        expected_theme: str,
        *,
        is_dark: bool,
        expected_primary: str,
    ) -> None:
        async def _run() -> None:
            app = _build_tui_app(tmp_path, mode)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.theme == expected_theme
                assert app.native_ansi_color is True
                assert app.current_theme.dark is is_dark
                assert app.current_theme.primary.lower() == expected_primary
                assert app.screen.styles.background.ansi == -1
                assert app.query_one("#prompt-input").styles.background.a == 0
                assert app.query_one("#status-bar").styles.background.a == 0

        asyncio.run(_run())

    def test_session_picker_app_applies_light_theme(self, tmp_path: Path) -> None:
        summaries = [
            SessionSummary(
                id="s-1",
                workspace_root=tmp_path,
                title="Session 1",
                created_at="2026-03-01T10:00:00+00:00",
                updated_at="2026-03-01T10:00:00+00:00",
                turn_count=1,
                usage=TokenUsage(),
            )
        ]

        async def _run() -> None:
            app = SessionPickerApp(
                summaries,
                workspace_root=tmp_path,
                theme_detector=lambda: "light",
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.theme == LIGHT_THEME_NAME
                assert app.native_ansi_color is True
                assert app.current_theme.dark is False
                assert app.screen.styles.background.ansi == -1

        asyncio.run(_run())
