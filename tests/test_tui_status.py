from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.runtime import PermissionMode
from the_harness.tui import StatusSnapshot
from the_harness.tui.composer import PromptComposer
from the_harness.tui.status import (
    StatusBar,
    format_context_usage,
    format_cost,
    format_status_bar,
    resolve_context_window,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestStatusFormatting:
    def test_known_model_unknown_model_unpriced_and_non_git_fallbacks(self, tmp_path: Path) -> None:
        known = make_config()
        assert resolve_context_window(known) == 200_000
        assert format_context_usage(1_500, 200_000) == "1,500/200,000 (0.8%)"
        assert format_cost(0.0025) == "$0.002500"
        assert format_cost(1.23456) == "$1.2346"

        unknown = make_config(provider="openai", model="custom-unlisted", models={})
        assert resolve_context_window(unknown) is None
        assert format_context_usage(1_500, None) == "1,500"
        assert "%" not in format_context_usage(1_500, None)
        assert format_cost(None) == "—"
        assert "$0.00" not in format_cost(None)

        snapshot = StatusSnapshot(
            model="custom-unlisted",
            provider="openai",
            workspace_root=tmp_path,
            permission_mode=PermissionMode.plan,
            git_branch=None,
            context_tokens=1_500,
            context_window=None,
            estimated_cost=None,
        )
        rendered = format_status_bar(snapshot)
        assert "openai/custom-unlisted" in rendered
        assert "git:—" in rendered
        assert "ctx:1,500 |" in rendered
        assert "cost:—" in rendered
        assert "mode:plan" in rendered


class TestStatusBarPilot:
    def test_git_branch_detected_off_event_loop(self, tmp_path: Path) -> None:
        main_thread_id = threading.get_ident()
        detector_threads: list[int] = []

        def _detect(_root: Path) -> str:
            detector_threads.append(threading.get_ident())
            return "feat/tui"

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), git_branch_detector=_detect)
            async with app.run_test() as pilot:
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert app.status_snapshot.git_branch == "feat/tui"
                bar_text = str(app.query_one("#status-bar", StatusBar).render())
                assert "git:feat/tui" in bar_text

        asyncio.run(_run())
        assert detector_threads
        assert all(tid != main_thread_id for tid in detector_threads)

    def test_unknown_model_and_unpriced_status_in_live_tui(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [
                    make_chunk(content="hello", finish_reason="stop"),
                    make_chunk(usage=make_usage(420, 30)),
                ]
            ]
        )
        config = make_config(provider="openai", model="unlisted-model", models={})

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                config=config,
                git_branch_detector=lambda _root: None,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("hi"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                bar_text = str(app.query_one("#status-bar", StatusBar).render())
                assert "git:—" in bar_text
                assert "ctx:420 |" in bar_text
                assert "%" not in bar_text
                assert "cost:—" in bar_text
                assert "$0.00" not in bar_text

        asyncio.run(_run())

    def test_auto_mode_styles_only_mode_segment_red(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(
                tmp_path,
                FakeStreamClient([]),
                permission_mode=PermissionMode.auto,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                status_bar = app.query_one("#status-bar", StatusBar)
                assert status_bar.has_class("mode-auto")

                rendered = status_bar.render()
                plain = rendered.plain
                assert plain.endswith("mode:auto")
                assert len(rendered.spans) == 1
                span = rendered.spans[0]
                assert plain[span.start : span.end] == "mode:auto"
                expected_style = status_bar.get_component_rich_style(
                    "status-bar--mode-auto", partial=True
                )
                assert span.style == expected_style
                assert expected_style.color is not None
                assert expected_style.bold is True

                status_bar.update_fields(permission_mode=PermissionMode.plan)
                await pilot.pause()
                assert not status_bar.has_class("mode-auto")
                plan_rendered = status_bar.render()
                assert plan_rendered.plain.endswith("mode:plan")
                assert plan_rendered.spans == []

        asyncio.run(_run())
