from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from rich.console import Console
from textual.containers import VerticalScroll
from textual.scrollbar import ScrollBar

from tests.tui_support import FakeStreamClient, make_app
from the_harness.session import SessionSummary, TokenUsage
from the_harness.tui import HelpDialog, SessionPickerApp, SlimScrollBarRender
from the_harness.tui.composer import PromptComposer
from the_harness.tui.scrollbar import SLIM_VERTICAL_BAR, use_slim_scrollbars

if TYPE_CHECKING:
    from pathlib import Path


def _row_segments(segments_obj: object) -> list[object]:
    return [seg for seg in segments_obj.segments if seg.text != "\n"]  # type: ignore[attr-defined]


class TestSlimScrollBarRender:
    def test_scrollable_positions_and_mouse_metadata(self) -> None:
        top = _row_segments(
            SlimScrollBarRender.render_bar(
                size=10,
                virtual_size=50,
                window_size=10,
                position=0,
                thickness=1,
                vertical=True,
            )
        )
        mid = _row_segments(
            SlimScrollBarRender.render_bar(
                size=10,
                virtual_size=50,
                window_size=10,
                position=20,
                thickness=1,
                vertical=True,
            )
        )
        bottom = _row_segments(
            SlimScrollBarRender.render_bar(
                size=10,
                virtual_size=50,
                window_size=10,
                position=40,
                thickness=1,
                vertical=True,
            )
        )

        assert len(top) == 10
        top_thumb = [i for i, seg in enumerate(top) if seg.text == SLIM_VERTICAL_BAR]
        mid_thumb = [i for i, seg in enumerate(mid) if seg.text == SLIM_VERTICAL_BAR]
        bot_thumb = [i for i, seg in enumerate(bottom) if seg.text == SLIM_VERTICAL_BAR]

        assert top_thumb[0] == 0
        assert bot_thumb[-1] == 9
        assert len(top_thumb) == len(mid_thumb) == len(bot_thumb) == 2

        for idx, seg in enumerate(mid):
            meta = seg.style.meta if seg.style is not None else {}
            if idx < mid_thumb[0]:
                assert seg.text == " "
                assert meta == {"@mouse.down": "scroll_up"}
            elif idx <= mid_thumb[-1]:
                assert seg.text == SLIM_VERTICAL_BAR
                assert meta == {"@mouse.down": "grab"}
            else:
                assert seg.text == " "
                assert meta == {"@mouse.down": "scroll_down"}

    def test_non_scrollable_and_horizontal_bars(self) -> None:
        empty_window = _row_segments(
            SlimScrollBarRender.render_bar(size=8, virtual_size=50, window_size=0, vertical=True)
        )
        equal_size = _row_segments(
            SlimScrollBarRender.render_bar(size=8, virtual_size=8, window_size=8, vertical=True)
        )
        assert all(seg.text == " " for seg in empty_window)
        assert all(seg.text == " " for seg in equal_size)

        horizontal = SlimScrollBarRender.render_bar(
            size=10,
            virtual_size=40,
            window_size=10,
            position=5,
            thickness=1,
            vertical=False,
        )
        assert all(SLIM_VERTICAL_BAR not in seg.text for seg in horizontal.segments)

    def test_context_manager_restores_renderer_on_exit_and_error(self) -> None:
        original = ScrollBar.renderer
        with use_slim_scrollbars():
            assert ScrollBar.renderer is SlimScrollBarRender
        assert ScrollBar.renderer is original

        def _fail_while_active() -> None:
            with use_slim_scrollbars():
                assert ScrollBar.renderer is SlimScrollBarRender
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _fail_while_active()
        assert ScrollBar.renderer is original


class TestGlobalSlimScrollbarsPilot:
    def test_harness_tui_applies_slim_scrollbars_globally(self, tmp_path: Path) -> None:
        skills_root = tmp_path / ".claude" / "skills"
        for idx in range(12):
            skill_dir = skills_root / f"skill-{idx:02d}"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: skill-{idx:02d}\ndescription: Skill {idx}\n---\nBody\n",
                encoding="utf-8",
            )
        original = ScrollBar.renderer

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                assert ScrollBar.renderer is SlimScrollBarRender

                transcript = app.query_one("#transcript", VerticalScroll)
                assert transcript.styles.scrollbar_size_vertical == 1

                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/help"))
                await pilot.pause()

                dialog = app.query_one("#help-dialog", HelpDialog)
                scroll = dialog.query_one("#info-dialog-scroll", VerticalScroll)
                assert scroll.styles.scrollbar_size_vertical == 1
                assert scroll.max_scroll_y > 0

                console = Console(width=1, height=scroll.size.height, color_system=None)
                with console.capture() as capture:
                    console.print(scroll.vertical_scrollbar.render(), end="")
                assert SLIM_VERTICAL_BAR in capture.get()

        asyncio.run(_run())
        assert ScrollBar.renderer is original

    def test_session_picker_app_applies_slim_scrollbars(self, tmp_path: Path) -> None:
        original = ScrollBar.renderer
        summaries = [
            SessionSummary(
                id=f"s-{idx}",
                workspace_root=tmp_path,
                title=f"Session {idx}",
                created_at="2026-03-01T10:00:00+00:00",
                updated_at="2026-03-01T10:00:00+00:00",
                turn_count=1,
                usage=TokenUsage(),
            )
            for idx in range(20)
        ]

        async def _run() -> None:
            app = SessionPickerApp(summaries, workspace_root=tmp_path)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                assert ScrollBar.renderer is SlimScrollBarRender
                picker_list = app.query_one("#session-picker-list")
                assert picker_list.styles.scrollbar_size_vertical == 1

        asyncio.run(_run())
        assert ScrollBar.renderer is original
