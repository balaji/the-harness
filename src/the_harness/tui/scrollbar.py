from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, override

from rich.color import Color
from rich.segment import Segment, Segments
from rich.style import Style
from textual.scrollbar import ScrollBar, ScrollBarRender

if TYPE_CHECKING:
    from collections.abc import Iterator

SLIM_VERTICAL_BAR = "▐"

_DEFAULT_BACK_COLOR = Color.parse("#555555")
_DEFAULT_BAR_COLOR = Color.parse("bright_magenta")
_GRAB_META: dict[str, str] = {"@mouse.down": "grab"}
_SCROLL_UP_META: dict[str, str] = {"@mouse.down": "scroll_up"}
_SCROLL_DOWN_META: dict[str, str] = {"@mouse.down": "scroll_down"}


class SlimScrollBarRender(ScrollBarRender):
    """ScrollBar renderer drawing a flush-right half-block vertical thumb."""

    @classmethod
    @override
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = _DEFAULT_BACK_COLOR,
        bar_color: Color = _DEFAULT_BAR_COLOR,
    ) -> Segments:
        """Render a slim right-half-block vertical scrollbar or default horizontal bar."""
        if not vertical:
            return super().render_bar(
                size=size,
                virtual_size=virtual_size,
                window_size=window_size,
                position=position,
                thickness=thickness,
                vertical=vertical,
                back_color=back_color,
                bar_color=bar_color,
            )
        total_rows = max(0, int(size))
        width = max(1, thickness)
        blank = cls.BLANK_GLYPH * width
        if (
            not window_size
            or not total_rows
            or not virtual_size
            or virtual_size <= window_size
            or total_rows == virtual_size
        ):
            style = Style(bgcolor=back_color)
            return Segments([Segment(blank, style=style)] * total_rows, new_lines=True)

        bar_ratio = virtual_size / total_rows
        thumb_rows = max(1, min(total_rows, round(window_size / bar_ratio)))
        position_ratio = max(0.0, min(1.0, position / (virtual_size - window_size)))
        start_index = round((total_rows - thumb_rows) * position_ratio)
        end_index = start_index + thumb_rows
        thumb_glyph = f"{cls.BLANK_GLYPH * (width - 1)}{SLIM_VERTICAL_BAR}"

        upper_seg = Segment(blank, Style(bgcolor=back_color, meta=_SCROLL_UP_META))
        thumb_seg = Segment(
            thumb_glyph,
            Style(color=bar_color, bgcolor=back_color, meta=_GRAB_META),
        )
        lower_seg = Segment(blank, Style(bgcolor=back_color, meta=_SCROLL_DOWN_META))
        segments = (
            [upper_seg] * start_index
            + [thumb_seg] * (end_index - start_index)
            + [lower_seg] * (total_rows - end_index)
        )
        return Segments(segments, new_lines=True)


@contextmanager
def use_slim_scrollbars() -> Iterator[None]:
    """Install ``SlimScrollBarRender`` globally for the duration of the context."""
    previous = ScrollBar.renderer
    ScrollBar.renderer = SlimScrollBarRender
    try:
        yield
    finally:
        ScrollBar.renderer = previous
