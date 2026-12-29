import struct
import zlib
from typing import TYPE_CHECKING, Any

import pytest

from evals.harness import run_eval, snapshot_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def _make_solid_png(rgb: tuple[int, int, int], *, width: int = 64, height: int = 64) -> bytes:
    """Create a valid uncompressed-filter RGB PNG using only stdlib zlib/struct."""
    row = b"\x00" + bytes(rgb) * width
    raw = row * height

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _has_image_url_part(requests: tuple[tuple[dict[str, Any], ...], ...]) -> bool:
    for request_messages in requests:
        for message in request_messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            ):
                return True
    return False


def _require_vision(config: Config) -> None:
    spec = config.active_model_spec()
    if not spec.supports_vision:
        pytest.skip(f"Eval model '{config.provider}/{config.model}' does not support vision.")


def test_vision_prompt_mention_identifies_image_color(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify @image.png attaches an image_url block and the vision model identifies its color."""
    _require_vision(eval_config)
    image_path = tmp_path / "assets" / "swatch.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(_make_solid_png((255, 0, 0)))
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "What dominant color fills @assets/swatch.png? "
            "Answer with the color name. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert _has_image_url_part(run.projected_requests), run.summary()
    assert "red" in run.final_content.lower(), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_vision_read_tool_identifies_image_color(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify reading a workspace PNG via tool call sends an image_url block and reports color."""
    _require_vision(eval_config)
    image_path = tmp_path / "assets" / "badge.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(_make_solid_png((0, 0, 255)))
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Inspect `assets/badge.png` and tell me what solid color it is. "
            "Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    read_calls = run.calls_for("Read")
    assert any(not call.is_error and "badge.png" in call.arguments for call in read_calls), (
        run.summary()
    )
    assert _has_image_url_part(run.projected_requests), run.summary()
    assert "blue" in run.final_content.lower(), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
