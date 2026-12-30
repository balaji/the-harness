from __future__ import annotations

import ast
import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.tui_support import FakeStreamClient, make_app
from the_harness.logging import (
    NOISY_THIRD_PARTY_LOGGERS,
    PACKAGE_LOGGER_NAME,
    configure_logging,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def restore_logging_state() -> Iterator[None]:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_level = pkg_logger.level
    saved_handlers = list(pkg_logger.handlers)
    saved_filters = list(pkg_logger.filters)
    saved_propagate = pkg_logger.propagate
    saved_third_party = {name: logging.getLogger(name).level for name in NOISY_THIRD_PARTY_LOGGERS}
    saved_tp_handlers = {
        name: list(logging.getLogger(name).handlers) for name in NOISY_THIRD_PARTY_LOGGERS
    }
    pkg_logger.handlers.clear()
    pkg_logger.filters.clear()
    pkg_logger.setLevel(logging.NOTSET)
    try:
        yield
    finally:
        pkg_logger.handlers.clear()
        pkg_logger.handlers.extend(saved_handlers)
        pkg_logger.filters.clear()
        pkg_logger.filters.extend(saved_filters)
        pkg_logger.setLevel(saved_level)
        pkg_logger.propagate = saved_propagate
        for name in NOISY_THIRD_PARTY_LOGGERS:
            tp = logging.getLogger(name)
            tp.handlers.clear()
            tp.handlers.extend(saved_tp_handlers[name])
            tp.setLevel(saved_third_party[name])


class TestTuiBoundaries:
    def test_stderr_logging_suppressed_while_mounted_and_restored_on_unmount(
        self,
        tmp_path: Path,
        restore_logging_state: None,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        configure_logging(level=logging.WARNING)
        test_logger = logging.getLogger("the_harness.tui_test")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            with caplog.at_level(logging.WARNING, logger="the_harness"):
                async with app.run_test() as pilot:
                    await pilot.pause()
                    test_logger.warning("hidden during tui")
                    assert capsys.readouterr().err == ""

        asyncio.run(_run())
        assert any("hidden during tui" in rec.getMessage() for rec in caplog.records)

        test_logger.warning("visible after unmount")
        assert "visible after unmount" in capsys.readouterr().err

    def test_on_unmount_awaits_harness_aclose_before_reset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        order: list[str] = []

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            orig_aclose = app._harness.aclose
            orig_reset = app._harness.reset_turn_state

            async def _spy_aclose() -> None:
                order.append("aclose")
                await orig_aclose()

            def _spy_reset() -> None:
                order.append("reset")
                orig_reset()

            monkeypatch.setattr(app._harness, "aclose", _spy_aclose)
            monkeypatch.setattr(app._harness, "reset_turn_state", _spy_reset)

            async with app.run_test() as pilot:
                await pilot.pause()

        asyncio.run(_run())
        assert order == ["aclose", "reset"]

    def test_tui_package_does_not_import_openai(self) -> None:
        tui_dir = Path(__file__).resolve().parent.parent / "src" / "the_harness" / "tui"
        for py_file in sorted(tui_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith("openai") for alias in node.names), (
                        f"{py_file} imports openai"
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("openai"), f"{py_file} imports openai"
