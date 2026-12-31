from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from textual import events

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness.config import ConfigError, ModelSpec, NotificationsConfig, load_config
from the_harness.harness import Harness
from the_harness.runtime import PermissionPolicy, TurnComplete, TurnError
from the_harness.tools import ToolRegistry
from the_harness.tui import ContinuationPrompt, HarnessTuiApp, TerminalNotifier
from the_harness.tui.composer import PromptComposer
from the_harness.tui.notifications import (
    format_osc9_notification,
    format_osc777_notification,
    format_turn_notification_body,
    sanitize_notification_text,
    select_osc_sequence,
    wrap_terminal_passthrough,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


async def _wait_for_widget(
    app: HarnessTuiApp,
    widget_type: type[Any],
    *,
    timeout_seconds: float = 5.0,
) -> None:
    elapsed = 0.0
    while not list(app.query(widget_type)):
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError(f"Timed out waiting for {widget_type.__name__} to mount")


def _recording_notifier(
    config: NotificationsConfig,
    *,
    env: dict[str, str] | None = None,
) -> tuple[TerminalNotifier, list[str], list[str]]:
    bells: list[str] = []
    osc_writes: list[str] = []
    notifier = TerminalNotifier(
        config,
        bell=lambda: bells.append("\x07"),
        write=osc_writes.append,
        env=env if env is not None else {},
    )
    return notifier, bells, osc_writes


class _EventStreamHarness(Harness):
    def __init__(self, event_batches: list[list[Any]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._batches = list(event_batches)

    async def stream(self, _session: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        batch = self._batches.pop(0) if self._batches else []
        for event in batch:
            yield event


class TestNotificationsConfig:
    def test_defaults(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={},
        )
        assert config.notifications == NotificationsConfig(
            enabled=True,
            bell=True,
            osc=True,
            only_when_unfocused=True,
            min_duration_seconds=0.0,
        )

    def test_layered_precedence_and_partial_override(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text(
            "[notifications]\n"
            "enabled = true\n"
            "bell = false\n"
            "osc = true\n"
            "only_when_unfocused = false\n"
            "min_duration_seconds = 5\n",
            encoding="utf-8",
        )
        project_cfg.write_text(
            "[notifications]\nbell = true\nmin_duration_seconds = 2.5\n",
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )
        assert config.notifications == NotificationsConfig(
            enabled=True,
            bell=True,
            osc=True,
            only_when_unfocused=False,
            min_duration_seconds=2.5,
        )

    @pytest.mark.parametrize(
        "toml_content",
        [
            'notifications = "yes"\n',
            "[notifications]\nunknown_key = true\n",
            '[notifications]\nenabled = "true"\n',
            "[notifications]\nbell = 1\n",
            '[notifications]\nosc = "off"\n',
            "[notifications]\nonly_when_unfocused = 0\n",
            "[notifications]\nmin_duration_seconds = -1.0\n",
            "[notifications]\nmin_duration_seconds = true\n",
            '[notifications]\nmin_duration_seconds = "5"\n',
            "[notifications]\nmin_duration_seconds = nan\n",
            "[notifications]\nmin_duration_seconds = inf\n",
        ],
    )
    def test_invalid_notifications_config_raises(self, tmp_path: Path, toml_content: str) -> None:
        cfg_path = tmp_path / "user.toml"
        cfg_path.write_text(toml_content, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(
                cwd=tmp_path,
                user_config_path=cfg_path,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )


class TestNotificationFormatting:
    def test_sanitize_strips_escape_and_control_sequences(self) -> None:
        dirty = (
            "ok\x1b]9;injected\x07"
            "\x1b[31mred\x1b[0m\r\nnext\tline"
            "\x1bPignored\x1b\\"
            "\x9b32mgreen\x9b0m"
            "\x9d777;evil\x9c"
            "\x00\x07\x1b\\end\u2028here"
        )
        cleaned = sanitize_notification_text(dirty)
        assert "\x1b" not in cleaned
        assert "\x07" not in cleaned
        assert "\r" not in cleaned
        assert "\n" not in cleaned
        assert "\x00" not in cleaned
        assert "\x9b" not in cleaned
        assert "injected" not in cleaned
        assert "evil" not in cleaned
        assert cleaned == "okred next linegreenend here"

    def test_sanitize_strips_semicolons_and_truncates(self) -> None:
        assert sanitize_notification_text("a;b;c", strip_semicolons=True) == "a b c"
        truncated = sanitize_notification_text("x" * 20, max_length=10)
        assert len(truncated) == 10
        assert truncated.endswith("…")

    def test_osc9_and_osc777_formatting(self) -> None:
        assert format_osc9_notification("Turn complete\x07\n") == "\x1b]9;Turn complete\x07"
        assert format_osc9_notification("\x1b[31m\x1b[0m") == ""
        assert (
            format_osc777_notification("the-harness;bad\x07", "Done\nnow\x1b[0m")
            == "\x1b]777;notify;the-harness bad;Done now\x07"
        )
        assert format_osc777_notification("", "Done") == "\x1b]777;notify;the-harness;Done\x07"
        assert format_osc777_notification("title", "") == ""

    def test_passthrough_and_terminal_selection(self) -> None:
        raw = "\x1b]9;hello\x07"
        assert wrap_terminal_passthrough(raw, {}) == raw
        assert (
            wrap_terminal_passthrough(raw, {"TMUX": "/tmp/tmux-1000/default,1,0"})
            == "\x1bPtmux;\x1b\x1b]9;hello\x07\x1b\\"
        )
        assert (
            wrap_terminal_passthrough(raw, {"STY": "1234.pts-0.host"})
            == "\x1bP\x1b\x1b]9;hello\x07\x1b\\"
        )
        assert (
            wrap_terminal_passthrough(raw, {"TERM": "screen-256color"})
            == "\x1bP\x1b\x1b]9;hello\x07\x1b\\"
        )
        ghostty_seq = select_osc_sequence(
            "the-harness",
            "Turn complete",
            env={"TERM_PROGRAM": "ghostty"},
        )
        assert ghostty_seq == "\x1b]777;notify;the-harness;Turn complete\x07"
        rex_seq = select_osc_sequence(
            "the-harness",
            "Turn complete",
            env={"TERM_PROGRAM": "rex"},
        )
        assert rex_seq == "\x1b]777;notify;the-harness;Turn complete\x07"
        rex_tmux_seq = select_osc_sequence(
            "the-harness",
            "Turn complete",
            env={
                "TERM_PROGRAM": "tmux",
                "REX_BLOCK": "block:test",
                "TMUX": "/tmp/tmux-1000/default,1,0",
            },
        )
        assert rex_tmux_seq == "\x1bPtmux;\x1b\x1b]777;notify;the-harness;Turn complete\x07\x1b\\"
        iterm_seq = select_osc_sequence(
            "the-harness",
            "Turn complete",
            env={"TERM_PROGRAM": "iTerm.app"},
        )
        assert iterm_seq == "\x1b]9;the-harness: Turn complete\x07"
        long_body = "Turn failed: " + ("a" * 186) + "Z"
        assert len(long_body) == 200
        long_osc9 = select_osc_sequence(
            "the-harness",
            long_body,
            env={"TERM_PROGRAM": "iTerm.app"},
        )
        assert long_osc9 == f"\x1b]9;the-harness: {long_body}\x07"

    def test_body_redacts_secrets_and_formats_duration(self) -> None:
        assert format_turn_notification_body("complete", elapsed_seconds=0.4) == "Turn complete"
        assert (
            format_turn_notification_body("complete", elapsed_seconds=3.26)
            == "Turn complete (3.3s)"
        )
        error_body = format_turn_notification_body(
            "error",
            message="auth failed for sk-supersecret123456\x1b]9;pwn\x07",
            secrets=("customsecret123",),
        )
        assert "sk-supersecret123456" not in error_body
        assert "[REDACTED]" in error_body
        assert "\x1b" not in error_body
        assert "\x07" not in error_body
        assert format_turn_notification_body("error", message="") == "Turn failed"
        split_secret_body = format_turn_notification_body(
            "error",
            message="auth sk-abc\x1b[31mdef123456",
        )
        assert split_secret_body == "Turn failed: auth [REDACTED]"


class TestTerminalNotifierGating:
    def test_channel_focus_and_duration_gates(self) -> None:
        disabled, bells, osc = _recording_notifier(NotificationsConfig(enabled=False))
        assert not disabled.notify("complete", elapsed_seconds=5.0, focused=False)
        assert bells == []
        assert osc == []

        bell_only, bells, osc = _recording_notifier(NotificationsConfig(bell=True, osc=False))
        assert bell_only.notify("complete", elapsed_seconds=1.0, focused=False)
        assert bells == ["\x07"]
        assert osc == []

        osc_only, bells, osc = _recording_notifier(NotificationsConfig(bell=False, osc=True))
        assert osc_only.notify("complete", elapsed_seconds=1.0, focused=False)
        assert bells == []
        assert len(osc) == 1

        none_on, bells, osc = _recording_notifier(NotificationsConfig(bell=False, osc=False))
        assert not none_on.notify("complete", elapsed_seconds=10.0, focused=False)
        assert bells == []
        assert osc == []

        threshold, bells, osc = _recording_notifier(NotificationsConfig(min_duration_seconds=3.0))
        assert not threshold.notify("complete", elapsed_seconds=2.9, focused=False)
        assert threshold.notify("complete", elapsed_seconds=3.0, focused=False)
        assert bells == ["\x07"]
        assert len(osc) == 1

        always, bells, osc = _recording_notifier(NotificationsConfig(only_when_unfocused=False))
        assert always.notify("complete", elapsed_seconds=0.0, focused=True)
        assert bells == ["\x07"]
        assert len(osc) == 1

    def test_emission_failures_are_non_fatal(self, caplog: pytest.LogCaptureFixture) -> None:
        osc_writes: list[str] = []

        def _failing_bell() -> None:
            raise OSError("bell unavailable")

        def _failing_write(_seq: str) -> None:
            raise BrokenPipeError("stream closed")

        notifier = TerminalNotifier(
            NotificationsConfig(),
            bell=_failing_bell,
            write=osc_writes.append,
            env={},
        )
        with caplog.at_level(logging.WARNING, logger="the_harness.tui.notifications"):
            assert notifier.notify("complete", elapsed_seconds=1.0, focused=False)
        assert len(osc_writes) == 1
        assert "Failed to emit terminal bell notification" in caplog.text

        caplog.clear()
        both_fail = TerminalNotifier(
            NotificationsConfig(),
            bell=_failing_bell,
            write=_failing_write,
            env={},
        )
        with caplog.at_level(logging.WARNING, logger="the_harness.tui.notifications"):
            assert not both_fail.notify("error", elapsed_seconds=1.0, focused=False, message="boom")
        assert "Failed to emit OSC terminal notification" in caplog.text


class TestTuiNotificationsIntegration:
    def test_notifies_when_unfocused_and_suppresses_when_focused(self, tmp_path: Path) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        client = FakeStreamClient(
            [
                [make_chunk(content="first", finish_reason="stop")],
                [make_chunk(content="second", finish_reason="stop")],
                [make_chunk(content="third", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                # Default initial state is focused: no notification.
                composer.post_message(PromptComposer.Submitted("hello"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == []
                assert osc == []

                # Blur terminal: completion emits one bell and one OSC notification.
                app.post_message(events.AppBlur())
                await pilot.pause()
                composer.post_message(PromptComposer.Submitted("world"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn complete" in osc[0]

                # Regaining focus suppresses future notifications.
                app.post_message(events.AppFocus())
                await pilot.pause()
                composer.post_message(PromptComposer.Submitted("again"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1

        asyncio.run(_run())

    def test_min_duration_threshold_gates_fast_and_slow_turns(self, tmp_path: Path) -> None:
        now = [0.0]
        durations = iter([1.5, 6.0])
        config = replace(
            make_config(),
            notifications=NotificationsConfig(min_duration_seconds=5.0),
        )
        notifier, bells, osc = _recording_notifier(config.notifications)

        class _ClockedStreamClient(FakeStreamClient):
            async def _create(self, **kwargs: Any) -> Any:
                now[0] += next(durations)
                return await super()._create(**kwargs)

        client = _ClockedStreamClient(
            [
                [make_chunk(content="fast", finish_reason="stop")],
                [make_chunk(content="slow", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                config=config,
                notifier=notifier,
                clock=lambda: now[0],
            )
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("fast turn"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == []
                assert osc == []

                composer.post_message(PromptComposer.Submitted("slow turn"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn complete (6.0s)" in osc[0]

        asyncio.run(_run())

    def test_only_when_unfocused_false_notifies_while_focused(self, tmp_path: Path) -> None:
        config = replace(
            make_config(),
            notifications=NotificationsConfig(only_when_unfocused=False),
        )
        notifier, bells, osc = _recording_notifier(config.notifications)
        client = FakeStreamClient([[make_chunk(content="ok", finish_reason="stop")]])

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("hello")
                )
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn complete" in osc[0]

        asyncio.run(_run())

    def test_inline_shell_command_does_not_notify(self, tmp_path: Path) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("!echo hello")
                )
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == []
                assert osc == []

        asyncio.run(_run())

    def test_unmount_during_turn_does_not_notify(self, tmp_path: Path) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        gate = asyncio.Event()
        client = FakeStreamClient([[make_chunk(content="bye", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("slow turn")
                )
                await pilot.pause()
            gate.set()
            assert bells == []
            assert osc == []

        asyncio.run(_run())

    def test_turn_error_emits_single_sanitized_notification_even_with_turn_complete(
        self, tmp_path: Path
    ) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        harness = _EventStreamHarness(
            [
                [
                    TurnError(
                        turn=1,
                        cause="api_error",
                        message="boom\x1b]9;evil\x07 sk-secretvalue12345",
                    ),
                    TurnComplete(turn=1, content="partial", finish_reason="stop"),
                ]
            ],
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            permission_policy=PermissionPolicy(),
            client=FakeStreamClient([]),
        )

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("trigger error")
                )
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn failed: boom" in osc[0]
                assert "evil" not in osc[0]
                assert "sk-secretvalue12345" not in osc[0]
                assert "[REDACTED]" in osc[0]

        asyncio.run(_run())

    def test_cancelled_turn_and_queued_auto_dispatch(self, tmp_path: Path) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        gate_cancel = asyncio.Event()
        gate_queue = asyncio.Event()
        client = FakeStreamClient(
            [
                [make_chunk(content="never", finish_reason="stop")],
                [make_chunk(content="first", finish_reason="stop")],
                [make_chunk(content="second", finish_reason="stop")],
            ],
            gate=gate_cancel,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                # Cancel an active turn: no notification fires.
                composer.post_message(PromptComposer.Submitted("cancel me"))
                await pilot.pause()
                app.action_handle_ctrl_c()
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == []
                assert osc == []

                # Queue a follow-up prompt mid-turn: only one notification at the very end.
                client._gate = gate_queue
                composer.post_message(PromptComposer.Submitted("part 1"))
                await pilot.pause()
                composer.post_message(PromptComposer.Submitted("part 2"))
                await pilot.pause()
                gate_queue.set()
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn complete" in osc[0]

        asyncio.run(_run())

    def test_rejected_queued_image_mention_still_emits_prior_turn_notification(
        self, tmp_path: Path
    ) -> None:
        tiny_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        (tmp_path / "shot.png").write_bytes(tiny_png)
        config = make_config(
            models={
                "openrouter:anthropic/claude-haiku-4.5": ModelSpec(
                    id="anthropic/claude-haiku-4.5",
                    provider="openrouter",
                    context_window=200_000,
                    supports_tools=True,
                    supports_vision=False,
                )
            }
        )
        notifier, bells, osc = _recording_notifier(config.notifications)
        gate = asyncio.Event()
        client = FakeStreamClient(
            [[make_chunk(content="first done", finish_reason="stop")]],
            gate=gate,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, config=config, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("first"))
                await pilot.pause()
                composer.post_message(PromptComposer.Submitted("check @shot.png"))
                await pilot.pause()
                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == ["\x07"]
                assert len(osc) == 1
                assert "Turn complete" in osc[0]

        asyncio.run(_run())

    def test_declined_continuation_emits_no_notification(self, tmp_path: Path) -> None:
        config = make_config()
        notifier, bells, osc = _recording_notifier(config.notifications)
        harness = _EventStreamHarness(
            [
                [
                    TurnComplete(
                        turn=1,
                        content="cut off",
                        finish_reason="length",
                        truncated=True,
                    )
                ]
            ],
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            permission_policy=PermissionPolicy(),
            client=FakeStreamClient([]),
        )

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False, notifier=notifier)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("long output")
                )
                await _wait_for_widget(app, ContinuationPrompt)
                await pilot.pause()
                await pilot.press("escape")
                await _wait_for_idle(app)
                await pilot.pause()
                assert bells == []
                assert osc == []

        asyncio.run(_run())

    def test_default_emit_bell_and_write_sequence_are_non_fatal_when_headless(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([[make_chunk(content="ok", finish_reason="stop")]])

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.post_message(events.AppBlur())
                await pilot.pause()
                app.query_one("#composer", PromptComposer).post_message(
                    PromptComposer.Submitted("hello")
                )
                await _wait_for_idle(app)
                await pilot.pause()
                assert not app.query_one("#composer", PromptComposer).is_busy

        asyncio.run(_run())
