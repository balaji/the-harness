from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from textual.widgets import Static
from tui_support import FakeStreamClient, make_app, make_chunk, make_config

from the_harness.harness import Harness
from the_harness.runtime import (
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
)
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tools.bash import BashTool
from the_harness.tui import ToolCard
from the_harness.tui.composer import PromptComposer
from the_harness.tui.tool_card import LIVE_OUTPUT_FLUSH_INTERVAL_SECONDS
from the_harness.tui.tool_format import LIVE_OUTPUT_MAX_CHARS, LiveOutputBuffer

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.tui import HarnessTuiApp


def _tool_call_delta(index: int, call_id: str, name: str, arguments: str) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _stream_client_for_tool(call_id: str, name: str, args: dict[str, Any]) -> FakeStreamClient:
    return FakeStreamClient(
        [
            [
                make_chunk(
                    tool_calls=[_tool_call_delta(0, call_id, name, json.dumps(args))],
                    finish_reason="tool_calls",
                )
            ],
            [make_chunk(content="Done.", finish_reason="stop")],
        ]
    )


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


async def _wait_for_card(
    app: HarnessTuiApp,
    call_id: str,
    *,
    timeout_seconds: float = 5.0,
) -> ToolCard:
    elapsed = 0.0
    while elapsed < timeout_seconds:
        for card in app.query(ToolCard):
            if card.tool_call_id == call_id:
                return card
        await asyncio.sleep(0.01)
        elapsed += 0.01
    raise TimeoutError(f"Timed out waiting for ToolCard {call_id}")


class _GatedStreamingTool:
    name = "Bash"
    description = "Fake streaming bash tool"
    risk_tier = "execute"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
    }

    def __init__(
        self,
        *,
        chunks: list[tuple[str, str]],
        gate: asyncio.Event | None = None,
        final_result: str | None = None,
    ) -> None:
        self._chunks = chunks
        self._gate = gate
        self._final_result = final_result
        self.first_chunk_emitted = asyncio.Event()

    async def execute(self, _args: dict[str, Any], ctx: ToolContext) -> str:
        assert ctx.on_tool_output is not None
        for idx, (stream, text) in enumerate(self._chunks):
            result = ctx.on_tool_output(stream, text)  # type: ignore[arg-type]
            if asyncio.iscoroutine(result):
                await result
            if idx == 0:
                self.first_chunk_emitted.set()
                if self._gate is not None:
                    await self._gate.wait()
        if self._final_result is not None:
            return self._final_result
        return "".join(text for _stream, text in self._chunks)


class TestLiveOutputBuffer:
    def test_short_output_has_no_truncation_prefix(self) -> None:
        buf = LiveOutputBuffer(max_chars=100)
        assert buf.tail_preview() == ""
        assert not buf.has_output
        buf.append("line 1\nline 2\n")
        assert buf.has_output
        assert not buf.truncated
        assert buf.tail_preview(max_lines=4) == "line 1\nline 2"

    def test_drops_oldest_text_past_max_chars(self) -> None:
        buf = LiveOutputBuffer(max_chars=20)
        buf.append("0123456789")
        buf.append("abcdefghij")
        buf.append("KLMNO")
        assert buf.truncated
        preview = buf.tail_preview(max_lines=10, max_chars=100)
        assert preview.startswith("…")
        assert preview.endswith("KLMNO")
        assert "01234" not in preview

    def test_tail_preview_caps_line_count(self) -> None:
        buf = LiveOutputBuffer(max_chars=1000)
        buf.append("".join(f"line-{i}\n" for i in range(1, 21)))
        preview = buf.tail_preview(max_lines=3, max_chars=200)
        assert preview == "…\nline-18\nline-19\nline-20"

    def test_tail_preview_caps_single_long_line(self) -> None:
        buf = LiveOutputBuffer(max_chars=500)
        buf.append("x" * 200)
        preview = buf.tail_preview(max_lines=4, max_chars=20)
        assert preview.startswith("…")
        assert len(preview) == 20

    def test_clear_resets_state(self) -> None:
        buf = LiveOutputBuffer(max_chars=10)
        buf.append("123456789012345")
        assert buf.truncated
        buf.clear()
        assert not buf.has_output
        assert not buf.truncated
        assert buf.tail_preview() == ""


class TestHarnessToolOutputStreaming:
    def test_harness_stream_emits_tool_output_deltas_before_result(self, tmp_path: Path) -> None:
        command = "python3 -c \"import sys; print('OUT-1', flush=True); sys.stderr.write('ERR-1\\n'); sys.stderr.flush()\""
        client = _stream_client_for_tool("call-bash-1", "Bash", {"command": command})
        registry = ToolRegistry()
        registry.register(BashTool())
        harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            registry=registry,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            client=client,
        )
        session = harness.create_session(include_user_global=False)
        session.add_user_message("run bash")

        async def _collect() -> list[Any]:
            return [event async for event in harness.stream(session)]

        events = asyncio.run(_collect())
        deltas = [e for e in events if isinstance(e, ToolOutputDelta)]
        assert deltas
        assert all(d.tool_call_id == "call-bash-1" for d in deltas)
        assert "".join(d.chunk for d in deltas if d.stream == "stdout").strip() == "OUT-1"
        assert "".join(d.chunk for d in deltas if d.stream == "stderr").strip() == "ERR-1"

        start_idx = next(i for i, e in enumerate(events) if isinstance(e, ToolCallStart))
        first_delta_idx = next(i for i, e in enumerate(events) if isinstance(e, ToolOutputDelta))
        result_idx = next(i for i, e in enumerate(events) if isinstance(e, ToolCallResult))
        assert start_idx < first_delta_idx < result_idx


class TestTuiLiveToolCardOutput:
    def test_streams_output_live_before_completion_and_finalizes_cleanly(
        self, tmp_path: Path
    ) -> None:
        gate = asyncio.Event()
        fake_bash = _GatedStreamingTool(
            chunks=[
                ("stdout", "step 1\n"),
                ("stderr", "step 2 stderr\n"),
                ("stdout", "step 3 done\n"),
            ],
            gate=gate,
            final_result=(
                "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\n"
                "[Full output (99999 chars) saved to /tmp/spill.log. Use Read to inspect.]"
            ),
        )
        registry = ToolRegistry()
        registry.register(fake_bash)
        client = _stream_client_for_tool("tc-live", "Bash", {"command": "long-task"})

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=registry,
            )
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("run it"))

                await asyncio.wait_for(fake_bash.first_chunk_emitted.wait(), timeout=5.0)
                card = await _wait_for_card(app, "tc-live")
                await pilot.pause()

                assert card.state == "running"
                live_body = card.query_one(".tool-card-body", Static)
                assert not live_body.has_class("hidden")
                assert "step 1" in str(live_body.render())

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert card.state == "success"
                assert card.is_expandable
                assert card.has_full_output_toggle
                assert card.expansion == "collapsed"
                assert not card.expanded
                assert live_body.has_class("hidden")
                card.toggle_output()
                await pilot.pause()
                assert card.expansion == "preview"
                card.toggle_output()
                await pilot.pause()
                assert card.expansion == "full"
                final_text = str(live_body.render())
                assert "step 1" not in final_text
                assert "[Full output (99999 chars) saved to /tmp/spill.log" in final_text

        asyncio.run(_run())

    def test_bounded_tail_truncation_under_heavy_output(self, tmp_path: Path) -> None:
        noisy_chunks = [("stdout", f"noisy-line-{i:04d} " + ("x" * 20) + "\n") for i in range(600)]
        assert sum(len(text) for _s, text in noisy_chunks) > LIVE_OUTPUT_MAX_CHARS
        fake_bash = _GatedStreamingTool(
            chunks=noisy_chunks,
            gate=None,
            final_result="final summary",
        )
        registry = ToolRegistry()
        registry.register(fake_bash)
        client = _stream_client_for_tool("tc-noisy", "Bash", {"command": "spam"})

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=registry,
            )
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("spam"))
                card = await _wait_for_card(app, "tc-noisy")
                await _wait_for_idle(app)
                await pilot.pause()

                assert card.state == "success"
                assert card.query_one(".tool-card-body", Static).has_class("hidden")
                card.toggle_collapsed()
                await pilot.pause()
                assert str(card.query_one(".tool-card-body", Static).render()) == "final summary"

            # Directly exercise live burst coalescing and bounded tail rendering while running.
            app2 = make_app(tmp_path, FakeStreamClient([]))
            async with app2.run_test() as pilot:
                start = ToolCallStart(
                    turn=1,
                    tool_call_id="tc-burst",
                    name="Bash",
                    arguments='{"command": "burst"}',
                )
                burst_card = ToolCard(start)
                await app2.query_one("#transcript").mount(burst_card)
                await pilot.pause()

                for _stream, text in noisy_chunks:
                    burst_card.append_output(text)
                await asyncio.sleep(LIVE_OUTPUT_FLUSH_INTERVAL_SECONDS * 2)
                await pilot.pause()

                rendered = str(burst_card.query_one(".tool-card-body", Static).render())
                assert rendered.startswith("…\n")
                assert "noisy-line-0599" in rendered
                assert "noisy-line-0000" not in rendered
                assert len(rendered) <= 1_250

        asyncio.run(_run())

    @pytest.mark.parametrize(
        ("status", "result"),
        [
            ("error", "Command exited with code 2: fatal error"),
            ("timeout", "Error: command timed out after 10s"),
        ],
    )
    def test_finalizes_cleanly_on_error_and_timeout(
        self,
        tmp_path: Path,
        status: str,
        result: str,
    ) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                card = ToolCard(
                    ToolCallStart(
                        turn=1,
                        tool_call_id=f"tc-{status}",
                        name="Bash",
                        arguments='{"command": "fail"}',
                    )
                )
                await app.query_one("#transcript").mount(card)
                await pilot.pause()

                card.append_output("partial live stdout\n")
                await pilot.pause()
                body = card.query_one(".tool-card-body", Static)
                assert "partial live stdout" in str(body.render())

                card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id=f"tc-{status}",
                        name="Bash",
                        result=result,
                        is_error=status == "timeout",
                        status=status,  # type: ignore[arg-type]
                    )
                )
                await pilot.pause()

                assert card.state == status
                assert body.has_class("hidden")
                card.toggle_collapsed()
                await pilot.pause()
                rendered = str(body.render())
                assert rendered == result
                assert "partial live stdout" not in rendered

        asyncio.run(_run())
