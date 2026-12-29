from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from tui_support import FakeStreamClient, make_app, make_chunk, make_config

from the_harness.harness import Harness
from the_harness.runtime import (
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
)
from the_harness.tools import ToolRegistry
from the_harness.tui import ContinuationPrompt, HarnessTuiApp, ToolCard
from the_harness.tui.composer import PromptComposer
from the_harness.tui.continuation import CONTINUATION_PROMPT_TEXT
from the_harness.tui.diff import parse_unified_diff, render_unified_diff
from the_harness.tui.tool_format import LiveOutputBuffer
from the_harness.tui.widgets import (
    TRUNCATED_NOTICE,
    AssistantMessage,
    TranscriptNotice,
    UserMessage,
)

if TYPE_CHECKING:
    from pathlib import Path


class _EchoTool:
    name: ClassVar[str] = "Echo"
    description: ClassVar[str] = "Return the supplied value."
    risk_tier: ClassVar[str] = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }

    async def execute(self, args: dict[str, Any], ctx: Any) -> str:
        return f"echo:{args['value']}"


async def _wait_for_widget(
    app: HarnessTuiApp,
    widget_type: type[Any],
    timeout_seconds: float = 3.0,
) -> Any:
    elapsed = 0.0
    while elapsed < timeout_seconds:
        matches = list(app.query(widget_type))
        if matches and matches[-1].is_mounted and app.focused is matches[-1]:
            return matches[-1]
        await asyncio.sleep(0.02)
        elapsed += 0.02
    raise AssertionError(f"Timed out waiting for focused {widget_type.__name__}")


async def _wait_for_idle(app: HarnessTuiApp, timeout_seconds: float = 3.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy and elapsed < timeout_seconds:
        await asyncio.sleep(0.02)
        elapsed += 0.02
    assert not composer.is_busy, "Timed out waiting for composer to become idle"


class TestContinuationPromptPilot:
    def test_truncated_response_accept_resumes_session(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [make_chunk(content="part one ", finish_reason="length")],
                [make_chunk(content="part two", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, permission_mode=PermissionMode.full_auto)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("tell a story"))

                prompt = await _wait_for_widget(app, ContinuationPrompt)
                assert prompt.reason == "truncated"
                assert prompt.selected_option == "continue"
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert TRUNCATED_NOTICE in notices

                await pilot.press("enter")
                await _wait_for_idle(app)
                await pilot.pause()

                assert not list(app.query(ContinuationPrompt))
                assert len(client.requests) == 2
                assert app.session is not None
                user_msgs = [m.content for m in app.session.messages if m.role == "user"]
                assert user_msgs == ["tell a story", CONTINUATION_PROMPT_TEXT]
                assert any(m.text == CONTINUATION_PROMPT_TEXT for m in app.query(UserMessage))
                assistants = [m.text for m in app.query(AssistantMessage)]
                assert assistants == ["part one ", "part two"]

        asyncio.run(_run())

    def test_truncated_response_decline_stops_cleanly(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [make_chunk(content="partial", finish_reason="length")],
                [make_chunk(content="should not run", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, permission_mode=PermissionMode.full_auto)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("long answer"))

                prompt = await _wait_for_widget(app, ContinuationPrompt)
                assert prompt.reason == "truncated"
                await pilot.press("escape")
                await _wait_for_idle(app)
                await pilot.pause()

                assert not list(app.query(ContinuationPrompt))
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_max_turns_accept_resumes_without_extra_user_message(self, tmp_path: Path) -> None:
        tool_call = SimpleNamespace(
            index=0,
            id="tc-1",
            function=SimpleNamespace(name="Echo", arguments='{"value": "ok"}'),
        )
        client = FakeStreamClient(
            [
                [make_chunk(tool_calls=[tool_call], finish_reason="tool_calls")],
                [make_chunk(content="all done", finish_reason="stop")],
            ]
        )
        harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry([_EchoTool()]),
            max_turns=1,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            client=client,  # type: ignore[arg-type]
        )

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("run echo"))

                prompt = await _wait_for_widget(app, ContinuationPrompt)
                assert prompt.reason == "max_turns"
                await pilot.press("1")
                await _wait_for_idle(app)
                await pilot.pause()

                assert not list(app.query(ContinuationPrompt))
                assert len(client.requests) == 2
                assert app.session is not None
                user_msgs = [m.content for m in app.session.messages if m.role == "user"]
                assert user_msgs == ["run echo"]
                assistants = [m.text for m in app.query(AssistantMessage)]
                assert assistants[-1] == "all done"

        asyncio.run(_run())

    def test_max_turns_decline_stops_cleanly(self, tmp_path: Path) -> None:
        tool_call = SimpleNamespace(
            index=0,
            id="tc-1",
            function=SimpleNamespace(name="Echo", arguments='{"value": "ok"}'),
        )
        client = FakeStreamClient(
            [
                [make_chunk(tool_calls=[tool_call], finish_reason="tool_calls")],
                [make_chunk(content="should not run", finish_reason="stop")],
            ]
        )
        harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry([_EchoTool()]),
            max_turns=1,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            client=client,  # type: ignore[arg-type]
        )

        async def _run() -> None:
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("run echo"))

                prompt = await _wait_for_widget(app, ContinuationPrompt)
                assert prompt.reason == "max_turns"
                await pilot.press("down", "enter")
                await _wait_for_idle(app)
                await pilot.pause()

                assert not list(app.query(ContinuationPrompt))
                assert len(client.requests) == 1

        asyncio.run(_run())


class TestTuiSecretRedaction:
    def test_live_output_buffer_and_diff_redact_secrets(self) -> None:
        buf = LiveOutputBuffer()
        buf.append("Bearer my-bearer-tok\nliteral=supersecretval\n")
        preview = buf.tail_preview(secrets=("supersecretval",))
        assert "my-bearer-tok" not in preview
        assert "supersecretval" not in preview
        assert "[REDACTED]" in preview

        raw_diff = (
            "Updated config.env\n"
            "--- a/config.env\n"
            "+++ b/config.env\n"
            "@@ -1,1 +1,1 @@\n"
            "-TOKEN=oldsecretvalue\n"
            "+TOKEN=ghp_abcdefghijklmnopqrstuvwxyz123456\n"
        )
        parsed = parse_unified_diff(raw_diff)
        assert parsed is not None
        rendered = render_unified_diff(parsed, secrets=("oldsecretvalue",))
        plain = rendered.plain
        assert "oldsecretvalue" not in plain
        assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in plain
        assert "[REDACTED]" in plain
        assert any(span.style == "green" for span in rendered.spans)

    def test_tool_card_redacts_header_live_completed_and_created_content(self) -> None:
        secret = "my-literal-api-key-123"
        start = ToolCallStart(
            turn=1,
            tool_call_id="c1",
            name="Bash",
            arguments=json.dumps({"command": f"echo {secret} sk-1234567890"}),
        )
        card = ToolCard(start, secrets=(secret,))
        assert secret not in card.target
        assert "sk-1234567890" not in card.target
        assert "[REDACTED]" in card.target

        card.append_output(f"out {secret}\n")
        assert secret not in (card._build_body() or "")

        raw_result = f"done {secret} ghp_abcdefghijklmnopqrstuvwxyz123456"
        card.complete(
            ToolCallResult(
                turn=1,
                tool_call_id="c1",
                name="Bash",
                result=raw_result,
                is_error=False,
                status="success",
            )
        )
        assert card.result_text == raw_result
        card.toggle_collapsed()
        body = card._build_body()
        assert isinstance(body, str)
        assert secret not in body
        assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in body
        assert "[REDACTED]" in body

        write_start = ToolCallStart(
            turn=1,
            tool_call_id="c2",
            name="Write",
            arguments=json.dumps({"file_path": "out.txt", "content": f"KEY={secret}"}),
        )
        write_card = ToolCard(write_start, secrets=(secret,))
        write_card.complete(
            ToolCallResult(
                turn=1,
                tool_call_id="c2",
                name="Write",
                result="Created out.txt (1 lines)",
                is_error=False,
                status="success",
            )
        )
        write_card.toggle_collapsed()
        write_card.toggle_full_output()
        created_body = write_card._build_body()
        assert isinstance(created_body, str)
        assert secret not in created_body
        assert "[REDACTED]" in created_body

    def test_harness_known_secrets_handles_present_and_missing_keys(self, tmp_path: Path) -> None:
        config = make_config()
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            client=SimpleNamespace(api_key="client-secret-999"),  # type: ignore[arg-type]
        )
        secrets = harness.known_secrets()
        assert "client-secret-999" in secrets
