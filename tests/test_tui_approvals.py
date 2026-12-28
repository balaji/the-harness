from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from textual.widgets import Input, Static

from the_harness.config import load_config
from the_harness.harness import Harness
from the_harness.runtime import (
    ApprovalRequest,
    PermissionMode,
    PermissionPolicy,
    next_permission_mode,
)
from the_harness.tools import ToolRegistry
from the_harness.tui import ApprovalPrompt, HarnessTuiApp, ToolCard
from the_harness.tui.approval_preview import (
    MAX_PREVIEW_FILE_BYTES,
    MAX_PREVIEW_LINES,
    REDACTED_PREVIEW_MESSAGE,
    build_approval_preview,
)
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.status import StatusBar


def _make_config() -> Any:
    return load_config(
        env={"OPENROUTER_API_KEY": "test-key", "OPENAI_API_KEY": "test-key"},
        cli_overrides={"provider": "openrouter", "model": "anthropic/claude-haiku-4.5"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None, model_extra=None)
    choices = (
        []
        if finish_reason is None and content is None and tool_calls is None
        else [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    )
    return SimpleNamespace(choices=choices, usage=None)


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        index=0,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class _FakeStreamClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        chunks = self._responses.pop(0)

        async def _gen() -> Any:
            for item in chunks:
                yield item

        return _gen()


class _FakeWriteTool:
    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        return f"Created {args['file_path']} (1 character, 1 line)"


class _FakeReadTool:
    name = "Read"
    description = "Read a file"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        return "SECRET_VALUE"


def _make_request(
    tool_name: str,
    parsed_args: dict[str, Any],
    *,
    is_sensitive: bool = False,
    allow_session_allowed: bool = True,
    tool_call_id: str = "tc-1",
    reason: str = "Needs approval",
) -> ApprovalRequest:
    return ApprovalRequest(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        arguments=json.dumps(parsed_args),
        parsed_args=parsed_args,
        risk_tier="write" if tool_name in {"Edit", "Write"} else "read_only",
        mode=PermissionMode.ask,
        reason=reason,
        is_sensitive=is_sensitive,
        allow_session_allowed=allow_session_allowed,
    )


def _make_app(
    tmp_path: Path,
    client: Any,
    *,
    permission_mode: PermissionMode = PermissionMode.ask,
    registry: ToolRegistry | None = None,
) -> HarnessTuiApp:
    harness = Harness(
        config=_make_config(),
        workspace_root=tmp_path,
        registry=registry if registry is not None else ToolRegistry(),
        permission_policy=PermissionPolicy(mode=permission_mode),
        client=client,
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
    )


class TestApprovalPreview:
    def test_edit_diff_preview_and_edge_cases(self, tmp_path: Path) -> None:
        sample = tmp_path / "sample.py"
        sample.write_text("value = 1\n", encoding="utf-8")

        preview = build_approval_preview(
            _make_request(
                "Edit",
                {"file_path": "sample.py", "old_string": "value = 1", "new_string": "value = 2"},
            ),
            tmp_path,
        )
        assert preview is not None
        assert preview.kind == "diff"
        plain = str(preview.content)
        assert "-value = 1" in plain
        assert "+value = 2" in plain
        assert getattr(preview.content, "spans", [])

        missing = build_approval_preview(
            _make_request(
                "Edit", {"file_path": "missing.py", "old_string": "a", "new_string": "b"}
            ),
            tmp_path,
        )
        assert missing is not None
        assert missing.kind == "note"
        assert "does not exist" in str(missing.content)

        binary = tmp_path / "data.bin"
        binary.write_bytes(b"hello\x00world")
        binary_preview = build_approval_preview(
            _make_request("Edit", {"file_path": "data.bin", "old_string": "a", "new_string": "b"}),
            tmp_path,
        )
        assert binary_preview is not None
        assert binary_preview.kind == "note"
        assert "binary" in str(binary_preview.content)

        oversized = tmp_path / "big.txt"
        oversized.write_text("a" * (MAX_PREVIEW_FILE_BYTES + 1), encoding="utf-8")
        big_preview = build_approval_preview(
            _make_request("Edit", {"file_path": "big.txt", "old_string": "a", "new_string": "b"}),
            tmp_path,
        )
        assert big_preview is not None
        assert big_preview.kind == "note"
        assert "exceeds" in str(big_preview.content)

    def test_write_new_file_and_overwrite_and_sensitive_redaction(self, tmp_path: Path) -> None:
        new_content = "\n".join(f"line {idx}" for idx in range(MAX_PREVIEW_LINES + 10))
        new_preview = build_approval_preview(
            _make_request("Write", {"file_path": "new.txt", "content": new_content}),
            tmp_path,
        )
        assert new_preview is not None
        assert new_preview.kind == "new_file"
        assert new_preview.truncated is True
        assert "line 0" in str(new_preview.content)

        existing = tmp_path / "existing.txt"
        existing.write_text("old\n", encoding="utf-8")
        overwrite = build_approval_preview(
            _make_request("Write", {"file_path": "existing.txt", "content": "new\n"}),
            tmp_path,
        )
        assert overwrite is not None
        assert overwrite.kind == "diff"
        assert "-old" in str(overwrite.content)
        assert "+new" in str(overwrite.content)

        env_file = tmp_path / ".env"
        env_file.write_text("API_KEY=super-secret-value\n", encoding="utf-8")
        redacted = build_approval_preview(
            _make_request(
                "Write",
                {"file_path": ".env", "content": "API_KEY=new-secret\n"},
                is_sensitive=True,
                allow_session_allowed=False,
            ),
            tmp_path,
        )
        assert redacted is not None
        assert redacted.kind == "redacted"
        assert str(redacted.content) == REDACTED_PREVIEW_MESSAGE
        assert "super-secret-value" not in str(redacted.content)
        assert "new-secret" not in str(redacted.content)

        assert (
            build_approval_preview(_make_request("Bash", {"command": "echo hi"}), tmp_path) is None
        )


class TestPermissionModeCycle:
    def test_next_permission_mode_wraps_all_four(self) -> None:
        assert next_permission_mode(PermissionMode.plan) is PermissionMode.ask
        assert next_permission_mode(PermissionMode.ask) is PermissionMode.auto_edit
        assert next_permission_mode(PermissionMode.auto_edit) is PermissionMode.full_auto
        assert next_permission_mode(PermissionMode.full_auto) is PermissionMode.plan

    def test_approval_callback_setter(self) -> None:
        policy = PermissionPolicy(mode=PermissionMode.ask)
        assert policy.approval_callback is None

        async def _cb(_req: ApprovalRequest) -> Any:
            raise AssertionError("not called")

        policy.approval_callback = _cb
        assert policy.approval_callback is _cb
        policy.approval_callback = None
        assert policy.approval_callback is None


class TestTuiApprovalsPilot:
    def test_allow_once_and_allow_session_and_clear_preserves_grants(self, tmp_path: Path) -> None:
        writer = _FakeWriteTool()
        client = _FakeStreamClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Write", {"file_path": "a.txt", "content": "1"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="done 1", finish_reason="stop")],
                [
                    _chunk(
                        tool_calls=[
                            _tool_call("tc-2", "Write", {"file_path": "b.txt", "content": "2"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="done 2", finish_reason="stop")],
                [
                    _chunk(
                        tool_calls=[
                            _tool_call("tc-3", "Write", {"file_path": "c.txt", "content": "3"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="done 3", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = _make_app(tmp_path, client, registry=ToolRegistry([writer]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("write a"))
                await _wait_for_prompt(app)
                card = app.query_one(ToolCard)
                assert card.state == "awaiting_approval"
                await pilot.click("#approval-allow-once")
                await _wait_for_idle(app)
                assert len(writer.calls) == 1
                assert card.state == "success"

                composer.post_message(PromptComposer.Submitted("write b"))
                await _wait_for_prompt(app)
                await pilot.click("#approval-allow-session")
                await _wait_for_idle(app)
                assert len(writer.calls) == 2

                # Switch mode via Shift+Tab, then /clear must preserve mode and session grants.
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.auto_edit
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.full_auto
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.plan
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.ask

                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.ask
                assert app._harness.permission_policy.has_session_grant("Write")

                composer.post_message(PromptComposer.Submitted("write c"))
                await _wait_for_idle(app)
                assert len(writer.calls) == 3
                assert len(app.query(ApprovalPrompt)) == 0

        asyncio.run(_run())

    def test_deny_with_feedback_forwarded_verbatim(self, tmp_path: Path) -> None:
        writer = _FakeWriteTool()
        client = _FakeStreamClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Write", {"file_path": "x.txt", "content": "1"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="understood", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = _make_app(tmp_path, client, registry=ToolRegistry([writer]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("write x"))
                await _wait_for_prompt(app)

                feedback_input = app.query_one("#approval-feedback", Input)
                feedback_input.value = "use a different name"
                await pilot.press("down", "down", "down")
                await pilot.pause()
                assert feedback_input.has_focus
                await pilot.press("enter")
                await _wait_for_idle(app)

                assert writer.calls == []
                card = app.query_one(ToolCard)
                assert card.state == "denied"
                tool_messages = [
                    m["content"] for m in client.requests[1]["messages"] if m["role"] == "tool"
                ]
                assert len(tool_messages) == 1
                assert "use a different name" in tool_messages[0]

        asyncio.run(_run())

    def test_sensitive_file_hides_session_button_and_redacts_preview(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("TOP_SECRET=do-not-leak\n", encoding="utf-8")
        reader = _FakeReadTool()
        client = _FakeStreamClient(
            [
                [
                    _chunk(
                        tool_calls=[_tool_call("tc-1", "Read", {"file_path": ".env"})],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="denied", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = _make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=ToolRegistry([reader]),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("read .env"))
                await _wait_for_prompt(app)

                session_option = app.query_one("#approval-allow-session")
                assert session_option.has_class("hidden")

                rendered_statics = " ".join(
                    str(w.render()) for w in app.query(ApprovalPrompt).first().query(Static)
                )
                assert REDACTED_PREVIEW_MESSAGE in rendered_statics
                assert "do-not-leak" not in rendered_statics

                # Shift+Tab while an approval prompt is active must not crash or change mode.
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._harness.permission_policy.mode is PermissionMode.full_auto

                # Sensitive prompt skips hidden session option on down arrow.
                prompt = app.query_one(ApprovalPrompt)
                assert prompt.selected_option == "allow_once"
                await pilot.press("down")
                await pilot.pause()
                assert prompt.selected_option == "deny"

                await pilot.press("enter")
                await _wait_for_idle(app)
                assert reader.calls == []

        asyncio.run(_run())

    def test_shift_tab_cycles_from_full_auto_with_prompt_focused(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = _make_app(
                tmp_path,
                _FakeStreamClient([]),
                permission_mode=PermissionMode.full_auto,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.focus()
                status_bar = app.query_one("#status-bar", StatusBar)
                assert status_bar.has_class("mode-full-auto")

                expected = [
                    PermissionMode.plan,
                    PermissionMode.ask,
                    PermissionMode.auto_edit,
                    PermissionMode.full_auto,
                ]
                for mode in expected:
                    await pilot.press("shift+tab")
                    await pilot.pause()
                    assert app._harness.permission_policy.mode is mode
                    assert app.status_snapshot.permission_mode is mode
                    assert f"mode:{mode.value}" in str(status_bar.render())
                    assert status_bar.has_class("mode-full-auto") is (
                        mode is PermissionMode.full_auto
                    )

        asyncio.run(_run())

    def test_subagent_approval_without_tool_card_and_off_thread_preview(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        main_thread_id = threading.get_ident()
        preview_threads: list[int] = []

        def _fake_preview(request: ApprovalRequest, root: Path) -> Any:
            preview_threads.append(threading.get_ident())
            return build_approval_preview(request, root)

        monkeypatch.setattr("the_harness.tui.overlays.build_approval_preview", _fake_preview)

        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                callback = app._harness.permission_policy.approval_callback
                assert callback is not None
                req = _make_request(
                    "Write",
                    {"file_path": "sub.txt", "content": "hi"},
                    tool_call_id="subagent-tc-1",
                )
                task = asyncio.create_task(callback(req))
                await _wait_for_prompt(app)
                await pilot.click("#approval-allow-once")
                decision = await task
                assert decision.action == "allow_once"

        asyncio.run(_run())
        assert preview_threads
        assert all(tid != main_thread_id for tid in preview_threads)

    def test_radio_keyboard_navigation_and_feedback_wrap(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                callback = app._harness.permission_policy.approval_callback
                assert callback is not None
                req = _make_request(
                    "Write",
                    {"file_path": "nav.txt", "content": "hi"},
                    tool_call_id="nav-tc-1",
                )
                task = asyncio.create_task(callback(req))
                await _wait_for_prompt(app)

                prompt = app.query_one(ApprovalPrompt)
                feedback_input = app.query_one("#approval-feedback", Input)
                assert prompt.selected_option == "allow_once"

                await pilot.press("down")
                await pilot.pause()
                assert prompt.selected_option == "allow_session"

                await pilot.press("down")
                await pilot.pause()
                assert prompt.selected_option == "deny"

                await pilot.press("down")
                await pilot.pause()
                assert prompt.selected_option == "feedback"
                assert feedback_input.has_focus

                # Up arrow from feedback input returns to Deny and restores prompt focus.
                await pilot.press("up")
                await pilot.pause()
                assert prompt.selected_option == "deny"
                assert not feedback_input.has_focus

                # Pressing "2" jumps straight to Allow for session and resolves.
                await pilot.press("2")
                decision = await task
                assert decision.action == "allow_session"

        asyncio.run(_run())


async def _wait_for_prompt(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    elapsed = 0.0
    while not app.query("#approval-allow-once"):
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for ApprovalPrompt")
    row = app.query_one("#approval-allow-once")
    row.scroll_visible(animate=False)
    await asyncio.sleep(0.05)


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")
