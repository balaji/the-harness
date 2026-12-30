from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Static

from the_harness.config import load_config
from the_harness.harness import Harness
from the_harness.runtime import (
    ApprovalDecision,
    ApprovalRequired,
    DoomLoopDetector,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
    TurnError,
)
from the_harness.runtime.tool_batching import run_tool_call_batches
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, ToolCallRecord
from the_harness.tools import BashTool, EditTool, ReadTool, ToolContext, ToolRegistry, WriteTool
from the_harness.tui import HarnessTuiApp, ToolCard
from the_harness.tui.composer import PromptComposer
from the_harness.tui.diff import (
    DIFF_ADD_STYLE,
    DIFF_DEL_STYLE,
    DIFF_HEADER_STYLE,
    DIFF_HUNK_STYLE,
    DIFF_META_STYLE,
    is_created_write_result,
    is_noop_write_result,
    parse_unified_diff,
    render_unified_diff,
)
from the_harness.tui.tool_format import (
    DIFF_COLLAPSE_LINE_THRESHOLD,
    INVALID_ARGS_LABEL,
    extract_tool_target,
    format_elapsed,
)


class _SimpleTool:
    def __init__(self, name: str, result: str, risk_tier: str = "read_only") -> None:
        self.name = name
        self.description = f"{name} tool"
        self.risk_tier = risk_tier
        self.parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
        self._result = result

    async def execute(self, _args: dict[str, Any], _ctx: ToolContext) -> str:
        return self._result


class _CardHostApp(App[None]):
    def __init__(self, card: ToolCard) -> None:
        super().__init__()
        self._card = card

    def compose(self) -> ComposeResult:
        yield self._card


class _FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeStreamClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs: Any) -> Any:
        chunks = self._responses.pop(0)

        async def _gen() -> Any:
            for item in chunks:
                yield item

        return _gen()


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None, model_extra=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        index=0,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _run_execute(
    tool_call: ToolCallRecord,
    *,
    workspace_root: Path,
    registry: ToolRegistry,
    policy: PermissionPolicy,
) -> list[Any]:
    exec_ctx = ToolExecutionContext(
        registry=registry,
        ctx=ToolContext(workspace_root=workspace_root),
        policy=policy,
        session=Session(workspace_root=workspace_root),
    )

    async def _collect() -> list[Any]:
        stream = run_tool_call_batches(
            1,
            [tool_call],
            exec_ctx,
            DoomLoopDetector(),
            cancelled_result="Cancelled",
            on_doom_loop=lambda turn, match: TurnError(turn=turn, message=str(match)),
        )
        return [event async for event in stream]

    return asyncio.run(_collect())


def _make_tui_app(
    tmp_path: Path,
    client: Any,
    *,
    permission_policy: PermissionPolicy,
    registry: ToolRegistry,
) -> HarnessTuiApp:
    config = load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        cli_overrides={"provider": "openrouter", "model": "anthropic/claude-haiku-4.5"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )
    harness = Harness(
        config=replace(config),
        workspace_root=tmp_path,
        registry=registry,
        permission_policy=permission_policy,
        client=client,
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
    )


class TestToolCallStatusClassification:
    def test_backward_compatible_defaults_and_explicit_statuses(self) -> None:
        ok = ToolCallResult(turn=1, tool_call_id="c1", name="Read", result="ok", is_error=False)
        assert ok.status == "success"

        err = ToolCallResult(
            turn=1, tool_call_id="c2", name="Read", result="Error: x", is_error=True
        )
        assert err.status == "error"

        timed_out = ToolCallResult(
            turn=1,
            tool_call_id="c3",
            name="Bash",
            result="Error: command timed out",
            is_error=True,
            status="timeout",
        )
        assert timed_out.status == "timeout"

        denied = ToolCallResult(
            turn=1,
            tool_call_id="c4",
            name="Write",
            result="Error: Permission denied",
            is_error=True,
            status="denied",
        )
        assert denied.status == "denied"

        nonzero = ToolCallResult(
            turn=1,
            tool_call_id="c5",
            name="Bash",
            result="Command exited with code 2",
            is_error=False,
            status="error",
        )
        assert nonzero.is_error is False
        assert nonzero.status == "error"

    def test_execute_tool_call_status_matrix(self, tmp_path: Path) -> None:
        registry = ToolRegistry(
            [
                BashTool(timeout=1, max_timeout=2),
                ReadTool(),
                _SimpleTool("Echo", "hello"),
                _SimpleTool("Fail", "Error: boom"),
                _SimpleTool("Grep", "Error: grep timed out"),
                _SimpleTool("Glob", "Error: glob search timed out"),
                _SimpleTool("Mutate", "done", risk_tier="write"),
            ]
        )

        # Success
        ev = _run_execute(
            ToolCallRecord(id="1", name="Echo", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is False
        assert ev[-1].status == "success"

        # Unsupported tool call type
        ev = _run_execute(
            ToolCallRecord(id="2", name="custom", arguments="", type="custom"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "error"

        # Unknown tool / invalid JSON
        ev = _run_execute(
            ToolCallRecord(id="3", name="Missing", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "error"

        ev = _run_execute(
            ToolCallRecord(id="4", name="Echo", arguments="{bad"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "error"

        # Plan mode denial
        ev = _run_execute(
            ToolCallRecord(id="5", name="Mutate", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.plan),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "denied"

        # Fail-closed denial
        ev = _run_execute(
            ToolCallRecord(id="6", name="Mutate", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.ask, approval_callback=None),
        )
        assert any(isinstance(e, ApprovalRequired) for e in ev)
        assert ev[-1].is_error is True
        assert ev[-1].status == "denied"

        # Explicit user denial
        async def _deny(_req: Any) -> ApprovalDecision:
            return ApprovalDecision.deny(feedback="no")

        ev = _run_execute(
            ToolCallRecord(id="7", name="Mutate", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.ask, approval_callback=_deny),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "denied"

        # Runtime error
        ev = _run_execute(
            ToolCallRecord(id="8", name="Fail", arguments="{}"),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "error"

        # Bash non-zero exit and Read missing-file OSError preserve is_error=False with status="error"
        ev = _run_execute(
            ToolCallRecord(id="9", name="Bash", arguments=json.dumps({"command": "exit 7"})),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is False
        assert ev[-1].status == "error"

        ev = _run_execute(
            ToolCallRecord(
                id="9b", name="Read", arguments=json.dumps({"file_path": "missing.txt"})
            ),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is False
        assert ev[-1].status == "error"

        # Bash timeout
        ev = _run_execute(
            ToolCallRecord(
                id="10", name="Bash", arguments=json.dumps({"command": "sleep 5", "timeout": 1})
            ),
            workspace_root=tmp_path,
            registry=registry,
            policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        assert ev[-1].is_error is True
        assert ev[-1].status == "timeout"

        # Grep / Glob timeout strings
        for tool_name in ("Grep", "Glob"):
            ev = _run_execute(
                ToolCallRecord(id=f"to-{tool_name}", name=tool_name, arguments="{}"),
                workspace_root=tmp_path,
                registry=registry,
                policy=PermissionPolicy(mode=PermissionMode.auto),
            )
            assert ev[-1].is_error is True
            assert ev[-1].status == "timeout"


class TestTargetExtractionAndFormatting:
    def test_builtin_tool_targets_and_fallbacks(self) -> None:
        assert (
            extract_tool_target("Read", json.dumps({"file_path": "src/a[1].py"})) == "src/a[1].py"
        )
        assert (
            extract_tool_target("Write", json.dumps({"file_path": "out.txt", "content": "hi"}))
            == "out.txt"
        )
        assert (
            extract_tool_target(
                "Edit", json.dumps({"file_path": "app.py", "old_string": "a", "new_string": "b"})
            )
            == "app.py"
        )
        assert extract_tool_target("Glob", json.dumps({"pattern": "**/*.py"})) == "**/*.py"
        assert (
            extract_tool_target("Glob", json.dumps({"pattern": "*.py", "path": "src"}))
            == "*.py in src"
        )
        assert extract_tool_target("Grep", json.dumps({"pattern": "TODO"})) == "TODO"
        assert (
            extract_tool_target("Grep", json.dumps({"pattern": "TODO", "path": "src"}))
            == "TODO in src"
        )
        assert (
            extract_tool_target("Bash", json.dumps({"command": "echo  hi\n&&  echo bye"}))
            == "echo hi && echo bye"
        )
        assert (
            extract_tool_target(
                "LSP",
                json.dumps({"operation": "goToDefinition", "filePath": "foo.py", "line": 12}),
            )
            == "goToDefinition foo.py:12"
        )
        assert extract_tool_target("Skill", json.dumps({"name": "review"})) == "review"
        assert (
            extract_tool_target("Skill", json.dumps({"name": "review", "args": "PR 5"}))
            == "review PR 5"
        )
        assert (
            extract_tool_target("Custom", json.dumps({"path": "docs/readme.md"}))
            == "docs/readme.md"
        )
        assert (
            extract_tool_target("Custom", json.dumps({"alpha": 1, "beta": "two"}))
            == "alpha=1 beta=two"
        )
        assert extract_tool_target("Read", "") == ""
        assert extract_tool_target("Read", "{}") == ""
        assert extract_tool_target("Read", "{invalid") == INVALID_ARGS_LABEL

        long_cmd = "x" * 120
        truncated = extract_tool_target("Bash", json.dumps({"command": long_cmd}))
        assert len(truncated) == 80
        assert truncated.endswith("…")

    def test_format_elapsed(self) -> None:
        assert format_elapsed(-0.1) == "0ms"
        assert format_elapsed(0.042) == "42ms"
        assert format_elapsed(1.24) == "1.2s"
        assert format_elapsed(65.5) == "1m 5.5s"


class TestUnifiedDiffParsingAndRendering:
    def test_edit_and_write_diff_parsing_and_styles(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        target.write_text("value = arr[1]\nold_line = 1", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        edit_result = asyncio.run(
            EditTool().execute(
                {
                    "file_path": "sample.py",
                    "old_string": "old_line = 1",
                    "new_string": "new_line = 2",
                },
                ctx,
            )
        )
        parsed = parse_unified_diff(edit_result)
        assert parsed is not None
        assert parsed.header == "Edited sample.py"
        assert parsed.additions == 1
        assert parsed.deletions == 1

        rendered = render_unified_diff(parsed)
        assert isinstance(rendered, Text)
        styles = [span.style for span in rendered.spans]
        assert DIFF_HEADER_STYLE in styles
        assert DIFF_HUNK_STYLE in styles
        assert DIFF_DEL_STYLE in styles
        assert DIFF_ADD_STYLE in styles
        assert DIFF_META_STYLE in styles
        assert "arr[1]" in rendered.plain

        # Read then Write overwrite produces unified diff too
        asyncio.run(ReadTool().execute({"file_path": "sample.py"}, ctx))
        write_update = asyncio.run(
            WriteTool().execute(
                {"file_path": "sample.py", "content": "value = arr[1]\nnew_line = 99\n"},
                ctx,
            )
        )
        parsed_write = parse_unified_diff(write_update)
        assert parsed_write is not None
        assert parsed_write.header == "Updated sample.py"
        assert parsed_write.additions == 1
        assert parsed_write.deletions == 1

        # New file and no-op Write are not unified diffs
        created = asyncio.run(
            WriteTool().execute({"file_path": "new.txt", "content": "hello\n"}, ctx)
        )
        assert parse_unified_diff(created) is None
        assert is_created_write_result("Write", created) is True

        noop = asyncio.run(
            WriteTool().execute(
                {"file_path": "sample.py", "content": "value = arr[1]\nnew_line = 99\n"}, ctx
            )
        )
        assert parse_unified_diff(noop) is None
        assert is_noop_write_result("Write", noop) is True


class TestToolCardPilot:
    def test_card_lifecycle_spinner_and_terminal_states(self) -> None:
        clock = _FakeClock(start=100.0)
        start = ToolCallStart(
            turn=1,
            tool_call_id="tc-1",
            name="Read",
            arguments=json.dumps({"file_path": "a.py"}),
        )
        card = ToolCard(start, clock=clock)

        async def _run() -> None:
            app = _CardHostApp(card)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert card.state == "running"
                assert card.has_class("status-running")
                initial_header = str(card.query_one(".tool-card-header", Static).render())
                assert "Read a.py" in initial_header
                assert "running" in initial_header

                await asyncio.sleep(0.15)
                await pilot.pause()
                later_header = str(card.query_one(".tool-card-header", Static).render())
                assert later_header != initial_header

                card.set_awaiting_approval("Requires confirmation")
                await pilot.pause()
                assert card.state == "awaiting_approval"
                assert card.has_class("status-awaiting-approval")
                assert "awaiting approval" in str(
                    card.query_one(".tool-card-header", Static).render()
                )
                assert "Requires confirmation" in str(
                    card.query_one(".tool-card-body", Static).render()
                )

                card.set_running()
                await pilot.pause()
                assert card.state == "running"

                clock.now = 101.25
                card.complete(
                    ToolCallResult(
                        turn=1, tool_call_id="tc-1", name="Read", result="ok line", is_error=False
                    )
                )
                await pilot.pause()
                assert card.state == "success"
                assert card.has_class("status-success")
                assert card.elapsed_seconds == pytest.approx(1.25)
                assert card.expansion == "collapsed"
                assert card.expanded is False
                assert "1.2s" in str(card.query_one(".tool-card-header", Static).render())
                assert card.query_one(".tool-card-body", Static).has_class("hidden")

        asyncio.run(_run())

    def test_short_output_single_level_expand_and_collapse(self) -> None:
        start = ToolCallStart(
            turn=1,
            tool_call_id="tc-short",
            name="Read",
            arguments=json.dumps({"file_path": "a.py"}),
        )
        card = ToolCard(start)

        async def _run() -> None:
            async with _CardHostApp(card).run_test() as pilot:
                await pilot.pause()
                card.complete(
                    ToolCallResult(turn=1, tool_call_id="tc-short", name="Read", result="ok line")
                )
                await pilot.pause()
                assert card.expansion == "collapsed"
                assert card.is_expandable is True
                assert card.has_full_output_toggle is False
                assert "▸" in str(card.query_one(".tool-card-header", Static).render())
                assert card.query_one(".tool-card-body", Static).has_class("hidden")
                assert card.query_one(".tool-card-toggle", Static).has_class("hidden")

                await pilot.click(ToolCard)
                await pilot.pause()
                assert card.expansion == "full"
                assert card.expanded is True
                assert "▾" in str(card.query_one(".tool-card-header", Static).render())
                assert str(card.query_one(".tool-card-body", Static).render()) == "ok line"
                assert card.query_one(".tool-card-toggle", Static).has_class("hidden")

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert card.expansion == "collapsed"
                assert card.query_one(".tool-card-body", Static).has_class("hidden")

        asyncio.run(_run())

    @pytest.mark.parametrize(
        ("status", "is_error", "css_class", "label"),
        [
            ("error", True, "status-error", "error"),
            ("timeout", True, "status-timeout", "timed out"),
            ("denied", True, "status-denied", "denied"),
        ],
    )
    def test_distinct_error_timeout_and_denied_states(
        self,
        status: Any,
        *,
        is_error: bool,
        css_class: str,
        label: str,
    ) -> None:
        start = ToolCallStart(
            turn=1, tool_call_id="tc-s", name="Bash", arguments='{"command": "x"}'
        )
        card = ToolCard(start, clock=_FakeClock())

        async def _run() -> None:
            app = _CardHostApp(card)
            async with app.run_test() as pilot:
                await pilot.pause()
                card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="tc-s",
                        name="Bash",
                        result=f"Outcome: {status}",
                        is_error=is_error,
                        status=status,
                    )
                )
                await pilot.pause()
                assert card.state == status
                assert card.has_class(css_class)
                assert label in str(card.query_one(".tool-card-header", Static).render())

        asyncio.run(_run())

    def test_collapsible_long_output_click_levels(self) -> None:
        long_output = "\n".join(f"line {i}" for i in range(12))
        start = ToolCallStart(
            turn=1, tool_call_id="tc-long", name="Read", arguments='{"file_path": "big.txt"}'
        )
        card = ToolCard(start)

        async def _run() -> None:
            async with _CardHostApp(card).run_test() as pilot:
                await pilot.pause()
                card.complete(
                    ToolCallResult(turn=1, tool_call_id="tc-long", name="Read", result=long_output)
                )
                await pilot.pause()
                body = card.query_one(".tool-card-body", Static)
                toggle = card.query_one(".tool-card-toggle", Static)
                header = card.query_one(".tool-card-header", Static)
                assert card.is_expandable is True
                assert card.has_full_output_toggle is True
                assert card.expansion == "collapsed"
                assert body.has_class("hidden")
                assert toggle.has_class("hidden")
                assert "▸" in str(header.render())

                await pilot.click(ToolCard)
                await pilot.pause()
                assert card.expansion == "preview"
                assert "▾" in str(header.render())
                assert "line 0" in str(body.render())
                assert "line 11" not in str(body.render())
                assert "Show full output (12 lines)" in str(toggle.render())

                await pilot.click(".tool-card-body")
                await pilot.pause()
                assert card.expansion == "preview"

                await pilot.click(".tool-card-toggle")
                await pilot.pause()
                assert card.expansion == "full"
                assert "line 11" in str(body.render())
                assert "Hide full output (12 lines)" in str(toggle.render())

                await pilot.click(".tool-card-toggle")
                await pilot.pause()
                assert card.expansion == "preview"
                assert "line 11" not in str(body.render())

                await pilot.click(".tool-card-toggle")
                await pilot.pause()
                assert card.expansion == "full"

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert card.expansion == "collapsed"
                assert body.has_class("hidden")
                assert toggle.has_class("hidden")

        asyncio.run(_run())

    def test_collapsible_long_output_keyboard_cycle(self) -> None:
        long_output = "\n".join(f"line {i}" for i in range(12))
        start = ToolCallStart(
            turn=1, tool_call_id="tc-kbd", name="Read", arguments='{"file_path": "big.txt"}'
        )
        card = ToolCard(start)

        async def _run() -> None:
            async with _CardHostApp(card).run_test() as pilot:
                await pilot.pause()
                card.complete(
                    ToolCallResult(turn=1, tool_call_id="tc-kbd", name="Read", result=long_output)
                )
                await pilot.pause()
                body = card.query_one(".tool-card-body", Static)
                card.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert card.expansion == "preview"
                assert "line 11" not in str(body.render())

                await pilot.press("space")
                await pilot.pause()
                assert card.expansion == "full"
                assert "line 11" in str(body.render())

                await pilot.press("enter")
                await pilot.pause()
                assert card.expansion == "collapsed"
                assert body.has_class("hidden")

        asyncio.run(_run())

    def test_short_colored_diff_toggle(self) -> None:
        old_lines = ["a = 1", "b = 2", "c = 3"]
        new_lines = ["a = 1", "b = 20", "c = 3"]
        diff_text = "Edited f.py\n--- a/f.py\n+++ b/f.py\n@@ -1,3 +1,3 @@\n" + "\n".join(
            [f" {old_lines[0]}", f"-{old_lines[1]}", f"+{new_lines[1]}", f" {old_lines[2]}"]
        )
        short_card = ToolCard(
            ToolCallStart(turn=1, tool_call_id="d1", name="Edit", arguments='{"file_path": "f.py"}')
        )

        async def _run_short() -> None:
            async with _CardHostApp(short_card).run_test() as pilot:
                await pilot.pause()
                short_card.complete(
                    ToolCallResult(turn=1, tool_call_id="d1", name="Edit", result=diff_text)
                )
                await pilot.pause()
                assert short_card.is_diff is True
                assert short_card.is_expandable is True
                assert short_card.has_full_output_toggle is False
                assert short_card.expansion == "collapsed"
                assert "(+1 -1)" in str(short_card.query_one(".tool-card-header", Static).render())
                assert short_card.query_one(".tool-card-body", Static).has_class("hidden")

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert short_card.expansion == "full"
                assert short_card.query_one(".tool-card-toggle", Static).has_class("hidden")
                rendered = short_card.query_one(".tool-card-body", Static).render()
                assert any(
                    getattr(s.style, "foreground", None) and s.style.foreground.ansi == 1
                    for s in rendered.spans
                )
                assert any(
                    getattr(s.style, "foreground", None) and s.style.foreground.ansi == 2
                    for s in rendered.spans
                )

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert short_card.expansion == "collapsed"
                assert short_card.query_one(".tool-card-body", Static).has_class("hidden")

        asyncio.run(_run_short())

    def test_long_diff_two_level_toggle(self) -> None:
        body_lines = [f"+added_{i}" for i in range(DIFF_COLLAPSE_LINE_THRESHOLD + 4)]
        long_diff = "Updated big.py\n--- a/big.py\n+++ b/big.py\n@@ -0,0 +1,20 @@\n" + "\n".join(
            body_lines
        )
        long_card = ToolCard(
            ToolCallStart(
                turn=1, tool_call_id="d2", name="Write", arguments='{"file_path": "big.py"}'
            )
        )

        async def _run_long() -> None:
            async with _CardHostApp(long_card).run_test() as pilot:
                await pilot.pause()
                long_card.complete(
                    ToolCallResult(turn=1, tool_call_id="d2", name="Write", result=long_diff)
                )
                await pilot.pause()
                assert long_card.is_diff is True
                assert long_card.is_expandable is True
                assert long_card.has_full_output_toggle is True
                assert long_card.expansion == "collapsed"
                assert long_card.query_one(".tool-card-body", Static).has_class("hidden")
                assert long_card.query_one(".tool-card-toggle", Static).has_class("hidden")

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert long_card.expansion == "preview"
                assert "Show full diff" in str(
                    long_card.query_one(".tool-card-toggle", Static).render()
                )
                assert f"+added_{DIFF_COLLAPSE_LINE_THRESHOLD + 3}" not in str(
                    long_card.query_one(".tool-card-body", Static).render()
                )

                await pilot.click(".tool-card-toggle")
                await pilot.pause()
                assert long_card.expansion == "full"
                assert "Hide full diff" in str(
                    long_card.query_one(".tool-card-toggle", Static).render()
                )
                assert f"+added_{DIFF_COLLAPSE_LINE_THRESHOLD + 3}" in str(
                    long_card.query_one(".tool-card-body", Static).render()
                )

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert long_card.expansion == "collapsed"

        asyncio.run(_run_long())

    def test_write_new_file_two_level_toggle(self) -> None:
        created_card = ToolCard(
            ToolCallStart(
                turn=1,
                tool_call_id="w1",
                name="Write",
                arguments=json.dumps({"file_path": "new.py", "content": "print(1)\nprint(2)\n"}),
            )
        )

        async def _run() -> None:
            async with _CardHostApp(created_card).run_test() as pilot:
                await pilot.pause()
                created_card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="w1",
                        name="Write",
                        result="Created new.py (18 characters, 2 lines)",
                    )
                )
                await pilot.pause()
                assert created_card.is_diff is False
                assert created_card.is_expandable is True
                assert created_card.has_full_output_toggle is True
                assert created_card.expansion == "collapsed"
                assert created_card.query_one(".tool-card-body", Static).has_class("hidden")

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert created_card.expansion == "preview"
                assert "Created new.py" in str(
                    created_card.query_one(".tool-card-body", Static).render()
                )
                assert "print(2)" not in str(
                    created_card.query_one(".tool-card-body", Static).render()
                )
                assert "Preview content (2 lines)" in str(
                    created_card.query_one(".tool-card-toggle", Static).render()
                )

                await pilot.click(".tool-card-toggle")
                await pilot.pause()
                assert created_card.expansion == "full"
                assert "print(2)" in str(created_card.query_one(".tool-card-body", Static).render())

                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert created_card.expansion == "collapsed"

        asyncio.run(_run())

    def test_write_empty_noop_and_truly_empty_cards(self) -> None:
        empty_card = ToolCard(
            ToolCallStart(
                turn=1,
                tool_call_id="w2",
                name="Write",
                arguments=json.dumps({"file_path": "empty.txt", "content": ""}),
            )
        )
        noop_card = ToolCard(
            ToolCallStart(
                turn=1,
                tool_call_id="w3",
                name="Write",
                arguments=json.dumps({"file_path": "same.txt", "content": "x"}),
            )
        )
        truly_empty_card = ToolCard(
            ToolCallStart(
                turn=1,
                tool_call_id="w4",
                name="Bash",
                arguments=json.dumps({"command": "true"}),
            )
        )

        async def _run() -> None:
            async with _CardHostApp(empty_card).run_test() as pilot:
                await pilot.pause()
                empty_card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="w2",
                        name="Write",
                        result="Created empty.txt (0 characters, 0 lines)",
                    )
                )
                await pilot.pause()
                assert empty_card.is_expandable is True
                assert empty_card.has_full_output_toggle is False
                assert empty_card.expansion == "collapsed"
                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert empty_card.expansion == "full"
                assert "Created empty.txt" in str(
                    empty_card.query_one(".tool-card-body", Static).render()
                )
                assert empty_card.query_one(".tool-card-toggle", Static).has_class("hidden")

            async with _CardHostApp(noop_card).run_test() as pilot:
                await pilot.pause()
                noop_card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="w3",
                        name="Write",
                        result="Updated same.txt (no changes)",
                    )
                )
                await pilot.pause()
                assert noop_card.is_diff is False
                assert noop_card.is_expandable is True
                assert noop_card.has_full_output_toggle is False
                assert noop_card.expansion == "collapsed"
                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert noop_card.expansion == "full"
                assert "no changes" in str(noop_card.query_one(".tool-card-body", Static).render())
                assert noop_card.query_one(".tool-card-toggle", Static).has_class("hidden")

            async with _CardHostApp(truly_empty_card).run_test() as pilot:
                await pilot.pause()
                truly_empty_card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="w4",
                        name="Bash",
                        result="",
                    )
                )
                await pilot.pause()
                assert truly_empty_card.is_expandable is False
                assert truly_empty_card.has_full_output_toggle is False
                assert truly_empty_card.can_focus is False
                assert "▸" not in str(
                    truly_empty_card.query_one(".tool-card-header", Static).render()
                )
                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert truly_empty_card.expansion == "collapsed"
                assert truly_empty_card.query_one(".tool-card-body", Static).has_class("hidden")
                assert truly_empty_card.query_one(".tool-card-toggle", Static).has_class("hidden")

        asyncio.run(_run())

    def test_harness_tui_end_to_end_cards_and_clear(self, tmp_path: Path) -> None:
        note = tmp_path / "note.txt"
        note.write_text("hello world\n", encoding="utf-8")
        client = _FakeStreamClient(
            [
                [
                    _chunk(
                        tool_calls=[_tool_call("c1", "Read", {"file_path": "note.txt"})],
                        finish_reason="tool_calls",
                    )
                ],
                [
                    _chunk(
                        tool_calls=[
                            _tool_call(
                                "c2",
                                "Edit",
                                {
                                    "file_path": "note.txt",
                                    "old_string": "world",
                                    "new_string": "tui",
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [
                    _chunk(
                        tool_calls=[_tool_call("c3", "Bash", {"command": "exit 3"})],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="done", finish_reason="stop")],
            ]
        )
        registry = ToolRegistry([ReadTool(), EditTool(), WriteTool(), BashTool()])

        async def _run() -> None:
            app = _make_tui_app(
                tmp_path,
                client,
                permission_policy=PermissionPolicy(mode=PermissionMode.auto),
                registry=registry,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("update note and test"))
                await asyncio.sleep(0.3)
                await pilot.pause()

                cards = list(app.query(ToolCard))
                assert [c.tool_name for c in cards] == ["Read", "Edit", "Bash"]
                assert [c.state for c in cards] == ["success", "success", "error"]
                assert cards[1].is_diff is True
                assert all(c.elapsed_seconds is not None for c in cards)
                assert note.read_text(encoding="utf-8") == "hello tui\n"

                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert list(app.query(ToolCard)) == []

        asyncio.run(_run())

    def test_consecutive_tool_cards_have_no_blank_gap(self) -> None:
        msg = Static("assistant note")
        first = ToolCard(ToolCallStart(turn=1, tool_call_id="c1", name="Read", arguments="{}"))
        second = ToolCard(ToolCallStart(turn=1, tool_call_id="c2", name="Read", arguments="{}"))
        separator = Static("another note")
        third = ToolCard(ToolCallStart(turn=2, tool_call_id="c3", name="Read", arguments="{}"))

        class _HostApp(App[None]):
            def compose(self) -> ComposeResult:
                yield msg
                yield first
                yield second
                yield separator
                yield third

        async def _run() -> None:
            app = _HostApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                assert not first.has_class("consecutive")
                assert second.has_class("consecutive")
                assert not third.has_class("consecutive")
                assert first.styles.margin.top == 1
                assert second.styles.margin.top == 0
                assert third.styles.margin.top == 1
                assert second.region.y == first.region.bottom
                assert third.region.y == separator.region.bottom + 1

        asyncio.run(_run())

    def test_tool_card_uses_half_width_border_and_single_line_ellipsis_header(self) -> None:
        long_cmd = "echo " + "a" * 70
        card = ToolCard(
            ToolCallStart(
                turn=1,
                tool_call_id="c1",
                name="Bash",
                arguments=json.dumps({"command": long_cmd}),
            )
        )

        class _HostApp(App[None]):
            def compose(self) -> ComposeResult:
                yield card

        async def _run() -> None:
            app = _HostApp()
            async with app.run_test(size=(40, 10)) as pilot:
                await pilot.pause()
                assert card.styles.border_left[0] == "outer"
                card.complete(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="c1",
                        name="Bash",
                        result="ok",
                        status="success",
                    )
                )
                await pilot.pause()
                assert card.styles.border_left[0] == "outer"
                header = card.query_one(".tool-card-header", Static)
                assert header.region.height == 1
                rendered = header.render_line(0).text
                assert rendered.endswith("…")

        asyncio.run(_run())
