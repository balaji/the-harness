from __future__ import annotations

import asyncio
import base64
import json
import stat
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness.config import Config, ModelSpec, ProviderProfile
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy, TurnError
from the_harness.runtime.compaction_prompt import (
    build_continuation_message,
    build_summary_messages,
)
from the_harness.session import ImageBlock, Session, TokenUsage, ToolCallRecord
from the_harness.tools import ToolRegistry
from the_harness.tui import HarnessTuiApp, HelpDialog
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, SlashAutocomplete
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.event_controller import RecordedTurnError
from the_harness.tui.export import (
    EXPORT_FILE_MODE,
    EXPORT_FORMAT_ID,
    EXPORT_SCHEMA_VERSION,
    ExportError,
    ExportRequest,
    default_export_path,
    export_session_transcript,
    format_transcript_json,
    format_transcript_markdown,
    parse_export_args,
    resolve_export_path,
)
from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path

_SAMPLE_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-image-bytes").decode("ascii")


def _sample_config(*, cli_backend: bool = False) -> Config:
    base = make_config()
    if not cli_backend:
        models = {
            **base.models,
            "openai:gpt-4o": ModelSpec(
                id="gpt-4o",
                provider="openai",
                context_window=128_000,
                input_cost_per_million=2.5,
                output_cost_per_million=10.0,
            ),
            "openai:unpriced-x": ModelSpec(
                id="unpriced-x",
                provider="openai",
                context_window=0,
                is_fallback=True,
            ),
        }
        return replace(base, models=models)
    agy_profile = ProviderProfile(
        name="agy",
        transport="agy_acp",
        requires_api_key=False,
        default_model="default",
    )
    return replace(
        base,
        provider="agy",
        model="default",
        base_url="",
        requires_api_key=False,
        providers={**base.providers, "agy": agy_profile},
    )


def _build_rich_session(workspace_root: Path) -> Session:
    session = Session(id="sess-export-123", workspace_root=workspace_root)
    session.add_system_message("SYSTEM PROMPT MUST NOT BE EXPORTED")
    session.add_user_message(
        "Check sk-userpatternsecret12345 and Bearer user-bearer-tok",
        content_blocks=(
            ImageBlock(
                mime_type="image/png",
                data_base64=_SAMPLE_PNG_B64,
                size_bytes=16,
                label="shot api_key=my_img_secret.png",
            ),
        ),
    )
    session.add_assistant_message(
        "Inspecting file with literal-provider-key-999.",
        reasoning="Thinking about AIzaSyDUMMYKEY1234567890abcdef and secondary-key-888.",
        tool_calls=(
            ToolCallRecord(
                id="tc-ok",
                name="Read",
                arguments='{"file_path": "notes.txt", "token": "ghp_1234567890abcdefghij12345"}',
            ),
            ToolCallRecord(
                id="tc-bad",
                name="Bash",
                arguments='{"command": "echo AKIAIOSFODNN7EXAMPLE"}',
            ),
            ToolCallRecord(
                id="tc-timeout",
                name="Bash",
                arguments='{"command": "sleep 99"}',
            ),
            ToolCallRecord(
                id="tc-denied",
                name="Write",
                arguments='{"file_path": ".env", "content": "password=topsecretvalue"}',
            ),
            ToolCallRecord(
                id="tc-invalid-json",
                name="Grep",
                arguments="{broken password=rawargsecret",
            ),
            ToolCallRecord(
                id="tc-missing",
                name="Glob",
                arguments='{"pattern": "*.py"}',
            ),
        ),
    )
    session.add_tool_message("tc-ok", "```python\nprint('hello')\n```\nliteral-provider-key-999")
    session.add_tool_message("tc-bad", "Command exited with code 2: failed mcp-secret-777")
    session.add_tool_message("tc-timeout", "Error: command timed out after 60s")
    session.add_tool_message("tc-denied", "Error: Permission denied by user.")
    session.add_tool_message("tc-invalid-json", "Error: invalid arguments")
    session.add_tool_message("tc-orphan", "Orphan tool output with web-secret-666")
    session.record_usage(
        TokenUsage(input_tokens=100, output_tokens=40, cached_tokens=20, estimated_cost=0.0012),
        model_key="openrouter:anthropic/claude-haiku-4.5",
    )
    session.record_usage(
        TokenUsage(input_tokens=200, output_tokens=50, cached_tokens=10, estimated_cost=0.0025),
        model_key="openai:gpt-4o",
    )
    return session


async def _wait_for_notice(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> TranscriptNotice:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or not list(app.query(TranscriptNotice)) or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for export notice")
    return list(app.query(TranscriptNotice))[-1]


class TestExportArgsAndPaths:
    def test_parse_export_args_valid_cases(self) -> None:
        assert parse_export_args("") == ExportRequest(fmt="md", raw_path=None)
        assert parse_export_args("   ") == ExportRequest(fmt="md", raw_path=None)
        assert parse_export_args("md") == ExportRequest(fmt="md", raw_path=None)
        assert parse_export_args("JSON") == ExportRequest(fmt="json", raw_path=None)
        assert parse_export_args("json out/report.json") == ExportRequest(
            fmt="json", raw_path="out/report.json"
        )
        assert parse_export_args('md "dir with spaces/my export.md"') == ExportRequest(
            fmt="md", raw_path="dir with spaces/my export.md"
        )

    @pytest.mark.parametrize(
        "raw_args",
        [
            "yaml",
            "html",
            "txt out.txt",
            'md ""',
            'json "   "',
            "md a.md extra.md",
            'md "unclosed',
        ],
    )
    def test_parse_export_args_rejects_invalid(self, raw_args: str) -> None:
        with pytest.raises(ExportError):
            parse_export_args(raw_args)

    def test_default_export_path_sanitizes_session_id(self, tmp_path: Path) -> None:
        assert default_export_path("abc-123", "md", tmp_path) == tmp_path.resolve() / "abc-123.md"
        assert (
            default_export_path("../weird/id:1", "json", tmp_path)
            == tmp_path.resolve() / "weird_id_1.json"
        )
        assert default_export_path("...", "md", tmp_path) == tmp_path.resolve() / "session.md"

    def test_resolve_export_path_accepts_relative_absolute_and_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setattr("pathlib.Path.home", classmethod(lambda _cls: fake_home))
        monkeypatch.setenv("HOME", str(fake_home))

        rel = resolve_export_path(
            ExportRequest(fmt="md", raw_path="nested/dir/out.md"),
            session_id="s1",
            workspace_root=workspace,
        )
        assert rel == (workspace / "nested" / "dir" / "out.md").resolve()
        assert not (workspace / "nested").exists()

        abs_target = resolve_export_path(
            ExportRequest(fmt="json", raw_path=str(tmp_path / "abs.json")),
            session_id="s1",
            workspace_root=workspace,
        )
        assert abs_target == (tmp_path / "abs.json").resolve()

        home_target = resolve_export_path(
            ExportRequest(fmt="md", raw_path="~/saved.md"),
            session_id="s1",
            workspace_root=workspace,
        )
        assert home_target == (fake_home / "saved.md").resolve()

    def test_resolve_export_path_rejects_unsafe_targets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        fake_home = tmp_path / "home"
        (fake_home / ".ssh").mkdir(parents=True)
        monkeypatch.setattr("pathlib.Path.home", classmethod(lambda _cls: fake_home))
        monkeypatch.setenv("HOME", str(fake_home))

        existing = workspace / "existing.md"
        existing.write_text("keep me\n", encoding="utf-8")
        link_target = tmp_path / "real.md"
        link_target.write_text("target\n", encoding="utf-8")
        symlink = workspace / "link.md"
        symlink.symlink_to(link_target)
        subdir = workspace / "docs"
        subdir.mkdir()
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir()

        cases = [
            ("existing.md", "overwrite"),
            ("link.md", "symlink"),
            ("docs", "directory"),
            ("newdir/", "directory"),
            (".env", "sensitive"),
            ("cert.pem", "sensitive"),
            ("priv.key", "sensitive"),
            (str(fake_home / ".ssh" / "out.md"), "sensitive"),
            (".git/out.md", ".git"),
            (str(sessions_dir / "leak.json"), "internal storage"),
        ]
        for raw_path, expected in cases:
            with pytest.raises(ExportError, match=expected):
                resolve_export_path(
                    ExportRequest(fmt="md", raw_path=raw_path),
                    session_id="s1",
                    workspace_root=workspace,
                    forbidden_dirs=(sessions_dir,),
                )
        assert existing.read_text(encoding="utf-8") == "keep me\n"
        assert link_target.read_text(encoding="utf-8") == "target\n"

    def test_export_allows_symlinked_parent_dir(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        symlink_dir = tmp_path / "sym_dir"
        symlink_dir.symlink_to(real_dir)
        workspace = tmp_path / "repo"
        workspace.mkdir()
        session = Session(id="s-sym", workspace_root=workspace)
        session.add_user_message("hello")

        result = export_session_transcript(
            ExportRequest(fmt="json", raw_path=str(symlink_dir / "out.json")),
            session=session,
            config=_sample_config(),
            workspace_root=workspace,
        )
        assert result.path.exists()
        assert json.loads(result.path.read_text(encoding="utf-8"))["session"]["id"] == "s-sym"

    def test_export_atomic_write_mode_and_io_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        session = Session(id="s-atomic", workspace_root=workspace)
        session.add_user_message("hi")

        result = export_session_transcript(
            ExportRequest(fmt="md", raw_path="nested/transcript.md"),
            session=session,
            config=_sample_config(),
            workspace_root=workspace,
        )
        assert stat.S_IMODE(result.path.stat().st_mode) == EXPORT_FILE_MODE
        assert [p.name for p in result.path.parent.iterdir()] == ["transcript.md"]

        def _boom(*_args, **_kwargs) -> None:
            raise PermissionError("disk denied literal-secret-999")

        monkeypatch.setattr("the_harness.tui.export.atomic_write_text", _boom)
        with pytest.raises(ExportError) as exc_info:
            export_session_transcript(
                ExportRequest(fmt="md", raw_path="nested/fail.md"),
                session=session,
                config=_sample_config(),
                workspace_root=workspace,
                secrets=("literal-secret-999",),
            )
        assert "literal-secret-999" not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)


class TestExportFormattingAndRedaction:
    def test_json_schema_and_redaction(self, tmp_path: Path) -> None:
        session = _build_rich_session(tmp_path)
        errors = (
            RecordedTurnError(
                turn=2,
                cause="APIError",
                message="Failed with literal-provider-key-999 and api_key=errsecret123",
                timestamp="2026-12-30T10:00:00+00:00",
            ),
        )
        raw = format_transcript_json(
            session,
            _sample_config(),
            secrets=(
                "literal-provider-key-999",
                "secondary-key-888",
                "mcp-secret-777",
                "web-secret-666",
            ),
            turn_errors=errors,
            exported_at="2026-12-30T12:00:00+00:00",
        )
        data = json.loads(raw)
        assert data["schema_version"] == EXPORT_SCHEMA_VERSION
        assert data["format"] == EXPORT_FORMAT_ID
        assert data["exported_at"] == "2026-12-30T12:00:00+00:00"
        assert data["session"]["id"] == "sess-export-123"
        assert _SAMPLE_PNG_B64 not in raw

        leaked_values = [
            "SYSTEM PROMPT MUST NOT BE EXPORTED",
            "sk-userpatternsecret12345",
            "user-bearer-tok",
            "my_img_secret",
            "literal-provider-key-999",
            "AIzaSyDUMMYKEY1234567890abcdef",
            "secondary-key-888",
            "ghp_1234567890abcdefghij12345",
            "AKIAIOSFODNN7EXAMPLE",
            "topsecretvalue",
            "rawargsecret",
            "mcp-secret-777",
            "web-secret-666",
            "errsecret123",
        ]
        for secret in leaked_values:
            assert secret not in raw, f"Secret leaked in JSON export: {secret}"

        assert len(data["messages"]) == 3
        user_msg, assistant_msg, orphan_msg = data["messages"]
        assert user_msg["role"] == "user"
        assert "[REDACTED]" in user_msg["images"][0]["label"]
        assert assistant_msg["role"] == "assistant"
        assert "[REDACTED]" in assistant_msg["reasoning"]
        tool_calls = {tc["id"]: tc for tc in assistant_msg["tool_calls"]}
        assert tool_calls["tc-ok"]["status"] == "success"
        assert tool_calls["tc-ok"]["parsed_arguments"]["token"] == "[REDACTED]"
        assert tool_calls["tc-bad"]["status"] == "error"
        assert tool_calls["tc-timeout"]["status"] == "timeout"
        assert tool_calls["tc-denied"]["status"] == "denied"
        assert tool_calls["tc-invalid-json"]["parsed_arguments"] is None
        assert tool_calls["tc-missing"]["result"] == "No result recorded (interrupted)"
        assert tool_calls["tc-missing"]["is_error"] is True
        assert orphan_msg["role"] == "tool"
        assert orphan_msg["tool_call_id"] == "tc-orphan"

        assert data["errors"][0]["cause"] == "APIError"
        assert data["usage"]["turns"] == 2
        assert data["usage"]["input_tokens"] == 300
        assert data["usage"]["output_tokens"] == 90
        assert data["usage"]["cached_tokens"] == 30
        assert data["usage"]["billing_mode"] == "api"
        assert set(data["usage"]["per_model"]) == {
            "openrouter/anthropic/claude-haiku-4.5",
            "openai/gpt-4o",
        }

    def test_markdown_formatting_fences_compaction_and_cli_backend(self, tmp_path: Path) -> None:
        session = _build_rich_session(tmp_path)
        summary_msg, ack_msg = build_summary_messages("Compacted summary body")
        session.messages.insert(1, summary_msg)
        session.messages.insert(2, ack_msg)
        session.messages.insert(3, build_continuation_message())

        md = format_transcript_markdown(
            session,
            _sample_config(),
            secrets=("literal-provider-key-999", "secondary-key-888"),
            turn_errors=(
                RecordedTurnError(
                    turn=3, cause="max_turns", message="Hit turn limit", timestamp="t"
                ),
            ),
            exported_at="2026-12-30T12:00:00+00:00",
        )
        assert "# Transcript: sess-export-123" in md
        assert "## Compaction Summary" in md
        assert "Compacted summary body" in md
        assert "Understood. I will continue from this summary" not in md
        assert "Continue the active task from the compaction summary" not in md
        assert "<details>\n<summary>Reasoning</summary>" in md
        assert "````text\n```python\nprint('hello')\n```" in md
        assert "## Errors" in md
        assert "## Usage & Cost" in md
        assert "### Per-Model Breakdown" in md
        assert _SAMPLE_PNG_B64 not in md
        assert "literal-provider-key-999" not in md
        assert "secondary-key-888" not in md

        empty_session = Session(id="empty-cli", workspace_root=tmp_path)
        cli_md = format_transcript_markdown(empty_session, _sample_config(cli_backend=True))
        assert "*No conversation messages yet.*" in cli_md
        assert "Transport:** agy_acp" in cli_md
        assert "subscription (CLI-managed; USD cost N/A)" in cli_md

        unpriced_cfg = replace(_sample_config(), provider="openai", model="unpriced-x")
        unpriced_md = format_transcript_markdown(empty_session, unpriced_cfg)
        assert "**Estimated cost:** unpriced" in unpriced_md

    def test_collect_known_secrets_includes_secondary_provider_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "active-or-key-111")
        monkeypatch.setenv("OPENAI_API_KEY", "secondary-oa-key-222")
        harness = Harness(config=_sample_config(), workspace_root=tmp_path)
        secrets = harness.known_secrets()
        assert "active-or-key-111" in secrets
        assert "secondary-oa-key-222" in secrets

    def test_json_tool_arguments_redact_opaque_sensitive_keys(self, tmp_path: Path) -> None:
        session = Session(id="s-json-redact", workspace_root=tmp_path)
        session.add_assistant_message(
            "Calling API",
            tool_calls=(
                ToolCallRecord(
                    id="tc-json-opaque",
                    name="Bash",
                    arguments=(
                        '{"api_key": "my-opaque-secret-123", '
                        '"nested": {"password": "my real password", "token": "opaque-tok-999"}, '
                        '"\\u0061pi_key": "unicode-escaped-secret", '
                        '"max_tokens": 256, "note": "keep this"}'
                    ),
                ),
                ToolCallRecord(
                    id="tc-json-escaped-empty",
                    name="Bash",
                    arguments='{"api_key": "", "token": null}',
                ),
            ),
        )
        session.add_tool_message(
            "tc-json-opaque",
            'Read {"api_key": "result-json-secret-456", "ok": true}',
        )
        session.add_tool_message("tc-json-escaped-empty", "ok")

        raw = format_transcript_json(session, _sample_config())
        for leaked in (
            "my-opaque-secret-123",
            "my real password",
            "opaque-tok-999",
            "unicode-escaped-secret",
            "result-json-secret-456",
        ):
            assert leaked not in raw, f"Opaque JSON secret leaked: {leaked}"
        data = json.loads(raw)
        tc = data["messages"][0]["tool_calls"][0]
        assert tc["parsed_arguments"]["api_key"] == "[REDACTED]"
        assert tc["parsed_arguments"]["nested"]["password"] == "[REDACTED]"
        assert tc["parsed_arguments"]["nested"]["token"] == "[REDACTED]"
        assert tc["parsed_arguments"]["max_tokens"] == 256
        assert tc["parsed_arguments"]["note"] == "keep this"
        assert tc["result"] == 'Read {"api_key": "[REDACTED]", "ok": true}'

    def test_mixed_api_cli_and_unpriced_usage_export(self, tmp_path: Path) -> None:
        base = _sample_config()
        agy_profile = ProviderProfile(
            name="agy",
            transport="agy_acp",
            requires_api_key=False,
            default_model="default",
        )
        mixed_cfg = replace(
            base,
            provider="agy",
            model="default",
            base_url="",
            requires_api_key=False,
            providers={**base.providers, "agy": agy_profile},
        )
        session = Session(id="s-mixed-cost", workspace_root=tmp_path)
        session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=50, cached_tokens=0, estimated_cost=0.0025),
            model_key="openai:gpt-4o",
        )
        session.record_usage(
            TokenUsage(input_tokens=200, output_tokens=80, cached_tokens=0, estimated_cost=None),
            model_key="openai:unpriced-x",
        )
        session.record_usage(
            TokenUsage(input_tokens=300, output_tokens=90, cached_tokens=0, estimated_cost=None),
            model_key="agy:default",
        )

        data = json.loads(format_transcript_json(session, mixed_cfg))
        assert data["usage"]["billing_mode"] == "mixed"
        assert data["usage"]["cost_status"] == "partial"
        assert data["usage"]["estimated_cost_usd"] == pytest.approx(0.0025)
        assert data["usage"]["per_model"]["openai/gpt-4o"]["billing_mode"] == "api"
        assert data["usage"]["per_model"]["openai/gpt-4o"]["estimated_cost_usd"] == pytest.approx(
            0.0025
        )
        assert data["usage"]["per_model"]["openai/unpriced-x"]["billing_mode"] == "api"
        assert data["usage"]["per_model"]["openai/unpriced-x"]["estimated_cost_usd"] is None
        assert data["usage"]["per_model"]["agy/default"]["billing_mode"] == "subscription"
        assert data["usage"]["per_model"]["agy/default"]["estimated_cost_usd"] is None

        md = format_transcript_markdown(session, mixed_cfg)
        assert "partial ($0.002500 + CLI-managed & unpriced models)" in md
        assert "`openai/gpt-4o` (1 turn): input=100, output=50, cached=0, cost=$0.002500" in md
        assert "`openai/unpriced-x` (1 turn): input=200, output=80, cached=0, cost=unpriced" in md
        assert (
            "`agy/default` (1 turn): input=300, output=90, cached=0, "
            "cost=subscription (CLI-managed; USD cost N/A)" in md
        )

        api_active_cfg = replace(
            mixed_cfg, provider="openai", model="gpt-4o", base_url=base.base_url
        )
        api_active_md = format_transcript_markdown(session, api_active_cfg)
        assert "partial ($0.002500 + CLI-managed & unpriced models)" in api_active_md
        assert "`agy/default`" in api_active_md
        assert "cost=subscription (CLI-managed; USD cost N/A)" in api_active_md

        api_only_session = Session(id="s-api-partial", workspace_root=tmp_path)
        api_only_session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=50, cached_tokens=0, estimated_cost=0.0025),
            model_key="openai:gpt-4o",
        )
        api_only_session.record_usage(
            TokenUsage(input_tokens=200, output_tokens=80, cached_tokens=0, estimated_cost=None),
            model_key="openai:unpriced-x",
        )
        api_only_data = json.loads(format_transcript_json(api_only_session, api_active_cfg))
        assert api_only_data["usage"]["billing_mode"] == "api"
        assert api_only_data["usage"]["cost_status"] == "partial"
        assert api_only_data["usage"]["estimated_cost_usd"] == pytest.approx(0.0025)
        api_only_md = format_transcript_markdown(api_only_session, api_active_cfg)
        assert "partial ($0.002500 + unpriced models)" in api_only_md

    def test_tool_messages_before_assistant_not_duplicated_as_orphans(self, tmp_path: Path) -> None:
        session = Session(id="s-acp-order", workspace_root=tmp_path)
        session.add_user_message("Inspect the repo")
        # Mirrors agy_acp ordering where tool results are appended before the assistant message.
        session.add_tool_message("call-1", "unique-tool-output-1")
        session.add_tool_message("call-orphan", "orphan-tool-output")
        session.add_assistant_message(
            "Here is the summary.",
            tool_calls=(ToolCallRecord(id="call-1", name="Read", arguments='{"file_path": "a"}'),),
        )

        data = json.loads(format_transcript_json(session, _sample_config(cli_backend=True)))
        assert [msg["role"] for msg in data["messages"]] == ["user", "tool", "assistant"]
        assert data["messages"][1]["tool_call_id"] == "call-orphan"
        assert data["messages"][2]["content"] == "Here is the summary."
        assert data["messages"][2]["tool_calls"][0]["result"] == "unique-tool-output-1"

        md = format_transcript_markdown(session, _sample_config(cli_backend=True))
        assert md.count("unique-tool-output-1") == 1
        assert "## Tool Result (`call-1`)" not in md
        assert "## Tool Result (`call-orphan`)" in md
        assert md.index("## Assistant") < md.index("unique-tool-output-1")


class TestExportTuiPilot:
    def test_export_in_autocomplete_and_help(self, tmp_path: Path) -> None:
        assert "export" in [cmd.name for cmd in BUILTIN_SLASH_COMMANDS]

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                prompt_input.insert("/ex")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["exit", "export"]

                prompt_input.clear()
                prompt_input.insert("/help")
                await pilot.press("enter")
                await pilot.pause()
                dialog = app.query_one("#help-dialog", HelpDialog)
                rendered = str(dialog.query_one("#info-dialog-body", Static).render())
                assert "/export" in rendered

        asyncio.run(_run())

    def test_export_md_json_overwrite_and_invalid_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-live-secret-1234")
        client = FakeStreamClient([])

        async def _run() -> None:
            harness = Harness(
                config=make_config(),
                workspace_root=tmp_path,
                registry=ToolRegistry(),
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                client=client,
            )
            app = HarnessTuiApp(harness, include_user_global=False)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.session is not None
                session_id = app.session.id
                app.session.add_user_message("My key is or-live-secret-1234")
                app.session.add_assistant_message("Got Bearer abcdef123456")
                await app._event_controller.handle_event(
                    TurnError(turn=1, message="Oops or-live-secret-1234", cause="APIError")
                )
                initial_count = len(app.session.messages)
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/export"))
                notice = await _wait_for_notice(app)
                assert notice.has_class("notice-info")
                md_path = tmp_path / f"{session_id}.md"
                assert md_path.exists()
                md_text = md_path.read_text(encoding="utf-8")
                assert "or-live-secret-1234" not in md_text
                assert "abcdef123456" not in md_text
                assert "[REDACTED]" in md_text
                assert "## Errors" in md_text

                composer.post_message(PromptComposer.Submitted("/export"))
                overwrite_notice = await _wait_for_notice(app)
                assert "Refusing to overwrite" in str(overwrite_notice.render())
                assert overwrite_notice.has_class("notice-error")

                out_json = tmp_path / "exports" / "chat.json"
                composer.post_message(PromptComposer.Submitted(f"/export json {out_json}"))
                await asyncio.sleep(0.1)
                notices = list(app.query(TranscriptNotice))
                assert notices[-1].has_class("notice-info")
                assert out_json.exists()
                payload = json.loads(out_json.read_text(encoding="utf-8"))
                assert payload["session"]["id"] == session_id
                assert "or-live-secret-1234" not in out_json.read_text(encoding="utf-8")

                composer.post_message(PromptComposer.Submitted("/export yaml"))
                await asyncio.sleep(0.1)
                err_notice = list(app.query(TranscriptNotice))[-1]
                assert err_notice.has_class("notice-error")
                assert "Unsupported export format" in str(err_notice.render())

                assert len(app.session.messages) == initial_count
                assert client.requests == []

        asyncio.run(_run())

    def test_export_while_busy_warns_and_restores_draft(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient([[make_chunk(content="done", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("hello"))
                await pilot.pause()
                assert composer.is_busy

                composer.post_message(PromptComposer.Submitted("/export json out.json"))
                await pilot.pause()
                notices = list(app.query(TranscriptNotice))
                assert notices
                assert "before running /export" in str(notices[-1].render())
                assert app.query_one("#prompt-input", PromptInput).text == "/export json out.json"
                assert not (tmp_path / "out.json").exists()
                app.action_cancel_active()
                gate.set()
                await pilot.pause()

        asyncio.run(_run())
