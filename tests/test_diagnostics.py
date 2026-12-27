import argparse
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.tools.lsp import LSPTool

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class FakeLSPClient:
    """In-memory fake LSP client returning queued notification batches."""

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.calls: list[tuple[int, int]] = []
        self.notifications_sent: list[tuple[str, dict]] = []
        self.extension_to_language = {".py": "python"}

    def notifications(self, after: int = 0, timeout_ms: int = 0) -> dict:
        self.calls.append((after, timeout_ms))
        if self._responses:
            return self._responses.pop(0)
        return {"cursor": after, "notifications": []}

    def notify(self, method: str, params: dict) -> None:
        self.notifications_sent.append((method, params))


def _publish(uri: str, diagnostics: list[dict], version: int | None = None) -> dict:
    params: dict = {"uri": uri, "diagnostics": diagnostics}
    if version is not None:
        params["version"] = version
    return {"method": "textDocument/publishDiagnostics", "params": params}


def _diag(line: int, character: int, message: str, severity: int = 1) -> dict:
    return {
        "range": {
            "start": {"line": line, "character": character},
            "end": {"line": line, "character": character + 5},
        },
        "severity": severity,
        "message": message,
    }


class TestPollDiagnostics:
    def test_cursor_advances_and_ignores_other_methods(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "checkout.py"
        client = FakeLSPClient(
            [
                {
                    "cursor": 4,
                    "notifications": [
                        {"method": "window/logMessage", "params": {"message": "ignored"}},
                        _publish(
                            target.as_uri(),
                            [_diag(4, 11, "Type Price is not assignable to return type int")],
                            version=1,
                        ),
                    ],
                },
                {"cursor": 4, "notifications": []},
            ]
        )
        tool = LSPTool(client)
        tool.opened[target.as_uri()] = 1

        first = tool.poll_diagnostics()
        second = tool.poll_diagnostics()

        assert first == (
            "<new-diagnostics>The following new diagnostic issues were detected:\n\n"
            "checkout.py:\n"
            "  [Line 5:12] Type Price is not assignable to return type int</new-diagnostics>"
        )
        assert second == ""
        assert client.calls == [(0, 0), (4, 0)]

    def test_version_filtering_and_missing_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        opened_file = tmp_path / "a.py"
        no_version_file = tmp_path / "b.py"
        unopened_file = tmp_path / "c.py"
        client = FakeLSPClient(
            [
                {
                    "cursor": 3,
                    "notifications": [
                        _publish(opened_file.as_uri(), [_diag(0, 0, "stale error")], version=1),
                        _publish(no_version_file.as_uri(), [_diag(1, 2, "unversioned error")]),
                        _publish(
                            unopened_file.as_uri(), [_diag(2, 3, "other file error")], version=5
                        ),
                    ],
                }
            ]
        )
        tool = LSPTool(client)
        tool.opened[opened_file.as_uri()] = 2

        result = tool.poll_diagnostics()

        assert "stale error" not in result
        assert "b.py:\n  [Line 2:3] unversioned error" in result
        assert "c.py:\n  [Line 3:4] other file error" in result

    def test_latest_report_for_same_uri_wins_including_clear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "app.py"
        client = FakeLSPClient(
            [
                {
                    "cursor": 2,
                    "notifications": [
                        _publish(target.as_uri(), [_diag(0, 0, "old error")]),
                        _publish(target.as_uri(), []),
                    ],
                }
            ]
        )
        tool = LSPTool(client)

        assert tool.poll_diagnostics() == ""

    def test_none_client_returns_empty(self) -> None:
        tool = LSPTool(None)
        assert tool.poll_diagnostics() == ""

    def test_notify_document_change_opens_closed_file_and_skips_unknown_ext(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        py_file = tmp_path / "reports.py"
        py_file.write_text("x = 1\n", encoding="utf-8")
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hello\n", encoding="utf-8")

        client = FakeLSPClient([])
        tool = LSPTool(client)

        tool.notify_document_change(str(py_file))
        tool.notify_document_change(str(txt_file))
        py_file.write_text("x = 2\n", encoding="utf-8")
        tool.notify_document_change(str(py_file))

        assert [m for m, _ in client.notifications_sent] == [
            "textDocument/didOpen",
            "textDocument/didChange",
        ]
        assert client.notifications_sent[0][1]["textDocument"]["version"] == 1
        assert client.notifications_sent[0][1]["textDocument"]["text"] == "x = 1\n"
        assert client.notifications_sent[1][1]["textDocument"]["version"] == 2
        assert client.notifications_sent[1][1]["contentChanges"] == [{"text": "x = 2\n"}]


class TestDiagnosticsInAgentLoop:
    def test_defers_until_tool_result_and_keeps_write_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        written_file = tmp_path / "checkout.py"
        other_file = tmp_path / "pricing.py"

        fake_client = FakeLSPClient(
            [
                {
                    "cursor": 1,
                    "notifications": [
                        _publish(
                            other_file.as_uri(),
                            [_diag(4, 11, "Type Price is not assignable to return type int")],
                            version=1,
                        )
                    ],
                }
            ]
        )
        fake_lsp = LSPTool(fake_client)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        config = load_config(env={"OPENROUTER_API_KEY": "test-key"})

        def _tool_stream(call_id: str, name: str, arguments: str):
            async def _gen():
                tc = SimpleNamespace(
                    index=0,
                    id=call_id,
                    type="function",
                    function=SimpleNamespace(name=name, arguments=arguments),
                    model_extra=None,
                )
                delta = SimpleNamespace(
                    content=None, tool_calls=[tc], refusal=None, model_extra=None
                )
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")],
                    usage=None,
                )

            return _gen()

        def _text_stream(text: str):
            async def _gen():
                delta = SimpleNamespace(
                    content=text, tool_calls=None, refusal=None, model_extra=None
                )
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                    usage=None,
                )

            return _gen()

        responses = [
            _tool_stream(
                "call_write",
                "Write",
                f'{{"file_path": "{written_file}", "content": "x = 1"}}',
            ),
            _tool_stream("call_read", "Read", f'{{"file_path": "{written_file}"}}'),
            _text_stream("fixed"),
        ]

        captured_messages: list[list[dict]] = []

        async def fake_create(*, model, messages, tools, **_kwargs):
            captured_messages.append([dict(m) for m in messages])
            return responses.pop(0)

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(side_effect=fake_create)
            result = app.the_loop(
                argparse.Namespace(p="fix it", permission_mode="auto_edit"),
                config=config,
                lsp_tool_override=fake_lsp,
            )

        assert result == "fixed"
        # Turn 1 had no tool message, so diagnostics must not have been polled yet.
        assert len(fake_client.calls) == 2
        assert fake_client.calls == [(0, 0), (1, 0)]

        # Turn 2 sees Write's original success message plus the diagnostics for pricing.py.
        turn2_tool_msg = captured_messages[1][-1]["content"]
        assert "Created checkout.py (5 characters, 1 line)" in turn2_tool_msg
        assert (
            "<new-diagnostics>The following new diagnostic issues were detected:\n\n"
            "pricing.py:\n"
            "  [Line 5:12] Type Price is not assignable to return type int</new-diagnostics>"
        ) in turn2_tool_msg

        # Turn 3 has no new diagnostics, so Read's tool result is untouched.
        turn3_tool_msg = captured_messages[2][-1]["content"]
        assert turn3_tool_msg == "1\tx = 1"
