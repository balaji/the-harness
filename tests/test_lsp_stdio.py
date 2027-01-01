from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from the_harness.lsp import (
    LSPError,
    LSPServerCrashError,
    LSPTimeoutError,
    StdioLSPClient,
    encode_lsp_message,
    read_lsp_message,
)
from the_harness.lsp._process import build_initialize_params

FAKE_SERVER = Path(__file__).resolve().parent / "fake_lsp_server.py"


class _ChunkedStream:
    def __init__(self, data: bytes, chunk_size: int = 3) -> None:
        self._data = data
        self._pos = 0
        self._chunk_size = chunk_size

    def readline(self) -> bytes:
        idx = self._data.find(b"\n", self._pos)
        if idx == -1:
            out = self._data[self._pos :]
            self._pos = len(self._data)
            return out
        out = self._data[self._pos : idx + 1]
        self._pos = idx + 1
        return out

    def read(self, size: int) -> bytes:
        take = min(size, self._chunk_size, len(self._data) - self._pos)
        out = self._data[self._pos : self._pos + take]
        self._pos += take
        return out


class TestFraming:
    def test_round_trip_utf8_multibyte(self) -> None:
        payload = {"jsonrpc": "2.0", "method": "test", "params": {"text": "héllo 🚀"}}
        encoded = encode_lsp_message(payload)
        stream = _ChunkedStream(encoded, chunk_size=2)
        assert read_lsp_message(stream) == payload  # type: ignore[arg-type]

    def test_clean_eof_returns_none(self) -> None:
        assert read_lsp_message(io.BytesIO(b"")) is None

    def test_missing_content_length_raises(self) -> None:
        with pytest.raises(LSPError, match="Missing Content-Length"):
            read_lsp_message(io.BytesIO(b"Content-Type: application/json\r\n\r\n{}"))

    def test_truncated_body_raises(self) -> None:
        with pytest.raises(LSPError, match="Unexpected EOF"):
            read_lsp_message(io.BytesIO(b"Content-Length: 20\r\n\r\n{}"))

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(LSPError, match="Invalid JSON"):
            read_lsp_message(io.BytesIO(b"Content-Length: 3\r\n\r\nabc"))

    def test_case_insensitive_header_and_lf_only(self) -> None:
        decoded = read_lsp_message(io.BytesIO(b'content-length: 8\n\n{"ok":1}'))
        assert decoded == {"ok": 1}


class TestInitializeParams:
    def test_advertises_advanced_client_capabilities(self, tmp_path: Path) -> None:
        params = build_initialize_params(tmp_path, {})
        capabilities = params["capabilities"]
        assert capabilities["workspace"]["symbol"]["symbolKind"]["valueSet"]
        text_doc = capabilities["textDocument"]
        assert text_doc["implementation"]["linkSupport"] is True
        assert text_doc["typeDefinition"]["linkSupport"] is True
        assert "callHierarchy" in text_doc


class TestStdioLSPClient:
    def test_lifecycle_server_requests_and_clean_shutdown(self, tmp_path: Path) -> None:
        client = StdioLSPClient(
            (sys.executable, str(FAKE_SERVER), "--server-requests", "--stderr-noise"),
            tmp_path,
            name="fake",
            request_timeout=5.0,
        )
        try:
            assert client.is_alive
            assert client.capabilities["implementationProvider"] is True
            assert client.capabilities["callHierarchyProvider"] is True
            target = tmp_path / "mod.py"
            target.write_text("def foo():\n    pass\n", encoding="utf-8")
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": target.as_uri(),
                        "languageId": "python",
                        "version": 1,
                        "text": "def foo():\n    pass\n",
                    }
                },
            )
            result = client.request(
                "textDocument/definition",
                {
                    "textDocument": {"uri": target.as_uri()},
                    "position": {"line": 0, "character": 4},
                },
            )
            assert result["uri"] == target.as_uri()
            proc = client._proc
        finally:
            client.close()
        assert not client.is_alive
        assert proc.poll() is not None
        # Calling close again is idempotent.
        client.close()

    def test_request_timeout_raises(self, tmp_path: Path) -> None:
        client = StdioLSPClient(
            (sys.executable, str(FAKE_SERVER), "--sleep-seconds", "5.0"),
            tmp_path,
            name="slow",
            request_timeout=5.0,
        )
        try:
            with pytest.raises(LSPTimeoutError, match="timed out"):
                client.request("textDocument/definition", {}, timeout=0.15)
        finally:
            client.close()

    def test_crash_wakes_pending_request(self, tmp_path: Path) -> None:
        client = StdioLSPClient(
            (sys.executable, str(FAKE_SERVER), "--crash-on-request"),
            tmp_path,
            name="crashy",
            request_timeout=5.0,
        )
        try:
            with pytest.raises(LSPServerCrashError):
                client.request(
                    "textDocument/definition",
                    {
                        "textDocument": {"uri": (tmp_path / "a.py").as_uri()},
                        "position": {"line": 0, "character": 0},
                    },
                )
        finally:
            client.close()
        assert not client.is_alive
