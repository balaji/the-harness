from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from the_harness.lsp import (
    LSPCapabilityError,
    LSPManager,
    LSPServerSpec,
    LSPUnavailableError,
    StdioLSPClient,
    build_server_specs,
    resolve_command,
)

FAKE_SERVER = Path(__file__).resolve().parent / "fake_lsp_server.py"


class _FakeClient:
    def __init__(
        self,
        *,
        alive: bool = True,
        fail_request: Exception | None = None,
        capabilities: dict[str, Any] | None = None,
    ) -> None:
        self.alive = alive
        self.fail_request = fail_request
        self.capabilities = capabilities or {}
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.notifications: list[tuple[str, dict[str, Any]]] = []
        self.queued: list[dict[str, Any]] = []
        self.closed = False

    @property
    def is_alive(self) -> bool:
        return self.alive and not self.closed

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        self.requests.append((method, params))
        if self.fail_request is not None:
            raise self.fail_request
        return {"ok": True}

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.notifications.append((method, params))

    def drain_notifications(self) -> list[dict[str, Any]]:
        out = list(self.queued)
        self.queued.clear()
        return out

    def wait_for_notifications(self, timeout: float) -> bool:
        return bool(self.queued)

    def close(self) -> None:
        self.closed = True


class TestServerSpecsAndResolution:
    def test_build_server_specs_override_and_custom(self) -> None:
        specs = build_server_specs(
            {
                "python": {"command": ["custom-pyright", "--stdio"], "enabled": True},
                "zig": {
                    "command": ["zls"],
                    "extensions": [".zig"],
                    "language_id": "zig",
                },
            }
        )
        assert specs["python"].commands == (("custom-pyright", "--stdio"),)
        assert specs["zig"].extension_to_language == {".zig": "zig"}
        assert specs["rust"].enabled is True

    def test_build_server_specs_rejects_incomplete_custom_server(self) -> None:
        with pytest.raises(ValueError, match="requires a 'command'"):
            build_server_specs({"custom": {"extensions": [".xyz"]}})
        with pytest.raises(ValueError, match="requires 'extension_to_language'"):
            build_server_specs({"custom": {"command": ["my-lsp"]}})

    def test_resolve_command_falls_back(self) -> None:
        with patch("the_harness.lsp.servers.shutil.which") as mock_which:
            mock_which.side_effect = lambda name: "/usr/bin/pylsp" if name == "pylsp" else None
            resolved = resolve_command(
                (
                    ("basedpyright-langserver", "--stdio"),
                    ("pyright-langserver", "--stdio"),
                    ("pylsp",),
                )
            )
        assert resolved == ("/usr/bin/pylsp",)


class TestLSPManager:
    def test_lazy_spawn_shared_server_and_multi_language_isolation(self, tmp_path: Path) -> None:
        created: list[tuple[str, _FakeClient]] = []

        def factory(spec: LSPServerSpec, _ws: Path, _timeout: float) -> _FakeClient:
            client = _FakeClient()
            created.append((spec.name, client))
            return client

        manager = LSPManager(tmp_path, client_factory=factory)
        ts_file = tmp_path / "a.ts"
        tsx_file = tmp_path / "b.tsx"
        rs_file = tmp_path / "c.rs"
        for f in (ts_file, tsx_file, rs_file):
            f.write_text("x\n", encoding="utf-8")

        assert created == []
        manager.request(ts_file, "textDocument/hover", {})
        manager.request(tsx_file, "textDocument/hover", {})
        assert [name for name, _ in created] == ["typescript"]
        assert [n[1]["textDocument"]["languageId"] for n in created[0][1].notifications] == [
            "typescript",
            "typescriptreact",
        ]

        manager.request(rs_file, "textDocument/hover", {})
        assert [name for name, _ in created] == ["typescript", "rust"]
        manager.close()
        assert all(client.closed for _, client in created)

    def test_missing_binary_disables_gracefully_without_retrying(self, tmp_path: Path) -> None:
        py_file = tmp_path / "a.py"
        py_file.write_text("x = 1\n", encoding="utf-8")
        manager = LSPManager(tmp_path)
        with patch("the_harness.lsp.manager.resolve_command", return_value=None) as mock_resolve:
            with pytest.raises(LSPUnavailableError, match="unavailable"):
                manager.request(py_file, "textDocument/hover", {})
            with pytest.raises(LSPUnavailableError, match="unavailable"):
                manager.request(py_file, "textDocument/hover", {})
            assert mock_resolve.call_count == 1

    def test_unsupported_extension_raises_unavailable(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hi\n", encoding="utf-8")
        manager = LSPManager(tmp_path)
        with pytest.raises(LSPUnavailableError, match="No LSP server configured"):
            manager.request(txt_file, "textDocument/hover", {})

    def test_crash_restarts_once_then_stops(self, tmp_path: Path) -> None:
        clients: list[_FakeClient] = []

        def factory(_spec: LSPServerSpec, _ws: Path, _timeout: float) -> _FakeClient:
            c = _FakeClient()
            clients.append(c)
            return c

        py_file = tmp_path / "a.py"
        py_file.write_text("x = 1\n", encoding="utf-8")
        manager = LSPManager(tmp_path, client_factory=factory)

        manager.request(py_file, "textDocument/hover", {})
        assert len(clients) == 1
        clients[0].alive = False
        manager.request(py_file, "textDocument/hover", {})
        assert len(clients) == 2
        clients[1].alive = False
        with pytest.raises(LSPUnavailableError):
            manager.request(py_file, "textDocument/hover", {})
        assert len(clients) == 2

    def test_required_provider_raises_clear_capability_error(self, tmp_path: Path) -> None:
        client = _FakeClient(capabilities={"hoverProvider": True})
        manager = LSPManager(tmp_path, client_factory=lambda *_: client)
        py_file = tmp_path / "a.py"
        py_file.write_text("x = 1\n", encoding="utf-8")

        with pytest.raises(LSPCapabilityError, match="implementationProvider"):
            manager.request(
                py_file,
                "textDocument/implementation",
                {},
                required_provider="implementationProvider",
            )
        manager.request(py_file, "textDocument/hover", {}, required_provider="hoverProvider")

    def test_required_provider_accepts_empty_option_object(self, tmp_path: Path) -> None:
        client = _FakeClient(capabilities={"implementationProvider": {}, "hoverProvider": False})
        manager = LSPManager(tmp_path, client_factory=lambda *_: client)
        py_file = tmp_path / "a.py"
        py_file.write_text("x = 1\n", encoding="utf-8")

        manager.request(
            py_file,
            "textDocument/implementation",
            {},
            required_provider="implementationProvider",
        )
        with pytest.raises(LSPCapabilityError, match="hoverProvider"):
            manager.request(py_file, "textDocument/hover", {}, required_provider="hoverProvider")

    def test_workspace_request_routes_by_file_hint_and_fans_out(self, tmp_path: Path) -> None:
        clients: dict[str, _FakeClient] = {}

        def factory(spec: LSPServerSpec, _ws: Path, _timeout: float) -> _FakeClient:
            client = _FakeClient(capabilities={"workspaceSymbolProvider": True})
            clients[spec.name] = client
            return client

        py_spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        rs_spec = LSPServerSpec(
            name="rust", commands=(("fake",),), extension_to_language={".rs": "rust"}
        )
        manager = LSPManager(
            tmp_path, servers={"python": py_spec, "rust": rs_spec}, client_factory=factory
        )
        py_file = tmp_path / "a.py"
        rs_file = tmp_path / "b.rs"
        py_file.write_text("x = 1\n", encoding="utf-8")
        rs_file.write_text("fn main() {}\n", encoding="utf-8")

        routed = manager.workspace_request(
            "workspace/symbol",
            {"query": "x"},
            file_path=py_file,
            required_provider="workspaceSymbolProvider",
        )
        assert list(routed) == ["python"]
        assert list(clients) == ["python"]

        fanned = manager.workspace_request(
            "workspace/symbol",
            {"query": "x"},
            required_provider="workspaceSymbolProvider",
        )
        assert set(fanned) == {"python", "rust"}
        assert [method for method, _ in clients["rust"].requests] == ["workspace/symbol"]
        manager.close()

    def test_workspace_request_skips_unsupported_and_errors_when_none_supported(
        self, tmp_path: Path
    ) -> None:
        client = _FakeClient(capabilities={"hoverProvider": True})
        py_spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        manager = LSPManager(
            tmp_path, servers={"python": py_spec}, client_factory=lambda *_: client
        )
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

        with pytest.raises(LSPCapabilityError, match="workspaceSymbolProvider"):
            manager.workspace_request(
                "workspace/symbol", {"query": "x"}, required_provider="workspaceSymbolProvider"
            )

        no_match = LSPManager(
            tmp_path,
            servers={
                "rust": LSPServerSpec(
                    name="rust", commands=(("fake",),), extension_to_language={".rs": "rust"}
                )
            },
            client_factory=lambda *_: _FakeClient(),
        )
        with pytest.raises(LSPUnavailableError, match="No enabled LSP server matches"):
            no_match.workspace_request("workspace/symbol", {"query": "x"})

    def test_external_disk_edit_triggers_did_change_and_did_save(self, tmp_path: Path) -> None:
        client = _FakeClient()
        manager = LSPManager(tmp_path, client_factory=lambda *_: client)
        py_file = tmp_path / "a.py"
        py_file.write_text("x = 1\n", encoding="utf-8")

        manager.notify_document_change(py_file)
        assert [m for m, _ in client.notifications] == ["textDocument/didOpen"]
        # Unchanged content does not emit didChange.
        manager.notify_document_change(py_file)
        assert [m for m, _ in client.notifications] == ["textDocument/didOpen"]
        py_file.write_text("x = 2\n", encoding="utf-8")
        manager.notify_document_change(py_file)
        assert [m for m, _ in client.notifications] == [
            "textDocument/didOpen",
            "textDocument/didChange",
            "textDocument/didSave",
        ]
        assert manager.opened[py_file.resolve().as_uri()] == 2

    def test_waits_for_delayed_diagnostics_from_real_stdio_server(self, tmp_path: Path) -> None:
        spec = LSPServerSpec(
            name="python",
            commands=((sys.executable, str(FAKE_SERVER), "--diag-delay", "0.15"),),
            extension_to_language={".py": "python"},
        )
        manager = LSPManager(
            tmp_path,
            servers={"python": spec},
            diagnostics_wait_seconds=2.0,
            client_factory=lambda s, ws, timeout: StdioLSPClient(
                s.commands[0], ws, name=s.name, request_timeout=timeout
            ),
        )
        try:
            py_file = tmp_path / "bug.py"
            py_file.write_text("BUG = True\n", encoding="utf-8")
            manager.notify_document_change(py_file)
            diags = manager.drain_diagnostics()
            assert py_file.resolve().as_uri() in diags
            assert diags[py_file.resolve().as_uri()][0]["message"] == "Found BUG token"
        finally:
            manager.close()
