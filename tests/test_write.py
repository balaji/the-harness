import asyncio
import stat
from pathlib import Path
from typing import Any
from unittest.mock import patch

from the_harness.lsp import LSPManager, LSPServerSpec
from the_harness.tools.lsp import LSPTool
from the_harness.tools.protocol import ToolContext
from the_harness.tools.read import ReadTool
from the_harness.tools.write import WriteTool


class _FakeLSPClient:
    def __init__(self) -> None:
        self.notifications_sent: list[tuple[str, dict[str, Any]]] = []

    @property
    def is_alive(self) -> bool:
        return True

    def request(self, method: str, params: dict[str, Any], *, timeout: float | None = None) -> Any:
        return None

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.notifications_sent.append((method, params))

    def drain_notifications(self) -> list[dict[str, Any]]:
        return []

    def wait_for_notifications(self, timeout: float) -> bool:
        return False

    def close(self) -> None:
        pass


class TestWriteTool:
    def test_create_new_file_and_record_snapshot(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        result = _exec(
            WriteTool(),
            {"file_path": "nested/new.txt", "content": "alpha\nbeta\n"},
            ctx,
        )
        target = tmp_path / "nested" / "new.txt"
        assert result == "Created nested/new.txt (11 characters, 2 lines)"
        assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"
        assert target.resolve() in ctx.file_snapshots

        update = _exec(
            WriteTool(),
            {"file_path": "nested/new.txt", "content": "alpha\ngamma\n"},
            ctx,
        )
        assert update.startswith("Updated nested/new.txt\n")
        assert "-beta\n" in update
        assert "+gamma" in update

    def test_rejects_overwriting_unread_existing_file(self, tmp_path: Path) -> None:
        target = tmp_path / "existing.txt"
        target.write_text("original\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        result = _exec(WriteTool(), {"file_path": "existing.txt", "content": "clobber\n"}, ctx)

        assert result.startswith("Error:")
        assert "has not been read" in result
        assert target.read_text(encoding="utf-8") == "original\n"

    def test_stale_read_guard_detects_size_and_same_size_changes(self, tmp_path: Path) -> None:
        target = tmp_path / "config.ini"
        target.write_text("mode=dev\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        _exec(ReadTool(), {"file_path": "config.ini"}, ctx)
        target.write_text("mode=staging\n", encoding="utf-8")

        stale_size = _exec(WriteTool(), {"file_path": "config.ini", "content": "mode=prod\n"}, ctx)
        assert stale_size.startswith("Error:")
        assert "modified on disk" in stale_size
        assert target.read_text(encoding="utf-8") == "mode=staging\n"

        _exec(ReadTool(), {"file_path": "config.ini"}, ctx)
        target.write_text("mode=qa_test\n", encoding="utf-8")

        stale_same_size = _exec(
            WriteTool(), {"file_path": "config.ini", "content": "mode=prod_x\n"}, ctx
        )
        assert stale_same_size.startswith("Error:")
        assert "modified on disk" in stale_same_size
        assert target.read_text(encoding="utf-8") == "mode=qa_test\n"

        _exec(ReadTool(), {"file_path": "config.ini"}, ctx)
        ok = _exec(WriteTool(), {"file_path": "config.ini", "content": "mode=prod\n"}, ctx)
        assert ok.startswith("Updated config.ini\n")
        assert "--- a/config.ini" in ok
        assert "+++ b/config.ini" in ok
        assert "@@" in ok
        assert "-mode=qa_test" in ok
        assert "+mode=prod" in ok
        assert target.read_text(encoding="utf-8") == "mode=prod\n"

    def test_identical_content_and_no_trailing_newline_diff(self, tmp_path: Path) -> None:
        target = tmp_path / "notes.txt"
        target.write_bytes(b"hello")
        ctx = ToolContext(workspace_root=tmp_path)
        _exec(ReadTool(), {"file_path": "notes.txt"}, ctx)

        same = _exec(WriteTool(), {"file_path": "notes.txt", "content": "hello"}, ctx)
        assert same == "Updated notes.txt (no changes)"

        changed = _exec(WriteTool(), {"file_path": "notes.txt", "content": "world"}, ctx)
        assert "-hello\n\\ No newline at end of file\n+world\n\\ No newline at end of file" in (
            changed
        )

    def test_preserves_permissions_and_cleans_temp_file_on_error(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        for name, expected_mode in (("run.sh", 0o755), ("secret.env", 0o600)):
            target = tmp_path / name
            target.write_text("v=1\n", encoding="utf-8")
            target.chmod(expected_mode)
            _exec(ReadTool(), {"file_path": name}, ctx)

            res = _exec(WriteTool(), {"file_path": name, "content": "v=2\n"}, ctx)
            assert res.startswith(f"Updated {name}\n")
            assert stat.S_IMODE(target.stat().st_mode) == expected_mode
            assert list(tmp_path.glob(f".{name}.*.tmp")) == []

        failing = tmp_path / "fail.txt"
        failing.write_text("old\n", encoding="utf-8")
        _exec(ReadTool(), {"file_path": "fail.txt"}, ctx)
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            err = _exec(WriteTool(), {"file_path": "fail.txt", "content": "new\n"}, ctx)
        assert err.startswith("Error: failed writing file fail.txt:")
        assert failing.read_text(encoding="utf-8") == "old\n"
        assert list(tmp_path.glob(".fail.txt.*.tmp")) == []

    def test_rejects_directory_path(self, tmp_path: Path) -> None:
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        ctx = ToolContext(workspace_root=tmp_path)

        err = _exec(WriteTool(), {"file_path": "subdir", "content": "nope"}, ctx)
        assert err == "Error: path is a directory, not a file: subdir"

    def test_lsp_notified_only_on_success(self, tmp_path: Path) -> None:
        client = _FakeLSPClient()
        spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        manager = LSPManager(tmp_path, servers={"python": spec}, client_factory=lambda *_: client)
        lsp_tool = LSPTool(manager, workspace_root=tmp_path)
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)

        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")

        unread_err = _exec(WriteTool(), {"file_path": "mod.py", "content": "x = 2\n"}, ctx)
        assert unread_err.startswith("Error:")
        assert client.notifications_sent == []

        _exec(ReadTool(), {"file_path": "mod.py"}, ctx)
        target.write_text("x = 9\n", encoding="utf-8")
        stale_err = _exec(WriteTool(), {"file_path": "mod.py", "content": "x = 2\n"}, ctx)
        assert stale_err.startswith("Error:")
        assert client.notifications_sent == []

        created = _exec(WriteTool(), {"file_path": "fresh.py", "content": "a = 1\n"}, ctx)
        assert created == "Created fresh.py (6 characters, 1 line)"
        updated = _exec(WriteTool(), {"file_path": "fresh.py", "content": "a = 2\n"}, ctx)
        assert updated.startswith("Updated fresh.py\n")

        assert [method for method, _ in client.notifications_sent] == [
            "textDocument/didOpen",
            "textDocument/didChange",
            "textDocument/didSave",
        ]
        assert client.notifications_sent[0][1]["textDocument"]["text"] == "a = 1\n"
        assert client.notifications_sent[1][1]["contentChanges"] == [{"text": "a = 2\n"}]


def _exec(tool: ReadTool | WriteTool, args: dict[str, Any], ctx: ToolContext) -> str:
    return asyncio.run(tool.execute(args, ctx))
