import asyncio
import stat
from pathlib import Path
from typing import Any
from unittest.mock import patch

from the_harness.lsp import LSPManager, LSPServerSpec
from the_harness.tools.edit import EditTool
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


class TestEditTool:
    def test_unique_match_relative_path_returns_diff(self, tmp_path: Path) -> None:
        target = tmp_path / "app.py"
        target.write_text('greeting = "hello"\nname = "world"\n', encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        result = asyncio.run(
            EditTool().execute(
                {"file_path": "app.py", "old_string": '"hello"', "new_string": '"hi"'},
                ctx,
            )
        )

        assert result.startswith("Edited app.py\n")
        assert "--- a/app.py" in result
        assert "+++ b/app.py" in result
        assert "@@" in result
        assert '-greeting = "hello"' in result
        assert '+greeting = "hi"' in result
        assert target.read_text(encoding="utf-8") == 'greeting = "hi"\nname = "world"\n'

    def test_absolute_path_and_empty_new_string_deletion(self, tmp_path: Path) -> None:
        target = tmp_path / "notes.txt"
        target.write_text("alpha\nremove me\nbeta\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path / "other")

        result = asyncio.run(
            EditTool().execute(
                {"file_path": str(target), "old_string": "remove me\n", "new_string": ""},
                ctx,
            )
        )

        assert result.startswith(f"Edited {target.resolve()}\n")
        assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"

    def test_validation_and_filesystem_errors(self, tmp_path: Path) -> None:
        tool = EditTool()
        ctx = ToolContext(workspace_root=tmp_path)

        missing = asyncio.run(
            tool.execute({"file_path": "missing.py", "old_string": "a", "new_string": "b"}, ctx)
        )
        assert missing.startswith("Error:")
        assert "file not found" in missing

        subdir = tmp_path / "subdir"
        subdir.mkdir()
        directory = asyncio.run(
            tool.execute({"file_path": "subdir", "old_string": "a", "new_string": "b"}, ctx)
        )
        assert directory.startswith("Error:")
        assert "directory" in directory

        empty_path = asyncio.run(
            tool.execute({"file_path": "", "old_string": "a", "new_string": "b"}, ctx)
        )
        assert empty_path.startswith("Error:")

        empty_old = asyncio.run(
            tool.execute({"file_path": "a.txt", "old_string": "", "new_string": "b"}, ctx)
        )
        assert empty_old.startswith("Error:")
        assert "empty" in empty_old

        identical = asyncio.run(
            tool.execute({"file_path": "a.txt", "old_string": "same", "new_string": "same"}, ctx)
        )
        assert identical.startswith("Error:")
        assert "identical" in identical

        bad_bool = asyncio.run(
            tool.execute(
                {
                    "file_path": "a.txt",
                    "old_string": "a",
                    "new_string": "b",
                    "replace_all": "true",
                },
                ctx,
            )
        )
        assert bad_bool == "Error: replace_all must be a boolean"

        binary = tmp_path / "blob.bin"
        binary.write_bytes(b"\xff\xfe\x00\x01")
        binary_err = asyncio.run(
            tool.execute({"file_path": "blob.bin", "old_string": "a", "new_string": "b"}, ctx)
        )
        assert binary_err.startswith("Error:")
        assert "non-UTF-8" in binary_err

    def test_zero_match_and_whitespace_hint(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        original = "def run():\n    return 1\n"
        target.write_text(original, encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        not_found = asyncio.run(
            EditTool().execute(
                {"file_path": "sample.py", "old_string": "return 99", "new_string": "return 2"},
                ctx,
            )
        )
        assert not_found.startswith("Error:")
        assert "not found" in not_found
        assert target.read_text(encoding="utf-8") == original

        whitespace_miss = asyncio.run(
            EditTool().execute(
                {"file_path": "sample.py", "old_string": "\treturn 1", "new_string": "\treturn 2"},
                ctx,
            )
        )
        assert whitespace_miss.startswith("Error:")
        assert "whitespace" in whitespace_miss
        assert target.read_text(encoding="utf-8") == original

    def test_ambiguous_multi_match_reports_count_and_lines(self, tmp_path: Path) -> None:
        target = tmp_path / "dup.py"
        original = "x = 1\ny = 2\nx = 1\nz = 3\nx = 1\n"
        target.write_text(original, encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        result = asyncio.run(
            EditTool().execute(
                {"file_path": "dup.py", "old_string": "x = 1", "new_string": "x = 9"},
                ctx,
            )
        )

        assert result.startswith("Error:")
        assert "3 times" in result
        assert "1, 3, 5" in result
        assert "context" in result
        assert "replace_all=True" in result
        assert target.read_text(encoding="utf-8") == original

    def test_replace_all_reports_count_for_multiple_and_single(self, tmp_path: Path) -> None:
        target = tmp_path / "hosts.py"
        target.write_text("A = 'old'\nB = 'old'\nC = 'old'\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        multi = asyncio.run(
            EditTool().execute(
                {
                    "file_path": "hosts.py",
                    "old_string": "old",
                    "new_string": "new",
                    "replace_all": True,
                },
                ctx,
            )
        )
        assert multi.startswith("Edited hosts.py (replaced 3 occurrences)\n")
        assert target.read_text(encoding="utf-8") == "A = 'new'\nB = 'new'\nC = 'new'\n"

        single = asyncio.run(
            EditTool().execute(
                {
                    "file_path": "hosts.py",
                    "old_string": "A = 'new'",
                    "new_string": "A = 'final'",
                    "replace_all": True,
                },
                ctx,
            )
        )
        assert single.startswith("Edited hosts.py (replaced 1 occurrence)\n")
        assert target.read_text(encoding="utf-8") == "A = 'final'\nB = 'new'\nC = 'new'\n"

    def test_preserves_file_permissions_and_cleans_temp_files(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        for name, expected_mode in (("script.sh", 0o755), ("secret.cfg", 0o600)):
            target = tmp_path / name
            target.write_text("value=1\n", encoding="utf-8")
            target.chmod(expected_mode)

            result = asyncio.run(
                EditTool().execute(
                    {"file_path": name, "old_string": "value=1", "new_string": "value=2"},
                    ctx,
                )
            )
            assert result.startswith(f"Edited {name}\n")
            assert stat.S_IMODE(target.stat().st_mode) == expected_mode
            assert [p.name for p in tmp_path.glob(f".{name}.*.tmp")] == []

        target = tmp_path / "fail.txt"
        target.write_text("before\n", encoding="utf-8")
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            err = asyncio.run(
                EditTool().execute(
                    {"file_path": "fail.txt", "old_string": "before", "new_string": "after"},
                    ctx,
                )
            )
        assert err.startswith("Error: failed writing file fail.txt:")
        assert target.read_text(encoding="utf-8") == "before\n"
        assert [p.name for p in tmp_path.glob(".fail.txt.*.tmp")] == []

    def test_preserves_crlf_and_missing_trailing_newline(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        crlf_file = tmp_path / "win.txt"
        crlf_file.write_bytes(b"line1\r\nline2\r\nline3\r\n")

        single_res = asyncio.run(
            EditTool().execute(
                {"file_path": "win.txt", "old_string": "line2", "new_string": "LINE2"},
                ctx,
            )
        )
        assert single_res.startswith("Edited win.txt\n")
        assert crlf_file.read_bytes() == b"line1\r\nLINE2\r\nline3\r\n"

        multi_res = asyncio.run(
            EditTool().execute(
                {
                    "file_path": "win.txt",
                    "old_string": "line1\nLINE2",
                    "new_string": "first\nsecond",
                },
                ctx,
            )
        )
        assert multi_res.startswith("Edited win.txt\n")
        assert crlf_file.read_bytes() == b"first\r\nsecond\r\nline3\r\n"

        no_nl = tmp_path / "no_nl.txt"
        no_nl.write_bytes(b"alpha\nbeta")
        no_nl_res = asyncio.run(
            EditTool().execute(
                {"file_path": "no_nl.txt", "old_string": "beta", "new_string": "gamma"},
                ctx,
            )
        )
        assert no_nl.read_bytes() == b"alpha\ngamma"
        assert "-beta\n\\ No newline at end of file\n+gamma\n\\ No newline at end of file" in (
            no_nl_res
        )

    def test_lsp_notified_only_on_successful_edit(self, tmp_path: Path) -> None:
        target = tmp_path / "mod.py"
        target.write_text("value = 1\n", encoding="utf-8")
        client = _FakeLSPClient()
        spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        manager = LSPManager(tmp_path, servers={"python": spec}, client_factory=lambda *_: client)
        lsp_tool = LSPTool(manager, workspace_root=tmp_path)
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)

        err = asyncio.run(
            EditTool().execute(
                {"file_path": "mod.py", "old_string": "missing", "new_string": "value = 2"},
                ctx,
            )
        )
        assert err.startswith("Error:")
        assert client.notifications_sent == []

        ok1 = asyncio.run(
            EditTool().execute(
                {"file_path": "mod.py", "old_string": "value = 1", "new_string": "value = 2"},
                ctx,
            )
        )
        assert ok1.startswith("Edited mod.py\n")

        ok2 = asyncio.run(
            EditTool().execute(
                {"file_path": "mod.py", "old_string": "value = 2", "new_string": "value = 3"},
                ctx,
            )
        )
        assert ok2.startswith("Edited mod.py\n")

        assert [method for method, _ in client.notifications_sent] == [
            "textDocument/didOpen",
            "textDocument/didChange",
            "textDocument/didSave",
        ]
        assert client.notifications_sent[0][1]["textDocument"]["text"] == "value = 2\n"
        assert client.notifications_sent[1][1]["contentChanges"] == [{"text": "value = 3\n"}]

    def test_stale_read_rejection_and_snapshot_update(self, tmp_path: Path) -> None:
        target = tmp_path / "shared.py"
        target.write_text("value = 1\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        asyncio.run(ReadTool().execute({"file_path": "shared.py"}, ctx))
        target.write_text("value = 2\n", encoding="utf-8")

        stale = asyncio.run(
            EditTool().execute(
                {"file_path": "shared.py", "old_string": "value = 2", "new_string": "value = 3"},
                ctx,
            )
        )
        assert stale.startswith("Error:")
        assert "modified on disk" in stale
        assert target.read_text(encoding="utf-8") == "value = 2\n"

        asyncio.run(ReadTool().execute({"file_path": "shared.py"}, ctx))
        edited = asyncio.run(
            EditTool().execute(
                {"file_path": "shared.py", "old_string": "value = 2", "new_string": "value = 3"},
                ctx,
            )
        )
        assert edited.startswith("Edited shared.py\n")

        written = asyncio.run(
            WriteTool().execute({"file_path": "shared.py", "content": "value = 4\n"}, ctx)
        )
        assert written.startswith("Updated shared.py\n")
        assert target.read_text(encoding="utf-8") == "value = 4\n"
