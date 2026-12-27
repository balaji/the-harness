import asyncio
import hashlib
from typing import TYPE_CHECKING

from the_harness.tools import build_default_registry
from the_harness.tools.protocol import ToolContext
from the_harness.tools.read import BINARY_SNIFF_BYTES, MAX_LINE_CHARS, ReadTool
from the_harness.utils.text import MAX_OUTPUT_CHARS

if TYPE_CHECKING:
    from pathlib import Path


class TestReadTool:
    def test_line_numbers_and_crlf(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.txt"
        target.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
        ctx = ToolContext(workspace_root=tmp_path)

        result = asyncio.run(ReadTool().execute({"file_path": "sample.txt"}, ctx))

        assert result == "1\talpha\n2\tbeta\n3\tgamma"

    def test_pagination_offset_and_limit(self, tmp_path: Path) -> None:
        target = tmp_path / "lines.txt"
        target.write_text("\n".join(f"line-{i}" for i in range(1, 51)) + "\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        slice_res = asyncio.run(
            ReadTool().execute({"file_path": "lines.txt", "offset": 10, "limit": 15}, ctx)
        )
        parts = slice_res.splitlines()
        assert len(parts) == 16
        assert parts[0] == "10\tline-10"
        assert parts[14] == "24\tline-24"
        assert parts[15] == "[Showing lines 10-24 of 50. Use offset=25 to read more.]"

        tail_res = asyncio.run(
            ReadTool().execute({"file_path": "lines.txt", "offset": 48, "limit": 10}, ctx)
        )
        assert tail_res.splitlines() == [
            "48\tline-48",
            "49\tline-49",
            "50\tline-50",
            "[Showing lines 48-50 of 50 (end of file).]",
        ]

        past_eof = asyncio.run(ReadTool().execute({"file_path": "lines.txt", "offset": 51}, ctx))
        assert past_eof == "Error: offset 51 exceeds total line count (50) in lines.txt"

    def test_invalid_offset_and_limit(self, tmp_path: Path) -> None:
        tool = ReadTool()
        ctx = ToolContext(workspace_root=tmp_path)

        assert tool_exec(tool, {"file_path": "a.txt", "offset": 0}, ctx) == (
            "Error: offset must be >= 1"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "offset": -2}, ctx) == (
            "Error: offset must be >= 1"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "offset": True}, ctx) == (
            "Error: offset must be an integer"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "offset": "2"}, ctx) == (
            "Error: offset must be an integer"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "limit": 0}, ctx) == (
            "Error: limit must be >= 1"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "limit": False}, ctx) == (
            "Error: limit must be an integer"
        )
        assert tool_exec(tool, {"file_path": "a.txt", "limit": "5"}, ctx) == (
            "Error: limit must be an integer"
        )

    def test_long_line_and_output_char_truncation(self, tmp_path: Path) -> None:
        long_line = tmp_path / "long_line.txt"
        long_line.write_text("x" * (MAX_LINE_CHARS + 500) + "\nafter\n", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)

        single = tool_exec(ReadTool(), {"file_path": "long_line.txt"}, ctx)
        lines = single.splitlines()
        assert lines[0] == f"1\t{'x' * MAX_LINE_CHARS} ... [line truncated]"
        assert lines[1] == "2\tafter"

        many = tmp_path / "many.txt"
        many.write_text("\n".join(f"{'y' * 400}" for _ in range(100)) + "\n", encoding="utf-8")
        capped = tool_exec(ReadTool(), {"file_path": "many.txt"}, ctx)
        assert f"(output truncated at {MAX_OUTPUT_CHARS} chars)" in capped
        assert "Use offset=" in capped
        assert "of 100" in capped

    def test_empty_file_and_snapshot(self, tmp_path: Path) -> None:
        target = tmp_path / "empty.txt"
        target.write_bytes(b"")
        ctx = ToolContext(workspace_root=tmp_path)

        assert tool_exec(ReadTool(), {"file_path": "empty.txt"}, ctx) == "(empty file)"
        assert target.resolve() in ctx.file_snapshots
        assert ctx.file_snapshots[target.resolve()].size == 0
        assert (
            tool_exec(ReadTool(), {"file_path": "empty.txt", "offset": 2}, ctx)
            == "Error: offset 2 exceeds total line count (0) in empty.txt"
        )

    def test_binary_detection_and_multibyte_boundary(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)

        null_bin = tmp_path / "null.bin"
        null_payload = b"hello\x00world"
        null_bin.write_bytes(null_payload)
        res_null = tool_exec(ReadTool(), {"file_path": "null.bin"}, ctx)
        assert (
            res_null
            == f"Binary file: null.bin ({len(null_payload)} bytes). Contents not displayed."
        )
        assert null_bin.resolve() not in ctx.file_snapshots

        bad_utf8 = tmp_path / "bad.bin"
        bad_payload = b"\xff\xfe\xfa\xfb"
        bad_utf8.write_bytes(bad_payload)
        res_bad = tool_exec(ReadTool(), {"file_path": "bad.bin"}, ctx)
        assert "Binary file: bad.bin (4 bytes)" in res_bad
        assert bad_utf8.resolve() not in ctx.file_snapshots

        ctrl_bin = tmp_path / "ctrl.bin"
        ctrl_bin.write_bytes(b"\x01\x02\x03\x04" * 10 + b"abc")
        res_ctrl = tool_exec(ReadTool(), {"file_path": "ctrl.bin"}, ctx)
        assert res_ctrl.startswith("Binary file: ctrl.bin (43 bytes)")

        boundary = tmp_path / "utf8_boundary.txt"
        prefix = b"a" * (BINARY_SNIFF_BYTES - 1)
        boundary_bytes = prefix + "é".encode() + b"\nnext line\n"
        boundary.write_bytes(boundary_bytes)
        res_utf8 = tool_exec(ReadTool(), {"file_path": "utf8_boundary.txt"}, ctx)
        assert not res_utf8.startswith("Binary file:")
        assert res_utf8.startswith("1\t")
        assert "2\tnext line" in res_utf8
        assert boundary.resolve() in ctx.file_snapshots

    def test_directory_listing_and_pagination(self, tmp_path: Path) -> None:
        folder = tmp_path / "pkg"
        folder.mkdir()
        (folder / "zeta.py").write_text("", encoding="utf-8")
        (folder / "alpha.py").write_text("", encoding="utf-8")
        (folder / "sub").mkdir()
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()
        ctx = ToolContext(workspace_root=tmp_path)

        listing = tool_exec(ReadTool(), {"file_path": "pkg"}, ctx)
        assert listing == "Directory: pkg (3 entries)\nalpha.py\nsub/\nzeta.py"
        assert folder.resolve() not in ctx.file_snapshots

        paged = tool_exec(ReadTool(), {"file_path": "pkg", "offset": 2, "limit": 1}, ctx)
        assert paged == (
            "Directory: pkg (3 entries)\nsub/\n[Showing entries 2-2 of 3. Use offset=3 to view more.]"
        )

        empty_listing = tool_exec(ReadTool(), {"file_path": "empty_dir"}, ctx)
        assert empty_listing == "Directory: empty_dir (0 entries)\n(empty directory)"

        past = tool_exec(ReadTool(), {"file_path": "pkg", "offset": 4}, ctx)
        assert past == "Error: offset 4 exceeds directory entry count (3) in pkg"

    def test_canonical_snapshot_key_and_schema(self, tmp_path: Path) -> None:
        target = tmp_path / "notes.txt"
        raw = b"one\ntwo\n"
        target.write_bytes(raw)
        ctx = ToolContext(workspace_root=tmp_path)

        tool_exec(ReadTool(), {"file_path": "./notes.txt"}, ctx)
        snapshot = ctx.file_snapshots[target.resolve()]
        assert snapshot.size == len(raw)
        assert snapshot.sha256 == hashlib.sha256(raw).hexdigest()

        tool_exec(ReadTool(), {"file_path": str(target)}, ctx)
        assert list(ctx.file_snapshots) == [target.resolve()]

        catalog = build_default_registry().catalog()
        read_entry = next(entry for entry in catalog if entry["function"]["name"] == "Read")
        params = read_entry["function"]["parameters"]
        assert params["required"] == ["file_path"]
        assert set(params["properties"]) == {"file_path", "offset", "limit"}
        assert params["properties"]["offset"]["type"] == "integer"
        assert params["properties"]["limit"]["type"] == "integer"


def tool_exec(tool: ReadTool, args: dict[str, object], ctx: ToolContext) -> str:
    return asyncio.run(tool.execute(args, ctx))
