import asyncio
import shlex
import time
from pathlib import Path

from the_harness.tools.bash import BashTool
from the_harness.tools.protocol import ToolContext
from the_harness.tools.read import ReadTool
from the_harness.tools.write import WriteTool
from the_harness.utils.string_utils import MAX_READ_BYTES, truncate_output


class TestTools:
    def test_bash_echo(self) -> None:
        result = asyncio.run(BashTool().execute({"command": "echo hello"}, ToolContext()))
        assert result.strip() == "hello"

    def test_bash_rejects_empty_command(self) -> None:
        result = asyncio.run(BashTool().execute({"command": ""}, ToolContext()))
        assert "command argument is required" in result

    def test_bash_replaces_invalid_utf8(self) -> None:
        result = asyncio.run(BashTool().execute({"command": "printf '\\377'"}, ToolContext()))
        assert "\ufffd" in result
        assert "Error executing command" not in result

    def test_bash_timeout_kills_process_group(self, tmp_path: Path) -> None:
        marker = tmp_path / "marker"
        command = f"sleep 4 && echo x > {shlex.quote(str(marker))}"
        started = time.monotonic()
        result = asyncio.run(
            BashTool(timeout=1).execute({"command": command}, ToolContext(workspace_root=tmp_path))
        )
        elapsed = time.monotonic() - started
        assert "timed out after 1s" in result
        assert elapsed < 3
        time.sleep(4)
        assert not marker.exists()

    def test_read_missing_file(self) -> None:
        result = asyncio.run(
            ReadTool().execute({"file_path": "/tmp/the-harness-does-not-exist"}, ToolContext())
        )
        assert result.startswith("Error reading file")

    def test_read_caps_large_file(self, tmp_path: Path) -> None:
        path = tmp_path / "big.txt"
        path.write_bytes(b"a" * (MAX_READ_BYTES + 50))
        result = asyncio.run(
            ReadTool().execute({"file_path": str(path)}, ToolContext(workspace_root=tmp_path))
        )
        assert result.startswith("a" * 10_000)
        assert f"file truncated after {MAX_READ_BYTES} bytes" in result
        assert "more chars" in result
        assert len(result) < 21_000

    def test_write_creates_parent_and_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "note.txt"
        ctx = ToolContext(workspace_root=tmp_path)
        result = asyncio.run(WriteTool().execute({"file_path": str(path), "content": "hello"}, ctx))
        assert "Wrote 5 characters" in result
        assert asyncio.run(ReadTool().execute({"file_path": str(path)}, ctx)) == "hello"

    def test_write_rejects_empty_file_path(self) -> None:
        result = asyncio.run(WriteTool().execute({"file_path": "", "content": "hi"}, ToolContext()))
        assert "file_path argument is required" in result

    def test_truncate_keeps_head_and_tail(self) -> None:
        text = "a" * 50 + "MIDDLE" + "b" * 50
        result = truncate_output(text, max_chars=20)
        assert result.startswith("a" * 10)
        assert result.endswith("b" * 10)
        assert "MIDDLE" not in result
        assert "86 more chars" in result
