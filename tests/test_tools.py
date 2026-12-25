import shlex
import time
from pathlib import Path

from the_harness.tools.bash import exec as bash_exec
from the_harness.tools.read import MAX_READ_BYTES
from the_harness.tools.read import exec as read_exec
from the_harness.tools.write import exec as write_exec
from the_harness.utils.string_utils import truncate_output


class TestTools:
    def test_bash_echo(self) -> None:
        assert bash_exec("echo hello").strip() == "hello"

    def test_bash_rejects_non_string(self) -> None:
        assert "command argument is required" in bash_exec(None)

    def test_bash_replaces_invalid_utf8(self) -> None:
        result = bash_exec("printf '\\377'")
        assert "\ufffd" in result
        assert "Error executing command" not in result

    def test_bash_timeout_kills_process_group(self, tmp_path: Path) -> None:
        marker = tmp_path / "marker"
        command = f"sleep 4 && echo x > {shlex.quote(str(marker))}"
        started = time.monotonic()
        result = bash_exec(command, timeout=1)
        elapsed = time.monotonic() - started
        assert "timed out after 1s" in result
        assert elapsed < 3
        time.sleep(4)
        assert not marker.exists()

    def test_read_missing_file(self) -> None:
        result = read_exec("/tmp/the-harness-does-not-exist")
        assert result.startswith("Error reading file")

    def test_read_caps_large_file(self, tmp_path: Path) -> None:
        path = tmp_path / "big.txt"
        path.write_bytes(b"a" * (MAX_READ_BYTES + 50))
        result = read_exec(str(path))
        assert result.startswith("a" * 10_000)
        assert f"file truncated after {MAX_READ_BYTES} bytes" in result
        assert "more chars" in result
        assert len(result) < 21_000

    def test_write_creates_parent_and_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "note.txt"
        result = write_exec(None, str(path), "hello")
        assert "Wrote 5 characters" in result
        assert read_exec(str(path)) == "hello"

    def test_write_rejects_non_string_content(self) -> None:
        assert "content argument is required" in write_exec(None, "note.txt", None)

    def test_truncate_keeps_head_and_tail(self) -> None:
        text = "a" * 50 + "MIDDLE" + "b" * 50
        result = truncate_output(text, max_chars=20)
        assert result.startswith("a" * 10)
        assert result.endswith("b" * 10)
        assert "MIDDLE" not in result
        assert "86 more chars" in result
