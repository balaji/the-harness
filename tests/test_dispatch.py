import json
from pathlib import Path

from the_harness import app


class TestDispatch:
    def test_invalid_json(self) -> None:
        result = app._execute_tool("Read", "{")
        assert "invalid JSON" in result

    def test_non_object_arguments(self) -> None:
        result = app._execute_tool("Read", "[1]")
        assert "JSON object" in result

    def test_wrong_argument_types(self) -> None:
        assert "file_path must be a string" in app._execute_tool("Read", '{"file_path": 1}')
        assert "content must be a string" in app._execute_tool(
            "Write", '{"file_path": "a", "content": 1}'
        )
        assert "command must be a string" in app._execute_tool("Bash", '{"command": 1}')

    def test_write_allows_empty_content(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.txt"
        result = app._execute_tool(
            "Write",
            json.dumps({"file_path": str(path), "content": ""}),
        )
        assert "Created " in result
        assert "(0 characters, 0 lines)" in result
        assert path.read_text(encoding="utf-8") == ""

    def test_unknown_tool(self) -> None:
        assert "unknown tool" in app._execute_tool("Nope", "{}")
