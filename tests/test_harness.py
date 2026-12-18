import argparse
import json
import shlex
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import pytest
from openai import APIError
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from the_harness import app
from the_harness.skills.parser import identified_claude_skills
from the_harness.tools.bash import exec as bash_exec
from the_harness.tools.read import MAX_READ_BYTES
from the_harness.tools.read import exec as read_exec
from the_harness.tools.write import exec as write_exec
from the_harness.utils import truncate_output


class TestTools:
    def test_bash_echo(self) -> None:
        assert bash_exec("echo hello").strip() == "hello"

    def test_bash_rejects_non_string(self) -> None:
        assert "command argument is required" in bash_exec(None)

    def test_bash_replaces_invalid_utf8(self) -> None:
        result = bash_exec("printf '\\xff'")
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
        result = write_exec(str(path), "hello")
        assert "Wrote 5 characters" in result
        assert read_exec(str(path)) == "hello"

    def test_write_rejects_non_string_content(self) -> None:
        assert "content argument is required" in write_exec("note.txt", None)

    def test_truncate_keeps_head_and_tail(self) -> None:
        text = "a" * 50 + "MIDDLE" + "b" * 50
        result = truncate_output(text, max_chars=20)
        assert result.startswith("a" * 10)
        assert result.endswith("b" * 10)
        assert "MIDDLE" not in result
        assert "86 more chars" in result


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
        assert "Wrote 0 characters" in result
        assert path.read_text(encoding="utf-8") == ""

    def test_unknown_tool(self) -> None:
        assert "unknown tool" in app._execute_tool("Nope", "{}")


class TestSkills:
    def test_loads_valid_skills_and_skips_broken_ones(self, tmp_path: Path) -> None:
        good = tmp_path / "good"
        good.mkdir()
        skill_file = good / "SKILL.md"
        skill_file.write_text(
            "---\nname: demo\ndescription: does things\n---\nbody\n",
            encoding="utf-8",
        )
        broken = tmp_path / "broken"
        broken.mkdir()
        (broken / "SKILL.md").write_text("---\n: :\n---\n", encoding="utf-8")
        skipped = tmp_path / "nameless"
        skipped.mkdir()
        (skipped / "SKILL.md").write_text(
            "---\nname: 1\ndescription: nope\n---\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert list(skills) == ["demo"]
        assert skills["demo"].name == "demo"
        assert skills["demo"].description == "does things"
        assert skills["demo"].path == skill_file
        assert skills["demo"].body == "body"

    def test_keeps_empty_body(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "empty"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: empty\ndescription: no steps\n---\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert skills["empty"].body == ""


class TestMessages:
    def _use_skills(self, monkeypatch: pytest.MonkeyPatch, skills_dir: Path) -> None:
        monkeypatch.setattr(
            app,
            "identified_claude_skills",
            lambda: identified_claude_skills(skills_dir),
        )

    def test_slash_command_inserts_body_before_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nfollow these steps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("please /demo. now /demo")

        assert [message["role"] for message in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == (
            "You have access to the following skills:\n\n- demo: does things"
        )
        assert messages[1]["content"] == "follow these steps"
        assert messages[2]["content"] == "please /demo. now /demo"

    def test_empty_body_is_still_attached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "empty"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: empty\ndescription: no steps\n---\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/empty")

        assert messages[1]["content"] == ""
        assert messages[2]["content"] == "/empty"

    def test_paths_and_unknown_commands_add_no_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nsteps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        prompt = "read /tmp/foo and /missing"
        messages = app._initialize_messages(prompt)

        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == prompt


class TestLoop:
    def test_api_error_is_reported(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        monkeypatch.setattr(app, "API_KEY", "test-key")
        with patch.object(app, "OpenAI") as mock_client:
            mock_client.return_value.chat.completions.create.side_effect = APIError(
                "boom",
                request,
                body=None,
            )
            result = app.the_loop(argparse.Namespace(p="hi"))

        captured = capsys.readouterr()
        assert result is None
        assert "Error calling model" in captured.err
        assert mock_client.call_args.kwargs["timeout"] == app.REQUEST_TIMEOUT_SECONDS

    def test_tool_calls_are_logged(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        tool_message = ChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id="call_1",
                    type="function",
                    function=Function(name="Bash", arguments='{"command": "echo hi"}'),
                )
            ],
        )
        done = ChatCompletionMessage(role="assistant", content="done")
        responses = [
            SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="tool_calls", message=tool_message)]
            ),
            SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=done)]),
        ]
        monkeypatch.setattr(app, "API_KEY", "test-key")
        with patch.object(app, "OpenAI") as mock_client:
            mock_client.return_value.chat.completions.create.side_effect = responses
            result = app.the_loop(argparse.Namespace(p="hi"))

        assert result == "done"
        logged = capsys.readouterr().err
        assert "[tool] Bash" in logged
        assert "hi" in logged
