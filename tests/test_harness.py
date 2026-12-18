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
from the_harness.prompt.parser import (
    Skill,
    identified_claude_skills,
    slash_commands_in_prompt,
    substitute_arguments,
)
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

    def test_loads_named_arguments_from_frontmatter(self, tmp_path: Path) -> None:
        inline = tmp_path / "inline"
        inline.mkdir()
        (inline / "SKILL.md").write_text(
            "---\nname: inline\ndescription: inline args\narguments: [name, age]\n---\nhi\n",
            encoding="utf-8",
        )
        block = tmp_path / "block"
        block.mkdir()
        (block / "SKILL.md").write_text(
            "---\n"
            "name: block\n"
            "description: block args\n"
            "arguments:\n"
            "  - first_name\n"
            "  - file-path\n"
            "---\n"
            "hi\n",
            encoding="utf-8",
        )
        empty_list = tmp_path / "empty_list"
        empty_list.mkdir()
        (empty_list / "SKILL.md").write_text(
            "---\nname: empty_list\ndescription: empty list\narguments: []\n---\nhi\n",
            encoding="utf-8",
        )
        null_args = tmp_path / "null_args"
        null_args.mkdir()
        (null_args / "SKILL.md").write_text(
            "---\nname: null_args\ndescription: null args\narguments:\n---\nhi\n",
            encoding="utf-8",
        )
        omitted = tmp_path / "omitted"
        omitted.mkdir()
        (omitted / "SKILL.md").write_text(
            "---\nname: omitted\ndescription: omitted args\n---\nhi\n",
            encoding="utf-8",
        )

        skills = identified_claude_skills(tmp_path)

        assert skills["inline"].arguments == ("name", "age")
        assert skills["block"].arguments == ("first_name", "file-path")
        assert skills["empty_list"].arguments == ()
        assert skills["null_args"].arguments == ()
        assert skills["omitted"].arguments == ()

    def test_skips_skills_with_invalid_arguments(self, tmp_path: Path) -> None:
        valid = tmp_path / "valid"
        valid.mkdir()
        (valid / "SKILL.md").write_text(
            "---\nname: valid\ndescription: valid skill\narguments: [name]\n---\nhi $name\n",
            encoding="utf-8",
        )

        invalid_specs = {
            "non_list": "arguments: name",
            "non_str": "arguments: [name, 123]",
            "empty_str": 'arguments: [""]',
            "numeric": 'arguments: ["0"]',
            "whitespace": 'arguments: ["foo bar"]',
            "leading_hyphen": 'arguments: ["-a"]',
            "trailing_hyphen": 'arguments: ["a-"]',
            "duplicate": "arguments: [name, name]",
        }
        for folder, arg_line in invalid_specs.items():
            skill_dir = tmp_path / folder
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {folder}\ndescription: invalid\n{arg_line}\n---\nbody\n",
                encoding="utf-8",
            )

        skills = identified_claude_skills(tmp_path)

        assert list(skills) == ["valid"]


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

        messages = app._initialize_messages("/demo /demo now")

        assert [message["role"] for message in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == (
            "You have access to the following skills:\n\n- demo: does things"
        )
        assert messages[1]["content"] == "follow these steps\n\nARGUMENTS: now"
        assert messages[2]["content"] == "/demo /demo now"

    def test_non_leading_slash_command_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: does things\n---\nfollow these steps\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        prompt = "please /demo now"
        messages = app._initialize_messages(prompt)

        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == prompt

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

        for prompt in ("read /tmp/foo and /missing", "/missing hello"):
            messages = app._initialize_messages(prompt)
            assert [message["role"] for message in messages] == ["system", "user"]
            assert messages[1]["content"] == prompt

    def test_stacked_slash_commands_share_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("first", "second", "third"):
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} skill\n---\n{name}: $ARGUMENTS\n",
                encoding="utf-8",
            )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/first /second /third shared context")

        assert messages[1]["content"] == (
            "first: shared context\nsecond: shared context\nthird: shared context"
        )

    def test_later_slash_command_is_treated_as_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("first", "second"):
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} skill\n---\n{name}: $ARGUMENTS\n",
                encoding="utf-8",
            )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/first some context /second")

        assert messages[1]["content"] == "first: some context /second"

    def test_unknown_leading_slash_token_stays_in_arguments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: demo skill\n---\ndemo: $ARGUMENTS\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/demo /missing hello")
        assert [message["role"] for message in messages] == ["system", "user", "user"]
        assert messages[1]["content"] == "demo: /missing hello"
        assert messages[2]["content"] == "/demo /missing hello"

        ignored = app._initialize_messages("/missing /demo hello")
        assert [message["role"] for message in ignored] == ["system", "user"]
        assert ignored[1]["content"] == "/missing /demo hello"

    def test_skill_without_placeholder_appends_arguments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "fix-issue"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: fix-issue\ndescription: fixes an issue\n---\nFix the issue carefully.\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        with_args = app._initialize_messages("/fix-issue 123")
        assert [message["role"] for message in with_args] == ["system", "user", "user"]
        assert with_args[1]["content"] == "Fix the issue carefully.\n\nARGUMENTS: 123"
        assert with_args[2]["content"] == "/fix-issue 123"

        without_args = app._initialize_messages("/fix-issue")
        assert [message["role"] for message in without_args] == ["system", "user", "user"]
        assert without_args[1]["content"] == "Fix the issue carefully."
        assert without_args[2]["content"] == "/fix-issue"

    def test_named_arguments_skill_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        skill_dir = tmp_path / "greet"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: greet\n"
            "description: greet user\n"
            "arguments: [name, age]\n"
            "---\n"
            "Hello $name, age $age ($0 / $ARGUMENTS)\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/greet Alice 30")

        assert [message["role"] for message in messages] == ["system", "user", "user"]
        assert messages[1]["content"] == "Hello Alice, age 30 ($0 / $ARGUMENTS)"
        assert messages[2]["content"] == "/greet Alice 30"

    def test_stacked_named_and_positional_skills(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        greet_dir = tmp_path / "greet"
        greet_dir.mkdir()
        (greet_dir / "SKILL.md").write_text(
            "---\nname: greet\ndescription: greet\narguments: [name, age]\n---\n$name is $age\n",
            encoding="utf-8",
        )
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        (log_dir / "SKILL.md").write_text(
            "---\nname: log\ndescription: log\n---\nlog: $ARGUMENTS\n",
            encoding="utf-8",
        )
        self._use_skills(monkeypatch, tmp_path)

        messages = app._initialize_messages("/greet /log Alice 30")

        assert messages[1]["content"] == "Alice is 30\nlog: Alice 30"


class TestSlashCommandsInPrompt:
    def test_single_command_without_text(self) -> None:
        assert slash_commands_in_prompt("/demo", {"demo"}) == {"demo": ""}
        assert slash_commands_in_prompt("/demo   ", {"demo"}) == {"demo": ""}

    def test_single_command_with_text(self) -> None:
        assert slash_commands_in_prompt("/demo foo bar", {"demo"}) == {"demo": "foo bar"}
        assert slash_commands_in_prompt("  /demo foo bar", {"demo"}) == {"demo": "foo bar"}

    def test_command_not_at_start_is_ignored(self) -> None:
        assert slash_commands_in_prompt("please /demo foo bar", {"demo"}) == {}
        assert slash_commands_in_prompt("", {"demo"}) == {}
        assert slash_commands_in_prompt("   ", {"demo"}) == {}

    def test_stacked_commands_share_context(self) -> None:
        skills = {"skill1", "skill2", "skill3"}
        assert slash_commands_in_prompt("/skill1 /skill2 /skill3 context", skills) == {
            "skill1": "context",
            "skill2": "context",
            "skill3": "context",
        }
        assert slash_commands_in_prompt("/skill1 /skill2", skills) == {
            "skill1": "",
            "skill2": "",
        }

    def test_later_command_treated_as_context(self) -> None:
        skills = {"skill1", "skill2", "skill3"}
        assert slash_commands_in_prompt("/skill1 some context /skill2", skills) == {
            "skill1": "some context /skill2"
        }
        assert slash_commands_in_prompt("/skill1 /skill2 some context /skill3", skills) == {
            "skill1": "some context /skill3",
            "skill2": "some context /skill3",
        }

    def test_paths_and_comments_are_kept_as_text(self) -> None:
        assert slash_commands_in_prompt("/demo read /tmp/foo //bar", {"demo"}) == {
            "demo": "read /tmp/foo //bar"
        }
        assert slash_commands_in_prompt("/tmp/foo /demo", {"demo"}) == {}
        assert slash_commands_in_prompt("//bar /demo", {"demo"}) == {}
        assert slash_commands_in_prompt("/demo /tmp/foo", {"demo"}) == {"demo": "/tmp/foo"}

    def test_duplicate_command_keeps_first_occurrence(self) -> None:
        assert slash_commands_in_prompt("/demo /demo foo", {"demo"}) == {"demo": "foo"}
        result = slash_commands_in_prompt("/first /second /first foo", {"first", "second"})
        assert list(result) == ["first", "second"]
        assert result == {"first": "foo", "second": "foo"}

    def test_unknown_leading_names_stay_in_argument_text(self) -> None:
        assert slash_commands_in_prompt("/demo /missing hello", {"demo"}) == {
            "demo": "/missing hello"
        }
        assert slash_commands_in_prompt("/demo /missing", {"demo"}) == {"demo": "/missing"}
        assert slash_commands_in_prompt("/first /second /missing hello", {"first", "second"}) == {
            "first": "/missing hello",
            "second": "/missing hello",
        }
        assert slash_commands_in_prompt("/first /missing /second hello", {"first", "second"}) == {
            "first": "/missing /second hello",
        }
        assert slash_commands_in_prompt("/missing /demo hello", {"demo"}) == {}
        assert slash_commands_in_prompt("/demo hello", set()) == {}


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


class TestSkillArguments:
    @staticmethod
    def _skill(body: str, arguments: tuple[str, ...] = ()) -> Skill:
        return Skill(
            name="demo",
            description="demo",
            path=Path("SKILL.md"),
            body=body,
            arguments=arguments,
        )

    def test_has_arguments_detects_all_forms(self) -> None:
        assert self._skill("all: $ARGUMENTS").has_arguments() is True
        assert self._skill("pos: $ARGUMENTS[0]").has_arguments() is True
        assert self._skill("short: $1").has_arguments() is True
        assert self._skill("plain text $FOO").has_arguments() is False

    def test_ignores_singular_and_suffixed_argument_names(self) -> None:
        for body in ("singular: $ARGUMENT[0]", "suffixed: $ARGUMENTS_EXTRA"):
            skill = self._skill(body)
            assert skill.has_arguments() is False
            assert substitute_arguments(skill, "") == body
            assert substitute_arguments(skill, "one two") == f"{body}\n\nARGUMENTS: one two"

    def test_ignores_escaped_dollar_placeholders(self) -> None:
        for body in (
            r"price is \$5000",
            r"\$ARGUMENTS",
            r"\$ARGUMENTS[0]",
            r"\$0",
            r"\\\$0",
        ):
            skill = self._skill(body)
            assert skill.has_arguments() is False
            assert substitute_arguments(skill, "") == body
            assert substitute_arguments(skill, "one two") == f"{body}\n\nARGUMENTS: one two"

    def test_appends_arguments_when_no_placeholder_and_phrase_given(self) -> None:
        skill = self._skill("Fix the issue.")
        assert substitute_arguments(skill, "123") == "Fix the issue.\n\nARGUMENTS: 123"
        assert substitute_arguments(skill, "") == "Fix the issue."
        assert substitute_arguments(skill, "   ") == "Fix the issue."

        empty = self._skill("")
        assert substitute_arguments(empty, "123") == "ARGUMENTS: 123"
        assert substitute_arguments(empty, "") == ""

    def test_mixed_escaped_and_unescaped_placeholders(self) -> None:
        skill = self._skill(r"price is \$5000 for $0 (\$ARGUMENTS / $ARGUMENTS[1])")
        assert skill.has_arguments() is True
        assert substitute_arguments(skill, "item two") == (
            r"price is \$5000 for item (\$ARGUMENTS / two)"
        )

    def test_escaped_backslash_before_placeholder_still_substitutes(self) -> None:
        assert self._skill(r"\\$0").has_arguments() is True
        assert self._skill(r"\\$ARGUMENTS[1]").has_arguments() is True
        assert self._skill(r"\\$ARGUMENTS").has_arguments() is True
        assert substitute_arguments(self._skill(r"\\$0"), "one two") == r"\\one"
        assert substitute_arguments(self._skill(r"\\$ARGUMENTS[1]"), "one two") == r"\\two"
        assert substitute_arguments(self._skill(r"\\$ARGUMENTS"), "one two") == r"\\one two"

    def test_substitutes_all_three_argument_forms(self) -> None:
        skill = self._skill("all=($ARGUMENTS) first=$ARGUMENTS[0] second=$1")
        assert substitute_arguments(skill, "one two") == "all=(one two) first=one second=two"

    def test_quoted_arguments_and_missing_indices(self) -> None:
        skill = self._skill("a=$ARGUMENTS[0] b=$1 c=$2 d=$ARGUMENTS[3]")
        assert substitute_arguments(skill, '"hello world" two') == "a=hello world b=two c= d="

    def test_multi_digit_index_and_no_double_substitution(self) -> None:
        skill = self._skill("$ARGUMENTS | $10 | $1")
        phrase = " ".join(str(i) for i in range(11))
        assert substitute_arguments(skill, phrase) == f"{phrase} | 10 | 1"

        nested = self._skill("$ARGUMENTS and $0")
        assert substitute_arguments(nested, "$0") == "$0 and $0"

    def test_unclosed_quote_falls_back_to_whitespace_split(self) -> None:
        skill = self._skill("first=$0 second=$1")
        assert substitute_arguments(skill, '"unclosed arg') == 'first="unclosed second=arg'

    def test_named_arguments_has_arguments_and_ignores_default_placeholders(self) -> None:
        args = ("name", "age")
        assert self._skill("hi $name", args).has_arguments() is True
        assert self._skill("age $age", args).has_arguments() is True
        for body in (
            "$ARGUMENTS",
            "$ARGUMENTS[0]",
            "$0",
            "$1",
            "$other",
            "$names",
            "$name_extra",
            r"\$name",
            r"\\\$name",
        ):
            assert self._skill(body, args).has_arguments() is False

    def test_named_arguments_substitution_basics(self) -> None:
        args = ("name", "age")
        skill = self._skill("name=$name age=$age again=$name", args)
        assert substitute_arguments(skill, "Alice 30") == "name=Alice age=30 again=Alice"
        assert substitute_arguments(skill, '"Alice Smith" 30') == (
            "name=Alice Smith age=30 again=Alice Smith"
        )
        assert substitute_arguments(skill, "Alice") == "name=Alice age= again=Alice"
        assert substitute_arguments(skill, "Alice 30 extra") == "name=Alice age=30 again=Alice"
        assert substitute_arguments(skill, "") == "name= age= again="
        assert substitute_arguments(skill, '"Alice 30') == 'name="Alice age=30 again="Alice'

        only_second = self._skill("age=$age", args)
        assert substitute_arguments(only_second, "Alice 30") == "age=30"

    def test_named_arguments_ignore_other_argument_forms(self) -> None:
        args = ("name", "age")
        mixed = self._skill("$name $age $ARGUMENTS $ARGUMENTS[0] $0 $1 $other", args)
        assert substitute_arguments(mixed, "Alice 30") == (
            "Alice 30 $ARGUMENTS $ARGUMENTS[0] $0 $1 $other"
        )

        no_named_placeholder = self._skill("$ARGUMENTS $ARGUMENTS[0] $0 $1 $other", args)
        assert substitute_arguments(no_named_placeholder, "") == (
            "$ARGUMENTS $ARGUMENTS[0] $0 $1 $other"
        )
        assert substitute_arguments(no_named_placeholder, "Alice 30") == (
            "$ARGUMENTS $ARGUMENTS[0] $0 $1 $other\n\nARGUMENTS: Alice 30"
        )

    def test_named_arguments_escaping_boundaries_and_overlaps(self) -> None:
        escaped = self._skill(r"\$name \\\$name \\$name", ("name",))
        assert substitute_arguments(escaped, "Alice") == r"\$name \\\$name \\Alice"

        underscore_overlap = self._skill("$name_full and $name", ("name", "name_full"))
        assert substitute_arguments(underscore_overlap, "Alice Bob") == "Bob and Alice"

        hyphen_overlap = self._skill("$file-path and $file", ("file", "file-path"))
        assert substitute_arguments(hyphen_overlap, "a.py b.py") == "b.py and a.py"

        boundary = self._skill("$name-tag and $names", ("name",))
        assert substitute_arguments(boundary, "Alice") == "Alice-tag and $names"

    def test_named_arguments_no_double_substitution(self) -> None:
        skill = self._skill("$first and $second", ("first", "second"))
        assert substitute_arguments(skill, "$second ok") == "$second and ok"

    def test_skill_rejects_invalid_or_duplicate_arguments(self) -> None:
        for invalid in (("0",), ("",), ("foo bar",), ("-a",), ("a-",), ("name", "name")):
            with pytest.raises(ValueError):
                self._skill("body", invalid)
