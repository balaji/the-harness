from the_harness.prompt.parser import slash_commands_in_prompt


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
