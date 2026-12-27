from pathlib import Path

import pytest

from the_harness.skills.skill import Skill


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
            assert skill.skill_details("") == body
            assert skill.skill_details("one two") == f"{body}\n\nARGUMENTS: one two"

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
            assert skill.skill_details("") == body
            assert skill.skill_details("one two") == f"{body}\n\nARGUMENTS: one two"

    def test_appends_arguments_when_no_placeholder_and_phrase_given(self) -> None:
        skill = self._skill("Fix the issue.")
        assert skill.skill_details("123") == "Fix the issue.\n\nARGUMENTS: 123"
        assert skill.skill_details("") == "Fix the issue."
        assert skill.skill_details("   ") == "Fix the issue."

        empty = self._skill("")
        assert empty.skill_details("123") == "ARGUMENTS: 123"
        assert empty.skill_details("") == ""

    def test_mixed_escaped_and_unescaped_placeholders(self) -> None:
        skill = self._skill(r"price is \$5000 for $0 (\$ARGUMENTS / $ARGUMENTS[1])")
        assert skill.has_arguments() is True
        assert skill.skill_details("item two") == (r"price is \$5000 for item (\$ARGUMENTS / two)")

    def test_escaped_backslash_before_placeholder_still_substitutes(self) -> None:
        assert self._skill(r"\\$0").has_arguments() is True
        assert self._skill(r"\\$ARGUMENTS[1]").has_arguments() is True
        assert self._skill(r"\\$ARGUMENTS").has_arguments() is True
        assert self._skill(r"\\$0").skill_details("one two") == r"\\one"
        assert self._skill(r"\\$ARGUMENTS[1]").skill_details("one two") == r"\\two"
        assert self._skill(r"\\$ARGUMENTS").skill_details("one two") == r"\\one two"

    def test_substitutes_all_three_argument_forms(self) -> None:
        skill = self._skill("all=($ARGUMENTS) first=$ARGUMENTS[0] second=$1")
        assert skill.skill_details("one two") == "all=(one two) first=one second=two"

    def test_quoted_arguments_and_missing_indices(self) -> None:
        skill = self._skill("a=$ARGUMENTS[0] b=$1 c=$2 d=$ARGUMENTS[3]")
        assert skill.skill_details('"hello world" two') == "a=hello world b=two c= d="

    def test_multi_digit_index_and_no_double_substitution(self) -> None:
        skill = self._skill("$ARGUMENTS | $10 | $1")
        phrase = " ".join(str(i) for i in range(11))
        assert skill.skill_details(phrase) == f"{phrase} | 10 | 1"

        nested = self._skill("$ARGUMENTS and $0")
        assert nested.skill_details("$0") == "$0 and $0"

    def test_unclosed_quote_falls_back_to_whitespace_split(self) -> None:
        skill = self._skill("first=$0 second=$1")
        assert skill.skill_details('"unclosed arg') == 'first="unclosed second=arg'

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
        assert skill.skill_details("Alice 30") == "name=Alice age=30 again=Alice"
        assert skill.skill_details('"Alice Smith" 30') == (
            "name=Alice Smith age=30 again=Alice Smith"
        )
        assert skill.skill_details("Alice") == "name=Alice age= again=Alice"
        assert skill.skill_details("Alice 30 extra") == "name=Alice age=30 again=Alice"
        assert skill.skill_details("") == "name= age= again="
        assert skill.skill_details('"Alice 30') == 'name="Alice age=30 again="Alice'

        only_second = self._skill("age=$age", args)
        assert only_second.skill_details("Alice 30") == "age=30"

    def test_named_arguments_ignore_other_argument_forms(self) -> None:
        args = ("name", "age")
        mixed = self._skill("$name $age $ARGUMENTS $ARGUMENTS[0] $0 $1 $other", args)
        assert mixed.skill_details("Alice 30") == ("Alice 30 $ARGUMENTS $ARGUMENTS[0] $0 $1 $other")

        no_named_placeholder = self._skill("$ARGUMENTS $ARGUMENTS[0] $0 $1 $other", args)
        assert no_named_placeholder.skill_details("") == ("$ARGUMENTS $ARGUMENTS[0] $0 $1 $other")
        assert no_named_placeholder.skill_details("Alice 30") == (
            "$ARGUMENTS $ARGUMENTS[0] $0 $1 $other\n\nARGUMENTS: Alice 30"
        )

    def test_named_arguments_escaping_boundaries_and_overlaps(self) -> None:
        escaped = self._skill(r"\$name \\\$name \\$name", ("name",))
        assert escaped.skill_details("Alice") == r"\$name \\\$name \\Alice"

        underscore_overlap = self._skill("$name_full and $name", ("name", "name_full"))
        assert underscore_overlap.skill_details("Alice Bob") == "Bob and Alice"

        hyphen_overlap = self._skill("$file-path and $file", ("file", "file-path"))
        assert hyphen_overlap.skill_details("a.py b.py") == "b.py and a.py"

        boundary = self._skill("$name-tag and $names", ("name",))
        assert boundary.skill_details("Alice") == "Alice-tag and $names"

    def test_named_arguments_no_double_substitution(self) -> None:
        skill = self._skill("$first and $second", ("first", "second"))
        assert skill.skill_details("$second ok") == "$second and ok"

    def test_skill_rejects_invalid_or_duplicate_arguments(self) -> None:
        for invalid in (("0",), ("",), ("foo bar",), ("-a",), ("a-",), ("name", "name")):
            with pytest.raises(ValueError, match=r"(Invalid|Duplicate) argument name"):
                self._skill("body", invalid)
