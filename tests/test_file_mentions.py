from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from the_harness import harness as harness_module
from the_harness.prompt import (
    extract_file_mentions,
    extract_mention_query,
    file_mentions,
    location_to_offset,
    offset_to_location,
    parse_mention_token,
    rank_paths,
    replace_mention_token,
    resolve_prompt_mentions,
)
from the_harness.prompt.file_mentions import (
    MAX_ATTACHMENT_FILE_LINES,
    MentionAttachment,
    MentionNotice,
)
from the_harness.prompt.file_mentions import resolve_prompt_mentions as resolve_mentions

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestMentionParsingAndRanking:
    def test_extract_mention_query_at_token_boundaries(self) -> None:
        query = extract_mention_query("@comp", (0, 5))
        assert query is not None
        assert (query.query, query.start, query.end) == ("comp", 0, 5)

        prefixed = extract_mention_query("hello @comp", (0, 11))
        assert prefixed is not None
        assert (prefixed.query, prefixed.start, prefixed.end) == ("comp", 6, 11)

        middle = extract_mention_query("check @src/composer now", (0, 10))
        assert middle is not None
        assert (middle.query, middle.start, middle.end) == ("src", 6, 19)

        multiline = extract_mention_query("line1\n  @notes.txt", (1, 12))
        assert multiline is not None
        assert multiline.query == "notes.txt"
        assert multiline.start == location_to_offset("line1\n  @notes.txt", 1, 2)
        assert multiline.end == len("line1\n  @notes.txt")

    def test_extract_mention_query_rejects_emails_and_non_mentions(self) -> None:
        assert extract_mention_query("email foo@bar.com", (0, 17)) is None
        assert extract_mention_query("@comp more", (0, 10)) is None
        assert extract_mention_query("no mention", (0, 4)) is None
        assert extract_mention_query("(@comp)", (0, 6)) is None
        assert extract_mention_query("line1\n@comp", (0, 5)) is None
        assert extract_mention_query("line1\n@comp", (1, 5)) is not None

    def test_replace_mention_token_preserves_surrounding_text(self) -> None:
        text = "before @comp middle\nsecond line"
        query = extract_mention_query(text, (0, 12))
        assert query is not None
        updated, cursor_offset = replace_mention_token(text, query, "@src/composer.py")
        assert updated == "before @src/composer.py middle\nsecond line"
        assert offset_to_location(updated, cursor_offset) == (0, 23)
        assert location_to_offset(updated, 0, 23) == cursor_offset

    def test_offset_and_location_round_trip(self) -> None:
        text = "alpha\nbeta\ngamma"
        for offset in range(len(text) + 1):
            row, col = offset_to_location(text, offset)
            assert location_to_offset(text, row, col) == offset

    def test_parse_and_extract_file_mentions(self) -> None:
        parsed = parse_mention_token("src/app.py:10-80")
        assert parsed.path == "src/app.py"
        assert parsed.line_range is not None
        assert (parsed.line_range.start, parsed.line_range.end) == (10, 80)

        plain = parse_mention_token("src/app.py")
        assert plain.line_range is None

        mentions = extract_file_mentions(
            "check @src/app.py:2-4 and @README.md\nmail user@example.com decorator @staticmethod"
        )
        assert [mention.path for mention in mentions] == [
            "src/app.py",
            "README.md",
            "staticmethod",
        ]

    def test_rank_paths_fuzzy_prefers_basename_matches(self) -> None:
        paths = [
            "src/the_harness/runtime/compaction.py",
            "src/the_harness/tui/composer.py",
            "README.md",
        ]
        assert rank_paths("comp", paths)[0] == "src/the_harness/tui/composer.py"
        assert rank_paths("README", paths) == ["README.md"]
        assert rank_paths("zzz", paths) == []
        assert rank_paths("", paths) == sorted(paths)
        assert rank_paths("COMP", paths)[0] == "src/the_harness/tui/composer.py"


class TestMentionResolution:
    def _workspace(self, tmp_path: Path) -> Path:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        return workspace

    def test_full_file_and_line_range_blocks(self, tmp_path: Path) -> None:
        workspace = self._workspace(tmp_path)
        (workspace / "sample.py").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

        full = resolve_prompt_mentions("Read @sample.py", workspace)
        assert full.content.startswith("Read @sample.py\n\n")
        assert '<file path="sample.py" lines="1-3">' in full.content
        assert "1\talpha" in full.content
        assert "3\tgamma" in full.content
        assert full.content.endswith("</file>")

        ranged = resolve_prompt_mentions("Read @sample.py:2-3", workspace)
        assert '<file path="sample.py" lines="2-3">' in ranged.content
        assert "1\talpha" not in ranged.content
        assert "2\tbeta" in ranged.content
        assert "3\tgamma" in ranged.content

    def test_unmatched_tokens_stay_literal_without_notices(self, tmp_path: Path) -> None:
        workspace = self._workspace(tmp_path)
        prompt = "Decorator @staticmethod, mail foo@bar.com, missing @nope.py"
        resolved = resolve_prompt_mentions(prompt, workspace)
        assert resolved.content == prompt
        assert resolved.attachments == ()
        assert resolved.notices == ()

    def test_duplicate_mentions_are_resolved_once(self, tmp_path: Path) -> None:
        workspace = self._workspace(tmp_path)
        (workspace / "note.txt").write_text("hello\n", encoding="utf-8")
        resolved = resolve_prompt_mentions("@note.txt and @note.txt", workspace)
        assert len(resolved.attachments) == 1
        assert resolved.content.count('<file path="note.txt"') == 1

    def test_guardrails_block_sensitive_binary_directory_and_outside(
        self,
        tmp_path: Path,
    ) -> None:
        workspace = self._workspace(tmp_path)
        (workspace / ".env").write_text("SECRET_VALUE=do-not-leak\n", encoding="utf-8")
        (workspace / "blob.bin").write_bytes(b"\x00\x01\x02binary")
        (workspace / "folder").mkdir()
        (tmp_path / "outside.txt").write_text("outside secret\n", encoding="utf-8")

        resolved = resolve_prompt_mentions(
            "Check @.env @blob.bin @folder @../outside.txt",
            workspace,
        )
        assert resolved.attachments == ()
        reasons = [notice.reason for notice in resolved.notices]
        assert reasons == [
            "blocked sensitive path",
            "blocked binary file",
            "blocked directory",
            "blocked path outside workspace",
        ]
        assert "SECRET_VALUE" not in resolved.content
        assert "outside secret" not in resolved.content
        assert "[file mention blocked sensitive path: @.env]" in resolved.content

    def test_invalid_and_out_of_range_slices_emit_notices(self, tmp_path: Path) -> None:
        workspace = self._workspace(tmp_path)
        (workspace / "short.txt").write_text("one\ntwo\n", encoding="utf-8")

        invalid = resolve_prompt_mentions("@short.txt:5-2", workspace)
        assert [notice.reason for notice in invalid.notices] == ["invalid line range"]

        beyond = resolve_prompt_mentions("@short.txt:9-10", workspace)
        assert [notice.reason for notice in beyond.notices] == ["line range beyond end of file"]

    def test_per_file_and_total_caps_truncate_with_notices(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        workspace = self._workspace(tmp_path)
        lines = "".join(f"line-{number}\n" for number in range(1, 20))
        (workspace / "long.txt").write_text(lines, encoding="utf-8")
        monkeypatch.setattr(file_mentions, "MAX_ATTACHMENT_FILE_LINES", 3)
        monkeypatch.setattr(file_mentions, "MAX_ATTACHMENT_TOTAL_LINES", 5)

        first = resolve_mentions("@long.txt", workspace)
        assert len(first.attachments) == 1
        assert first.attachments[0].line_count == 3
        assert "[file mention truncated" in first.content
        assert "line-4" not in first.content

        both = resolve_mentions("@long.txt @long.txt:4-10", workspace)
        assert len(both.attachments) == 2
        assert both.attachments[1].line_count == 2
        assert "attachment limit reached" not in both.content

        three = resolve_mentions("@long.txt @long.txt:4-10 @long.txt:11-15", workspace)
        assert any(notice.reason == "attachment limit reached" for notice in three.notices)

    def test_file_char_cap_truncates_cleanly(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        workspace = self._workspace(tmp_path)
        (workspace / "wide.txt").write_text("a" * 500 + "\nsecond\n", encoding="utf-8")
        monkeypatch.setattr(file_mentions, "MAX_ATTACHMENT_FILE_CHARS", 40)
        resolved = resolve_mentions("@wide.txt", workspace)
        assert len(resolved.attachments) == 1
        assert resolved.attachments[0].line_count == 1
        assert "[file mention truncated" in resolved.content


class TestHarnessMentionIntegration:
    def test_initialize_messages_resolves_mentions(self, tmp_path: Path) -> None:
        (tmp_path / "facts.txt").write_text("CODE-42 is the answer\n", encoding="utf-8")
        messages = asyncio.run(
            harness_module.Harness(workspace_root=tmp_path).initialize_messages(
                "What is in @facts.txt?",
                include_user_global=False,
            )
        )
        assert [message["role"] for message in messages] == ["system", "user"]
        assert '<file path="facts.txt" lines="1-1">' in messages[1]["content"]
        assert "1\tCODE-42 is the answer" in messages[1]["content"]

    def test_resolved_attachment_shape(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
        resolved = resolve_prompt_mentions("@a.txt", tmp_path)
        assert isinstance(resolved.attachments[0], MentionAttachment)
        assert resolved.notices == ()
        assert isinstance(MentionNotice(token="x", reason="x"), MentionNotice)
        assert MAX_ATTACHMENT_FILE_LINES >= 1
