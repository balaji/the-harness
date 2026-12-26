import asyncio
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from the_harness.tools.grep import GrepTool
from the_harness.tools.protocol import ToolContext

_BACKENDS = (
    pytest.param(
        "rg",
        marks=pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed"),
    ),
    "python",
)


class _FakeProcess:
    returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return b"a.py\n", b""


def _make_tool(backend: str, **kwargs: object) -> GrepTool:
    if backend == "python":
        return GrepTool(rg_resolver=lambda: None, **kwargs)  # type: ignore[arg-type]
    return GrepTool(**kwargs)  # type: ignore[arg-type]


def _write(root: Path, rel: str, content: str) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


class TestGrepTool:
    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_output_modes(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "a.py", "alpha one\nbeta\nalpha two\n")
        _write(tmp_path, "b.py", "gamma\nalpha three\n")

        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        files = asyncio.run(tool.execute({"pattern": "alpha"}, ctx))
        assert files.splitlines() == ["a.py", "b.py"]

        content = asyncio.run(tool.execute({"pattern": "alpha", "output_mode": "content"}, ctx))
        lines = content.splitlines()
        assert "a.py:1:alpha one" in lines
        assert "a.py:3:alpha two" in lines
        assert "b.py:2:alpha three" in lines

        count = asyncio.run(tool.execute({"pattern": "alpha", "output_mode": "count"}, ctx))
        assert count.splitlines() == ["a.py:2", "b.py:1"]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_case_insensitive_and_literal(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "sample.py", "Needle\nitem_42\na[0].b(c)\nax0ybxc\n")
        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        assert asyncio.run(tool.execute({"pattern": "needle"}, ctx)) == "No matches found"
        ci = asyncio.run(tool.execute({"pattern": "needle", "case_insensitive": True}, ctx))
        assert ci.splitlines() == ["sample.py"]

        regex_match = asyncio.run(
            tool.execute({"pattern": r"item_\d+", "output_mode": "content"}, ctx)
        )
        assert regex_match.strip() == "sample.py:2:item_42"

        literal_match = asyncio.run(
            tool.execute(
                {"pattern": "a[0].b(c)", "literal": True, "output_mode": "content"},
                ctx,
            )
        )
        assert literal_match.strip() == "sample.py:3:a[0].b(c)"

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_context_lines_and_group_separator(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "ctx.txt", "L1\nMATCH1\nL3\nL4\nL5\nL6\nMATCH2\nL8\n")
        tool = _make_tool(backend)
        result = asyncio.run(
            tool.execute(
                {"pattern": "MATCH", "output_mode": "content", "context": 1},
                ToolContext(workspace_root=tmp_path),
            )
        )
        assert result.splitlines() == [
            "ctx.txt-1-L1",
            "ctx.txt:2:MATCH1",
            "ctx.txt-3-L3",
            "--",
            "ctx.txt-6-L6",
            "ctx.txt:7:MATCH2",
            "ctx.txt-8-L8",
        ]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_glob_type_and_noisy_dir_exclusions(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, ".gitignore", "ignored.py\n")
        _write(tmp_path, "src/keep.py", "TOKEN\n")
        _write(tmp_path, "src/keep.md", "TOKEN\n")
        _write(tmp_path, "ignored.py", "TOKEN\n")
        for noisy in (".git", "node_modules", ".venv", "__pycache__"):
            _write(tmp_path, f"{noisy}/skip.py", "TOKEN\n")

        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        globbed = asyncio.run(tool.execute({"pattern": "TOKEN", "glob": "*.py"}, ctx))
        assert globbed.splitlines() == ["src/keep.py"]
        assert "ignored.py" not in globbed
        assert "src/keep.md" not in globbed.splitlines()
        for noisy in (".git", "node_modules", ".venv", "__pycache__"):
            assert f"{noisy}/skip.py" not in globbed

        glob_content = asyncio.run(
            tool.execute({"pattern": "TOKEN", "glob": "*.py", "output_mode": "content"}, ctx)
        )
        assert glob_content.splitlines() == ["src/keep.py:1:TOKEN"]
        assert "ignored.py" not in glob_content
        assert ".venv/skip.py" not in glob_content

        typed = asyncio.run(tool.execute({"pattern": "TOKEN", "type": "py"}, ctx))
        assert typed.splitlines() == ["src/keep.py"]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_workspace_relative_dir_and_single_file_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        workspace = tmp_path / "ws"
        other = tmp_path / "other"
        other.mkdir()
        _write(workspace, "sub/one.py", "FINDME here\n")
        _write(workspace, "top.py", "FINDME there\n")
        monkeypatch.chdir(other)

        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=workspace)

        dir_res = asyncio.run(tool.execute({"pattern": "FINDME", "path": "sub"}, ctx))
        assert dir_res.splitlines() == ["sub/one.py"]

        file_res = asyncio.run(
            tool.execute(
                {"pattern": "FINDME", "path": "sub/one.py", "output_mode": "content"},
                ctx,
            )
        )
        assert file_res.strip() == "sub/one.py:1:FINDME here"

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_leading_dash_pattern_and_bounds(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "flags.txt", "--strict\n")
        for idx in range(5):
            _write(tmp_path, f"m{idx}.txt", f"HIT line {idx}\n")

        tool = _make_tool(backend, max_matches=2)
        ctx = ToolContext(workspace_root=tmp_path)

        flag_res = asyncio.run(tool.execute({"pattern": "--strict", "output_mode": "content"}, ctx))
        assert flag_res.strip() == "flags.txt:1:--strict"

        capped = asyncio.run(tool.execute({"pattern": "HIT"}, ctx))
        lines = capped.splitlines()
        assert lines[:2] == ["m0.txt", "m1.txt"]
        assert "capped at 2 matches" in lines[2] or "3 more matches omitted" in lines[2]

        char_capped = asyncio.run(
            _make_tool(backend, max_output_chars=25).execute({"pattern": "HIT"}, ctx)
        )
        assert "more chars" in char_capped

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_errors_and_invalid_inputs(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "a.py", "hello\n")
        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        assert "pattern argument is required" in asyncio.run(tool.execute({"pattern": ""}, ctx))
        assert "does not exist" in asyncio.run(tool.execute({"pattern": "x", "path": "nope"}, ctx))
        assert "non-negative" in asyncio.run(tool.execute({"pattern": "x", "context": -1}, ctx))
        assert "integer" in asyncio.run(tool.execute({"pattern": "x", "context": True}, ctx))
        assert "output_mode must be one of" in asyncio.run(
            tool.execute({"pattern": "x", "output_mode": "bad"}, ctx)
        )
        assert "Error:" in asyncio.run(tool.execute({"pattern": "[unclosed"}, ctx))
        assert "file type" in asyncio.run(tool.execute({"pattern": "x", "type": "unknownxyz"}, ctx))

    def test_falls_back_when_rg_missing_on_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, "ok.py", "FALLBACK_TOKEN\n")
        _write(tmp_path, "bin.dat", b"FALLBACK_TOKEN\x00\x01".decode("latin-1"))
        _write(tmp_path, ".venv/skip.py", "FALLBACK_TOKEN\n")
        monkeypatch.setattr(shutil, "which", lambda _: None)

        result = asyncio.run(
            GrepTool().execute({"pattern": "FALLBACK_TOKEN"}, ToolContext(workspace_root=tmp_path))
        )
        assert result.splitlines() == ["ok.py"]

    def test_rg_uses_exec_never_shell(self, tmp_path: Path) -> None:
        _write(tmp_path, "a.py", "needle\n")
        exec_mock = AsyncMock(return_value=_FakeProcess())
        with (
            patch("asyncio.create_subprocess_shell") as shell_mock,
            patch("asyncio.create_subprocess_exec", exec_mock),
        ):
            result = asyncio.run(
                GrepTool(rg_resolver=lambda: "/fake/rg").execute(
                    {"pattern": "needle"}, ToolContext(workspace_root=tmp_path)
                )
            )
        assert result.splitlines() == ["a.py"]
        shell_mock.assert_not_called()
        exec_mock.assert_called_once()
        args = exec_mock.call_args.args
        assert args[0] == "/fake/rg"
        assert "-e" in args and "needle" in args
