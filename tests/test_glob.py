import asyncio
import os
import shutil
from pathlib import Path

import pytest

from the_harness.tools.glob import GlobTool
from the_harness.tools.protocol import ToolContext

_BACKENDS = (
    pytest.param(
        "rg",
        marks=pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed"),
    ),
    "python",
)


def _make_tool(backend: str, **kwargs: object) -> GlobTool:
    if backend == "python":
        return GlobTool(rg_resolver=lambda: None, **kwargs)  # type: ignore[arg-type]
    return GlobTool(**kwargs)  # type: ignore[arg-type]


def _write(root: Path, rel: str, content: str = "x\n", mtime: float | None = None) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if mtime is not None:
        os.utime(target, (mtime, mtime))
    return target


class TestGlobTool:
    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_matches_patterns_and_braces(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "top.md", mtime=100)
        _write(tmp_path, "root.py", mtime=110)
        _write(tmp_path, "src/app.py", mtime=120)
        _write(tmp_path, "src/sub/util.py", mtime=130)
        _write(tmp_path, "src/note.txt", mtime=140)
        _write(tmp_path, "other/skip.py", mtime=150)

        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        all_py = asyncio.run(tool.execute({"pattern": "**/*.py"}, ctx)).splitlines()
        assert all_py == ["other/skip.py", "src/sub/util.py", "src/app.py", "root.py"]

        top_md = asyncio.run(tool.execute({"pattern": "*.md"}, ctx)).splitlines()
        assert top_md == ["top.md"]

        src_py = asyncio.run(tool.execute({"pattern": "src/**/*.py"}, ctx)).splitlines()
        assert src_py == ["src/sub/util.py", "src/app.py"]

        braces = asyncio.run(tool.execute({"pattern": "src/**/*.{py,txt}"}, ctx)).splitlines()
        assert braces == ["src/note.txt", "src/sub/util.py", "src/app.py"]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_sorts_newest_mtime_first(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, "oldest.py", mtime=1_000)
        _write(tmp_path, "newest.py", mtime=3_000)
        _write(tmp_path, "middle.py", mtime=2_000)

        tool = _make_tool(backend)
        result = asyncio.run(
            tool.execute({"pattern": "*.py"}, ToolContext(workspace_root=tmp_path))
        )
        assert result.splitlines() == ["newest.py", "middle.py", "oldest.py"]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_skips_noisy_dirs_and_respects_gitignore(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, ".gitignore", "ignored.py\nbuild/\n!keep.log\n*.log\n")
        _write(tmp_path, "kept.py")
        _write(tmp_path, "ignored.py")
        _write(tmp_path, "build/out.py")
        _write(tmp_path, "app.log")
        _write(tmp_path, "src/.gitignore", "local_ignored.py\n")
        _write(tmp_path, "src/local_kept.py")
        _write(tmp_path, "src/local_ignored.py")
        for noisy in (".git", "node_modules", ".venv", "__pycache__"):
            _write(tmp_path, f"{noisy}/hidden.py")

        tool = _make_tool(backend)
        result = asyncio.run(
            tool.execute({"pattern": "**/*.py"}, ToolContext(workspace_root=tmp_path))
        )
        assert set(result.splitlines()) == {"kept.py", "src/local_kept.py"}

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_negated_gitignore_rule_reincludes_file(self, tmp_path: Path, backend: str) -> None:
        _write(tmp_path, ".gitignore", "*.log\n!keep.log\n")
        _write(tmp_path, "drop.log")
        _write(tmp_path, "keep.log")

        tool = _make_tool(backend)
        result = asyncio.run(
            tool.execute({"pattern": "*.log"}, ToolContext(workspace_root=tmp_path))
        )
        assert result.splitlines() == ["keep.log"]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_resolves_relative_and_absolute_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        workspace = tmp_path / "ws"
        other = tmp_path / "other"
        other.mkdir()
        _write(workspace, ".gitignore", "ignored.py\n")
        _write(workspace, "pkg/a.py")
        _write(workspace, "pkg/ignored.py")
        _write(workspace, "root.py")
        monkeypatch.chdir(other)

        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=workspace)

        rel_result = asyncio.run(tool.execute({"pattern": "*.py", "path": "pkg"}, ctx))
        assert rel_result.splitlines() == ["pkg/a.py"]

        abs_dir = tmp_path / "external"
        _write(abs_dir, "ext.py")
        abs_result = asyncio.run(tool.execute({"pattern": "*.py", "path": str(abs_dir)}, ctx))
        assert abs_result.splitlines() == [str((abs_dir / "ext.py").resolve())]

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_caps_results_and_handles_empty(self, tmp_path: Path, backend: str) -> None:
        for idx in range(5):
            _write(tmp_path, f"f{idx}.py", mtime=100 + idx)

        tool = _make_tool(backend, max_results=2)
        ctx = ToolContext(workspace_root=tmp_path)

        capped = asyncio.run(tool.execute({"pattern": "*.py"}, ctx))
        lines = capped.splitlines()
        assert lines[:2] == ["f4.py", "f3.py"]
        assert "3 more files omitted" in lines[2]

        char_capped = asyncio.run(
            _make_tool(backend, max_output_chars=25).execute({"pattern": "*.py"}, ctx)
        )
        assert "more chars" in char_capped

        empty = asyncio.run(tool.execute({"pattern": "*.rs"}, ctx))
        assert empty == "No files found"

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_errors_on_invalid_inputs(self, tmp_path: Path, backend: str) -> None:
        target_file = _write(tmp_path, "file.txt")
        tool = _make_tool(backend)
        ctx = ToolContext(workspace_root=tmp_path)

        assert "pattern argument is required" in asyncio.run(tool.execute({"pattern": "  "}, ctx))
        assert "does not exist" in asyncio.run(
            tool.execute({"pattern": "*.py", "path": "missing"}, ctx)
        )
        assert "not a directory" in asyncio.run(
            tool.execute({"pattern": "*.py", "path": str(target_file)}, ctx)
        )

    def test_falls_back_when_rg_missing_on_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, "ok.py")
        _write(tmp_path, ".venv/skip.py")
        monkeypatch.setattr(shutil, "which", lambda _: None)

        result = asyncio.run(
            GlobTool().execute({"pattern": "**/*.py"}, ToolContext(workspace_root=tmp_path))
        )
        assert result.splitlines() == ["ok.py"]
