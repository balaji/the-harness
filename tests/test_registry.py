import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from the_harness.lsp import LSPManager, LSPServerSpec
from the_harness.skills.loader import identified_claude_skills
from the_harness.tools import ToolContext, ToolRegistry, build_default_registry
from the_harness.tools.lsp import LSPTool


class _EchoTool:
    name = "Echo"
    description = "Echo text"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["text"],
        "properties": {"text": {"type": "string"}},
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return f"{ctx.workspace_root.name}:{args['text']}"


class _FakeLSPClient:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.notifications_sent: list[tuple[str, dict[str, Any]]] = []

    @property
    def is_alive(self) -> bool:
        return True

    def request(
        self, method: str, params: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        self.requests.append((method, params))
        return {
            "uri": params["textDocument"]["uri"],
            "range": {"start": {"line": 0, "character": 0}},
        }

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.notifications_sent.append((method, params))

    def drain_notifications(self) -> list[dict[str, Any]]:
        return []

    def wait_for_notifications(self, timeout: float) -> bool:
        return False

    def close(self) -> None:
        pass


class TestToolRegistry:
    def test_default_registry_tools_and_risk_tiers(self) -> None:
        registry = build_default_registry()
        names = [tool.name for tool in registry]
        assert names == [
            "Read",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "Bash",
            "TaskOutput",
            "TaskStop",
            "Skill",
            "Subagent",
            "LSP",
            "WebFetch",
            "WebSearch",
            "AskQuestion",
            "Todo",
        ]
        assert len(registry) == 15
        assert "Read" in registry
        assert "Edit" in registry
        assert "Glob" in registry
        assert "Grep" in registry
        assert "TaskOutput" in registry
        assert "TaskStop" in registry
        assert "Subagent" in registry
        assert "WebFetch" in registry
        assert "WebSearch" in registry
        assert "AskQuestion" in registry
        assert "Todo" in registry
        assert "Missing" not in registry

        expected_tiers = {
            "Read": "read_only",
            "Write": "write",
            "Edit": "write",
            "Glob": "read_only",
            "Grep": "read_only",
            "Bash": "execute",
            "TaskOutput": "read_only",
            "TaskStop": "execute",
            "Skill": "read_only",
            "Subagent": "read_only",
            "LSP": "read_only",
            "WebFetch": "read_only",
            "WebSearch": "read_only",
            "AskQuestion": "read_only",
            "Todo": "read_only",
        }
        for name, tier in expected_tiers.items():
            tool = registry.get(name)
            assert tool is not None
            assert tool.risk_tier == tier

        catalog = registry.catalog()
        assert [entry["function"]["name"] for entry in catalog] == names
        for entry in catalog:
            assert entry["type"] == "function"
            assert entry["function"]["parameters"]["type"] == "object"

    def test_register_duplicate_raises(self) -> None:
        registry = ToolRegistry([_EchoTool()])
        with pytest.raises(ValueError, match="already registered"):
            registry.register(_EchoTool())

    def test_dispatch_valid_and_workspace_relative(self, tmp_path: Path) -> None:
        registry = build_default_registry()
        ctx = ToolContext(workspace_root=tmp_path)

        write_res = asyncio.run(
            registry.dispatch("Write", json.dumps({"file_path": "note.txt", "content": "hi"}), ctx)
        )
        assert write_res == "Created note.txt (2 characters, 1 line)"

        read_res = asyncio.run(
            registry.dispatch("Read", json.dumps({"file_path": "note.txt"}), ctx)
        )
        assert read_res == "1\thi"

        edit_res = asyncio.run(
            registry.dispatch(
                "Edit",
                json.dumps({"file_path": "note.txt", "old_string": "hi", "new_string": "hello"}),
                ctx,
            )
        )
        assert edit_res.startswith("Edited note.txt")
        assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hello"

        bash_res = asyncio.run(registry.dispatch("Bash", json.dumps({"command": "pwd"}), ctx))
        assert Path(bash_res.strip()).resolve() == tmp_path.resolve()

    def test_dispatch_errors(self, tmp_path: Path) -> None:
        registry = build_default_registry()
        ctx = ToolContext(workspace_root=tmp_path)

        assert "unknown tool" in asyncio.run(registry.dispatch("Nope", "{}", ctx))
        assert "invalid JSON" in asyncio.run(registry.dispatch("Read", "{", ctx))
        assert "JSON object" in asyncio.run(registry.dispatch("Read", "[]", ctx))
        assert "JSON string" in asyncio.run(registry.dispatch("Read", 123, ctx))  # type: ignore[arg-type]
        assert "argument file_path is not found" in asyncio.run(
            registry.dispatch("Read", "{}", ctx)
        )
        assert "file_path must be a string" in asyncio.run(
            registry.dispatch("Read", '{"file_path": 1}', ctx)
        )
        assert "content must be a string" in asyncio.run(
            registry.dispatch("Write", '{"file_path": "a", "content": 1}', ctx)
        )
        assert "command must be a string" in asyncio.run(
            registry.dispatch("Bash", '{"command": 1}', ctx)
        )
        assert "operation must be one of" in asyncio.run(
            registry.dispatch(
                "LSP",
                json.dumps(
                    {
                        "operation": "invalid",
                        "filePath": "a.py",
                        "line": 1,
                        "character": 1,
                    }
                ),
                ctx,
            )
        )
        assert "line must be a integer" in asyncio.run(
            registry.dispatch(
                "LSP",
                json.dumps(
                    {
                        "operation": "goToDefinition",
                        "filePath": "a.py",
                        "line": True,
                        "character": 1,
                    }
                ),
                ctx,
            )
        )
        assert "replace_all must be a boolean" in asyncio.run(
            registry.dispatch(
                "Edit",
                json.dumps(
                    {
                        "file_path": "note.txt",
                        "old_string": "a",
                        "new_string": "b",
                        "replace_all": "yes",
                    }
                ),
                ctx,
            )
        )
        assert "argument pattern is not found" in asyncio.run(registry.dispatch("Glob", "{}", ctx))
        assert "output_mode must be one of" in asyncio.run(
            registry.dispatch(
                "Grep",
                json.dumps({"pattern": "foo", "output_mode": "invalid"}),
                ctx,
            )
        )
        assert "context must be a integer" in asyncio.run(
            registry.dispatch(
                "Grep",
                json.dumps({"pattern": "foo", "context": True}),
                ctx,
            )
        )
        assert "case_insensitive must be a boolean" in asyncio.run(
            registry.dispatch(
                "Grep",
                json.dumps({"pattern": "foo", "case_insensitive": "yes"}),
                ctx,
            )
        )

    def test_write_allows_empty_content(self, tmp_path: Path) -> None:
        registry = build_default_registry()
        ctx = ToolContext(workspace_root=tmp_path)
        path = tmp_path / "empty.txt"
        result = asyncio.run(
            registry.dispatch(
                "Write",
                json.dumps({"file_path": str(path), "content": ""}),
                ctx,
            )
        )
        assert "Created " in result
        assert "(0 characters, 0 lines)" in result
        assert path.read_text(encoding="utf-8") == ""

    def test_dispatch_forked_skill_uses_mocked_subagent_runner(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / ".claude" / "skills" / "review"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: review\ndescription: review code\ncontext: fork\n---\nReview $ARGUMENTS\n",
            encoding="utf-8",
        )
        seen: list[str] = []

        async def fake_runner(body: str) -> str:
            seen.append(body)
            return "mocked review result"

        registry = build_default_registry()
        ctx = ToolContext(workspace_root=tmp_path, subagent_runner=fake_runner)

        result = asyncio.run(
            registry.dispatch("Skill", json.dumps({"name": "review", "args": "main.py"}), ctx)
        )
        assert result == "mocked review result"
        assert seen == ["Review main.py"]

    def test_lsp_and_skill_discovery_use_workspace_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "workspace"
        other_dir = tmp_path / "other"
        workspace.mkdir()
        other_dir.mkdir()
        monkeypatch.chdir(other_dir)

        target = workspace / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")

        client = _FakeLSPClient()
        spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        manager = LSPManager(workspace, servers={"python": spec}, client_factory=lambda *_: client)
        lsp_tool = LSPTool(manager, workspace_root=workspace)
        result = lsp_tool.goto_definition("mod.py", 1, 1)
        assert result == "mod.py:1:1"
        assert client.requests[0][1]["textDocument"]["uri"] == target.as_uri()

        skill_dir = workspace / ".claude" / "skills" / "local"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: local\ndescription: local skill\n---\nbody\n",
            encoding="utf-8",
        )
        skills = identified_claude_skills(workspace_root=workspace)
        assert list(skills) == ["local"]
