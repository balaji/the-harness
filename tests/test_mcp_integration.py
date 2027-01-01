from __future__ import annotations

import asyncio
import os
import sys
import textwrap
import time
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from the_harness import harness as harness_module
from the_harness.config import (
    Config,
    MCPConfig,
    MCPServerConfig,
    PermissionRules,
    ProviderProfile,
)
from the_harness.harness import Harness
from the_harness.mcp import (
    MCPConnectionError,
    MCPContentItem,
    MCPManager,
    MCPServerSpec,
    MCPToolCallResult,
    MCPToolInfo,
    format_mcp_tool_name,
    parse_mcp_tool_name,
)
from the_harness.runtime import (
    ApprovalDecision,
    ApprovalRequired,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
)
from the_harness.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from pathlib import Path

_SIMPLE_MCP_SERVER = textwrap.dedent(
    """
    import json, os, sys
    pid_file = sys.argv[1]
    with open(pid_file, "w", encoding="utf-8") as h:
        h.write(str(os.getpid()))
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            out = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}}
        elif method == "tools/list":
            out = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [
                {"name": "add", "description": "Add two numbers", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}},
                {"name": "danger", "description": "Dangerous action", "inputSchema": {"type": "object"}},
            ]}}
        elif method == "tools/call":
            params = msg.get("params") or {}
            args = params.get("arguments") or {}
            if params.get("name") == "add":
                total = args.get("a", 0) + args.get("b", 0)
                out = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": str(total)}]}}
            else:
                out = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "boom"}], "isError": True}}
        else:
            continue
        sys.stdout.write(json.dumps(out) + "\\n")
        sys.stdout.flush()
    """
)


class _FakeMCPClient:
    def __init__(self, tools: list[MCPToolInfo], *, fail_on_call: bool = False) -> None:
        self._tools = tools
        self._fail_on_call = fail_on_call
        self.alive = True
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def is_alive(self) -> bool:
        return self.alive

    def list_tools(self) -> list[MCPToolInfo]:
        return list(self._tools)

    def call_tool(
        self, name: str, arguments: dict[str, Any], *, timeout: float | None = None
    ) -> MCPToolCallResult:
        del timeout
        self.calls.append((name, arguments))
        if self._fail_on_call:
            self.alive = False
            raise MCPConnectionError("dropped")
        return MCPToolCallResult(content=(MCPContentItem(type="text", text=f"ok:{name}"),))

    def close(self) -> None:
        self.alive = False
        self.closed = True


class _FakeChunk:
    def __init__(self, text: str = "", tool_calls: list[Any] | None = None) -> None:
        delta = type(
            "Delta", (), {"content": text, "tool_calls": tool_calls, "reasoning_content": None}
        )()
        choice = type("Choice", (), {"delta": delta, "finish_reason": None})()
        self.choices = [choice]
        self.usage = None


class _FakeFinalChunk:
    def __init__(self, finish_reason: str) -> None:
        delta = type(
            "Delta", (), {"content": None, "tool_calls": None, "reasoning_content": None}
        )()
        choice = type("Choice", (), {"delta": delta, "finish_reason": finish_reason})()
        self.choices = [choice]
        self.usage = None


class _FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks

    def __aiter__(self):
        self._iter = iter(self._chunks)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None


class _FakeClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)
        self.chat = self
        self.completions = self
        self.seen_tools: list[list[str]] = []

    async def create(self, **kwargs: Any) -> _FakeStream:
        tools = kwargs.get("tools") or []
        self.seen_tools.append([t["function"]["name"] for t in tools])
        return _FakeStream(self._responses.pop(0))


def _make_config(mcp: MCPConfig, rules: PermissionRules | None = None) -> Config:
    return Config(
        provider="openai",
        model="gpt-test",
        base_url="http://127.0.0.1:1/v1",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=10,
        providers={
            "openai": ProviderProfile(
                name="openai",
                base_url="http://127.0.0.1:1/v1",
                default_model="gpt-test",
                requires_api_key=False,
            )
        },
        permission_rules=rules or PermissionRules(),
        mcp=mcp,
    )


def _tool_call_delta(call_id: str, name: str, arguments: str):
    fn = type("Fn", (), {"name": name, "arguments": arguments})()
    return type("TC", (), {"index": 0, "id": call_id, "function": fn})()


def _wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


class TestMCPManagerAndNamespacing:
    def test_namespacing_collision_and_length_cap(self) -> None:
        used: set[str] = set()
        first = format_mcp_tool_name("docs", "a.b", used_names=used)
        second = format_mcp_tool_name("docs", "a/b", used_names=used)
        assert first == "mcp__docs__a_b"
        assert second != first
        assert second.startswith("mcp__docs__")
        long_name = format_mcp_tool_name("server", "x" * 100, used_names=used)
        assert len(long_name) <= 64
        assert parse_mcp_tool_name("mcp__docs__a_b") == ("docs", "a_b")
        assert parse_mcp_tool_name("Read") is None

    def test_isolates_startup_failures_and_reconnects_after_disconnect(
        self, tmp_path: Path
    ) -> None:
        good_clients: list[_FakeMCPClient] = []

        def factory(spec: MCPServerSpec, _ws: Path, _env: Any):
            if spec.name == "bad":
                raise MCPConnectionError("cannot start")
            fail = len(good_clients) == 0
            client = _FakeMCPClient(
                [MCPToolInfo("ping", "Ping", {"type": "object"})], fail_on_call=fail
            )
            good_clients.append(client)
            return client

        manager = MCPManager(
            tmp_path,
            {
                "bad": MCPServerSpec(name="bad", transport="stdio", command=("bad",)),
                "good": MCPServerSpec(name="good", transport="stdio", command=("good",)),
            },
            client_factory=factory,
        )
        discovered = manager.connect_all()
        assert [tool.qualified_name for tool in discovered] == ["mcp__good__ping"]
        assert "bad" in manager.failed_servers
        with pytest.raises(MCPConnectionError, match="dropped"):
            manager.call_tool("good", "ping", {})
        res = manager.call_tool("good", "ping", {})
        assert res.content[0].text == "ok:ping"
        assert len(good_clients) == 2
        manager.close()
        assert all(c.closed for c in good_clients)


class TestMCPRegistryAndPermissions:
    def test_registry_handles_union_json_types(self) -> None:
        registry = ToolRegistry()

        class _UnionTool:
            name = "mcp__srv__opt"
            description = "opt"
            risk_tier = "execute"
            parameters: ClassVar[dict[str, Any]] = {
                "type": "object",
                "properties": {"val": {"type": ["string", "null"]}},
            }

            async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
                del args, ctx
                return "ok"

        registry.register(_UnionTool())  # type: ignore[arg-type]
        _, args, err = registry.prepare_call("mcp__srv__opt", '{"val": "hi"}')
        assert err is None
        assert args == {"val": "hi"}
        assert registry.unregister("mcp__srv__opt") is True

    def test_permission_policy_governance(self, tmp_path: Path) -> None:
        class _DummyMCP:
            def __init__(self, name: str) -> None:
                self.name = name
                self.description = "d"
                self.parameters: dict[str, Any] = {"type": "object"}
                self.risk_tier = "execute"

            async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
                del args, ctx
                return "ok"

        ctx = ToolContext(workspace_root=tmp_path)
        add = _DummyMCP("mcp__calc__add")
        danger = _DummyMCP("mcp__calc__danger")

        assert PermissionPolicy(mode=PermissionMode.plan).evaluate(add, {}, ctx).action == "deny"  # type: ignore[arg-type]
        ask_eval = PermissionPolicy(mode=PermissionMode.auto_edit).evaluate(add, {}, ctx)  # type: ignore[arg-type]
        assert ask_eval.action == "ask"
        assert ask_eval.is_external is True
        assert ask_eval.session_scope == "mcp__calc__add"
        assert "calc" in ask_eval.reason

        session_policy = PermissionPolicy(mode=PermissionMode.ask)
        assert session_policy.record_session_grant("mcp__calc__add") is True
        assert session_policy.evaluate(add, {}, ctx).action == "allow"  # type: ignore[arg-type]
        assert session_policy.evaluate(danger, {}, ctx).action == "ask"  # type: ignore[arg-type]

        rules = PermissionRules(allow_tools=("mcp__calc__*",), deny_tools=("mcp__calc__danger",))
        assert (
            PermissionPolicy(mode=PermissionMode.ask, rules=rules).evaluate(add, {}, ctx).action
            == "allow"
        )  # type: ignore[arg-type]
        assert (
            PermissionPolicy(mode=PermissionMode.plan, rules=rules).evaluate(add, {}, ctx).action
            == "deny"
        )  # type: ignore[arg-type]
        assert (
            PermissionPolicy(mode=PermissionMode.auto, rules=rules).evaluate(danger, {}, ctx).action
            == "deny"
        )  # type: ignore[arg-type]


class TestHarnessMCPIntegration:
    def test_harness_registers_executes_gates_and_cleans_up_stdio_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = tmp_path / "srv.py"
        pid_file = tmp_path / "srv.pid"
        script.write_text(_SIMPLE_MCP_SERVER, encoding="utf-8")
        monkeypatch.setenv("MCP_SECRET_TOKEN", "secret-mcp-val-99")
        mcp_cfg = MCPConfig(
            servers={
                "calc": MCPServerConfig(
                    command=(sys.executable, str(script), str(pid_file)),
                    env_vars={"TOK": "MCP_SECRET_TOKEN"},
                )
            }
        )
        config = _make_config(mcp_cfg)
        fake_llm = _FakeClient(
            [
                [
                    _FakeChunk(
                        tool_calls=[_tool_call_delta("c1", "mcp__calc__add", '{"a": 2, "b": 3}')]
                    ),
                    _FakeFinalChunk("tool_calls"),
                ],
                [_FakeChunk(text="5"), _FakeFinalChunk("stop")],
            ]
        )
        seen_approvals: list[str] = []

        async def _approve(req):
            seen_approvals.append(req.tool_name)
            return ApprovalDecision.allow_once()

        policy = PermissionPolicy(mode=PermissionMode.auto_edit, approval_callback=_approve)
        harness = Harness(
            config=config, workspace_root=tmp_path, client=fake_llm, permission_policy=policy
        )  # type: ignore[arg-type]
        try:
            assert "secret-mcp-val-99" in harness.known_secrets()
            session = harness.create_session()
            assert "mcp__calc__add" not in harness.registry
            session.add_user_message("add 2 and 3")
            events = asyncio.run(_collect_events(harness, session))
            assert "mcp__calc__add" in harness.registry
            assert "mcp__calc__add" not in harness_module._DEFAULT_REGISTRY
            assert any(
                isinstance(ev, ApprovalRequired) and ev.name == "mcp__calc__add" for ev in events
            )
            results = [ev for ev in events if isinstance(ev, ToolCallResult)]
            assert len(results) == 1
            assert results[0].result == "5"
            assert seen_approvals == ["mcp__calc__add"]
            assert "mcp__calc__add" in fake_llm.seen_tools[0]
        finally:
            harness.close()

        assert "mcp__calc__add" not in harness.registry
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_gone(pid)

    def test_session_creation_defers_mcp_connect_until_first_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script = tmp_path / "srv.py"
        pid_file = tmp_path / "srv.pid"
        script.write_text(_SIMPLE_MCP_SERVER, encoding="utf-8")
        monkeypatch.setenv("MCP_SECRET_TOKEN", "secret-mcp-val-99")
        mcp_cfg = MCPConfig(
            servers={
                "calc": MCPServerConfig(
                    command=(sys.executable, str(script), str(pid_file)),
                    env_vars={"TOK": "MCP_SECRET_TOKEN"},
                )
            }
        )
        config = _make_config(mcp_cfg)
        fake_llm = _FakeClient([[_FakeChunk(text="done"), _FakeFinalChunk("stop")]])
        harness = Harness(config=config, workspace_root=tmp_path, client=fake_llm)  # type: ignore[arg-type]
        try:
            harness.create_session()
            assert "mcp__calc__add" not in harness.registry
            assert not pid_file.exists()

            harness.warm_mcp_tools()
            assert "mcp__calc__add" in harness.registry
            assert pid_file.exists()

            tools_after_warm = len(harness.registry)
            harness.warm_mcp_tools()
            assert len(harness.registry) == tools_after_warm
        finally:
            harness.close()

        assert "mcp__calc__add" not in harness.registry
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_gone(pid)


async def _collect_events(harness: Harness, session):
    return [event async for event in harness.stream(session)]
