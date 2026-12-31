from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock

import pytest

from evals.harness import _make_subagent_runner as eval_make_subagent_runner
from the_harness.config import ModelSpec, is_known_model, load_config
from the_harness.harness import SUBAGENT_SYSTEM_PROMPT, Harness
from the_harness.harness.subagents import DEFAULT_MAX_SUBAGENT_DEPTH, _drain_subagent_events
from the_harness.runtime import PermissionMode, PermissionPolicy, TurnError
from the_harness.runtime.tool_conflicts import build_next_batch
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, SessionStore, ToolCallRecord
from the_harness.skills.skill import SubagentOptions
from the_harness.tools import (
    DEFAULT_SUBAGENT_MAX_TURNS,
    MAX_SUBAGENT_TURNS,
    ReadTool,
    SubagentTool,
    ToolContext,
    ToolRegistry,
    build_default_registry,
)
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from pathlib import Path


async def _text_stream(text: str):
    delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
        usage=None,
    )


async def _tool_stream(call_id: str, name: str, args_json: str):
    tc = SimpleNamespace(
        index=0,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=args_json),
    )
    delta = SimpleNamespace(content=None, tool_calls=[tc], refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")],
        usage=None,
    )


def _make_config(tmp_path: Path, env: dict[str, str], *, provider: str = "openrouter"):
    return load_config(
        user_config_path=tmp_path / "missing-user.toml",
        project_config_path=tmp_path / "missing-project.toml",
        env=env,
        cli_overrides={"provider": provider},
    )


def _fake_client(create_mock: AsyncMock, *, api_key: str = "test-key", close_mock: Any = None):
    return SimpleNamespace(
        api_key=api_key,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)),
        close=close_mock if close_mock is not None else AsyncMock(),
    )


class TestSubagentToolValidation:
    def test_validates_arguments_and_caps_max_turns(self, tmp_path: Path) -> None:
        captured: list[tuple[str, SubagentOptions | None]] = []

        async def _runner(body: str, *, options: SubagentOptions | None = None) -> str:
            captured.append((body, options))
            return "done"

        registry = ToolRegistry([SubagentTool()])
        ctx = ToolContext(workspace_root=tmp_path, subagent_runner=_runner)

        assert "must not be empty" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "   "}), ctx)
        )
        assert "allowed_tools must be a array" in asyncio.run(
            registry.dispatch(
                "Subagent", json.dumps({"prompt": "go", "allowed_tools": "Read"}), ctx
            )
        )
        assert "entries must be strings" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go", "allowed_tools": [123]}), ctx)
        )
        assert "Invalid allowed-tools entry" in asyncio.run(
            registry.dispatch(
                "Subagent", json.dumps({"prompt": "go", "allowed_tools": ["Read File"]}), ctx
            )
        )
        assert "invalid subagent model" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go", "model": "bad model"}), ctx)
        )
        assert "max_turns must be a integer" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go", "max_turns": True}), ctx)
        )
        assert "at least 1" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go", "max_turns": 0}), ctx)
        )

        no_runner = ToolContext(workspace_root=tmp_path, subagent_runner=None)
        assert "not configured" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go"}), no_runner)
        )

        none_ctx = ToolContext(workspace_root=tmp_path, subagent_runner=_none_runner)
        assert "did not complete" in asyncio.run(
            registry.dispatch("Subagent", json.dumps({"prompt": "go"}), none_ctx)
        )

        assert (
            asyncio.run(
                registry.dispatch(
                    "Subagent",
                    json.dumps(
                        {
                            "prompt": "  find secrets  ",
                            "allowed_tools": ["Read", "Grep", "Read"],
                            "max_turns": MAX_SUBAGENT_TURNS + 99,
                        }
                    ),
                    ctx,
                )
            )
            == "done"
        )
        assert captured[-1] == (
            "find secrets",
            SubagentOptions(
                allowed_tools=("Read", "Grep"),
                model=None,
                max_turns=MAX_SUBAGENT_TURNS,
                require_known_model=True,
            ),
        )

        assert (
            asyncio.run(registry.dispatch("Subagent", json.dumps({"prompt": "default turns"}), ctx))
            == "done"
        )
        assert captured[-1][1] == SubagentOptions(
            allowed_tools=None,
            model=None,
            max_turns=DEFAULT_SUBAGENT_MAX_TURNS,
            require_known_model=True,
        )

    def test_extract_tool_target_uses_prompt(self) -> None:
        target = extract_tool_target("Subagent", json.dumps({"prompt": "Inspect auth module"}))
        assert target == "Inspect auth module"


async def _none_runner(body: str, *, options: SubagentOptions | None = None) -> str | None:
    return None


class TestSubagentExecution:
    def test_delegates_in_isolated_session_without_persisting_to_store(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "note.txt").write_text("SECRET-991\n", encoding="utf-8")
        store = SessionStore(base_dir=tmp_path / "sessions")
        create = AsyncMock(
            side_effect=[
                _tool_stream(
                    "p1",
                    "Subagent",
                    json.dumps({"prompt": "Read note.txt and return the marker"}),
                ),
                _tool_stream("s1", "Read", json.dumps({"file_path": "note.txt"})),
                _text_stream("Marker is SECRET-991"),
                _text_stream("Final answer: SECRET-991"),
            ]
        )
        client = _fake_client(create)
        config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "test-key"})
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            client=client,  # type: ignore[arg-type]
            session_store=store,
        )

        parent_session = harness.create_session(include_user_global=False)
        parent_session.add_user_message("Find the marker using a subagent.")
        result = asyncio.run(harness.run(parent_session, include_user_global=False))

        assert result == "Final answer: SECRET-991"
        subagent_req_messages = create.call_args_list[1].kwargs["messages"]
        assert [m["role"] for m in subagent_req_messages] == ["system", "user"]
        assert SUBAGENT_SYSTEM_PROMPT in subagent_req_messages[0]["content"]
        assert subagent_req_messages[1]["content"] == "Read note.txt and return the marker"

        listed = store.list_sessions(tmp_path)
        assert [entry.id for entry in listed] == [parent_session.id]
        loaded = store.load_session(tmp_path, parent_session.id)
        tool_msgs = [m for m in loaded.messages if m.role == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].content == "Marker is SECRET-991"
        assert not any(tc.name == "Read" for m in loaded.messages for tc in m.tool_calls)

    def test_enforces_allowed_tools_and_prevents_nested_widening(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        create = AsyncMock(
            side_effect=[
                _tool_stream(
                    "c1",
                    "Subagent",
                    json.dumps(
                        {"prompt": "child task", "allowed_tools": ["Read", "Write", "Bash"]}
                    ),
                ),
                _text_stream("child ok"),
                _text_stream("parent ok"),
                _text_stream("empty ok"),
            ]
        )
        client = _fake_client(create)
        config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "test-key"})
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            client=client,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(client=client, include_user_global=False)  # type: ignore[arg-type]
        ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=runner, include_user_global=False
        )

        with caplog.at_level("WARNING", logger="the_harness.harness"):
            res = asyncio.run(
                build_default_registry().dispatch(
                    "Subagent",
                    json.dumps(
                        {
                            "prompt": "parent task",
                            "allowed_tools": ["Read", "Subagent", "UnknownTool"],
                        }
                    ),
                    ctx,
                )
            )
        empty_res = asyncio.run(
            build_default_registry().dispatch(
                "Subagent",
                json.dumps({"prompt": "no tools", "allowed_tools": []}),
                ctx,
            )
        )

        assert res == "parent ok"
        assert empty_res == "empty ok"
        parent_tools = [t["function"]["name"] for t in create.call_args_list[0].kwargs["tools"]]
        child_tools = [t["function"]["name"] for t in create.call_args_list[1].kwargs["tools"]]
        assert sorted(parent_tools) == ["Read", "Subagent"]
        assert child_tools == ["Read"]
        assert "UnknownTool" in caplog.text
        assert "tools" not in create.call_args_list[3].kwargs

    def test_validates_model_overrides_against_configured_and_catalog_models(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")

        base_config = _make_config(
            tmp_path, {"OPENROUTER_API_KEY": "or-key", "OPENAI_API_KEY": "oa-key"}
        )
        config = replace(
            base_config,
            models={
                "openrouter:alt-model": ModelSpec(id="alt-model", provider="openrouter"),
                "openai:gpt-4o-mini": ModelSpec(id="gpt-4o-mini", provider="openai"),
            },
        )
        base_create = AsyncMock(return_value=_text_stream("same done"))
        base_client = _fake_client(base_create, api_key="or-key")
        cross_create = AsyncMock(return_value=_text_stream("cross done"))
        cross_close = AsyncMock()
        created_configs: list[tuple[str, str]] = []

        def _factory(cfg: Any) -> Any:
            created_configs.append((cfg.provider, cfg.model))
            return _fake_client(cross_create, api_key="oa-key", close_mock=cross_close)

        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            client=base_client,  # type: ignore[arg-type]
            client_factory=_factory,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(client=base_client, include_user_global=False)  # type: ignore[arg-type]
        ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=runner, include_user_global=False
        )
        registry = build_default_registry()

        same_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "openrouter:alt-model"}),
                ctx,
            )
        )
        cross_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "openai:gpt-4o-mini"}),
                ctx,
            )
        )
        unlisted_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "openrouter:unlisted/model"}),
                ctx,
            )
        )
        bare_unknown_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "does-not-exist"}),
                ctx,
            )
        )
        bad_provider_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "nope:model"}),
                ctx,
            )
        )
        cli_res = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "agy:default"}),
                ctx,
            )
        )

        assert same_res == "same done"
        assert base_create.call_args.kwargs["model"] == "alt-model"
        assert cross_res == "cross done"
        assert created_configs == [("openai", "gpt-4o-mini")]
        assert cross_create.call_args.kwargs["model"] == "gpt-4o-mini"
        cross_close.assert_awaited_once()
        assert unlisted_res.startswith("Error: invalid subagent model override")
        assert "Unknown model" in unlisted_res
        assert bare_unknown_res.startswith("Error: invalid subagent model override")
        assert bad_provider_res.startswith("Error: invalid subagent model override")
        assert "CLI backend" in cli_res

        eval_runner = eval_make_subagent_runner(
            client=base_client,  # type: ignore[arg-type]
            max_turns=3,
            config=config,
            workspace_root=tmp_path,
            registry=registry,
            subagent_runs=[],
            include_user_global=False,
        )
        eval_ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=eval_runner, include_user_global=False
        )
        eval_unlisted = asyncio.run(
            registry.dispatch(
                "Subagent",
                json.dumps({"prompt": "hi", "model": "openrouter:unlisted/model"}),
                eval_ctx,
            )
        )
        assert eval_unlisted.startswith("Error: invalid subagent model override")

    def test_enforces_max_turns_and_parent_ceiling(self, tmp_path: Path) -> None:
        create = AsyncMock(
            side_effect=[
                _tool_stream("s1", "Read", json.dumps({"file_path": "a.txt"})),
                _tool_stream("s2", "Read", json.dumps({"file_path": "b.txt"})),
                _tool_stream("s3", "Read", json.dumps({"file_path": "c.txt"})),
            ]
        )
        client = _fake_client(create)
        config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "test-key"})
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            max_turns=2,
            client=client,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(client=client, include_user_global=False)  # type: ignore[arg-type]
        ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=runner, include_user_global=False
        )

        result = asyncio.run(
            build_default_registry().dispatch(
                "Subagent",
                json.dumps({"prompt": "keep looping", "max_turns": 10}),
                ctx,
            )
        )

        assert result == "Error: Reached max turns (2) without completion."
        assert create.await_count == 2

    def test_inherits_plan_permission_policy(self, tmp_path: Path) -> None:
        target = tmp_path / "blocked.txt"
        create = AsyncMock(
            side_effect=[
                _tool_stream(
                    "w1",
                    "Write",
                    json.dumps({"file_path": "blocked.txt", "content": "nope"}),
                ),
                _text_stream("could not write"),
            ]
        )
        client = _fake_client(create)
        config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "test-key"})
        policy = PermissionPolicy(mode=PermissionMode.plan)
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            permission_policy=policy,
            client=client,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(client=client, include_user_global=False)  # type: ignore[arg-type]
        ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=runner, include_user_global=False
        )

        result = asyncio.run(
            build_default_registry().dispatch(
                "Subagent",
                json.dumps({"prompt": "write blocked.txt"}),
                ctx,
            )
        )

        assert result == "could not write"
        assert not target.exists()
        second_messages = create.call_args_list[1].kwargs["messages"]
        assert "Plan mode" in second_messages[-1]["content"]

    def test_is_scheduled_as_barrier_batch(self, tmp_path: Path) -> None:
        registry = ToolRegistry([ReadTool(), SubagentTool()])
        exec_ctx = ToolExecutionContext(
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            policy=PermissionPolicy(mode=PermissionMode.auto),
            session=Session(workspace_root=tmp_path),
        )
        calls = [
            ToolCallRecord(id="r1", name="Read", arguments='{"file_path": "a.txt"}'),
            ToolCallRecord(id="sub", name="Subagent", arguments='{"prompt": "inspect"}'),
        ]
        batch = build_next_batch(1, calls, 0, exec_ctx)
        assert [item.tool_call.id for item in batch] == ["r1"]
        second_batch = build_next_batch(1, calls, 1, exec_ctx)
        assert [item.tool_call.id for item in second_batch] == ["sub"]
        assert second_batch[0].access.mode == "barrier"

    def test_cancellation_propagates_to_inflight_subagent_and_closes_client(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
        base_config = _make_config(
            tmp_path, {"OPENROUTER_API_KEY": "or-key", "OPENAI_API_KEY": "oa-key"}
        )
        config = replace(
            base_config,
            models={"openai:gpt-4o-mini": ModelSpec(id="gpt-4o-mini", provider="openai")},
        )
        events_order: list[str] = []
        child_started = asyncio.Event()

        class _SlowTool:
            name = "Slow"
            description = "Blocks until cancelled"
            risk_tier = "read_only"
            parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

            async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
                child_started.set()
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    events_order.append("child_cancelled")
                    raise
                return "never"

        async def _cross_close() -> None:
            events_order.append("client_closed")

        parent_create = AsyncMock(
            return_value=_tool_stream(
                "p1",
                "Subagent",
                json.dumps({"prompt": "wait", "model": "openai:gpt-4o-mini"}),
            )
        )
        child_create = AsyncMock(return_value=_tool_stream("s1", "Slow", "{}"))
        base_client = _fake_client(parent_create, api_key="or-key")
        cross_client = _fake_client(child_create, api_key="oa-key", close_mock=_cross_close)

        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=ToolRegistry([SubagentTool(), _SlowTool()]),
            client=base_client,  # type: ignore[arg-type]
            client_factory=lambda _cfg: cross_client,  # type: ignore[arg-type]
        )

        async def _run_and_cancel() -> None:
            session = harness.create_session(include_user_global=False)
            session.add_user_message("delegate")
            task = asyncio.create_task(harness.run(session, include_user_global=False))
            await asyncio.wait_for(child_started.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run_and_cancel())
        assert events_order == ["child_cancelled", "client_closed"]

    def test_enforces_max_nesting_depth(self, tmp_path: Path) -> None:
        nested_call = json.dumps({"prompt": "go deeper"})
        create = AsyncMock(
            side_effect=[
                _tool_stream(f"d{i}", "Subagent", nested_call)
                for i in range(DEFAULT_MAX_SUBAGENT_DEPTH)
            ]
            + [_text_stream(f"done-{i}") for i in range(DEFAULT_MAX_SUBAGENT_DEPTH)]
        )
        client = _fake_client(create)
        config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "test-key"})
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            registry=build_default_registry(),
            client=client,  # type: ignore[arg-type]
        )
        runner = harness.make_subagent_runner(client=client, include_user_global=False)  # type: ignore[arg-type]
        ctx = ToolContext(
            workspace_root=tmp_path, subagent_runner=runner, include_user_global=False
        )

        result = asyncio.run(build_default_registry().dispatch("Subagent", nested_call, ctx))

        assert result == f"done-{DEFAULT_MAX_SUBAGENT_DEPTH - 1}"
        assert create.await_count == DEFAULT_MAX_SUBAGENT_DEPTH * 2
        deepest_reply_messages = create.call_args_list[DEFAULT_MAX_SUBAGENT_DEPTH].kwargs[
            "messages"
        ]
        assert (
            f"maximum subagent nesting depth ({DEFAULT_MAX_SUBAGENT_DEPTH}) exceeded"
            in deepest_reply_messages[-1]["content"]
        )

    def test_is_known_model_rejects_inactive_provider(self, tmp_path: Path) -> None:
        base_config = _make_config(tmp_path, {"OPENROUTER_API_KEY": "or-key"})
        config = replace(
            base_config,
            enabled_providers=frozenset({"openrouter"}),
            models={
                "openrouter:active-model": ModelSpec(id="active-model", provider="openrouter"),
                "openai:gpt-4o-mini": ModelSpec(id="gpt-4o-mini", provider="openai"),
            },
        )
        assert is_known_model(config, "openrouter", "active-model") is True
        assert is_known_model(config, "openai", "gpt-4o-mini") is False

    def test_drain_subagent_events_avoids_double_error_prefix(self) -> None:
        async def _events_prefixed():
            yield TurnError(turn=1, message="Error: no choices in response", cause="empty_choices")

        async def _events_plain():
            yield TurnError(turn=1, message="Reached max turns (2).", cause="max_turns")

        assert (
            asyncio.run(_drain_subagent_events(_events_prefixed(), report_errors=True))
            == "Error: no choices in response"
        )
        assert (
            asyncio.run(_drain_subagent_events(_events_plain(), report_errors=True))
            == "Error: Reached max turns (2)."
        )
