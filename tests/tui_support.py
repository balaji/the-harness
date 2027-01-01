from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.config import ModelSpec, load_config
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tools import ToolRegistry
from the_harness.tui import HarnessTuiApp

if TYPE_CHECKING:
    import asyncio

    from the_harness.config import Config
    from the_harness.tui.notifications import TerminalNotifier


_DEFAULT_TEST_MODELS: dict[str, ModelSpec] = {
    "openrouter:anthropic/claude-haiku-4.5": ModelSpec(
        id="anthropic/claude-haiku-4.5",
        provider="openrouter",
        context_window=200_000,
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
        cache_read_cost_per_million=0.1,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
}


def make_config(
    *,
    provider: str = "openrouter",
    model: str = "anthropic/claude-haiku-4.5",
    models: dict[str, ModelSpec] | None = None,
) -> Config:
    """Build an isolated test ``Config`` without reading user or project TOML files."""
    base = load_config(
        cwd=Path("/nonexistent/workspace"),
        env={"OPENROUTER_API_KEY": "test-key", "OPENAI_API_KEY": "test-key"},
        cli_overrides={"provider": provider, "model": model},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        user_hooks_path=Path("/nonexistent/hooks.json"),
        user_mcp_path=Path("/nonexistent/mcp_config.json"),
        trusted_workspaces_path=Path("/nonexistent/trusted_workspaces.json"),
    )
    return replace(base, models=dict(_DEFAULT_TEST_MODELS) if models is None else models)


def make_chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> Any:
    """Build a fake streaming chat-completion chunk."""
    model_extra = {"reasoning": reasoning} if reasoning is not None else None
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        refusal=None,
        model_extra=model_extra,
    )
    choices = (
        []
        if finish_reason is None and content is None and reasoning is None and tool_calls is None
        else [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    )
    return SimpleNamespace(choices=choices, usage=usage)


def make_usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> Any:
    """Build a fake completion usage payload."""
    details = SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens else None
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=details,
    )


class FakeStreamClient:
    """Minimal fake async streaming OpenAI client for offline TUI tests."""

    def __init__(self, responses: list[list[Any]], gate: asyncio.Event | None = None) -> None:
        self._responses = list(responses)
        self._gate = gate
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        chunks = self._responses.pop(0)

        async def _gen() -> Any:
            if self._gate is not None:
                await self._gate.wait()
            for item in chunks:
                if isinstance(item, Exception):
                    raise item
                yield item

        return _gen()


class RecordingWriteTool:
    """Fake ``Write`` tool that records invocations without writing to disk."""

    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        """Record ``args`` and return a stub write summary."""
        self.calls.append(args)
        return "wrote"


def make_app(
    tmp_path: Path,
    client: Any,
    *,
    config: Config | None = None,
    permission_mode: PermissionMode = PermissionMode.ask,
    registry: ToolRegistry | None = None,
    history_path: Path | None = None,
    shell_timeout_seconds: int = 60,
    git_branch_detector: Any = lambda _root: "main",
    clock: Any = time.monotonic,
    user_config_dir: Path | None = None,
    include_user_global: bool = False,
    notifier: TerminalNotifier | None = None,
) -> HarnessTuiApp:
    """Construct a ``HarnessTuiApp`` wired to a fake client and temporary workspace."""
    harness = Harness(
        config=config or make_config(),
        workspace_root=tmp_path,
        registry=registry if registry is not None else ToolRegistry(),
        permission_policy=PermissionPolicy(mode=permission_mode),
        client=client,
    )
    return HarnessTuiApp(
        harness,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
        history_path=tmp_path / "history.jsonl" if history_path is None else history_path,
        shell_timeout_seconds=shell_timeout_seconds,
        git_branch_detector=git_branch_detector,
        clock=clock,
        notifier=notifier,
    )
