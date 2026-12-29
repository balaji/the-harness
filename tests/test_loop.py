import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import httpx2
from openai import APIError

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import DEFAULT_REQUEST_TIMEOUT_SECONDS, load_config

if TYPE_CHECKING:
    import pytest


async def _stream(chunks: list[Any]) -> Any:
    for chunk in chunks:
        yield chunk


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[Any] | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None, model_extra=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _load_isolated_config() -> Any:
    return load_config(
        env={},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


class TestLoop:
    def test_api_error_is_reported(
        self,
        mock_api_key: None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        config = _load_isolated_config()
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                side_effect=APIError(
                    "boom",
                    request,
                    body=None,
                )
            )
            result = app.the_loop(argparse.Namespace(p="hi"), config=config)

        captured = capsys.readouterr()
        assert result is None
        assert "Error calling model" in captured.err
        assert mock_client.call_args.kwargs["timeout"] == DEFAULT_REQUEST_TIMEOUT_SECONDS

    def test_tool_calls_are_logged(
        self,
        mock_api_key: None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        tool_call = SimpleNamespace(
            index=0,
            id="call_1",
            type="function",
            function=SimpleNamespace(name="Bash", arguments='{"command": "echo hi"}'),
            model_extra=None,
        )
        responses = [
            _stream([_chunk(tool_calls=[tool_call], finish_reason="tool_calls")]),
            _stream([_chunk(content="do"), _chunk(content="ne", finish_reason="stop")]),
        ]
        config = _load_isolated_config()
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(side_effect=responses)
            result = app.the_loop(
                argparse.Namespace(p="hi", permission_mode="full_auto", verbose=True),
                config=config,
            )

        assert result == "done"
        captured = capsys.readouterr()
        assert captured.out == "done\n"
        assert "[tool] Bash" in captured.err
        assert "hi" in captured.err

    def test_streams_text_deltas_incrementally(
        self,
        mock_api_key: None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        chunks = [
            _chunk(content="one "),
            _chunk(content="two "),
            _chunk(content="three", finish_reason="stop"),
        ]
        config = _load_isolated_config()
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_stream(chunks)
            )
            result = app.the_loop(argparse.Namespace(p="count"), config=config)

        assert result == "one two three"
        assert capsys.readouterr().out == "one two three\n"
