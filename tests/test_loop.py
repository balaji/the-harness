import argparse
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import APIError
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from the_harness import app
from the_harness.config import DEFAULT_REQUEST_TIMEOUT_SECONDS, load_config


class TestLoop:
    def test_api_error_is_reported(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        config = load_config(env={"OPENROUTER_API_KEY": "test-key"})
        with patch.object(app, "AsyncOpenAI") as mock_client:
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
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        tool_message = ChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id="call_1",
                    type="function",
                    function=Function(name="Bash", arguments='{"command": "echo hi"}'),
                )
            ],
        )
        done = ChatCompletionMessage(role="assistant", content="done")
        responses = [
            SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="tool_calls", message=tool_message)]
            ),
            SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=done)]),
        ]
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        config = load_config(env={"OPENROUTER_API_KEY": "test-key"})
        with patch.object(app, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(side_effect=responses)
            result = app.the_loop(argparse.Namespace(p="hi"), config=config)

        assert result == "done"
        logged = capsys.readouterr().err
        assert "[tool] Bash" in logged
        assert "hi" in logged
