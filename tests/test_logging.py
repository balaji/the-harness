import argparse
import asyncio
import io
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import RateLimitError

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.logging import (
    DEFAULT_LOG_LEVEL,
    NOISY_THIRD_PARTY_LOGGERS,
    PACKAGE_LOGGER_NAME,
    TRACE_LOGGER_NAME,
    SecretRedactionFilter,
    configure_logging,
    is_logging_configured,
    resolve_cli_log_level,
    suppress_stderr_logging,
)
from the_harness.runtime import AgentLoop, RetryPolicy, TurnComplete
from the_harness.session import Session
from the_harness.skills.skill import Skill
from the_harness.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Iterator

_REQUEST = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


@pytest.fixture(autouse=True)
def _restore_logging_state() -> Iterator[None]:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
    saved_level = pkg_logger.level
    saved_handlers = list(pkg_logger.handlers)
    saved_filters = list(pkg_logger.filters)
    saved_propagate = pkg_logger.propagate
    saved_trace_level = trace_logger.level
    saved_trace_handlers = list(trace_logger.handlers)
    saved_trace_filters = list(trace_logger.filters)
    saved_trace_propagate = trace_logger.propagate
    saved_third_party = {name: logging.getLogger(name).level for name in NOISY_THIRD_PARTY_LOGGERS}
    pkg_logger.handlers.clear()
    pkg_logger.filters.clear()
    pkg_logger.setLevel(logging.NOTSET)
    trace_logger.handlers.clear()
    trace_logger.filters.clear()
    trace_logger.setLevel(logging.NOTSET)
    try:
        yield
    finally:
        for handler in list(trace_logger.handlers):
            if handler not in saved_trace_handlers:
                handler.close()
        for handler in list(pkg_logger.handlers):
            if handler not in saved_handlers:
                handler.close()
        pkg_logger.handlers.clear()
        pkg_logger.handlers.extend(saved_handlers)
        pkg_logger.filters.clear()
        pkg_logger.filters.extend(saved_filters)
        pkg_logger.setLevel(saved_level)
        pkg_logger.propagate = saved_propagate
        trace_logger.handlers.clear()
        trace_logger.handlers.extend(saved_trace_handlers)
        trace_logger.filters.clear()
        trace_logger.filters.extend(saved_trace_filters)
        trace_logger.setLevel(saved_trace_level)
        trace_logger.propagate = saved_trace_propagate
        for name, level in saved_third_party.items():
            logging.getLogger(name).setLevel(level)


def _config() -> Any:
    return load_config(
        cwd=Path("/nonexistent/workspace"),
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


def _async_stream(chunks: list[Any]) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            yield chunk

    return _gen()


def _chunk(*, content: str | None = None, finish_reason: str | None = None) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=None, refusal=None, model_extra=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


class TestConfigureLogging:
    def test_default_setup_and_third_party_silencing(self) -> None:
        buf = io.StringIO()
        assert is_logging_configured() is False

        pkg_logger = configure_logging(stream=buf)

        assert is_logging_configured() is True
        assert pkg_logger.name == PACKAGE_LOGGER_NAME
        assert pkg_logger.level == DEFAULT_LOG_LEVEL
        assert len(pkg_logger.handlers) == 1
        assert pkg_logger.propagate is True
        for name in NOISY_THIRD_PARTY_LOGGERS:
            assert logging.getLogger(name).level == logging.WARNING

        child = logging.getLogger("the_harness.sample")
        child.debug("hidden debug")
        child.info("hidden info")
        child.warning("visible warn")

        output = buf.getvalue()
        assert "hidden debug" not in output
        assert "hidden info" not in output
        assert "WARNING the_harness.sample: visible warn" in output

    def test_level_resolution_and_third_party_bounds(self) -> None:
        configure_logging(level="info")
        assert logging.getLogger(PACKAGE_LOGGER_NAME).level == logging.INFO
        assert all(logging.getLogger(n).level == logging.WARNING for n in NOISY_THIRD_PARTY_LOGGERS)

        configure_logging(level=logging.DEBUG)
        assert logging.getLogger(PACKAGE_LOGGER_NAME).level == logging.DEBUG
        assert all(logging.getLogger(n).level == logging.WARNING for n in NOISY_THIRD_PARTY_LOGGERS)

        configure_logging(level=logging.ERROR)
        assert all(logging.getLogger(n).level == logging.ERROR for n in NOISY_THIRD_PARTY_LOGGERS)

        configure_logging(level=logging.DEBUG, third_party_level="info")
        assert all(logging.getLogger(n).level == logging.INFO for n in NOISY_THIRD_PARTY_LOGGERS)

        with pytest.raises(ValueError, match="Invalid log level"):
            configure_logging(level="NOT_A_LEVEL")
        with pytest.raises(ValueError, match="Invalid log level"):
            configure_logging(level=True)

    def test_idempotent_reconfiguration_and_dynamic_stderr(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        buf1 = io.StringIO()
        buf2 = io.StringIO()
        pkg_logger = configure_logging(level="info", stream=buf1, secrets=("first-secret",))
        configure_logging(level="debug", stream=buf2, secrets=("second-secret",))

        assert len(pkg_logger.handlers) == 1
        handler = pkg_logger.handlers[0]
        assert sum(isinstance(f, SecretRedactionFilter) for f in handler.filters) == 1

        logging.getLogger("the_harness.dup").info("once only second-secret")
        assert buf1.getvalue() == ""
        assert buf2.getvalue().count("once only") == 1
        assert "second-secret" not in buf2.getvalue()
        assert "[REDACTED]" in buf2.getvalue()

        configure_logging(level="warning")
        logging.getLogger("the_harness.stderr").warning("via stderr")
        assert "via stderr" in capsys.readouterr().err

    def test_resolve_cli_log_level_precedence(self) -> None:
        assert resolve_cli_log_level() == logging.WARNING
        assert resolve_cli_log_level(verbose=True) == logging.INFO
        assert resolve_cli_log_level(debug=True) == logging.DEBUG
        assert resolve_cli_log_level(verbose=True, debug=True) == logging.DEBUG

    def test_log_file_creation_redaction_and_tui_stderr_suppression(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        log_path = tmp_path / "nested" / "dir" / "harness.log"
        configure_logging(
            level="debug",
            log_file=log_path,
            secrets=("custom-file-secret",),
        )
        child = logging.getLogger("the_harness.file_test")

        with suppress_stderr_logging():
            child.debug("tui debug sk-1234567890 custom-file-secret")

        assert capsys.readouterr().err == ""
        content = log_path.read_text(encoding="utf-8")
        assert "DEBUG the_harness.file_test: tui debug" in content
        assert "sk-1234567890" not in content
        assert "custom-file-secret" not in content
        assert "[REDACTED]" in content

        configure_logging(level="warning", log_file=None)
        child.info("after removal")
        assert "after removal" not in log_path.read_text(encoding="utf-8")


class TestSecretRedaction:
    def test_redacts_known_secrets_and_common_patterns(self) -> None:
        buf = io.StringIO()
        configure_logging(
            level="info",
            stream=buf,
            secrets=("my-custom-secret", "not-required"),
        )
        child = logging.getLogger("the_harness.secrets")

        child.info(
            "sk-1234567890 pk-1234567890 rk-1234567890 "
            "AIzaSyAbCdEfGhIjKlMnOpQrStUv Bearer tok_abc123 "
            "api_key=val_xyz token=tok_xyz my-custom-secret not-required"
        )

        out = buf.getvalue()
        for raw in (
            "sk-1234567890",
            "pk-1234567890",
            "rk-1234567890",
            "AIzaSyAbCdEfGhIjKlMnOpQrStUv",
            "tok_abc123",
            "val_xyz",
            "tok_xyz",
            "my-custom-secret",
        ):
            assert raw not in out
        assert "not-required" in out
        assert "[REDACTED]" in out

    def test_redacts_percent_args_dict_args_and_handles_edge_cases(self) -> None:
        buf = io.StringIO()
        configure_logging(level="info", stream=buf, secrets=("dict-secret-val",))
        child = logging.getLogger("the_harness.args")

        child.info("Auth: Bearer %s and api_key=%s", "tok_split_123", "kv_split_456")
        child.info("Dict token=%(token)s", {"token": "dict-secret-val"})
        child.info("Percent literal 100%% %s", "ok")
        child.info("Literal percent in arg: %s", "50% done")

        out = buf.getvalue()
        for raw in ("tok_split_123", "kv_split_456", "dict-secret-val"):
            assert raw not in out
        assert "100% ok" in out
        assert "50% done" in out

        bad_record = logging.LogRecord(
            name="the_harness.args",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Bad format %s %s",
            args=("sk-9876543210",),
            exc_info=None,
        )
        SecretRedactionFilter().filter(bad_record)
        assert bad_record.args == ("[REDACTED]",)

    def test_redacts_exception_tracebacks_and_stack_info(self) -> None:
        buf = io.StringIO()
        redaction_filter = SecretRedactionFilter(secrets=("exc-secret-123",))
        configure_logging(level="error", stream=buf, secrets=("exc-secret-123",))
        child = logging.getLogger("the_harness.exc")

        def _raise_boom() -> None:
            raise RuntimeError("boom with sk-secret-999999 and exc-secret-123")

        try:
            _raise_boom()
        except RuntimeError:
            child.exception("failed", stack_info=True)

        out = buf.getvalue()
        assert "sk-secret-999999" not in out
        assert "exc-secret-123" not in out
        assert "[REDACTED]" in out

        record = logging.LogRecord(
            name="the_harness.exc",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="msg",
            args=(),
            exc_info=None,
            sinfo="stack with Bearer stack_tok_123",
        )
        redaction_filter.filter(record)
        assert record.stack_info == "stack with Bearer [REDACTED]"


class TestOperationalLoggingAndCliInvariants:
    def test_get_lsp_tool_logs_connect_and_error(self, caplog: pytest.LogCaptureFixture) -> None:
        harness = harness_module.Harness(config=_config())
        with (
            caplog.at_level(logging.INFO, logger=harness_module.__name__),
            patch.object(harness_module, "LSPManager", return_value=SimpleNamespace()),
            patch.object(harness_module, "LSPTool", return_value=object()),
        ):
            assert harness._resources.get_lsp_tool() is not None
        assert any(
            r.levelno == logging.INFO and "LSP manager initialized" in r.getMessage()
            for r in caplog.records
        )

        caplog.clear()
        harness = harness_module.Harness(config=_config())
        with (
            caplog.at_level(logging.INFO, logger=harness_module.__name__),
            patch.object(harness_module, "LSPManager", side_effect=RuntimeError("boom")),
        ):
            assert harness._resources.get_lsp_tool() is None
        assert any(
            r.levelno == logging.WARNING
            and "Error initializing LSP manager: boom" in r.getMessage()
            for r in caplog.records
        )

    def test_skill_sync_and_async_log_lifecycle_at_info(
        self, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging()
        skill = Skill(
            name="helper", description="d", path=Path("SKILL.md"), body="go", context="fork"
        )
        assert skill.skill_details("", subagent_runner=lambda _: "ok") == "ok"
        assert capsys.readouterr().err == ""

        async def _async_runner(_: str) -> str:
            return "async ok"

        with caplog.at_level(logging.INFO, logger="the_harness.skills.skill"):
            assert skill.skill_details("", subagent_runner=lambda _: "ok") == "ok"
            assert asyncio.run(skill.resolve("", subagent_runner=_async_runner)) == "async ok"

        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert messages == [
            "[subagent] helper started",
            "[subagent] helper finished",
            "[subagent] helper started",
            "[subagent] helper finished",
        ]

    def test_agent_loop_logs_retry_at_info_without_stderr_noise(
        self, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging()
        response = httpx2.Response(
            429, request=_REQUEST, headers={}, json={"error": {"message": "slow"}}
        )
        err = RateLimitError("slow", response=response, body={"error": {"message": "slow"}})
        items: list[Any] = [err, _async_stream([_chunk(content="ok", finish_reason="stop")])]

        async def _create(**_: Any) -> Any:
            item = items.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        async def _noop_sleep(_: float) -> None:
            return None

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=RetryPolicy(max_retries=2, base_delay=0.1, sleep=_noop_sleep),
        )

        def _run_once() -> list[Any]:
            items.extend([err, _async_stream([_chunk(content="ok", finish_reason="stop")])])

            async def _run() -> list[Any]:
                return [e async for e in loop.run(Session(), "hi")]

            return asyncio.run(_run())

        items.clear()
        events = _run_once()
        assert events[-1] == TurnComplete(turn=1, content="ok", finish_reason="stop")
        assert capsys.readouterr().err == ""

        with caplog.at_level(logging.INFO, logger="the_harness.runtime.loop"):
            _run_once()
        assert any(
            r.levelno == logging.INFO and "Retrying turn 1 (attempt 1/2)" in r.getMessage()
            for r in caplog.records
        )

    def test_cli_the_loop_keeps_clean_stdout_and_stderr(
        self, mock_api_key: None, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_async_stream([_chunk(content="hello", finish_reason="stop")])
            )
            result = app.the_loop(argparse.Namespace(p="hi"), config=_config())

        captured = capsys.readouterr()
        assert result == "hello"
        assert captured.out == "hello\n"
        assert captured.err == ""
