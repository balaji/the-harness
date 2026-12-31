from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from the_harness.utils.redaction import redact_secrets, redact_value

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

PACKAGE_LOGGER_NAME = "the_harness"
TRACE_LOGGER_NAME = "the_harness.telemetry"
TELEMETRY_PAYLOAD_ATTR = "telemetry_payload"
DEFAULT_LOG_LEVEL = logging.WARNING
DEFAULT_THIRD_PARTY_LEVEL = logging.WARNING
DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
NOISY_THIRD_PARTY_LOGGERS: tuple[str, ...] = ("openai", "httpx", "httpx2", "httpcore")

_EXCEPTION_FORMATTER = logging.Formatter()


class SecretRedactionFilter(logging.Filter):
    """Scrub known secrets and common token patterns from log records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact secrets from message, exception, stack info, and telemetry payload fields."""
        self._redact_message(record)
        self._redact_exception(record)
        self._redact_stack_info(record)
        self._redact_telemetry_payload(record)
        return True

    def set_secrets(self, secrets: Iterable[str]) -> None:
        """Replace the literal secret values scrubbed by this filter."""
        self._secrets = tuple(secrets)

    def add_secrets(self, secrets: Iterable[str]) -> None:
        """Merge additional literal secret values into this filter."""
        self._secrets = tuple(dict.fromkeys((*self._secrets, *secrets)))

    def _redact_message(self, record: logging.LogRecord) -> None:
        try:
            formatted = record.getMessage()
        except TypeError, ValueError:
            record.msg = redact_secrets(str(record.msg), self._secrets)
            record.args = self._redact_args(record.args)
            return
        record.msg = redact_secrets(formatted, self._secrets)
        record.args = None

    def _redact_args(self, args: object) -> object:
        if args is None:
            return None
        if isinstance(args, dict):
            return {key: self._redact_arg_value(val) for key, val in args.items()}
        if isinstance(args, tuple):
            return tuple(self._redact_arg_value(item) for item in args)
        return self._redact_arg_value(args)

    def _redact_arg_value(self, value: object) -> object:
        if isinstance(value, (str, BaseException)):
            return redact_secrets(str(value), self._secrets)
        if value is None or isinstance(value, (int, float, bool)):
            return value
        return redact_secrets(str(value), self._secrets)

    def _redact_exception(self, record: logging.LogRecord) -> None:
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text, self._secrets)
            record.exc_info = None
            return
        if (
            isinstance(record.exc_info, tuple)
            and len(record.exc_info) == 3
            and record.exc_info[0] is not None
        ):
            formatted = _EXCEPTION_FORMATTER.formatException(record.exc_info)
            record.exc_text = redact_secrets(formatted, self._secrets)
            record.exc_info = None

    def _redact_stack_info(self, record: logging.LogRecord) -> None:
        if isinstance(record.stack_info, str) and record.stack_info:
            record.stack_info = redact_secrets(record.stack_info, self._secrets)

    def _redact_telemetry_payload(self, record: logging.LogRecord) -> None:
        payload = getattr(record, TELEMETRY_PAYLOAD_ATTR, None)
        if payload is not None:
            setattr(record, TELEMETRY_PAYLOAD_ATTR, redact_value(payload, self._secrets))


class _TelemetryPayloadFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, TELEMETRY_PAYLOAD_ATTR, None) is not None


class _NonTelemetryFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, TELEMETRY_PAYLOAD_ATTR, None) is None


class _JsonlTelemetryFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, TELEMETRY_PAYLOAD_ATTR, None)
        return (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )


class _HarnessStreamHandler(logging.StreamHandler):
    def __init__(self, stream: TextIO | None = None) -> None:
        self._explicit_stream = stream
        self._suppressed = False
        super().__init__(sys.stderr if stream is None else stream)

    @property
    def is_suppressed(self) -> bool:
        return self._suppressed

    def targets_stderr(self) -> bool:
        return self._explicit_stream is None or self._explicit_stream is sys.stderr

    def set_suppressed(self, *, suppressed: bool) -> None:
        self._suppressed = suppressed

    def emit(self, record: logging.LogRecord) -> None:
        if self._suppressed and self.targets_stderr():
            return
        if self._explicit_stream is None:
            self.stream = sys.stderr
        super().emit(record)

    def flush(self) -> None:
        if self._suppressed and self.targets_stderr():
            return
        if self._explicit_stream is None:
            self.stream = sys.stderr
        super().flush()

    def set_target_stream(self, stream: TextIO | None) -> None:
        self._explicit_stream = stream
        self.setStream(sys.stderr if stream is None else stream)


class _HarnessFileHandler(logging.FileHandler):
    def __init__(self, path: Path) -> None:
        self.target_path = path
        super().__init__(path, encoding="utf-8")


class _HarnessTraceHandler(logging.FileHandler):
    def __init__(self, path: Path) -> None:
        self.target_path = path
        super().__init__(path, mode="a", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def resolve_cli_log_level(*, verbose: bool = False, debug: bool = False) -> int:
    """Resolve the package log level from ``--verbose`` and ``--debug`` CLI flags."""
    if debug:
        return logging.DEBUG
    if verbose:
        return logging.INFO
    return DEFAULT_LOG_LEVEL


def configure_logging(  # noqa: PLR0913
    level: int | str = DEFAULT_LOG_LEVEL,
    *,
    stream: TextIO | None = None,
    log_file: str | Path | None = None,
    trace_file: str | Path | None = None,
    secrets: Iterable[str] = (),
    third_party_level: int | str | None = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
) -> logging.Logger:
    """Configure the ``the_harness`` logger hierarchy idempotently."""
    resolved_level = _resolve_level(level)
    resolved_third_party = (
        max(resolved_level, DEFAULT_THIRD_PARTY_LEVEL)
        if third_party_level is None
        else _resolve_level(third_party_level)
    )
    formatter = logging.Formatter(fmt, datefmt=datefmt)
    _sync_trace_handler(logging.getLogger(TRACE_LOGGER_NAME), trace_file, secrets)
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    package_logger.setLevel(resolved_level)

    file_handler = _sync_file_handler(package_logger, log_file, formatter, secrets)
    stream_handler = _get_or_create_handler(package_logger, stream)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    _set_redaction_filter(stream_handler, secrets)
    _ensure_non_telemetry_filter(stream_handler)
    if file_handler is not None:
        file_handler.setLevel(resolved_level)
        _ensure_non_telemetry_filter(file_handler)
    _configure_third_party_loggers(resolved_third_party)
    return package_logger


def is_logging_configured() -> bool:
    """Return whether the managed ``the_harness`` stream handler is attached."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    return any(isinstance(handler, _HarnessStreamHandler) for handler in package_logger.handlers)


def format_logging_oserror(
    exc: OSError,
    log_file: str | None,
    trace_file: str | None,
) -> str:
    """Format an ``OSError`` from ``configure_logging()`` naming the failing file option."""
    filename = exc.filename
    if trace_file is not None and log_file is not None and filename is not None:
        failed_path = Path(os.fsdecode(filename)).resolve(strict=False)
        trace_path = Path(trace_file).resolve(strict=False)
        log_path = Path(log_file).resolve(strict=False)
        if failed_path == trace_path or (
            trace_path.is_relative_to(failed_path) and not log_path.is_relative_to(failed_path)
        ):
            return f"Error: Unable to open trace file '{trace_file}': {exc}"
        return f"Error: Unable to open log file '{log_file}': {exc}"
    if trace_file is not None and log_file is None:
        return f"Error: Unable to open trace file '{trace_file}': {exc}"
    return f"Error: Unable to open log file '{log_file}': {exc}"


def is_trace_logging_configured() -> bool:
    """Return whether the managed ``the_harness.telemetry`` JSONL trace handler is attached."""
    trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
    return any(isinstance(handler, _HarnessTraceHandler) for handler in trace_logger.handlers)


def add_logging_secrets(secrets: Iterable[str]) -> None:
    """Register additional literal secret values on all managed log redaction filters."""
    cleaned = tuple(item.strip() for item in secrets if isinstance(item, str) and item.strip())
    if not cleaned:
        return
    managed_types = (_HarnessStreamHandler, _HarnessFileHandler, _HarnessTraceHandler)
    for logger_name in (PACKAGE_LOGGER_NAME, TRACE_LOGGER_NAME):
        target_logger = logging.getLogger(logger_name)
        for handler in target_logger.handlers:
            if not isinstance(handler, managed_types):
                continue
            for log_filter in handler.filters:
                if isinstance(log_filter, SecretRedactionFilter):
                    log_filter.add_secrets(cleaned)


@contextmanager
def suppress_stderr_logging() -> Iterator[None]:
    """Suppress stderr log output while keeping logger propagation intact."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers: list[tuple[_HarnessStreamHandler, bool]] = []
    null_attachments: list[tuple[logging.Logger, logging.NullHandler]] = []

    for handler in package_logger.handlers:
        if isinstance(handler, _HarnessStreamHandler) and handler.targets_stderr():
            saved_handlers.append((handler, handler.is_suppressed))
            handler.set_suppressed(suppressed=True)

    if not package_logger.handlers:
        null_handler = logging.NullHandler()
        package_logger.addHandler(null_handler)
        null_attachments.append((package_logger, null_handler))

    for name in NOISY_THIRD_PARTY_LOGGERS:
        third_party = logging.getLogger(name)
        if not third_party.handlers:
            null_handler = logging.NullHandler()
            third_party.addHandler(null_handler)
            null_attachments.append((third_party, null_handler))

    try:
        yield
    finally:
        for logger_obj, null_handler in reversed(null_attachments):
            logger_obj.removeHandler(null_handler)
        for handler, was_suppressed in reversed(saved_handlers):
            handler.set_suppressed(suppressed=was_suppressed)


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int) and not isinstance(level, bool):
        return level
    if isinstance(level, str):
        mapping = logging.getLevelNamesMapping()
        normalized = level.strip().upper()
        if normalized in mapping:
            return mapping[normalized]
    raise ValueError(f"Invalid log level: {level!r}")


def _get_or_create_handler(
    package_logger: logging.Logger,
    stream: TextIO | None,
) -> _HarnessStreamHandler:
    existing = [h for h in package_logger.handlers if isinstance(h, _HarnessStreamHandler)]
    if existing:
        handler = existing[0]
        handler.set_target_stream(stream)
        for duplicate in existing[1:]:
            package_logger.removeHandler(duplicate)
        return handler
    handler = _HarnessStreamHandler(stream)
    package_logger.addHandler(handler)
    return handler


def _sync_file_handler(
    package_logger: logging.Logger,
    log_file: str | Path | None,
    formatter: logging.Formatter,
    secrets: Iterable[str],
) -> _HarnessFileHandler | None:
    existing = [h for h in package_logger.handlers if isinstance(h, _HarnessFileHandler)]
    if log_file is None:
        for handler in existing:
            package_logger.removeHandler(handler)
            handler.close()
        return None
    target_path = Path(log_file)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    new_handler = _HarnessFileHandler(target_path)
    new_handler.setFormatter(formatter)
    _set_redaction_filter(new_handler, secrets)
    for handler in existing:
        package_logger.removeHandler(handler)
        handler.close()
    package_logger.addHandler(new_handler)
    return new_handler


def _sync_trace_handler(
    trace_logger: logging.Logger,
    trace_file: str | Path | None,
    secrets: Iterable[str],
) -> _HarnessTraceHandler | None:
    existing = [h for h in trace_logger.handlers if isinstance(h, _HarnessTraceHandler)]
    if trace_file is None:
        for handler in existing:
            trace_logger.removeHandler(handler)
            handler.close()
        trace_logger.setLevel(logging.NOTSET)
        return None
    target_path = Path(trace_file)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        len(existing) == 1
        and existing[0].target_path == target_path
        and (existing[0].stream is None or not existing[0].stream.closed)
    ):
        trace_logger.propagate = True
        trace_logger.setLevel(logging.DEBUG)
        _set_redaction_filter(existing[0], secrets)
        return existing[0]
    new_handler = _HarnessTraceHandler(target_path)
    new_handler.setLevel(logging.DEBUG)
    new_handler.setFormatter(_JsonlTelemetryFormatter())
    new_handler.addFilter(_TelemetryPayloadFilter())
    _set_redaction_filter(new_handler, secrets)
    for handler in existing:
        trace_logger.removeHandler(handler)
        handler.close()
    trace_logger.propagate = True
    trace_logger.setLevel(logging.DEBUG)
    trace_logger.addHandler(new_handler)
    return new_handler


def _ensure_non_telemetry_filter(handler: logging.Handler) -> None:
    if not any(isinstance(f, _NonTelemetryFilter) for f in handler.filters):
        handler.addFilter(_NonTelemetryFilter())


def _set_redaction_filter(handler: logging.Handler, secrets: Iterable[str]) -> None:
    incoming = tuple(secrets)
    existing = [f for f in handler.filters if isinstance(f, SecretRedactionFilter)]
    if existing:
        redaction_filter = existing[0]
        if incoming:
            redaction_filter.set_secrets(incoming)
        for duplicate in existing[1:]:
            handler.removeFilter(duplicate)
        return
    handler.addFilter(SecretRedactionFilter(incoming))


def _configure_third_party_loggers(level: int) -> None:
    for name in NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(level)
