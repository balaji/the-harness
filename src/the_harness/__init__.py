from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from the_harness.app import run_tui, the_loop
from the_harness.headless import EXIT_INVALID_ARGS, OUTPUT_FORMATS, write_stderr_line
from the_harness.logging import (
    configure_logging,
    format_logging_oserror,
    resolve_cli_log_level,
)
from the_harness.runtime import DEFAULT_PERMISSION_MODE, PermissionMode

if TYPE_CHECKING:
    from collections.abc import Sequence

NON_TTY_ERROR = 'Error: Interactive TUI requires a TTY on stdin and stdout. Pass -p "<prompt>" for headless mode.\n'


def run() -> None:
    """Parse CLI arguments from ``sys.argv`` and dispatch to headless or TUI mode."""
    main()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run headless mode (``-p``) or interactive TUI."""
    args = _build_parser().parse_args(argv)
    level = resolve_cli_log_level(verbose=args.verbose, debug=args.debug)
    try:
        configure_logging(level=level, log_file=args.log_file, trace_file=args.trace_file)
    except OSError as exc:
        write_stderr_line(format_logging_oserror(exc, args.log_file, args.trace_file))
        raise SystemExit(EXIT_INVALID_ARGS) from exc
    if args.p is not None:
        if args.continue_session or args.resume:
            write_stderr_line("Error: -c/--continue and -r/--resume cannot be used with -p.")
            raise SystemExit(EXIT_INVALID_ARGS)
        the_loop(args, exit_on_nonzero=True, read_stdin=True)
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.stderr.write(NON_TTY_ERROR)
        sys.stderr.flush()
        raise SystemExit(EXIT_INVALID_ARGS)
    run_tui(args)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-p",
        nargs="?",
        const="",
        default=None,
        help="Run a single prompt headlessly (reads piped stdin when non-TTY)",
    )
    session_group = p.add_mutually_exclusive_group()
    session_group.add_argument(
        "-c",
        "--continue",
        dest="continue_session",
        action="store_true",
        default=False,
        help="Continue the most recent saved session for the current workspace",
    )
    session_group.add_argument(
        "-r",
        "--resume",
        action="store_true",
        default=False,
        help="Open an interactive picker to resume a saved session for the current workspace",
    )
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument(
        "--permission-mode",
        choices=[mode.value for mode in PermissionMode],
        default=DEFAULT_PERMISSION_MODE.value,
        help=f"Permission mode controlling tool approvals (default: {DEFAULT_PERMISSION_MODE.value})",
    )
    p.add_argument(
        "--sandbox",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable OS-level command sandboxing for Bash (sandbox-exec on macOS, bwrap on Linux)",
    )
    p.add_argument(
        "--output-format",
        choices=list(OUTPUT_FORMATS),
        default="text",
        help="Headless output format: text, json, or stream-json (default: text)",
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum number of agent turns before stopping (headless) or prompting to continue (TUI)",
    )
    p.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Maximum estimated USD spend in headless mode (skipped for unpriced models)",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable INFO logs on stderr and verbose CLI progress output",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable DEBUG logs (overrides --verbose); third-party loggers stay quiet",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Write formatted logs to the given file path (creates parent directories)",
    )
    p.add_argument(
        "--trace-file",
        default=None,
        help="Write redacted structured JSONL API turn, retry, and tool timing logs to the given file path (creates parent directories)",
    )
    return p
