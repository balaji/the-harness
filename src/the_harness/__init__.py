from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from the_harness.app import run_tui, the_loop
from the_harness.logging import configure_logging
from the_harness.runtime import PermissionMode

if TYPE_CHECKING:
    from collections.abc import Sequence

NON_TTY_ERROR = 'Error: Interactive TUI requires a TTY on stdin and stdout. Pass -p "<prompt>" for headless mode.\n'


def run() -> None:
    """Parse CLI arguments from ``sys.argv`` and dispatch to headless or TUI mode."""
    main()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run headless mode (``-p``) or interactive TUI."""
    configure_logging()
    args = _build_parser().parse_args(argv)
    if args.p is not None:
        the_loop(args)
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.stderr.write(NON_TTY_ERROR)
        sys.stderr.flush()
        raise SystemExit(2)
    run_tui(args)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-p",
        default=None,
        help="Run a single prompt headlessly instead of launching the interactive TUI",
    )
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument(
        "--permission-mode",
        choices=[mode.value for mode in PermissionMode],
        default=PermissionMode.ask.value,
        help="Permission mode controlling tool approvals (default: ask)",
    )
    return p
