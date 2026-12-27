import argparse

from the_harness.app import the_loop
from the_harness.logging import configure_logging
from the_harness.runtime import PermissionMode


def run() -> None:
    """Parse CLI arguments and run the agent loop."""
    configure_logging()
    the_loop(_build_parser().parse_args())


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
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
