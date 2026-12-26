import argparse

from the_harness.app import the_loop
from the_harness.logging import configure_logging


def run() -> None:
    """Parse CLI arguments and run the agent loop."""
    configure_logging()
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    the_loop(p.parse_args())
