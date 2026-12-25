import argparse

from the_harness.app import the_loop


def run() -> None:
    """Parse CLI arguments and run the agent loop."""
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    the_loop(p.parse_args())
