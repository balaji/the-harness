import argparse

from the_harness.app import the_loop


def run() -> None:
    """Parse CLI arguments and run the agent loop."""
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    the_loop(p.parse_args())
