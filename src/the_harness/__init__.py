import argparse

from the_harness.app import the_loop


def run() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    the_loop(p.parse_args())
