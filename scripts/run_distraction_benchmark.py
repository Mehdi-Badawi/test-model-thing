#!/usr/bin/env python3
"""Run the synthetic distraction benchmark from a source checkout."""
import argparse

from tmt.cli.commands import DISTRACTION_BENCHMARK, argument
from tmt.cli.handlers import handle_distraction_benchmark
from tmt.util.validation import ValidationError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    argument(parser, DISTRACTION_BENCHMARK)
    args = parser.parse_args()
    try:
        handle_distraction_benchmark(args, parser)
    except (ValidationError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
