#!/usr/bin/env python3
"""Run the frozen Wave 25 report with absent unlearning counters read as zero.

The frozen report indexes the replaced-replay and suppressed-arrival counters directly, but a scheduler that
never unlearns leaves its counter empty, so the frozen report raises KeyError on R12-GateOnly rows. This wrapper
was added after the freeze, outside src/ and test/. It leaves the frozen report and the raw artifacts untouched.
Digests are still computed from the original bytes. Only the parsed rows gain explicit zero counters.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

from tmt.runtime import distraction_trust_report as frozen


COUNTERS = ('replaced_replays', 'suppressed_incoming', 'suppressed_steps')


def loads_with_zero_counters(payload):
    result = json.loads(payload)
    for row in result['rows']:
        if 'unlearning' in row:
            row['unlearning'] = {**dict.fromkeys(COUNTERS, 0), **row['unlearning']}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, nargs=5)
    args = parser.parse_args()
    frozen.json = SimpleNamespace(loads=loads_with_zero_counters)
    frozen.report(args.raw)


if __name__ == '__main__':
    main()
