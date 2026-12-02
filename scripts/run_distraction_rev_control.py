#!/usr/bin/env python3
"""Calibrate, execute once, or report the Wave 24 matrix."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from tmt.runtime.distraction_rev_control import HELD_OUT_SEEDS, MINIMUM_SUPPORT, calibrate, run_seed
from tmt.runtime.distraction_rev_control_report import report, verify_freeze


REPOSITORY = Path(__file__).resolve().parents[1]


def write_json(path, result):
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


def held_out(seed, freeze, output):
    result = run_seed('held-out', seed, lambda line: print(line, flush=True))
    write_json(output / f'held-out-{seed}.json', {**result, 'freeze_commit': freeze})


def run_once(freeze, workers):
    verify_freeze(freeze, REPOSITORY)
    output = REPOSITORY / 'runs' / 'wave24-held-out'
    # The fixed directory is an exclusive, persistent start marker, including
    # if any worker fails. Reporting can be repeated without running models.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'started.json', {'freeze_commit': freeze, 'seeds': HELD_OUT_SEEDS, 'workers': workers})
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
            futures = [executor.submit(held_out, seed, freeze, output) for seed in HELD_OUT_SEEDS]
            for future in futures:
                future.result()
    finally:
        verify_freeze(freeze, REPOSITORY)
    write_json(output / 'complete.json', {'freeze_commit': freeze, 'seeds': HELD_OUT_SEEDS})


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    tune = modes.add_parser('calibrate')
    tune.add_argument('--output', type=Path, required=True)
    execute = modes.add_parser('held-out')
    execute.add_argument('--freeze-commit', required=True)
    execute.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5), default=3)
    summarize = modes.add_parser('report')
    summarize.add_argument('raw', type=Path, nargs=len(HELD_OUT_SEEDS))
    args = parser.parse_args()
    if args.mode == 'calibrate':
        result = calibrate()
        if result['selected'] != MINIMUM_SUPPORT:
            parser.error(f'calibration selected {result["selected"]}, frozen constant is {MINIMUM_SUPPORT}')
        write_json(args.output, result)
    elif args.mode == 'held-out':
        run_once(args.freeze_commit, args.workers)
    else:
        report(args.raw)


if __name__ == '__main__':
    main()
