#!/usr/bin/env python3
"""Calibrate, run or report the Wave 22 BPE prose experiment."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tmt.runtime.distraction_conflict import MINIMUM_SUPPORT, SEEDS, calibrate, run_seed, validate_seed
from tmt.runtime.distraction_conflict_report import report, verify_freeze


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    tune = modes.add_parser('calibrate')
    tune.add_argument('--output', type=Path, required=True)
    run = modes.add_parser('run')
    run.add_argument('--split', choices=SEEDS, required=True)
    run.add_argument('--seed', type=int, required=True)
    run.add_argument('--freeze-commit')
    run.add_argument('--output', type=Path, required=True)
    summarize = modes.add_parser('report')
    summarize.add_argument('raw', type=Path, nargs=len(SEEDS['held-out']))
    args = parser.parse_args()
    if args.mode == 'report':
        report(args.raw)
        return
    if args.output.exists():
        parser.error('output file already exists')
    if args.mode == 'calibrate':
        result = calibrate()
        if result['selected'] != MINIMUM_SUPPORT:
            parser.error(f'calibration selected {result["selected"]}, frozen constant is {MINIMUM_SUPPORT}')
    else:
        try:
            validate_seed(args.split, args.seed)
            if args.split == 'held-out':
                verify_freeze(args.freeze_commit, Path(__file__).resolve().parents[1])
            elif args.freeze_commit is not None:
                raise ValueError('freeze SHA is used only for held-out runs')
        except ValueError as error:
            parser.error(str(error))
        result = run_seed(args.split, args.seed, lambda line: print(line, flush=True))
        result['freeze_commit'] = args.freeze_commit
    with args.output.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
