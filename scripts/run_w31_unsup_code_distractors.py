"""Run the Wave 31 label-free D#52 experiment on Host R WSL1 Ubuntu."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from tmt.runtime.w31_unsup_code_distractors import ARMS, Hyperparams, run_benchmark


def worker_count(value):
    workers = int(value)
    if not 1 <= workers <= 4:
        raise argparse.ArgumentTypeError('workers must be between 1 and 4')
    return workers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=worker_count, default=4)
    parser.add_argument('--freeze')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    parser.add_argument('--budget-weight', type=float)
    parser.add_argument('--target-rate', type=float)
    parser.add_argument('--hard-budget', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--cache-weight', type=float)
    parser.add_argument('--aligned-init', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--cutoff-milli', type=int)
    parser.add_argument('--threshold-milli', type=int)
    parser.add_argument('--margin-milli', type=int)
    args = parser.parse_args(argv)
    overrides = {
        key: getattr(args, key) for key in (
            'updates', 'per_cell', 'budget_weight', 'target_rate', 'hard_budget', 'cache_weight', 'aligned_init',
            'cutoff_milli', 'threshold_milli', 'margin_milli',
        )
        if getattr(args, key) is not None
    }
    if args.mode == 'held_out' and (overrides or args.arms or not args.freeze):
        parser.error('held-out mode requires --freeze and accepts no grid overrides')
    if args.mode == 'dev' and args.freeze:
        parser.error('--freeze is for held-out mode')
    run_benchmark(
        args.mode, args.out, args.workers, hp=replace(Hyperparams(), **overrides),
        arms=ARMS if args.arms is None else tuple(args.arms), freeze=args.freeze,
    )


if __name__ == '__main__':
    main()
