"""Launch Wave 31 in the Host R WSL1 CPU environment."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from tmt.runtime.w31_code_distractor_benchmark import ARMS, Hyperparams, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--batch-mult', type=int)
    parser.add_argument('--per-cell', type=int)
    args = parser.parse_args()
    overrides = {
        name: getattr(args, name) for name in ('updates', 'batch_mult', 'per_cell')
        if getattr(args, name) is not None
    }
    if args.mode == 'held_out' and (
        overrides or args.seeds is not None or args.arms is not None or args.workers != 4
    ):
        parser.error('held-out mode accepts only --out and --workers 4')
    run_benchmark(
        args.mode, args.out, args.workers, hp=replace(Hyperparams(), **overrides),
        seeds=args.seeds, arms=ARMS if args.arms is None else tuple(args.arms),
    )


if __name__ == '__main__':
    main()
