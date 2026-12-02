from __future__ import annotations

import argparse
from pathlib import Path

from tmt.runtime.d47_deterministic_int_byzantine import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    D47Hyperparams,
    active_calibration,
    run_d47_benchmark,
    run_d47_calibration,
)


def _hyperparams(args: argparse.Namespace) -> D47Hyperparams:
    return D47Hyperparams(
        lr = args.lr,
        updates = args.updates,
        batch_mult = args.batch_mult,
        inner_steps = args.inner_steps,
        outer_lr = args.outer_lr,
        eval_assoc_count = args.eval_assoc,
        eval_multihop_count = args.eval_multihop,
        eval_prose_docs = args.eval_prose,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description = 'Wave 27 D#47: deterministic integer DiLoCo and Byzantine screens',
    )
    parser.add_argument('--mode', choices = ('calibrate', 'dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--workers', type = int, default = 1)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock-path', type = Path, default = Path('runs/held_out_w27_d47_det_byz.lock'))
    parser.add_argument('--lr', type = float, default = 5e-3)
    parser.add_argument('--updates', type = int, default = 24)
    parser.add_argument('--batch-mult', type = int, default = 1)
    parser.add_argument('--inner-steps', type = int, default = 6)
    parser.add_argument('--outer-lr', type = float, default = 1.0)
    parser.add_argument('--eval-assoc', type = int, default = 16)
    parser.add_argument('--eval-multihop', type = int, default = 16)
    parser.add_argument('--eval-prose', type = int, default = 4)
    args = parser.parse_args()

    hp = _hyperparams(args)
    if args.mode == 'calibrate':
        seeds = tuple(args.seeds) if args.seeds is not None else DEV_SEEDS
        payload = run_d47_calibration(seeds = seeds, output_path = args.output, hp = hp)
        print(
            f"Calibrated in {payload['wall_sec']:.1f}s | output={args.output}",
            flush = True,
        )
        return

    seeds = tuple(args.seeds) if args.seeds is not None else (
        DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS
    )
    payload = run_d47_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        lock_path = args.lock_path if args.mode == 'held_out' else None,
        hp = hp,
        calibration = active_calibration(),
        workers = args.workers,
    )
    summary = payload['summary']
    print(
        f"Completed {args.mode} in {payload['wall_sec']:.1f}s | "
        f"param_spread={summary['param_spread'] * 100:.2f}% | output={args.output}",
        flush = True,
    )


if __name__ == '__main__':
    main()
