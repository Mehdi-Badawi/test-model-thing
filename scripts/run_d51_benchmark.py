from __future__ import annotations

import argparse
from pathlib import Path

from tmt.runtime.d51_diffusion_blocks import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    D51Hyperparams,
    run_d51_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description = 'Wave 26 D#51: DiffusionBlocks (K=2) & DiLoCo int8 on Non-Transformer vs Transformer Stacks',
    )
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--workers', type = int, default = 3)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock-path', type = Path, default = Path('runs/held_out_w26_d51.lock'))
    parser.add_argument('--lr', type = float, default = 5e-3)
    parser.add_argument('--updates', type = int, default = 160)
    parser.add_argument('--batch-mult', type = int, default = 2)
    parser.add_argument('--inner-steps', type = int, default = 10)
    parser.add_argument('--diff-bridge-weight', type = float, default = 1.0)
    parser.add_argument('--diff-local-ce-weight', type = float, default = 0.25)
    args = parser.parse_args()

    seeds = tuple(args.seeds) if args.seeds is not None else (
        DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS
    )
    hp = D51Hyperparams(
        lr = args.lr,
        updates = args.updates,
        batch_mult = args.batch_mult,
        diloco_inner_steps = args.inner_steps,
        diff_bridge_weight = args.diff_bridge_weight,
        diff_local_ce_weight = args.diff_local_ce_weight,
    )
    payload = run_d51_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        lock_path = args.lock_path if args.mode == 'held_out' else None,
        hp = hp,
        workers = args.workers,
    )
    summary = payload['summary']
    print(
        f"Completed {args.mode} in {payload['wall_sec']:.1f}s | "
        f"param_spread={summary['param_spread']*100:.2f}% | output={args.output}",
        flush = True,
    )


if __name__ == '__main__':
    main()
