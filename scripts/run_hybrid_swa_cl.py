from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from tmt.runtime.hybrid_swa_cl import (
    CL_ARCHS,
    CL_STRATEGIES,
    HELD_OUT_SEEDS_W26,
    W26CLHyperparams,
    run_w26_cl_benchmark,
)
from tmt.runtime.i48_benchmark import DEV_SEEDS


def format_w26_summary(payload: dict) -> str:
    arms = payload['summary']['arms']
    lines = [
        f"wave=26 mode={payload['mode']} seeds={payload['seeds']} spread={payload['summary']['param_spread']*100:.2f}% wall={payload['wall_sec']:.1f}s",
        f"{'arm':38s} {'A_ret':>7s} {'B_acq':>7s} {'p2_rec':>7s} {'1h':>6s} {'2h':>6s} {'bpb2':>6s} {'bytes':>7s} {'tok/s':>7s}",
    ]
    for arch in CL_ARCHS:
        for strat in CL_STRATEGIES:
            arm = f'{arch}::{strat}'
            m = arms[arm]['metrics']
            b = arms[arm]['byte_ledger']['bytes_total']
            lines.append(
                f"{arm:38s} "
                f"{m['p2_cl_prior_choice']['mean']*100:6.2f}% "
                f"{m['p2_cl_new_choice']['mean']*100:6.2f}% "
                f"{m['p2_live_recall_choice']['mean']*100:6.2f}% "
                f"{m['p2_assoc_choice']['mean']*100:5.1f}% "
                f"{m['p2_multihop_choice']['mean']*100:5.1f}% "
                f"{m['p2_prose_bpb']['mean']:6.3f} "
                f"{b:6d}B "
                f"{m['train_tokens_per_sec']['mean']:7.1f}"
            )
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    defaults = W26CLHyperparams()
    parser = argparse.ArgumentParser(description='Wave 26 Hybrid SWA Continual Learning Benchmark')
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--marker', type=Path, default=None)
    parser.add_argument('--p2-lr-scale', type=float, default=defaults.p2_lr_scale)
    parser.add_argument('--replay-weight', type=float, default=defaults.replay_weight)
    parser.add_argument('--replay-batch-size', type=int, default=defaults.replay_batch_size)
    parser.add_argument('--lwf-weight', type=float, default=defaults.lwf_weight)
    parser.add_argument('--anchor-kl-weight', type=float, default=defaults.anchor_kl_weight)
    parser.add_argument('--anchor-topk', type=int, default=defaults.anchor_topk)
    parser.add_argument('--anchor-prose-docs', type=int, default=defaults.anchor_prose_docs)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELD_OUT_SEEDS_W26)
    if args.mode == 'held_out':
        hp = defaults
        marker = args.marker or Path('runs/held_out_w26_cl.lock')
    else:
        hp = W26CLHyperparams(
            p2_lr_scale=args.p2_lr_scale,
            replay_weight=args.replay_weight,
            replay_batch_size=args.replay_batch_size,
            lwf_weight=args.lwf_weight,
            anchor_kl_weight=args.anchor_kl_weight,
            anchor_topk=args.anchor_topk,
            anchor_prose_docs=args.anchor_prose_docs,
        )
        marker = None

    payload = run_w26_cl_benchmark(
        mode=args.mode,
        seeds=seeds,
        output_path=args.output,
        hp=hp,
        marker_path=marker,
        workers=args.workers,
    )
    print(format_w26_summary(payload), flush=True)


if __name__ == '__main__':
    main()
