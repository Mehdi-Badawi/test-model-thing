from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

os.environ['TMPDIR'] = '/var/tmp'
os.environ.setdefault('MLX_CPU_CACHE_DIR', '/var/tmp/tmt-mlx-cache')

from tmt.runtime.i48_benchmark import DEV_SEEDS
from tmt.runtime.w26b_tight_budget_cl import (
    FROZEN_ARMS,
    HELD_OUT_SEEDS_W26B,
    W26BHyperparams,
    run_w26b_benchmark,
)


def format_w26b_summary(payload: dict) -> str:
    arms = payload['summary']['arms']
    lines = [
        (
            f"wave=26B mode={payload['mode']} seeds={payload['seeds']} "
            f"spread={payload['summary']['param_spread'] * 100:.2f}% "
            f"wall={payload['wall_sec']:.1f}s workers={payload['workers']}"
        ),
        (
            f"{'arm':42s} {'prior':>7s} {'D1':>7s} {'D2':>7s} {'D3':>7s} {'D4':>7s} "
            f"{'rec':>7s} {'bpb':>7s} {'bytes':>8s} {'facts':>6s} {'tok/s':>8s}"
        ),
    ]
    for arch, strategy in FROZEN_ARMS:
        arm = f'{arch}::{strategy}'
        if arm not in arms:
            continue
        metrics = arms[arm]['metrics']
        lines.append(
            f"{arm:42s} "
            f"{metrics['prior_mean_choice']['mean'] * 100:6.2f}% "
            f"{metrics['d1_ret_choice']['mean'] * 100:6.2f}% "
            f"{metrics['d2_ret_choice']['mean'] * 100:6.2f}% "
            f"{metrics['d3_ret_choice']['mean'] * 100:6.2f}% "
            f"{metrics['d4_acq_choice']['mean'] * 100:6.2f}% "
            f"{metrics['p4_live_recall_choice']['mean'] * 100:6.2f}% "
            f"{metrics['p4_prose_bpb']['mean']:7.3f} "
            f"{metrics['bytes_total']['mean']:7.0f}B "
            f"{metrics['unique_facts_kept']['mean']:6.1f} "
            f"{metrics['train_tokens_per_sec']['mean']:8.1f}"
        )
    holm = payload['summary'].get('paired_holm') or {}
    for metric, families in holm.items():
        lines.append(f'-- holm {metric}')
        for family_name, rows in families.items():
            for row in rows:
                sig = 'yes' if row['holm_significant'] else 'no'
                lines.append(
                    f"  [{family_name}] {row['comparison']}: diff={row['mean_diff']:+.4f} "
                    f"ci=[{row['ci95_low']:+.4f},{row['ci95_high']:+.4f}] "
                    f"holm_ci=[{row['holm_ci_low']:+.4f},{row['holm_ci_high']:+.4f}] "
                    f"p_raw={row['p_raw']:.5f} p_holm={row['p_holm']:.5f} {sig} "
                    f"W/L/T={row['wins']}/{row['losses']}/{row['ties']}"
                )
    return '\n'.join(lines)


def _parse_arms(raw: Sequence[str] | None) -> tuple[tuple[str, str], ...] | None:
    if raw is None:
        return None
    known = {f'{arch}::{strategy}': (arch, strategy) for arch, strategy in FROZEN_ARMS}
    selected = []
    for name in raw:
        if name not in known:
            raise SystemExit(f'unknown arm {name!r}')
        selected.append(known[name])
    return tuple(selected)


def main(argv: Sequence[str] | None = None) -> None:
    defaults = W26BHyperparams()
    parser = argparse.ArgumentParser(description='Wave 26B four-domain tight-budget continual learning')
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--marker', type=Path, default=None)
    parser.add_argument('--p2-lr-scale', type=float, default=defaults.p2_lr_scale)
    parser.add_argument('--p3-lr-scale', type=float, default=defaults.p3_lr_scale)
    parser.add_argument('--p4-lr-scale', type=float, default=defaults.p4_lr_scale)
    parser.add_argument('--anchor-kl-weight', type=float, default=defaults.anchor_kl_weight)
    parser.add_argument('--anchor-fraction', type=float, default=defaults.anchor_fraction)
    parser.add_argument('--replay-weight', type=float, default=defaults.replay_weight)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--arms', nargs='+', default=None)
    args = parser.parse_args(argv)

    if args.mode == 'held_out':
        hp = defaults
        seeds = HELD_OUT_SEEDS_W26B
        marker = args.marker or Path('runs/held_out_w26b_cl.lock')
        if args.seeds is not None and tuple(args.seeds) != HELD_OUT_SEEDS_W26B:
            parser.error(f'held-out seeds are frozen: {HELD_OUT_SEEDS_W26B}')
        overrides = {
            'p2_lr_scale': args.p2_lr_scale,
            'p3_lr_scale': args.p3_lr_scale,
            'p4_lr_scale': args.p4_lr_scale,
            'anchor_kl_weight': args.anchor_kl_weight,
            'anchor_fraction': args.anchor_fraction,
            'replay_weight': args.replay_weight,
        }
        for name, value in overrides.items():
            if value != getattr(defaults, name):
                parser.error(f'held-out hyperparameter {name} is frozen at {getattr(defaults, name)}')
        if args.arms is not None:
            parser.error('held-out runs the full frozen arm set')
        arms = None
    else:
        seeds = tuple(args.seeds) if args.seeds is not None else DEV_SEEDS
        hp = W26BHyperparams(
            p2_lr_scale=args.p2_lr_scale,
            p3_lr_scale=args.p3_lr_scale,
            p4_lr_scale=args.p4_lr_scale,
            anchor_kl_weight=args.anchor_kl_weight,
            anchor_fraction=args.anchor_fraction,
            replay_weight=args.replay_weight,
        )
        marker = None
        arms = _parse_arms(args.arms)

    payload = run_w26b_benchmark(
        mode=args.mode,
        seeds=seeds,
        output_path=args.output,
        hp=hp,
        marker_path=marker,
        workers=args.workers,
        arms=arms,
    )
    print(format_w26b_summary(payload), flush=True)


if __name__ == '__main__':
    main()
