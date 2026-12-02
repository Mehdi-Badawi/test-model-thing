from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import tmt.util.validation as validation
from tmt.runtime.d51_high_power_unequal_123 import (
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    HP_ARCH_ORDER,
    HP_HNET_MODE_ORDER,
    HP_REGIME_ORDER,
    project_heldout_wall_sec,
    run_benchmark,
)
from tmt.runtime.d51_k_scaling_hnet import KScalingHNetHyperparams


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = 'Wave 28 D#51 high-power unequal [1,2,3] and compressed byte-boundary H-Net benchmark',
    )
    p.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    p.add_argument('--out', type = Path, required = True)
    p.add_argument('--lock', type = Path, default = DEFAULT_HELDOUT_LOCK)
    p.add_argument('--workers', type = int, default = 1)
    p.add_argument('--seeds', type = str, default = None, help = 'Comma-separated seeds (dev mode only)')
    p.add_argument('--arches', type = str, default = None, help = 'Comma-separated Part 1 arches (dev mode only)')
    p.add_argument('--regimes', type = str, default = None, help = 'Comma-separated Part 1 regimes (dev mode only)')
    p.add_argument('--hnet-modes', type = str, default = None, help = 'Comma-separated Part 2 modes (dev mode only)')
    p.add_argument('--updates', type = int, default = None)
    p.add_argument('--lr', type = float, default = None)
    p.add_argument('--diff-bridge-weight', type = float, default = None)
    p.add_argument('--diff-local-ce-weight', type = float, default = None)
    p.add_argument('--batch-mult', type = int, default = None)
    p.add_argument('--max-param-spread', type = float, default = None)
    return p.parse_args(argv)


def _csv(value: str | None, default: Sequence[str]) -> tuple[str, ...]:
    return tuple(x for x in value.split(',') if x) if value is not None else tuple(default)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    overrides = {
        'updates': args.updates,
        'lr': args.lr,
        'diff_bridge_weight': args.diff_bridge_weight,
        'diff_local_ce_weight': args.diff_local_ce_weight,
        'batch_mult': args.batch_mult,
        'max_param_spread': args.max_param_spread,
    }
    used = {k: v for k, v in overrides.items() if v is not None}
    if args.mode == 'held_out':
        validation.require(not used, f'hyperparameter overrides are forbidden in held_out mode: {used}')
        for name in ('seeds', 'arches', 'regimes', 'hnet_modes'):
            validation.require(getattr(args, name) is None, f'custom --{name.replace("_", "-")} forbidden in held_out mode')
        hp = KScalingHNetHyperparams()
        seeds, arches, regimes, modes = HELDOUT_SEEDS, HP_ARCH_ORDER, HP_REGIME_ORDER, HP_HNET_MODE_ORDER
    else:
        hp = KScalingHNetHyperparams(**used)
        seeds = tuple(int(x) for x in args.seeds.split(',')) if args.seeds else DEV_SEEDS
        arches = _csv(args.arches, HP_ARCH_ORDER)
        regimes = _csv(args.regimes, HP_REGIME_ORDER)
        modes = _csv(args.hnet_modes, HP_HNET_MODE_ORDER)

    payload = run_benchmark(
        mode = args.mode, seeds = seeds, hp = hp, out_path = args.out, lock_path = args.lock,
        workers = args.workers, arches = arches, regimes = regimes, hnet_modes = modes, verbose = True,
    )
    per_seed = payload['wall_sec'] / max(len(payload['seeds']), 1)
    projected = project_heldout_wall_sec(per_seed * (120.0 / max(hp.updates, 1)), n_seeds = 10, workers = 5)
    print(
        f"Completed {payload['mode']} run: seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"k_runs={len(payload['k_runs'])} hnet_runs={len(payload['hnet_runs'])} out={args.out} "
        f"projected_n10_w5_at_120updates={projected:.0f}s"
    )
    for arch, reg_map in payload['summary']['k_scaling_aggregate'].items():
        print(f'\n--- Part 1: {arch} ---')
        for reg, st in reg_map.items():
            print(
                f"  {reg:14s} {str(st['partition']):10s} p={st['params']} | "
                f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
                f"Recall={st['live_recall_choice']['mean'] * 100:5.1f}% | "
                f"stage_mem_KB={[round(b / 1024.0, 1) for b in st['stage_mem_bytes']]} | "
                f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
            )
    if payload['summary']['hnet_aggregate']:
        print('\n--- Part 2: H-Net (analytic full-inventory peak, not RSS) ---')
    for name, st in payload['summary']['hnet_aggregate'].items():
        print(
            f"  {name:28s} dim={st['dim']} p={st['params']} aux={st['aux_params']} boundary={st['boundary_params']} | "
            f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
            f"Recall={st['live_recall_choice']['mean'] * 100:5.1f}% | "
            f"peak_stage_mem={st['stage_mem_peak_bytes']['mean'] / 1024.0:.1f}KB | "
            f"rss={st['peak_rss_mb']['mean']:.1f}MB | "
            f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
        )
    gap = payload['summary']['hnet_gap_closure']
    if gap:
        print(f'  gap closure: {gap}')


if __name__ == '__main__':
    main(sys.argv[1:])
