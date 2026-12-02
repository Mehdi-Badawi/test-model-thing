from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import tmt.util.validation as validation
from tmt.runtime.d51_heavy_rear_k4_eager import (
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    EAGER_MODE_ORDER,
    HELDOUT_SEEDS,
    K4_ARCH_ORDER,
    K4_REGIME_ORDER,
    run_benchmark,
)
from tmt.runtime.d51_k_scaling_hnet import KScalingHNetHyperparams


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = 'Wave 29 D#51 K=4 8-layer heavy-rear scaling and eager/stale pipeline benchmark',
    )
    p.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    p.add_argument('--out', type = Path, required = True)
    p.add_argument('--lock', type = Path, default = DEFAULT_HELDOUT_LOCK)
    p.add_argument('--workers', type = int, default = 2)
    p.add_argument('--seeds', type = str, default = None, help = 'Comma-separated seeds (dev mode only)')
    p.add_argument('--arches', type = str, default = None, help = 'Comma-separated Part 1 arches (dev mode only)')
    p.add_argument('--regimes', type = str, default = None, help = 'Comma-separated Part 1 regimes (dev mode only)')
    p.add_argument('--eager-modes', type = str, default = None, help = 'Comma-separated Part 2 modes (dev mode only)')
    p.add_argument('--updates', type = int, default = None)
    p.add_argument('--lr', type = float, default = None)
    p.add_argument('--diff-bridge-weight', type = float, default = None)
    p.add_argument('--diff-local-ce-weight', type = float, default = None)
    p.add_argument('--batch-mult', type = int, default = None)
    p.add_argument('--max-param-spread', type = float, default = None)
    return p.parse_args(argv)


def _csv(value: str | None, default: Sequence[str]) -> tuple[str, ...]:
    if value is None:
        return tuple(default)
    return tuple(x for x in value.split(',') if x)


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
        for name in ('seeds', 'arches', 'regimes', 'eager_modes'):
            validation.require(
                getattr(args, name) is None,
                f'custom --{name.replace("_", "-")} forbidden in held_out mode',
            )
        hp = KScalingHNetHyperparams()
        seeds, arches, regimes, modes = HELDOUT_SEEDS, K4_ARCH_ORDER, K4_REGIME_ORDER, EAGER_MODE_ORDER
    else:
        hp = KScalingHNetHyperparams(**used)
        seeds = tuple(int(x) for x in args.seeds.split(',')) if args.seeds else DEV_SEEDS
        arches = _csv(args.arches, K4_ARCH_ORDER)
        regimes = _csv(args.regimes, K4_REGIME_ORDER)
        modes = _csv(args.eager_modes, EAGER_MODE_ORDER)

    payload = run_benchmark(
        mode = args.mode,
        seeds = seeds,
        hp = hp,
        out_path = args.out,
        lock_path = args.lock,
        workers = args.workers,
        arches = arches,
        regimes = regimes,
        eager_modes = modes,
        verbose = True,
    )
    print(
        f"Completed {payload['mode']} run: seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"k4_runs={len(payload['k4_runs'])} eager_runs={len(payload['eager_runs'])} out={args.out}"
    )
    for arch, reg_map in payload['summary']['k4_aggregate'].items():
        print(f'\n--- Part 1 (K=4, 8-layer): {arch} ---')
        for reg, st in reg_map.items():
            print(
                f"  {reg:14s} {str(st['partition']):12s} p={st['params']} | "
                f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
                f"Assoc={st['assoc_recall_choice']['mean'] * 100:5.1f}% | "
                f"Live={st['live_recall_choice']['mean'] * 100:5.1f}% | "
                f"full_peak={st['stage_mem_peak_bytes']['mean'] / 1024.0:6.1f}KB | "
                f"rss={st['peak_rss_mb']['mean']:.1f}MB | "
                f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
            )
    if payload['summary']['eager_aggregate']:
        print('\n--- Part 2 (Eager/Stale Pipeline, tmt0 8-layer) ---')
    for mode, st in payload['summary']['eager_aggregate'].items():
        print(
            f"  {mode:26s} {str(st['partition']):12s} tau={st['tau']} | "
            f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
            f"Assoc={st['assoc_recall_choice']['mean'] * 100:5.1f}% | "
            f"drift={st['stale_boundary_drift_mse']['mean']:.4f} | "
            f"sim_spd_c0={st['sim_speedup_vs_tau0_c0']:.2f}x | "
            f"sim_spd_c4={st['sim_speedup_vs_tau0_c4']:.2f}x | "
            f"peak={st['stage_mem_peak_bytes']['mean'] / 1024.0:6.1f}KB"
        )


if __name__ == '__main__':
    main(sys.argv[1:])
