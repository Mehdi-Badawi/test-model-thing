from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import tmt.util.validation as validation
from tmt.runtime.d51_local_ce_async_pipeline import (
    ARCH_ORDER,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    REGIME_ORDER,
    LocalCEAsyncHyperparams,
    run_benchmark,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = 'Wave 29 Partner D#51: local_ce & local_ce_boundary_distill K=4 async (tau=1) pipeline scaling',
    )
    p.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    p.add_argument('--out', type = Path, required = True)
    p.add_argument('--lock', type = Path, default = DEFAULT_HELDOUT_LOCK)
    p.add_argument('--workers', type = int, default = 3)
    p.add_argument('--seeds', type = str, default = None, help = 'Comma-separated seeds (dev mode only)')
    p.add_argument('--arches', type = str, default = None, help = 'Comma-separated arches (dev mode only)')
    p.add_argument('--regimes', type = str, default = None, help = 'Comma-separated regimes (dev mode only)')
    p.add_argument('--updates', type = int, default = None)
    p.add_argument('--lr', type = float, default = None)
    p.add_argument('--distill-weight', type = float, default = None)
    p.add_argument('--distill-temp', type = float, default = None)
    p.add_argument('--batch-mult', type = int, default = None)
    p.add_argument('--max-param-spread', type = float, default = None)
    return p.parse_args(argv)


def _csv(value: str | None, default: Sequence[str]) -> tuple[str, ...]:
    if value is None:
        return tuple(default)
    return tuple(x for x in value.split(',') if x)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f'Output path already exists: {out_path}')

    overrides = {
        'updates': args.updates,
        'lr': args.lr,
        'distill_weight': args.distill_weight,
        'distill_temp': args.distill_temp,
        'batch_mult': args.batch_mult,
        'max_param_spread': args.max_param_spread,
    }
    used = {k: v for k, v in overrides.items() if v is not None}
    if args.mode == 'held_out':
        validation.require(not used, f'hyperparameter overrides are forbidden in held_out mode: {used}')
        for name in ('seeds', 'arches', 'regimes'):
            validation.require(
                getattr(args, name) is None,
                f'custom --{name.replace("_", "-")} forbidden in held_out mode',
            )
        hp = LocalCEAsyncHyperparams()
        seeds, arches, regimes = HELDOUT_SEEDS, ARCH_ORDER, REGIME_ORDER
    else:
        hp = LocalCEAsyncHyperparams(**used)
        seeds = tuple(int(x) for x in args.seeds.split(',')) if args.seeds else DEV_SEEDS
        arches = _csv(args.arches, ARCH_ORDER)
        regimes = _csv(args.regimes, REGIME_ORDER)

    payload = run_benchmark(
        mode = args.mode,
        seeds = seeds,
        hp = hp,
        out_path = out_path,
        lock_path = args.lock,
        workers = args.workers,
        arches = arches,
        regimes = regimes,
        verbose = True,
    )
    print(
        f"Completed {payload['mode']} run: seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"runs={len(payload['runs'])} out={args.out}"
    )
    for arch, reg_map in payload['summary']['aggregate'].items():
        print(f'\n--- {arch} (8-layer, tau=1 async) ---')
        for reg, st in reg_map.items():
            print(
                f"  {reg:22s} {str(st['partition']):12s} p={st['params']} | "
                f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
                f"1hop={st['assoc_recall_choice']['mean'] * 100:5.1f}% | "
                f"2hop={st['multihop_recall_choice']['mean'] * 100:5.1f}% | "
                f"drift={st['stale_boundary_drift_mse']['mean']:.4f} | "
                f"peak={st['stage_mem_peak_bytes']['mean'] / 1024.0:6.1f}KB | "
                f"spd_c4={st['sim_speedup_vs_tau0_c4']:.2f}x | "
                f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
            )


if __name__ == '__main__':
    main(sys.argv[1:])
