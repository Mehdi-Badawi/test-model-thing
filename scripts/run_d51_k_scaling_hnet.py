from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from tmt.runtime.d51_k_scaling_hnet import (
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    HNET_MODE_ORDER,
    K_ARCH_ORDER,
    K_REGIME_ORDER,
    KScalingHNetHyperparams,
    run_benchmark,
)
import tmt.util.validation as validation


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = 'Wave 26 D#51 K-Scaling (K=1,2,3,4,6) & Asymmetric H-Net Symmetrical-I/O Benchmark',
    )
    p.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    p.add_argument('--out', type = Path, required = True)
    p.add_argument('--lock', type = Path, default = DEFAULT_HELDOUT_LOCK)
    p.add_argument('--workers', type = int, default = 1)
    p.add_argument('--seeds', type = str, default = None, help = 'Comma-separated seeds (dev mode only)')
    p.add_argument('--arches', type = str, default = None, help = 'Comma-separated Part 1 arches (dev mode only)')
    p.add_argument('--regimes', type = str, default = None, help = 'Comma-separated Part 1 regimes (dev mode only)')
    p.add_argument('--hnet-modes', type = str, default = None, help = 'Comma-separated Part 2 modes (dev mode only)')
    # Dev-only calibration overrides
    p.add_argument('--updates', type = int, default = None)
    p.add_argument('--lr', type = float, default = None)
    p.add_argument('--diff-bridge-weight', type = float, default = None)
    p.add_argument('--diff-local-ce-weight', type = float, default = None)
    p.add_argument('--batch-mult', type = int, default = None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    default_hp = KScalingHNetHyperparams()

    overrides = {
        'updates': args.updates,
        'lr': args.lr,
        'diff_bridge_weight': args.diff_bridge_weight,
        'diff_local_ce_weight': args.diff_local_ce_weight,
        'batch_mult': args.batch_mult,
    }
    used_overrides = {k: v for k, v in overrides.items() if v is not None}

    if args.mode == 'held_out':
        validation.require(
            not used_overrides,
            f'hyperparameter overrides are forbidden in held_out mode: {used_overrides}',
        )
        validation.require(args.seeds is None, 'custom --seeds forbidden in held_out mode')
        validation.require(args.arches is None, 'custom --arches forbidden in held_out mode')
        validation.require(args.regimes is None, 'custom --regimes forbidden in held_out mode')
        validation.require(args.hnet_modes is None, 'custom --hnet-modes forbidden in held_out mode')
        hp = default_hp
        seeds = HELDOUT_SEEDS
        arches = K_ARCH_ORDER
        regimes = K_REGIME_ORDER
        hnet_modes = HNET_MODE_ORDER
    else:
        hp = KScalingHNetHyperparams(
            updates = args.updates if args.updates is not None else default_hp.updates,
            lr = args.lr if args.lr is not None else default_hp.lr,
            diff_bridge_weight = (
                args.diff_bridge_weight if args.diff_bridge_weight is not None else default_hp.diff_bridge_weight
            ),
            diff_local_ce_weight = (
                args.diff_local_ce_weight if args.diff_local_ce_weight is not None else default_hp.diff_local_ce_weight
            ),
            batch_mult = args.batch_mult if args.batch_mult is not None else default_hp.batch_mult,
        )
        seeds = tuple(int(x) for x in args.seeds.split(',')) if args.seeds else DEV_SEEDS
        arches = tuple(x for x in args.arches.split(',') if x) if args.arches is not None else K_ARCH_ORDER
        regimes = tuple(x for x in args.regimes.split(',') if x) if args.regimes is not None else K_REGIME_ORDER
        hnet_modes = tuple(x for x in args.hnet_modes.split(',') if x) if args.hnet_modes is not None else HNET_MODE_ORDER

    payload = run_benchmark(
        mode = args.mode,
        seeds = seeds,
        hp = hp,
        out_path = args.out,
        lock_path = args.lock,
        workers = args.workers,
        arches = arches,
        regimes = regimes,
        hnet_modes = hnet_modes,
        verbose = True,
    )

    print(
        f"Completed {payload['mode']} run: seeds={payload['seeds']} "
        f"wall={payload['wall_sec']:.1f}s k_runs={len(payload['k_runs'])} hnet_runs={len(payload['hnet_runs'])} "
        f"out={args.out}"
    )

    k_agg = payload['summary']['k_scaling_aggregate']
    if k_agg:
        print('\n--- Part 1: K-Scaling Summary ---')
        for arch, reg_map in k_agg.items():
            for reg, st in reg_map.items():
                print(
                    f"  {arch:11s} {reg:11s} (K={st['k']}, p={st['params']}) | "
                    f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
                    f"Recall={st['live_recall_choice']['mean']*100:5.1f}% | "
                    f"BMSE={st['bridge_mse']['mean']:.4f} | "
                    f"GVar={st['grad_norm_var']['mean']:.4f} | "
                    f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
                )

    h_agg = payload['summary']['hnet_aggregate']
    if h_agg:
        print('\n--- Part 2: Asymmetric H-Net Summary ---')
        for mode_name, st in h_agg.items():
            print(
                f"  {mode_name:22s} (K={st['k']}, p={st['params']}) | "
                f"BPB={st['prose_bpb']['mean']:.3f}+-{st['prose_bpb']['sd']:.3f} | "
                f"Recall={st['live_recall_choice']['mean']*100:5.1f}% | "
                f"BMSE={st['bridge_mse']['mean']:.4f} | "
                f"ActMem={st['act_mem_proxy_bytes']['mean']/1024.0:.1f}KB | "
                f"tok/s={st['train_tokens_per_sec']['mean']:.0f}"
            )


if __name__ == '__main__':
    main(sys.argv[1:])
