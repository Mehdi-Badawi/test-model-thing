#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from tmt.runtime.ops_benchmark import (
    DEFAULT_HELD_OUT_LOCK,
    DEV_SEEDS,
    HELD_OUT_SEEDS,
    OpsBenchmarkConfig,
    run_ops_dispatch_benchmark,
)


def _format_summary(payload: dict) -> str:
    summary = payload.get('summary')
    if summary is None:
        return f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s (Suite A only)"

    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s",
        f"pure_dispatch_overhead={summary['dispatch_micro']['pure_dispatch_overhead_us_per_step']['mean']:.2f} "
        f"+/- {summary['dispatch_micro']['pure_dispatch_overhead_us_per_step']['sd']:.2f} us/step",
        "",
        "=== Suite A: Fwd+Bwd Throughput (tok/s) & Parity ===",
        f"{'cell':22s} {'direct':>9s} {'generic':>9s} {'compiled':>9s} {'ratio':>7s} {'disp_us':>9s} {'max_df':>9s} {'max_dg':>9s}",
    ]
    for key, cell in summary['suite_a_cells'].items():
        b = cell['backends']
        d_tok = b['direct_no_registry']['step_tok_per_sec']['mean']
        g_tok = b['generic_mlx']['step_tok_per_sec']['mean']
        c_tok = b['compiled_chunked']['step_tok_per_sec']['mean']
        disp = b['generic_mlx']['step_us_per_step']['mean'] - b['direct_no_registry']['step_us_per_step']['mean']
        df = b['compiled_chunked']['max_fwd_abs_diff_vs_generic']
        dg = b['compiled_chunked']['max_grad_abs_diff_vs_generic']
        lines.append(
            f"{key:22s} {d_tok:9.1f} {g_tok:9.1f} {c_tok:9.1f} {c_tok/max(g_tok,1e-9):6.2f}x {disp:+9.1f} {df:9.2e} {dg:9.2e}"
        )

    lines.extend([
        "",
        "=== Suite B: Training BPB, Live Recall & Throughput ===",
        f"{'arch':12s} {'backend':18s} {'bpb':>7s} {'recall':>7s} {'tok/s':>8s} {'mem_KiB':>9s} {'dp_gen':>9s}",
    ])
    for arch, arch_map in summary['suite_b'].items():
        for be, info in arch_map.items():
            m = info['metrics']
            lines.append(
                f"{arch:12s} {be:18s} {m['prose_bpb']['mean']:7.3f} "
                f"{m['live_recall_choice']['mean']*100:6.2f}% "
                f"{m['train_tokens_per_sec']['mean']:8.1f} "
                f"{m['train_peak_mem_kib']['mean']:9.1f} "
                f"{info['max_param_abs_diff_vs_generic']:9.2e}"
            )
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    defaults = OpsBenchmarkConfig()
    parser = argparse.ArgumentParser(description = 'Wave 28 D#51/D#41 Hardware-Agnostic Ops Backend Dispatch Benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock-file', type = Path, default = DEFAULT_HELD_OUT_LOCK)
    parser.add_argument('--tmt0-chunk-size', type = int, default = defaults.tmt0_chunk_size)
    parser.add_argument('--gdn-chunk-size', type = int, default = defaults.gdn_chunk_size)
    parser.add_argument('--swa-chunk-size', type = int, default = defaults.swa_chunk_size)
    parser.add_argument('--lm-chunk-tokens', type = int, default = defaults.lm_chunk_tokens)
    parser.add_argument('--train-updates', type = int, default = defaults.train_updates)
    parser.add_argument('--batch-mult', type = int, default = defaults.batch_mult)
    parser.add_argument('--skip-suite-b', action = 'store_true')
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELD_OUT_SEEDS)
    if args.mode == 'held_out':
        # Held-out mode strictly locks to frozen OpsBenchmarkConfig defaults
        cfg = defaults
    else:
        cfg = OpsBenchmarkConfig(
            tmt0_chunk_size = args.tmt0_chunk_size,
            gdn_chunk_size = args.gdn_chunk_size,
            swa_chunk_size = args.swa_chunk_size,
            lm_chunk_tokens = args.lm_chunk_tokens,
            train_updates = args.train_updates,
            batch_mult = args.batch_mult,
        )

    payload = run_ops_dispatch_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        cfg = cfg,
        lock_path = args.lock_file,
        skip_suite_b = args.skip_suite_b,
    )
    print(_format_summary(payload), flush = True)


if __name__ == '__main__':
    main()
