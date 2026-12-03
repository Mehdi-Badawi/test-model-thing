#!/usr/bin/env python3
"""Wave 31 Partner (`D#51 x D#52`) CLI: dev_sweep, dev, held_out, report, digests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import tmt.util.validation as validation
from tmt.runtime.w31_early_kv_pipeline import (
    BACKBONE_EARLY_KV,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    FOCUSED_CELL_PAIRS,
    HELDOUT_SEEDS,
    W31Hyperparams,
    cell_key,
    run_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

FREEZE_FILES: tuple[str, ...] = (
    'src/tmt/runtime/w31_early_kv_pipeline.py',
    'scripts/run_w31_early_kv_pipeline.py',
    'test/runtime/test_w31_early_kv_pipeline.py',
    'docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md',
)


CANONICAL_HELDOUT_LOCK: Path = (REPO_ROOT / DEFAULT_HELDOUT_LOCK).resolve()


def resolve_heldout_lock(lock_arg: Path | None) -> Path:
    """Pin `held_out` to the canonical single-attempt lock; reject any other `--lock` override."""

    if lock_arg is None:
        return CANONICAL_HELDOUT_LOCK
    candidate = Path(lock_arg).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        resolved = candidate.resolve()
    except (RuntimeError, OSError) as exc:
        raise validation.ValidationError(f'cannot resolve --lock {lock_arg}: {exc}') from exc
    if resolved != CANONICAL_HELDOUT_LOCK:
        raise validation.ValidationError(
            f'held_out requires the canonical lock {CANONICAL_HELDOUT_LOCK}; '
            f'custom --lock {lock_arg} would bypass single-attempt exclusivity'
        )
    return CANONICAL_HELDOUT_LOCK


def write_json_atomic_excl(out_path: Path, payload: dict[str, Any]) -> Path:
    """Stage JSON in a temp file, then publish with an atomic no-overwrite `os.link`.

    The final path either does not exist or holds the complete JSON; never a partial file.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    tmp_path = out_path.with_name(f'.{out_path.name}.{os.getpid()}.tmp')
    fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
            json.dump(payload, handle, indent = 2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, out_path)
        except FileExistsError as exc:
            raise validation.ValidationError(
                f'refusing to overwrite existing output file at {out_path}'
            ) from exc
    finally:
        tmp_path.unlink(missing_ok = True)
    return out_path


def lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(raw).hexdigest()


def cmd_digests() -> int:
    for rel in FREEZE_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            print(f'MISSING  {rel}', file = sys.stderr)
            return 1
        print(f'{lf_sha256(p)}  {rel}')
    return 0


def _fmt_pct(val: float, sd: float | None = None) -> str:
    if sd is None:
        return f'{val * 100:.2f}%'
    return f'{val * 100:.2f} ± {sd * 100:.2f}%'


def _fmt_diff(metric: str, val: float) -> str:
    if metric.startswith('recall_'):
        return f'{val * 100:+.2f} pp'
    if metric == 'prose_bpb':
        return f'{val:+.4f}'
    return f'{val:+.1f}'


def _fmt_ci(metric: str, lo: float, hi: float) -> str:
    if metric.startswith('recall_'):
        return f'[{lo * 100:+.2f}, {hi * 100:+.2f}]'
    if metric == 'prose_bpb':
        return f'[{lo:+.4f}, {hi:+.4f}]'
    return f'[{lo:+.1f}, {hi:+.1f}]'


def _fmt_t(t_val: Any) -> str:
    if isinstance(t_val, str):
        return t_val
    return f'{float(t_val):+.2f}'


def _fmt_p(p_val: float) -> str:
    if p_val < 0.00001:
        return '<0.00001'
    return f'{p_val:.5f}'


def format_report_markdown(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    cells = summary['cells']
    backbones = summary['backbones']
    regimes = summary['regimes']
    seeds = summary['seeds']
    n = len(seeds)
    df = max(1, n - 1)

    lines: list[str] = []
    lines.append(
        f"Seeds: `{seeds}` (`n = {n}`, `df = {df}`), wall `{payload['wall_sec']:.1f}s`, "
        f"workers `{payload['workers']}`."
    )
    lines.append('')
    lines.append('### Parameter Parity')
    lines.append('')
    lines.append('| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    min_p = min(summary['param_counts'].values())
    for b in backbones:
        ck = next(k for k in cells if cells[k]['backbone'] == b)
        c = cells[ck]
        p = c['params']
        delta = (p - min_p) / float(min_p) * 100.0
        kv_kb = c['metrics']['kv_bank_mem_bytes']['mean'] / 1024.0
        stack_str = ' + '.join(payload['configs'][b]['block_stack'])
        lines.append(f'| `{b}` | {stack_str} | {c["dim"]} | {p:,} | +{delta:.2f}% | {kv_kb:.2f} KB |')
    lines.append('')
    lines.append(f"Parameter spread: **{summary['param_spread'] * 100:.2f}%** (`<= 2.00%`).")
    lines.append('')

    lines.append('### Aggregate Performance, Analytic Stage Memory & Discrete-Event DAG Metrics')
    lines.append('')
    lines.append(
        '| Backbone | Regime | Sync Frac | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | '
        'Prose BPB | Bank Hit @48/80 | Decoupled / Peak Mem | Eff Sim Bubble (c=0/4) | '
        'Eff Sim Speedup (c=0/4) | Peak RSS | Train tok/s |'
    )
    lines.append(
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    )
    for b in backbones:
        for r in regimes:
            ck = cell_key(b, r)
            if ck not in cells:
                continue
            c = cells[ck]
            m = c['metrics']
            hit_str = (
                f"{m['bank_hit_span48']['mean']*100:.1f}% / {m['bank_hit_span80']['mean']*100:.1f}%"
                if 'bank_hit_span48' in m else 'n/a'
            )
            dec_kb = m['decoupled_step_mem_peak_bytes']['mean'] / 1024.0
            pk_kb = m['stage_mem_peak_bytes']['mean'] / 1024.0
            mem_str = f'{dec_kb:.1f} KB' if abs(dec_kb - pk_kb) < 0.05 else f'{dec_kb:.1f} / {pk_kb:.1f} KB'
            bub_str = f"{m['sim_sync_bubble_c0']['mean']*100:.1f}% / {m['sim_sync_bubble_c4']['mean']*100:.1f}%"
            spd_str = f"{m['sim_speedup_vs_tau0_c0']['mean']:.2f}x / {m['sim_speedup_vs_tau0_c4']['mean']:.2f}x"
            rss_str = f"{m['peak_rss_mb']['mean']:.1f} MB"
            lines.append(
                f"| `{b}` | `{r}` | {m['sync_fraction']['mean']*100:.1f}% | "
                f"{_fmt_pct(m['recall_span16']['mean'], m['recall_span16']['sd'])} | "
                f"{_fmt_pct(m['recall_span48']['mean'], m['recall_span48']['sd'])} | "
                f"{_fmt_pct(m['recall_span80']['mean'], m['recall_span80']['sd'])} | "
                f"{_fmt_pct(m['recall_beyond']['mean'], m['recall_beyond']['sd'])} | "
                f"{m['prose_bpb']['mean']:.3f} ± {m['prose_bpb']['sd']:.3f} | "
                f"{hit_str} | {mem_str} | {bub_str} | {spd_str} | {rss_str} | "
                f"{m['train_tokens_per_sec']['mean']:,.0f} ± {m['train_tokens_per_sec']['sd']:,.0f} |"
            )
    lines.append('')

    fam_titles = {
        'family_a_decoupling_recovery': 'Family A — Decoupling Recovery on `K = 4 [1,1,2,4]` (`tau = 1`)',
        'family_b_gap_to_e2e': 'Family B — Retention / Gap Relative to `e2e_k1`',
        'family_c_kv_vs_swa': 'Family C — `SalienceKVSWABlock` Placement Upgrade vs `tmt0x7+swa` Baseline',
    }
    report_metrics = ('recall_span16', 'recall_span48', 'recall_span80', 'recall_beyond', 'prose_bpb')

    for fam_key, title in fam_titles.items():
        fam_data = summary['paired_families'].get(fam_key, {})
        if not fam_data:
            continue
        m_size = summary['family_sizes'].get(fam_key, 0)
        lines.append(f'### {title} (`m = {m_size}` per metric)')
        lines.append('')
        lines.append(
            f'| Metric | Contrast | Delta | 95% Paired CI | t (df={df}) | p_raw | p_holm | W/L/T | Sig |'
        )
        lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |')
        for metric in report_metrics:
            rows = fam_data.get(metric, [])
            for r in rows:
                sig = 'YES' if r['holm_significant'] else 'no'
                wlt = f"{r['wins']}/{r['losses']}/{r['ties']}"
                lines.append(
                    f"| `{metric}` | `{r['comparison']}` | {_fmt_diff(metric, r['mean_diff'])} | "
                    f"{_fmt_ci(metric, r['ci95_low'], r['ci95_high'])} | {_fmt_t(r['t_stat'])} | "
                    f"{_fmt_p(r['p_raw'])} | {_fmt_p(r['p_holm'])} | {wlt} | {sig} |"
                )
        lines.append('')

    return '\n'.join(lines)


def cmd_dev_sweep(out_path: Path, workers: int) -> int:
    """Sweep Stage-0 boundary forwarding modes & alpha strictly on `DEV_SEEDS = (11, 22, 33)`."""

    base_hp = W31Hyperparams()
    candidates: list[tuple[str, float]] = [
        ('skip_anchor', 0.0),
        ('rear_residual', 0.5),
        ('rear_residual', 1.0),
        ('both', 0.5),
        ('both', 1.0),
    ]
    sweep_rows: list[dict[str, Any]] = []
    for mode, alpha in candidates:
        hp = replace(base_hp, h0_fwd_mode = mode, h0_fwd_alpha = alpha)
        payload = run_benchmark(
            mode = 'dev',
            seeds = DEV_SEEDS,
            hp = hp,
            cell_pairs = ((BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),),
            workers = workers,
            verbose = True,
        )
        ck = cell_key(BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1')
        m = payload['summary']['cells'][ck]['metrics']
        sweep_rows.append(
            {
                'h0_fwd_mode': mode,
                'h0_fwd_alpha': alpha,
                'recall_span16': m['recall_span16']['mean'],
                'recall_span48': m['recall_span48']['mean'],
                'recall_span80': m['recall_span80']['mean'],
                'recall_beyond': m['recall_beyond']['mean'],
                'prose_bpb': m['prose_bpb']['mean'],
                'bank_hit_span48': m.get('bank_hit_span48', {}).get('mean', 0.0),
                'bank_hit_span80': m.get('bank_hit_span80', {}).get('mean', 0.0),
                'decoupled_step_mem_peak_bytes': m['decoupled_step_mem_peak_bytes']['mean'],
            }
        )

    sweep_rows.sort(key = lambda r: (r['recall_beyond'], r['recall_span16'], -r['prose_bpb']), reverse = True)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_text(
        json.dumps({'dev_seeds': list(DEV_SEEDS), 'candidates': sweep_rows}, indent = 2) + '\n',
        encoding = 'utf-8',
    )
    print('\n=== Dev Sweep Summary (sorted by recall_beyond) ===')
    for r in sweep_rows:
        print(
            f"mode={r['h0_fwd_mode']:14s} alpha={r['h0_fwd_alpha']:.1f} | "
            f"r16={r['recall_span16']*100:5.2f}% r48={r['recall_span48']*100:5.2f}% "
            f"r80={r['recall_span80']*100:5.2f}% bey={r['recall_beyond']*100:5.2f}% "
            f"bpb={r['prose_bpb']:.3f} hit48={r['bank_hit_span48']*100:4.1f}% "
            f"mem={r['decoupled_step_mem_peak_bytes']/1024:.1f}KB"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = 'Wave 31 Partner (D#51 x D#52) benchmark CLI')
    sub = parser.add_subparsers(dest = 'cmd', required = True)

    p_sw = sub.add_parser('dev_sweep', help = 'Sweep Stage-0 forwarding modes on DEV_SEEDS only')
    p_sw.add_argument('out', type = Path)
    p_sw.add_argument('--workers', type = int, default = 3)

    p_dev = sub.add_parser('dev', help = 'Run 10-cell dev calibration on DEV_SEEDS only')
    p_dev.add_argument('out', type = Path)
    p_dev.add_argument('--workers', type = int, default = 3)

    p_ho = sub.add_parser('held_out', help = 'Run single O_EXCL-locked held-out on frozen HELDOUT_SEEDS')
    p_ho.add_argument('out', type = Path)
    p_ho.add_argument('--workers', type = int, default = 3)
    p_ho.add_argument(
        '--lock',
        type = Path,
        default = None,
        help = 'Optional; must resolve to the canonical held-out lock (custom paths are rejected)',
    )

    p_rep = sub.add_parser('report', help = 'Format Markdown tables from a saved JSON payload')
    p_rep.add_argument('json_path', type = Path)

    sub.add_parser('digests', help = 'Print LF-normalized SHA-256 digests of the 4 freeze files')

    args = parser.parse_args(argv)
    if args.cmd == 'digests':
        return cmd_digests()
    if args.cmd == 'dev_sweep':
        return cmd_dev_sweep(args.out, workers = args.workers)
    if args.cmd == 'dev':
        payload = run_benchmark(
            mode = 'dev',
            seeds = DEV_SEEDS,
            hp = W31Hyperparams(),
            cell_pairs = FOCUSED_CELL_PAIRS,
            workers = args.workers,
            out_path = args.out,
            verbose = True,
        )
        print('\n' + format_report_markdown(payload))
        return 0
    if args.cmd == 'held_out':
        try:
            lock_path = resolve_heldout_lock(args.lock)
        except validation.ValidationError as exc:
            print(f'error: {exc}', file = sys.stderr)
            return 2
        if args.out.exists():
            print(f'error: refusing to run held_out: output file already exists at {args.out}', file = sys.stderr)
            return 2
        payload = run_benchmark(
            mode = 'held_out',
            seeds = HELDOUT_SEEDS,
            hp = W31Hyperparams(),
            cell_pairs = FOCUSED_CELL_PAIRS,
            workers = args.workers,
            lock_path = lock_path,
            out_path = None,
            verbose = True,
        )
        write_json_atomic_excl(args.out, payload)
        print('\n' + format_report_markdown(payload))
        return 0
    if args.cmd == 'report':
        payload = json.loads(args.json_path.read_text(encoding = 'utf-8'))
        print(format_report_markdown(payload))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
