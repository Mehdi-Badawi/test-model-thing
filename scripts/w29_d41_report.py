"""Render Wave 29 D#41 partial hybrid tying JSON artifacts as markdown tables.

Usage: python scripts/w29_d41_report.py <runs/artifact.json> [--per-seed]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tmt.runtime.w29_partial_hybrid_tying_benchmark import ARM_ORDER_W29, W29_HOLM_M


def signed(val: float, fmt: str) -> str:
    return ('+' if val >= 0 else '−') + fmt.format(abs(val))


def p_str(p: float) -> str:
    return '<0.00001' if p < 1e-5 else f'{p:.5f}'


def ms(stat: dict, scale: float = 1.0, fmt: str = '{:.2f}') -> str:
    return (fmt + ' ± ' + fmt).format(stat['mean'] * scale, stat['sd'] * scale)


def holm_table(rows: list[dict], scale: float, unit: str, fmt: str) -> list[str]:
    out = [
        f'| Comparison | Mean Diff ({unit}) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{{\\text{{raw}}}}$ | $p_{{\\text{{Holm}}}}$ | Sig | W/L/T |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |',
    ]
    for r in rows:
        t = r['t_stat'] if isinstance(r['t_stat'], str) else f"{r['t_stat']:+.3f}"
        out.append(
            f"| `{r['comparison']}` | {signed(r['mean_diff'] * scale, fmt)} "
            f"| [{signed(r['ci95_low'] * scale, fmt)}, {signed(r['ci95_high'] * scale, fmt)}] "
            f"| [{signed(r['holm_ci_low'] * scale, fmt)}, {signed(r['holm_ci_high'] * scale, fmt)}] "
            f"| {t} | {p_str(r['p_raw'])} | {p_str(r['p_holm'])} | {'Yes' if r['holm_significant'] else 'No'} "
            f"| {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return out


def render(payload: dict, per_seed: bool = False) -> str:
    summary = payload['summary']
    arms = summary['arms']
    lines: list[str] = []

    mismatches = sum(
        1
        for r in payload['runs']
        if r['raw_counts']['assoc']['choice_hits'] != r['raw_counts']['assoc']['exact_hits']
        or r['raw_counts']['multihop']['choice_hits'] != r['raw_counts']['multihop']['exact_hits']
    )
    hp = payload['hyperparams']
    lines.append(
        f"mode={payload['mode']}, seeds={payload['seeds']}, wall={payload['wall_sec']:.2f}s, "
        f"lowrank_rank={hp['lowrank_rank']}, lowrank_init_scale={hp['lowrank_init_scale']}, "
        f"grad_alpha={hp['grad_alpha']}, adapter_rank={hp['adapter_rank']}, "
        f"holm_m={summary.get('holm_m', W29_HOLM_M)}, "
        f"exact_choice_mismatches={mismatches}/{len(payload['runs'])}"
    )
    lines.append('')
    lines.append('| Arm | `dim` | Params | Save % | Extra % | Prose BPB | Live Recall (`1h / 2h`, Hop-1) | B8 / B32 tok/s | Param+Opt MB | Train Peak / B32 Peak MB |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |')
    for arm in ARM_ORDER_W29:
        if arm not in arms:
            continue
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"| `{arm}` | {info['dim']} | {info['param_count']:,} | {info['param_savings_pct']*100:.2f}% | "
            f"{info['head_extra_pct_vs_untied']*100:.2f}% | {ms(m['prose_bpb'], fmt='{:.3f}')} | "
            f"{m['live_recall_choice']['mean']*100:.2f}% ({m['assoc_choice']['mean']*100:.1f}% / {m['multihop_choice']['mean']*100:.1f}%, {m['multihop_hop1']['mean']*100:.1f}%) | "
            f"{m['tput_b8_tok_s']['mean']:,.0f} / {m['tput_b32_tok_s']['mean']:,.0f} | "
            f"{m['param_opt_mb']['mean']:.3f} | {m['train_peak_mlx_mb']['mean']:.2f} / {m['peak_mlx_mb_b32']['mean']:.2f} |"
        )

    lines.append('')
    lines.append('| Arm | Param+Opt MB | Active B1 / B8 / B32 MB | Peak B1 / B8 / B32 MB | Train Peak MB | Worker RSS MB |')
    lines.append('| --- | ---: | --- | --- | ---: | ---: |')
    for arm in ARM_ORDER_W29:
        if arm not in arms:
            continue
        m = arms[arm]['metrics']
        lines.append(
            f"| `{arm}` | {m['param_opt_mb']['mean']:.3f} | "
            f"{m['active_mlx_mb_b1']['mean']:.2f} / {m['active_mlx_mb_b8']['mean']:.2f} / {m['active_mlx_mb_b32']['mean']:.2f} | "
            f"{m['peak_mlx_mb_b1']['mean']:.2f} / {m['peak_mlx_mb_b8']['mean']:.2f} / {m['peak_mlx_mb_b32']['mean']:.2f} | "
            f"{m['train_peak_mlx_mb']['mean']:.2f} | {m['peak_rss_mb']['mean']:.1f} |"
        )

    families = (
        ('prose_bpb', 1.0, 'BPB', '{:.3f}'),
        ('live_recall_choice', 100.0, 'pp', '{:.2f}'),
        ('assoc_choice', 100.0, 'pp', '{:.2f}'),
        ('multihop_choice', 100.0, 'pp', '{:.2f}'),
        ('tput_b8_tok_s', 1.0, 'tok/s', '{:.1f}'),
        ('tput_b32_tok_s', 1.0, 'tok/s', '{:.1f}'),
        ('train_tokens_per_sec', 1.0, 'tok/s', '{:.1f}'),
        ('train_peak_mlx_mb', 1.0, 'MB', '{:.2f}'),
        ('peak_mlx_mb_b32', 1.0, 'MB', '{:.2f}'),
    )
    for key, scale, unit, fmt in families:
        rows = summary.get('paired_holm', {}).get(key)
        if not rows:
            continue
        lines.append('')
        lines.append(f'### `{key}` (family size m={len(rows)})')
        lines.extend(holm_table(rows, scale, unit, fmt))

    if per_seed:
        lines.append('')
        lines.append('### Per-Seed Records')
        lines.append('| Seed | Arm | Prose BPB | Live (1h / 2h, Hop-1) | B8 / B32 tok/s | Train Peak / B32 Peak MB |')
        lines.append('| ---: | --- | ---: | --- | --- | --- |')
        for r in payload['runs']:
            m = r['metrics']
            lines.append(
                f"| {r['seed']} | `{r['arm']}` | {m['prose_bpb']:.3f} | "
                f"{m['live_recall_choice']*100:.1f}% ({m['assoc_choice']*100:.1f}% / {m['multihop_choice']*100:.1f}%, {m['multihop_hop1']*100:.1f}%) | "
                f"{m['tput_b8_tok_s']:,.0f} / {m['tput_b32_tok_s']:,.0f} | "
                f"{m['train_peak_mlx_mb']:.2f} / {m['peak_mlx_mb_b32']:.2f} |"
            )

    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    per_seed = '--per-seed' in args
    paths = [Path(a) for a in args if a != '--per-seed']
    if len(paths) != 1:
        raise SystemExit('Usage: python scripts/w29_d41_report.py <runs/artifact.json> [--per-seed]')
    payload = json.loads(paths[0].read_text(encoding = 'utf-8'))
    print(render(payload, per_seed = per_seed))


if __name__ == '__main__':
    main()
