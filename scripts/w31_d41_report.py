"""Render a Wave 31 D#41 JSON artifact as markdown tables.

Confirmatory Holm (`m = 4`) is printed separately from the unadjusted exploratory table.
The interval column is the unadjusted 95% Paired CI.

Usage: python scripts/w31_d41_report.py <runs/artifact.json> [--per-seed]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tmt.runtime.w31_d41_partial_vocab_high_power import ARM_ORDER_W31, W31_HOLM_M, recall_gap_recovery


def signed(val: float, fmt: str) -> str:
    return ('+' if val >= 0 else '−') + fmt.format(abs(val))


def p_str(p: float | None) -> str:
    if p is None:
        return '—'
    return '<0.00001' if p < 1e-5 else f'{p:.5f}'


def ms(stat: dict, fmt: str = '{:.2f}') -> str:
    return (fmt + ' ± ' + fmt).format(stat['mean'], stat['sd'])


def paired_table(rows: list[dict], scale: float, unit: str, fmt: str, *, holm: bool) -> list[str]:
    df = rows[0]['df'] if rows else 7
    if holm:
        header = (
            f'| Comparison | Mean diff ({unit}) | 95% Paired CI | $t_{{{df}}}$ | '
            f'$p_{{\\text{{raw}}}}$ | $p_{{\\text{{Holm}}}}$ | Gate | W/L/T |'
        )
    else:
        header = (
            f'| Comparison | Mean diff ({unit}) | 95% Paired CI | $t_{{{df}}}$ | '
            f'$p_{{\\text{{raw}}}}$ | W/L/T |'
        )
    out = [header, '| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |' if holm else '| --- | ---: | ---: | ---: | ---: | :---: |']
    for row in rows:
        t = row['t_stat'] if isinstance(row['t_stat'], str) else f"{row['t_stat']:+.3f}"
        left = (
            f"| `{row['comparison']}` | {signed(row['mean_diff'] * scale, fmt)} "
            f"| [{signed(row['ci95_low'] * scale, fmt)}, {signed(row['ci95_high'] * scale, fmt)}] "
            f"| {t} | {p_str(row['p_raw'])} "
        )
        if holm:
            gate = 'pass' if row.get('gate_pass') else 'fail'
            left += f"| {p_str(row.get('p_holm'))} | {gate} "
        left += f"| {row['wins']}/{row['losses']}/{row['ties']} |"
        out.append(left)
    return out


def render(payload: dict, per_seed: bool = False) -> str:
    if payload.get('phase') == 'dev_calibration':
        return _render_dev(payload)
    summary = payload['summary']
    arms = summary['arms']
    lines: list[str] = []
    mismatches = sum(
        1
        for row in payload['runs']
        if row['raw_counts']['assoc']['choice_hits'] != row['raw_counts']['assoc']['exact_hits']
        or row['raw_counts']['multihop']['choice_hits'] != row['raw_counts']['multihop']['exact_hits']
    )
    hp = payload['hyperparams']
    lines.append(
        f"mode={payload['mode']}, seeds={payload['seeds']}, wall={payload['wall_sec']:.2f}s, "
        f"grad_alpha={hp['grad_alpha']}, bpe_K={hp['bpe_untied_prefix']}, "
        f"partial_byte_K={hp['partial_byte_prefix']}, grad_byte_K={hp['grad_byte_prefix']}, "
        f"holm_m={summary.get('holm_m', W31_HOLM_M)}, ci={summary.get('ci_label', '95% Paired CI')}, "
        f"exact_choice_mismatches={mismatches}/{len(payload['runs'])}"
    )
    lines.append('')
    lines.append('| Arm | `dim` | Params | Save % | Prose BPB | Live recall (`1h / 2h`, hop-1) | B8 / B32 tok/s | Param+opt MB | Train peak / B32 peak MB |')
    lines.append('| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |')
    for arm in ARM_ORDER_W31:
        if arm not in arms:
            continue
        info = arms[arm]
        m = info['metrics']
        save = (info['param_savings_pct'] or 0.0) * 100.0
        lines.append(
            f"| `{arm}` | {info['dim']} | {info['param_count']:,} | {save:.2f}% | "
            f"{ms(m['prose_bpb'], '{:.3f}')} | "
            f"{m['live_recall_choice']['mean']*100:.2f}% "
            f"({m['assoc_choice']['mean']*100:.1f}% / {m['multihop_choice']['mean']*100:.1f}%, "
            f"{m['multihop_hop1']['mean']*100:.1f}%) | "
            f"{m['tput_b8_tok_s']['mean']:,.0f} / {m['tput_b32_tok_s']['mean']:,.0f} | "
            f"{m['param_opt_mb']['mean']:.3f} | "
            f"{m['train_peak_mlx_mb']['mean']:.2f} / {m['peak_mlx_mb_b32']['mean']:.2f} |"
        )

    panel = 'bpe1025:tmt0x3+swa'
    live = {}
    for tying in ('untied', 'tied_plain', 'tied_partial_vocab', 'tied_partial_vocab_grad_decoupled'):
        arm = f'{panel}:{tying}'
        if arm in arms:
            live[tying] = arms[arm]['metrics']['live_recall_choice']['mean']
    if {'untied', 'tied_plain'} <= set(live):
        lines.append('')
        lines.append(f'### `{panel}` live-recall gap recovery')
        lines.append('| Arm | Live recall | Recovery |')
        lines.append('| --- | ---: | ---: |')
        for tying, value in live.items():
            rec = recall_gap_recovery(value, live['tied_plain'], live['untied'])
            rec_s = '—' if rec is None or tying in ('untied', 'tied_plain') else f'{rec * 100:.2f}%'
            lines.append(f'| `{tying}` | {value * 100:.2f}% | {rec_s} |')

    confirmatory = summary.get('confirmatory') or []
    if confirmatory:
        lines.append('')
        lines.append(f'### Confirmatory family (`m = {len(confirmatory)}`, Holm α = 0.05)')
        recall_rows = [row for row in confirmatory if row.get('metric') == 'live_recall_choice']
        byte_rows = [row for row in confirmatory if row.get('metric') == 'prose_bpb']
        if recall_rows:
            lines.extend(paired_table(recall_rows, 100.0, 'pp', '{:.2f}', holm = True))
            for row in recall_rows:
                if row.get('recovery') is not None:
                    lines.append(f"- `{row['comparison']}` recovery `{row['recovery'] * 100:.2f}%`")
        if byte_rows:
            lines.append('')
            lines.extend(paired_table(byte_rows, 1.0, 'BPB', '{:.3f}', holm = True))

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
        ('peak_rss_mb', 1.0, 'MB', '{:.2f}'),
        ('param_opt_mb', 1.0, 'MB', '{:.3f}'),
    )
    exploratory = summary.get('exploratory') or {}
    for key, scale, unit, fmt in families:
        rows = exploratory.get(key)
        if not rows:
            continue
        lines.append('')
        lines.append(f'### Exploratory `{key}` (unadjusted, not in the m={W31_HOLM_M} family)')
        lines.extend(paired_table(rows, scale, unit, fmt, holm = False))

    if per_seed:
        lines.append('')
        lines.append('### Per-seed records')
        lines.append('| Seed | Arm | Prose BPB | Live | B8 / B32 tok/s | Train peak / B32 peak MB |')
        lines.append('| ---: | --- | ---: | ---: | --- | --- |')
        for row in payload['runs']:
            m = row['metrics']
            lines.append(
                f"| {row['seed']} | `{row['arm']}` | {m['prose_bpb']:.3f} | "
                f"{m['live_recall_choice']*100:.1f}% | "
                f"{m['tput_b8_tok_s']:,.0f} / {m['tput_b32_tok_s']:,.0f} | "
                f"{m['train_peak_mlx_mb']:.2f} / {m['peak_mlx_mb_b32']:.2f} |"
            )
    return '\n'.join(lines)


def _render_dev(payload: dict) -> str:
    lines = [
        f"phase={payload['phase']}, seeds={payload['seeds']}, wall={payload['wall_sec']:.2f}s, workers={payload['workers']}",
        '',
        '### `tied_partial_vocab` dev grid',
        '| K_byte | Live recall | Recovery | byte tmt0 ΔBPB | byte swa ΔBPB | Byte-safe |',
        '| ---: | ---: | ---: | ---: | ---: | :---: |',
    ]
    for row in payload['partial_rows']:
        rec = row['recovery']
        rec_s = '—' if rec is None else f'{rec * 100:.2f}%'
        lines.append(
            f"| {row['k_byte']} | {row['live_recall']*100:.2f}% | {rec_s} | "
            f"{row['byte_delta']['tmt0']:+.3f} | {row['byte_delta']['tmt0x3+swa']:+.3f} | "
            f"{'yes' if row['byte_safe'] else 'no'} |"
        )
    lines.extend([
        '',
        '### `tied_partial_vocab_grad_decoupled` dev grid',
        '| alpha | K_byte | Live recall | Recovery | byte tmt0 ΔBPB | byte swa ΔBPB | Byte-safe |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | :---: |',
    ])
    for row in payload['grad_rows']:
        rec = row['recovery']
        rec_s = '—' if rec is None else f'{rec * 100:.2f}%'
        lines.append(
            f"| {row['alpha']:.2f} | {row['k_byte']} | {row['live_recall']*100:.2f}% | {rec_s} | "
            f"{row['byte_delta']['tmt0']:+.3f} | {row['byte_delta']['tmt0x3+swa']:+.3f} | "
            f"{'yes' if row['byte_safe'] else 'no'} |"
        )
    sel = payload['selection']
    lines.extend([
        '',
        f"Chosen partial `K_byte={sel['tied_partial_vocab']['k_byte']}` "
        f"fallback=`{sel['tied_partial_vocab']['fallback']}`.",
        f"Chosen grad `alpha={sel['tied_partial_vocab_grad_decoupled']['alpha']}` "
        f"`K_byte={sel['tied_partial_vocab_grad_decoupled']['k_byte']}` "
        f"fallback=`{sel['tied_partial_vocab_grad_decoupled']['fallback']}`.",
    ])
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    per_seed = '--per-seed' in args
    paths = [Path(a) for a in args if a != '--per-seed']
    if len(paths) != 1:
        raise SystemExit('Usage: python scripts/w31_d41_report.py <runs/artifact.json> [--per-seed]')
    payload = json.loads(paths[0].read_text(encoding = 'utf-8'))
    print(render(payload, per_seed = per_seed))


if __name__ == '__main__':
    main()
