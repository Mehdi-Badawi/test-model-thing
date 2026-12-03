"""Render Wave 30 benchmark JSON artifacts as markdown tables.

Usage: python scripts/w30_salience_kv_cl_report.py <runs/artifact.json> [--per-seed]

Tables report the standard 95% paired CI next to the exact Holm-adjusted p-value and significance flag. No Holm-adjusted CI is
printed (a CI at the Holm step-down level has no single coverage statement for the family).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

def ms(stat: dict, scale: float = 1.0, fmt: str = '{:.2f}') -> str:
    if stat['mean'] != stat['mean']: return 'n/a'
    return (fmt + ' ± ' + fmt).format(stat['mean'] * scale, stat['sd'] * scale)

def cell(stat: dict, scale: float, fmt: str) -> str:
    text = ms(stat, scale, fmt)
    return text if text == 'n/a' or scale != 100 else text + '%'

def signed(x: float, fmt: str) -> str: return ('+' if x >= 0 else '−') + fmt.format(abs(x))

def p_text(p: float) -> str: return '<0.00001' if p < 1e-5 else f'{p:.5f}'

def short(arm: str) -> str:
    model, _, policy = arm.partition(' :: ')
    tag = 'salience_kv' if model.endswith('salience_kv') else 'dense_swa'
    return f'{tag} / {policy}'

def holm_table(rows: list[dict], scale: float, unit: str, fmt: str) -> list[str]:
    out = [
        f'| Comparison | Mean Diff ({unit}) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |',
        '| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |',
    ]
    for r in sorted(rows, key = lambda r: r['p_raw']):
        t = r['t_stat'] if isinstance(r['t_stat'], str) else f"{r['t_stat']:+.3f}"
        a, b = r['comparison'].split(' - ')[0], r['comparison'].split(' - ')[-1]
        label = f'{short(a)} − {short(b) if " :: " in b else b}'
        out.append(
            f"| `{label}` | {signed(r['mean_diff'] * scale, fmt)} "
            f"| [{signed(r['ci95_low'] * scale, fmt)}, {signed(r['ci95_high'] * scale, fmt)}] "
            f"| {t} | {p_text(r['p_raw'])} | {p_text(r['p_holm'])} | {'Yes' if r['holm_significant'] else 'No'} "
            f"| {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return out

def criterion_section(criterion: dict | None) -> list[str]:
    if criterion is None: return ['Criterion not evaluated (not all six arms were run).', '']

    f = criterion['forgetting']
    out = [
        f"**Forgetting confirmed (zero-replay SalienceKV loses ≥ 10 pp beyond-window recall on D1–D3, 95% CI > 0): {'YES' if f['confirmed'] else 'NO'}** "
        f"(mean loss {f['forgetting_beyond_mean'] * 100:.2f} pp, 95% CI [{f['ci95_low'] * 100:.2f}, {f['ci95_high'] * 100:.2f}], p_holm {p_text(f['p_holm'])})", '',
    ]
    names = {
        'prior_beyond_beats_uniform_holm': 'D1–D3 beyond-window recall beats uniform replay (Holm p<0.05)',
        'prior_beyond_above_60': 'D1–D3 beyond-window recall > 60%',
        'plasticity_beyond_not_blocked': 'D4 beyond-window recall ≥ uniform replay − 10 pp',
        'plasticity_in_window_at_least_90': 'D4 in-window @16 ≥ 90%',
        'prior_bpb_not_collapsed': 'D1–D3 prose BPB ≤ uniform replay + 0.10',
        'bytes_within_cap': 'serialized replay + anchors ≤ 25,000 B on every seed',
    }
    arms = criterion['arms']
    out += ['| Clause | ' + ' | '.join(f'`{short(a)}`' for a in arms) + ' |', '| --- ' + '| :---: ' * len(arms) + '|']
    for key, label in names.items(): out.append(f'| {label} | ' + ' | '.join('PASS' if v['checks'][key] else 'FAIL' for v in arms.values()) + ' |')
    out.append('| **all clauses** | ' + ' | '.join('**PASS**' if v['passes'] else '**FAIL**' for v in arms.values()) + ' |')
    out += ['', f"**Protection achieved (any protector passes every clause): {'YES' if criterion['protects'] else 'NO'}**", '']
    return out

def render(payload: dict, per_seed: bool) -> str:
    summary, hp = payload['summary'], payload['hyperparams']
    arms = summary['arms']
    lines: list[str] = []

    lo = min(summary['param_counts'].values())
    lines += ['#### Parameter parity', '', '| Arm | Block stack | dim | Params | Delta vs min |', '| --- | --- | ---: | ---: | ---: |']
    for arm, info in arms.items():
        lines.append(f"| `{arm}` | {' + '.join(info['block_stack'])} | {info['dim']} | {info['param_count']:,} | {signed((info['param_count'] - lo) / lo * 100, '{:.2f}')}% |")
    lines += ['', f"Parameter spread: **{summary['param_spread'] * 100:.2f}%**; seeds {payload['seeds']}; wall {payload['wall_sec']:.1f}s; workers {payload['workers']}.", '']

    def row(arm: str, info: dict, keys: list[tuple[str, float, str]]) -> str:
        m = info['metrics']
        return f'| `{short(arm)}` | ' + ' | '.join(cell(m[k], s, f) for k, s, f in keys) + ' |'

    pct = lambda k: (k, 100, '{:.2f}')  # noqa: E731
    lines += [
        f'#### After D4: prior domains D1–D3 (mean ± SD over {len(payload["seeds"])} seeds; chance 25%)', '',
        '| Arm | in-window @16 | beyond @48 | beyond @80 | beyond @128 | beyond mean | D1 @16 | D1 beyond | forgetting (beyond, pp) | prior BPB |',
        '| --- ' + '| ---: ' * 9 + '|',
    ]
    for arm, info in arms.items():
        lines.append(row(arm, info, [pct('prior_r16'), pct('prior_r48'), pct('prior_r80'), pct('prior_r128'), pct('prior_beyond'), pct('d1_r16'), pct('d1_beyond'), pct('forgetting_beyond'), ('prior_bpb', 1, '{:.3f}')]))
    lines.append('')

    lines += [
        '#### After D4: current domain D4 (plasticity)', '',
        '| Arm | @16 | beyond @48 | beyond @80 | beyond @128 | beyond mean | D4 BPB | train tok/s | eval tok/s |', '| --- ' + '| ---: ' * 8 + '|',
    ]
    for arm, info in arms.items():
        lines.append(row(arm, info, [pct('cur_r16'), pct('cur_r48'), pct('cur_r80'), pct('cur_r128'), pct('cur_beyond'), ('cur_bpb', 1, '{:.3f}'), ('train_tokens_per_sec', 1, '{:,.0f}'), ('eval_tokens_per_sec', 1, '{:,.0f}')]))
    lines.append('')

    lines += [
        '#### Replay buffer (as used while training D4) and write-gate drift vs the D1 snapshot', '',
        '| Arm | bytes used (≤ 25,000) | of which anchors | records | unique records | answer facts | bank-hit prior beyond | bank-hit D4 beyond | scorer cosine | scorer rel. L2 | probe-gate rank drift | probe-gate W1 shift |',
        '| --- ' + '| ---: ' * 11 + '|',
    ]
    for arm, info in arms.items():
        lines.append(row(arm, info, [
            ('replay_bytes_used', 1, '{:,.0f}'), ('replay_anchor_bytes', 1, '{:,.0f}'), ('replay_records', 1, '{:.1f}'), ('replay_unique_records', 1, '{:.1f}'),
            ('replay_answer_facts', 1, '{:.1f}'), pct('prior_bank_hit_beyond'), pct('cur_bank_hit_beyond'), ('gate_weight_cosine', 1, '{:.3f}'),
            ('gate_weight_rel_l2', 1, '{:.3f}'), ('gate_rank_drift', 1, '{:.3f}'), ('gate_w1_shift', 1, '{:.3f}'),
        ]))
    lines.append('')

    lines += ['#### Preregistered criterion', '', *criterion_section(summary.get('criterion'))]

    if summary.get('forgetting_vs_zero_holm'):
        rows = summary['forgetting_vs_zero_holm']
        lines += [f'#### Forgetting (D1–D3 beyond-window loss, pp) vs 0 (df={rows[0]["df"]}, Holm over {len(rows)} arms)', '', *holm_table(rows, 100, 'pp', '{:.2f}'), '']

    for metric, rows in summary.get('vs_chance_holm', {}).items():
        if not rows: continue
        lines += [f'#### `{metric}` vs 25% chance floor (df={rows[0]["df"]}, Holm over {len(rows)} arms)', '', *holm_table(rows, 100, 'pp', '{:.2f}'), '']

    titles = {
        'prior_r16': ('D1–D3 in-window recall @16', 100, 'pp', '{:.2f}'), 'prior_r48': ('D1–D3 recall @48', 100, 'pp', '{:.2f}'),
        'prior_r80': ('D1–D3 recall @80', 100, 'pp', '{:.2f}'), 'prior_r128': ('D1–D3 recall @128', 100, 'pp', '{:.2f}'),
        'prior_beyond': ('D1–D3 mean beyond-window recall', 100, 'pp', '{:.2f}'), 'd1_r16': ('D1 retention @16', 100, 'pp', '{:.2f}'),
        'd1_beyond': ('D1 retention beyond-window', 100, 'pp', '{:.2f}'), 'cur_r16': ('D4 in-window recall @16', 100, 'pp', '{:.2f}'),
        'cur_beyond': ('D4 beyond-window recall', 100, 'pp', '{:.2f}'), 'forgetting_beyond': ('Forgetting (beyond-window loss D1–D3, lower better)', 100, 'pp', '{:.2f}'),
        'prior_bpb': ('D1–D3 prose BPB (lower better)', 1, 'BPB', '{:.3f}'), 'cur_bpb': ('D4 prose BPB (lower better)', 1, 'BPB', '{:.3f}'),
        'train_tokens_per_sec': ('Training throughput (tok/s)', 1, 'tok/s', '{:,.1f}'), 'eval_tokens_per_sec': ('Streaming eval throughput (tok/s)', 1, 'tok/s', '{:,.1f}'),
    }
    for metric, rows in summary['paired_holm'].items():
        if not rows: continue  # single-arm dev summaries have no paired comparison families
        title, scale, unit, fmt = titles.get(metric, (metric, 1, '', '{:.3f}'))
        lines += [f'#### {title}: paired Student-t (df={rows[0]["df"]}) with Holm over {len(rows)} comparisons', '', *holm_table(rows, scale, unit, fmt), '']

    if per_seed:
        lines += ['#### Per-seed (after D4)', '', '| Seed | Arm | prior @16 | prior beyond | D1 beyond | D4 @16 | D4 beyond | forgetting | prior BPB | bytes |', '| ---: | --- ' + '| ---: ' * 8 + '|']
        for r in payload['runs']:
            m = r['metrics']
            lines.append(
                f"| {r['seed']} | `{short(r['arm'])}` | {m['prior_r16'] * 100:.1f}% | {m['prior_beyond'] * 100:.1f}% | {m['d1_beyond'] * 100:.1f}% | {m['cur_r16'] * 100:.1f}% "
                f"| {m['cur_beyond'] * 100:.1f}% | {m['forgetting_beyond'] * 100:.1f} pp | {m['prior_bpb']:.3f} | {m['replay_bytes_peak']:,.0f} |"
            )
        lines.append('')

    return '\n'.join(lines)

def main(argv: list[str]) -> None:
    paths = [a for a in argv if not a.startswith('--')]
    if len(paths) != 1: raise SystemExit(__doc__)
    payload = json.loads(Path(paths[0]).read_text())
    print(render(payload, '--per-seed' in argv))

if __name__ == '__main__':
    main(sys.argv[1:])
