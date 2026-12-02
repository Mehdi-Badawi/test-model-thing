"""Render a Wave 31 / D#47 benchmark JSON artifact as markdown. Fails closed on any parity/safety violation.

Usage: python scripts/w31_d47_report.py <runs/artifact.json> [--per-cell]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MECHS = ('unverified_mean', 'commit_only', 'full_backprop_zk_bound', 'freivalds_k4', 'freivalds_k16', 'spotcheck_p0.10', 'spotcheck_p0.25', 'spotcheck_p0.50')
ATTACKS = ('sign_flip', 'scale_10x', 'stealth_poison_0.2x', 'post_commit_equivocation')

STATUS = {
    'unverified_mean': ('nothing', 'none'),
    'commit_only': ('post-commit equivocation only (SHA-256 binding of weights/batch/gradient); a poison consistent with its commitment passes', 'cryptographic (collision resistance), for equivocation only'),
    'full_backprop_zk_bound': ('exact integer re-execution of the committed step: every wrong gradient is rejected. NOT a proof system: constraints are an analytic count', 'exact for the executed relation; a real ZK proof adds a prover, not measured here'),
    'freivalds_k4': ('4 Fiat-Shamir directions: claimed <u,g> vs forward-mode JVP of the batch loss (end-to-end, no trusted witness)', 'probabilistic and float-tolerance based (not a finite-field proof)'),
    'freivalds_k16': ('16 Fiat-Shamir directions, same check', 'probabilistic and float-tolerance based (not a finite-field proof)'),
    'spotcheck_p0.10': ('exact replica re-execution on an audited 10% of submissions', 'probabilistic: undetected per round with prob 0.90'),
    'spotcheck_p0.25': ('exact replica re-execution on an audited 25% of submissions', 'probabilistic: undetected per round with prob 0.75'),
    'spotcheck_p0.50': ('exact replica re-execution on an audited 50% of submissions', 'probabilistic: undetected per round with prob 0.50'),
}

def pct(x: float, digits: int = 2) -> str: return f'{x * 100:.{digits}f}%'
def signed(x: float, fmt: str) -> str: return ('+' if x >= 0 else '−') + fmt.format(abs(x))
def p_text(p: float) -> str: return '<0.00001' if p < 1e-5 else f'{p:.5f}'
def sci(x: float) -> str: return f'{x:.3e}'

def validate(payload: dict) -> None:
    """Fail-closed: refuse to render anything if the artifact records a parity/safety violation or is structurally incomplete."""

    problems = []
    if payload.get('violations'): problems += [f'recorded violation: {v}' for v in payload['violations']]
    for key in ('summary', 'cells', 'seeds', 'hyperparams'):
        if key not in payload or payload[key] in (None, {}, []): problems.append(f'missing or empty {key!r}')
    summary = payload.get('summary') or {}
    for key in ('pooled', 'per_seed', 'paired_holm', 'scaling', 'criteria'):
        if key not in summary: problems.append(f'summary lacks {key!r}')
    if not problems and payload.get('mode') == 'held_out':
        expected = len(payload['seeds']) * len(payload.get('backbones', ['tmt0', 'gdn'])) * len(payload.get('dims', [64, 128, 256]))
        if len(payload['cells']) != expected: problems.append(f"expected {expected} cells, found {len(payload['cells'])}")
    if not problems:
        for c in payload['cells']:
            if c['parity']['mismatches']: problems.append(f"parity drift in seed={c['seed']} {c['backbone']} dim={c['dim']}")
    if problems: raise SystemExit('fail-closed: refusing to render, ' + '; '.join(problems))

def holm_table(rows: list[dict], scale: float, unit: str, fmt: str) -> list[str]:
    out = [f'| Comparison | Mean diff ({unit}) | 95% paired CI | Holm CI | t | p_raw | p_holm | Sig | W/L/T |', '| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |']
    for r in sorted(rows, key = lambda r: r['p_raw']):
        t = r['t_stat'] if isinstance(r['t_stat'], str) else f"{r['t_stat']:+.3f}"
        out.append(
            f"| `{r['comparison']}` | {signed(r['mean_diff'] * scale, fmt)} | [{signed(r['ci95_low'] * scale, fmt)}, {signed(r['ci95_high'] * scale, fmt)}] "
            f"| [{signed(r['holm_ci_low'] * scale, fmt)}, {signed(r['holm_ci_high'] * scale, fmt)}] | {t} | {p_text(r['p_raw'])} | {p_text(r['p_holm'])} "
            f"| {'Yes' if r['holm_significant'] else 'No'} | {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return out

def render(payload: dict, per_cell: bool) -> str:
    validate(payload)
    summary, hp = payload['summary'], payload['hyperparams']
    pooled, scaling, crit = summary['pooled'], summary['scaling'], summary['criteria']
    cells = payload['cells']
    lines: list[str] = []

    lines += [
        f"#### Run: mode `{payload['mode']}`, seeds {payload['seeds']}, {len(cells)} cells, workers {payload['workers']}, wall {payload['wall_sec']:.1f}s", '',
        f"Rounds {hp.get('rounds')}, clients {hp.get('clients')} (1 attacker, {hp.get('clients', 3) - 1} honest), batch {hp.get('batch_seqs')} sequences, "
        f"SGD lr {hp.get('lr')} with norm clip {hp.get('grad_clip')}, fixed point 2^-{payload['fixed_bits']}, Freivalds tolerance {hp.get('freivalds_tol')}.", '',
    ]

    lines += ['#### What each mechanism actually establishes', '', '| Mechanism | Establishes | Soundness kind |', '| --- | --- | --- |']
    for m in MECHS: lines.append(f'| `{m}` | {STATUS[m][0]} | {STATUS[m][1]} |')
    lines.append('')

    head = ' | '.join(a for a in ATTACKS)
    lines += [f'#### Detection rate of the Byzantine submission (pooled over seeds x backbones x dims x rounds; 99% Wilson CI)', '',
              f'| Mechanism | {head} | false rejection | mean first-detect round |', '| --- ' + '| ---: ' * (len(ATTACKS) + 2) + '|']
    for m in MECHS:
        p = pooled[m]
        cols = ' | '.join(f"{pct(p['by_attack'][a]['rate'], 1)} [{pct(p['by_attack'][a]['wilson99_low'], 1)}, {pct(p['by_attack'][a]['wilson99_high'], 1)}]" for a in ATTACKS)
        fd = '—' if p['mean_first_detect_round'] is None else f"{p['mean_first_detect_round']:.2f}"
        lines.append(f"| `{m}` | {cols} | {p['false_rejection_rate'] * 100:.3f}% ({p['honest_rejected']}/{p['honest_submissions']}) | {fd} |")
    lines.append('')

    ps = summary['per_seed']
    lines += ['#### Eval BPB and verifier cost (mean over seeds)', '',
              '| Mechanism | benign BPB | BPB under attack (3 poison + equivocation) | overhead vs `unverified_mean` | per-seed overhead range |', '| --- | ---: | ---: | ---: | --- |']
    for m in MECHS:
        seeds = list(ps[m])
        att = sum(ps[m][s]['bpb_under_attack'] for s in seeds) / len(seeds)
        ov = [ps[m][s]['overhead_ratio'] for s in seeds]
        lines.append(f"| `{m}` | {pooled[m]['benign_bpb']:.4f} | {att:.4f} | {sum(ov) / len(ov):.3f}x | {min(ov):.3f}x – {max(ov):.3f}x |")
    lines += ['', 'Overhead = (client step + verifier work) / client step, from dedicated per-cell microbenchmarks (median of replicated runs) and independent of the cached trajectory runs.', '']

    geo: dict[str, list[float]] = {}
    for c in cells:
        for a, g in c['attack_geometry'].items(): geo.setdefault(a, []).append((g['norm_ratio'], g['cosine']))
    lines += ['#### Attack geometry (submitted vs honest gradient) and projection-check margin', '', '| Attack | norm ratio | cosine | min projection score (worst cell) | honest max score (all cells) |', '| --- | ---: | ---: | ---: | ---: |']
    honest_max = max(c['freivalds_scores_honest_max'] for c in cells)
    for a in ATTACKS:
        nr = sum(x[0] for x in geo[a]) / len(geo[a])
        cs = sum(x[1] for x in geo[a]) / len(geo[a])
        mins = [c['freivalds_scores_poison_min'].get(a) for c in cells if c['freivalds_scores_poison_min'].get(a) is not None]
        lines.append(f"| `{a}` | {nr:.3f} | {cs:+.3f} | {sci(min(mins)) if mins else '—'} | {sci(honest_max)} |")
    lines.append('')

    lines += ['#### Arithmetization scaling with width (analytic gate counts; batch tokens fixed per cell)', '']
    for backbone, s in scaling.items():
        lines += [f'##### `{backbone}` (2 layers)', '', '| dim | params | constraints | witness bytes | forward matmul MACs | JVP-projection k=4 mults | JVP-projection k=16 mults | witness-Freivalds k=4 MACs (analytic) |', '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for i, d in enumerate(s['dims']):
            lines.append(f"| {d} | {int(s['param_count'][i]):,} | {int(s['constraints'][i]):,} | {int(s['witness_bytes'][i]):,} | {int(s['forward_matmul_macs'][i]):,} | {int(s['jvp_k4_mult'][i]):,} | {int(s['jvp_k16_mult'][i]):,} | {int(s['witness_freivalds_k4_macs'][i]):,} |")
        e = s['exponents']
        lines += ['', f"Log-log exponent vs `dim` (64→256): constraints **{e['constraints']:.3f}**, witness bytes {e['witness_bytes']:.3f}, forward matmul MACs {e['forward_matmul_macs']:.3f}, "
                  f"JVP-projection k=4 {e['jvp_k4_mult']:.3f}, k=16 {e['jvp_k16_mult']:.3f}, witness-Freivalds k=4 {e['witness_freivalds_k4_macs']:.3f}, parameters {e['param_count']:.3f}.", '']
        w = s['wall_clock']
        lines += ['| wall-clock (median s) | ' + ' | '.join(f'dim {d}' for d in s['dims']) + ' | exponent |', '| --- ' + '| ---: ' * (len(s['dims']) + 1) + '|']
        for k, v in w.items(): lines.append(f'| `{k}` | ' + ' | '.join(f'{x:.4f}' for x in v['values']) + f" | {v['exponent']:.3f} |")
        lines.append('')

    lines += ['#### Per-submission bytes (k=16 / p_audit rows reveal data only on demand)', '',
              '| Mechanism | commitment bytes | extra witness bytes shipped | note |', '| --- | ---: | ---: | --- |',
              '| `commit_only` | 96 + 32 | 0 | three SHA-256 digests + binding digest |',
              '| `full_backprop_zk_bound` | 96 + 32 | up to witness bytes above (8 B per wire, analytic) | witness lives with the prover; a succinct proof would replace it (not built) |',
              '| `freivalds_k4/16` | 96 + 32 | 0 | verifier recomputes the forward-mode pass; needs `(weights, batch)` |',
              '| `spotcheck_*` | 96 + 32 | batch reveal on audit | verifier re-executes on audit |', '']

    lines += ['#### Preregistered criteria', '']
    k4 = crit['K4_spotcheck_calibration']
    lines += [
        '| Clause | Result |', '| --- | :---: |',
        f"| K1 `full_backprop_zk_bound` detects 100% of every poison and falsely rejects 0 | {'PASS' if crit['K1_zk_complete_and_sound'] else 'FAIL'} |",
        f"| K2 honest replicas match to 0 integer drift ({crit['K2_replica_parity_zero_drift']['mismatches']}/{crit['K2_replica_parity_zero_drift']['checks']}) | {'PASS' if crit['K2_replica_parity_zero_drift']['passes'] else 'FAIL'} |",
        f"| K3 `freivalds_k16` detects ≥99% of consistent poisons, 0 false rejections | {'PASS' if crit['K3_freivalds_k16_detects'] else 'FAIL'} |",
        '| K4 spot-check realized detection inside the 99% Wilson interval of `p_audit` | ' + ', '.join(f"p={v['p_audit']}: {pct(v['realized'], 1)} [{pct(v['wilson99'][0], 1)}, {pct(v['wilson99'][1], 1)}] {'PASS' if v['calibrated'] else 'FAIL'}" for v in k4.values()) + ' |',
        '| K5 fitted constraint exponent in [1.0, 2.0] | ' + ', '.join(f"{b}: {v['exponent']:.3f} {'PASS' if v['in_band'] else 'FAIL'}" for b, v in crit['K5_constraint_exponent_in_band'].items()) + ' |',
        f"| K6 end-to-end projection check costs MORE than re-execution (k=4: {crit['K6_projection_vs_reexecution']['freivalds_k4_over_zk']:.2f}x, k=16: {crit['K6_projection_vs_reexecution']['freivalds_k16_over_zk']:.2f}x of re-execution overhead) | {'PASS' if crit['K6_projection_vs_reexecution']['end_to_end_projection_is_not_cheaper'] else 'FAIL'} |",
        f"| **all primary clauses** | **{'PASS' if crit['all_primary'] else 'FAIL'}** |", '',
    ]

    titles = {'detect_rate': ('Detection rate of poison attacks (pp, higher better)', 100, 'pp', '{:.2f}'),
              'bpb_under_attack': ('Eval BPB under attack (lower better)', 1, 'BPB', '{:.4f}'),
              'overhead_ratio': ('Verifier overhead ratio (x of a bare step)', 1, 'x', '{:.3f}')}
    for metric, rows in summary['paired_holm'].items():
        title, scale, unit, fmt = titles.get(metric, (metric, 1, '', '{:.3f}'))
        lines += [f'#### {title}: paired Student-t (df={rows[0]["df"]}) with Holm over {len(rows)} comparisons', '', *holm_table(rows, scale, unit, fmt), '']

    if per_cell:
        lines += ['#### Per-cell', '', '| seed | backbone | dim | params | step ms | reexec ms | fv4 ms | fv16 ms | wall s | parity |', '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for c in cells:
            t = c['timings']
            lines.append(f"| {c['seed']} | {c['backbone']} | {c['dim']} | {c['param_count']:,} | {t['step_sec'] * 1e3:.1f} | {t['reexec_sec'] * 1e3:.1f} | {t['freivalds_k4_sec'] * 1e3:.1f} | {t['freivalds_k16_sec'] * 1e3:.1f} | {c['wall_sec']:.1f} | {c['parity']['mismatches']}/{c['parity']['checks']} |")
        lines.append('')

    return '\n'.join(lines)

def main(argv: list[str]) -> None:
    paths = [a for a in argv if not a.startswith('--')]
    if len(paths) != 1: raise SystemExit(__doc__)
    print(render(json.loads(Path(paths[0]).read_text()), '--per-cell' in argv))

if __name__ == '__main__':
    main(sys.argv[1:])
