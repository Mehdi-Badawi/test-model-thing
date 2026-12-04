"""Run or audit the Wave 55 recall and prose experiment."""

import argparse
from dataclasses import replace
import hashlib
import json
import math

from tmt.runtime.i48_benchmark import student_t_critical, student_t_two_sided_p
from tmt.runtime.w55_zero_pos_cue_grokking_curriculum import (
    ALPHA, ARMS, BEYOND, COLLAPSE_RECALL, CONTRASTS, FAMILIES, HELDOUT_SEEDS, HORIZON, INPLACE, MAX_COLLAPSE_PERCENT,
    MAX_KEY_BLIND, MAX_UPDATES, MIN_COLLAPSE_REDUCTION_PERCENT, MIN_PROSE_GAIN, PARITY_MARGIN, PROSE_MARGIN, PURE,
    RECALL_METRICS, RECALL_TARGETS, SETTINGS, TREATMENTS, _read_journal_file, audit_journal, decode_json, run,
    run_controls,
)
from tmt.util.validation import ValidationError, require


def _audit_metrics(row):
    counts = row['counts']
    rates = {name: count['correct'] / count['total'] for name, count in counts.items() if '/' not in name}
    prose = row['prose']
    # Recompute the pooled beyond-window rate from the three band counts rather than the stored pool.
    rates['beyond_window'] = (sum(counts[band]['correct'] for band in BEYOND)
                              / sum(counts[band]['total'] for band in BEYOND))
    return {**rates, 'prose_bpb': prose['nll_nats'] / (prose['bytes'] * math.log(2))}


def _audit_pair(differences):
    count = len(differences)
    df = count - 1
    mean = sum(differences) / count
    deviation = math.sqrt(sum((diff - mean) ** 2 for diff in differences) / df)
    error = deviation / math.sqrt(count)
    critical = student_t_critical(ALPHA, df)
    half = critical * error
    if error:
        statistic = mean / error
        probability = student_t_two_sided_p(statistic, df)
    elif mean:
        statistic, probability = ('inf' if mean > 0 else '-inf'), 0.0
    else:
        statistic, probability = 0.0, 1.0
    return {'n': count, 'df': df, 'mean_diff': mean, 'sd_diff': deviation, 'se_diff': error,
            't_stat': statistic, 't_crit_95': critical, 'ci95_low': mean - half,
            'ci95_high': mean + half, 'p_raw': probability, 'per_seed_diffs': differences,
            'wins': len([diff for diff in differences if diff > 0]),
            'losses': len([diff for diff in differences if diff < 0]), 'ties': differences.count(0)}


def _audit_holm(entries):
    maximum = 0.0
    for rank, entry in enumerate(sorted(entries, key=lambda item: item['p_raw']), start=1):
        remaining = len(entries) + 1 - rank
        maximum = min(1.0, max(maximum, entry['p_raw'] * remaining))
        alpha = ALPHA / remaining
        half = student_t_critical(alpha, entry['df']) * entry['se_diff']
        mean = entry['mean_diff']
        entry.update(holm_rank=rank, holm_multiplier=remaining, p_holm=maximum, holm_alpha=alpha,
                     holm_ci_low=mean - half, holm_ci_high=mean + half, holm_significant=maximum < ALPHA)
    return entries


def independent_summary(rows):
    """Rebuild the summary with separate aggregation and Holm code."""
    measurements = {(row['seed'], row['arm']): _audit_metrics(row) for row in rows}
    differences_count = len(HELDOUT_SEEDS)
    parameter_fields = ('params', 'backbone_params')
    arms = {}
    for arm in ARMS:
        group = [row for row in rows if row['arm'] == arm]
        grams = [measurements[seed, arm] for seed in HELDOUT_SEEDS]
        arms[arm] = {field: group[0][field] for field in parameter_fields}
        arms[arm].update({field: sum(row[field] for row in grams) / differences_count for field in grams[0]})
        arms[arm].update({field: max(row['stream'][field] for row in group)
                          for field in ('attention_peak_bytes', 'recurrent_peak_bytes')})
        arms[arm]['stream_tok_s'] = (sum(row['stream']['tokens'] for row in group)
                                    / sum(row['stream']['seconds'] for row in group))
        arms[arm]['untrained_max'] = max(row['untrained'][name]['correct'] / row['untrained'][name]['total']
                                        for row in group for name in RECALL_METRICS)
        arms[arm]['collapses'] = len([seed for seed in HELDOUT_SEEDS
                                      if measurements[seed, arm]['beyond_window'] < COLLAPSE_RECALL])

    families = {}
    for family, metrics in FAMILIES.items():
        entries = []
        for metric in metrics:
            for left, right in CONTRASTS:
                diffs = [measurements[seed, left][metric] - measurements[seed, right][metric]
                         for seed in HELDOUT_SEEDS]
                entries.append(dict(arm=left, baseline=right, metric=metric, **_audit_pair(diffs)))
        families[family] = _audit_holm(entries)
    spread = {}
    for field in parameter_fields:
        values = sorted(arm[field] for arm in arms.values())
        spread[field] = (values[-1] - values[0]) / values[0]
    return dict(arms=arms, spread=spread, families=families,
                decisions=_audit_decisions(arms, families, ordered_baseline(rows)))


def ordered_baseline(rows):
    return rows[0]['baselines']


def _audit_decisions(arms, families, baseline):
    """Re-derive Q1 and Q2 and the recall tiers from per-test summaries with separate arithmetic."""
    by_pair = {(item['arm'], item['baseline']): item for item in families['recall'] if item['metric'] == 'beyond_window'}
    by_prose = {(item['arm'], item['baseline']): item for item in families['prose']}
    size = baseline['bytes'] * math.log(2)
    unigram, bigram = baseline['unigram_nll_nats'] / size, baseline['bigram_nll_nats'] / size
    references = {}
    for arm in ARMS:
        recall, bpb = arms[arm]['beyond_window'], arms[arm]['prose_bpb']
        references[arm] = {
            'beyond_window': recall, 'exceeds_key_blind_ceiling': recall > MAX_KEY_BLIND,
            'reaches_60': recall >= RECALL_TARGETS[0], 'reaches_75': recall >= RECALL_TARGETS[1],
            'collapses': arms[arm]['collapses'],
            'joint_pass': recall >= RECALL_TARGETS[0] and MIN_PROSE_GAIN <= unigram - bpb and bpb < bigram,
        }
    treatments = {}
    for arm in TREATMENTS:
        seeds, ours, theirs = len(HELDOUT_SEEDS), arms[arm]['collapses'], arms[HORIZON]['collapses']
        gates = {
            'recall_60': arms[arm]['beyond_window'] >= RECALL_TARGETS[0],
            'beats_pure_holm': by_pair[arm, PURE]['holm_significant'] and by_pair[arm, PURE]['mean_diff'] > 0,
            'beats_horizon_holm': by_pair[arm, HORIZON]['holm_significant'] and by_pair[arm, HORIZON]['mean_diff'] > 0,
            'collapse_rate_at_most_40_percent': ours * 100 <= seeds * MAX_COLLAPSE_PERCENT,
            'collapse_reduction_at_least_40_percent': ours * 100 <= theirs * (100 - MIN_COLLAPSE_REDUCTION_PERCENT),
            'prose_upper_bound_below_margin': by_prose[arm, PURE]['ci95_high'] < PROSE_MARGIN,
        }
        gates['q1_pass'] = all(gates.values())
        gates['supervised_noninferior'] = by_pair[arm, INPLACE]['ci95_low'] > -PARITY_MARGIN
        gates['q2_pass'] = gates['q1_pass'] and gates['supervised_noninferior']
        treatments[arm] = gates
    return {'arms': references, 'treatments': treatments}


def _quadrature_t_tail(statistic, df):
    if isinstance(statistic, str):
        return 0.0
    # Substitute t = sqrt(df) * cot(theta) in the two-sided density integral.
    bound = math.atan2(math.sqrt(df), abs(statistic))
    intervals = 8192
    step = bound / intervals
    terms = ((4 if index % 2 else 2) * math.sin(index * step) ** (df - 1)
             for index in range(1, intervals))
    scale = 2 * math.gamma((df + 1) / 2) / (math.sqrt(math.pi) * math.gamma(df / 2))
    return scale * step * math.fsum([math.sin(bound) ** (df - 1), *terms]) / 3


def _audit_exact_payload():
    _, published = audit_journal(evidence=True)
    raw = _read_journal_file()
    *rows, trailer = map(decode_json, raw.splitlines())
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    summary = independent_summary(ordered)
    rebuilt = dict(trailer['run_metadata'], rows=ordered, summary=summary,
                   journal_sha256=hashlib.sha256(raw).hexdigest())
    encoded = (json.dumps(rebuilt, sort_keys=True, allow_nan=False) + '\n').encode()
    require(encoded == (json.dumps(published, sort_keys=True, allow_nan=False) + '\n').encode(),
            'independent reconstruction differs from held-out payload')
    max_error = 0.0
    df = len(HELDOUT_SEEDS) - 1
    for entries in summary['families'].values():
        tails = [(_quadrature_t_tail(item['t_stat'], df), index, item) for index, item in enumerate(entries)]
        adjusted = 0.0
        for rank, (tail, _, item) in enumerate(sorted(tails)):
            require(item['df'] == df, 'held-out test must have seven degrees of freedom')
            adjusted = min(1.0, max(adjusted, (len(entries) - rank) * tail))
            max_error = max(max_error, abs(tail - item['p_raw']), abs(adjusted - item['p_holm']))
    require(max_error < 1e-12, 'independent Student-t or Holm p-values differ by at least 1e-12')
    print(f'Byte-for-byte reconstruction SHA-256 {hashlib.sha256(encoded).hexdigest()}')
    print(f'Maximum absolute independent Student-t and Holm p-value error {max_error:.3g}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w55_zero_pos_cue_grokking_curriculum.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held-out', 'controls', 'audit'))
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=(2,))
    parser.add_argument('--controls')
    parser.add_argument('--dev-artifact')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args(argv)
    if args.mode != 'dev' and args.updates is not None:
        parser.error('--updates requires dev mode')
    if args.updates is not None and not 0 < args.updates <= MAX_UPDATES:
        parser.error(f'--updates must be between 1 and {MAX_UPDATES}')
    settings = replace(SETTINGS, updates=SETTINGS.updates if args.updates is None else args.updates)
    try:
        if args.mode == 'audit':
            if any((args.out, args.workers, args.lock, args.freeze, args.controls, args.dev_artifact)):
                parser.error('audit reads the pinned lock and journal')
            _audit_exact_payload()
            return
        if args.out is None or args.workers is None:
            parser.error('run requires --out and --workers')
        if args.mode == 'controls':
            if any((args.lock, args.freeze, args.controls, args.dev_artifact)):
                parser.error('controls require only --out and --workers')
            maximum = run_controls(args.workers, args.out)
            print(f'Published {args.out} with maximum untrained recall {maximum:.2%}', flush=True)
            return
        if args.controls is None:
            parser.error('training runs require --controls')
        result = run(args.mode.replace('-', '_'), args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     controls=args.controls, dev_artifact=args.dev_artifact, settings=settings)
    except (ValidationError, OSError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
