"""Run or audit the Wave 57 recall and prose experiment."""

import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import math

from tmt.model.w57_bpe_surprisal_content_write_symmetry import gates_from_counts
from tmt.runtime.i48_benchmark import student_t_critical
from tmt.runtime.w57_bpe_surprisal_content_write_symmetry import (
    ALPHA, ARMS, BEYOND, CONTRASTS, FAMILIES, HELDOUT_SEEDS, MAX_UPDATES, RECALL_METRICS, SETTINGS,
    BASELINE, COMBINED, ORACLE, PURE_UNTIED, TREATMENTS, audit_journal, run, run_controls, student_t_tail,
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
        probability = student_t_tail(statistic, df)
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


def _audit_decisions(measurements, arms, families):
    """Check treatment criteria from the independently aggregated seed measurements."""
    endpoint = {(entry['arm'], entry['baseline'], entry['metric']): entry
                for entries in families.values() for entry in entries}
    collapse_counts = {
        arm: len([seed for seed in HELDOUT_SEEDS if measurements[seed, arm]['beyond_window'] < 0.4])
        for arm in arms
    }
    treatments = {}
    for arm in TREATMENTS:
        prose = endpoint[arm, BASELINE, 'prose_bpb']
        upper = prose['mean_diff'] + prose['se_diff'] * student_t_critical(0.10, len(HELDOUT_SEEDS) - 1)
        baseline = endpoint[arm, BASELINE, 'beyond_window']
        pure = endpoint[arm, PURE_UNTIED, 'beyond_window']
        conditions = {
            'recall_pass': arms[arm]['beyond_window'] >= 0.65,
            'collapse_pass': collapse_counts[arm] <= 2,
            'prose_noninferior': upper <= 0.05,
            'positive_and_holm_significant_vs_baseline': baseline['mean_diff'] > 0 and baseline['p_holm'] < 0.05,
            'positive_and_holm_significant_vs_pure_gdn': pure['mean_diff'] > 0 and pure['p_holm'] < 0.05,
        }
        treatments[arm] = dict(conditions, prose_ci90_upper=upper, joint_pass=all(conditions.values()))
    return dict(collapse_counts=collapse_counts, treatments=treatments, primary_pass=treatments[COMBINED]['joint_pass'],
                oracle_recall_gap=endpoint[ORACLE, COMBINED, 'beyond_window']['mean_diff'])


def independent_summary(rows):
    """Rebuild the summary with separate aggregation and Holm code."""
    measurements = {(row['seed'], row['arm']): _audit_metrics(row) for row in rows}
    differences_count = len(HELDOUT_SEEDS)
    parameter_fields = ('params', 'backbone_params')
    arms = {}
    for arm in ARMS:
        group = [row for row in rows if row['arm'] == arm]
        seed_metrics = [measurements[seed, arm] for seed in HELDOUT_SEEDS]
        arms[arm] = {field: group[0][field] for field in parameter_fields}
        arms[arm].update({field: sum(row[field] for row in seed_metrics) / differences_count
                          for field in seed_metrics[0]})
        arms[arm].update({field: max(row['stream'][field] for row in group)
                          for field in ('attention_peak_bytes', 'recurrent_peak_bytes')})
        arms[arm]['stream_tok_s'] = (sum(row['stream']['tokens'] for row in group)
                                    / sum(row['stream']['seconds'] for row in group))
        arms[arm]['untrained_max'] = max(row['untrained'][name]['correct'] / row['untrained'][name]['total']
                                        for row in group for name in RECALL_METRICS)

    families = {}
    for family, metrics in FAMILIES.items():
        entries = []
        for metric in metrics:
            for left, right in CONTRASTS:
                diffs = [measurements[seed, left][metric] - measurements[seed, right][metric]
                         for seed in HELDOUT_SEEDS]
                entries.append(dict(arm=left, baseline=right, metric=metric, **_audit_pair(diffs)))
        families[family] = _audit_holm(entries)
    budgets = gates_from_counts([arms[arm]['params'] for arm in ARMS],
                                [arms[arm]['backbone_params'] for arm in ARMS])
    return dict(arms=arms, parameter_gates=budgets, families=families,
                decisions=_audit_decisions(measurements, arms, families))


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


@lru_cache(maxsize=82)
def _quadrature_t_critical(alpha, df):
    """Invert the independent tail over the registered range of Holm levels."""
    lower, upper = 0.0, 32.0
    for _ in range(52):
        middle = (lower + upper) / 2
        if _quadrature_t_tail(middle, df) > alpha:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def _audit_intervals(summary, df):
    critical_95 = _quadrature_t_critical(ALPHA, df)
    critical_90 = _quadrature_t_critical(0.10, df)
    errors = []
    for entries in summary['families'].values():
        for item in entries:
            mean, error = item['mean_diff'], item['se_diff']
            regular = critical_95 * error
            holm = _quadrature_t_critical(item['holm_alpha'], df) * error if error else 0.0
            errors.extend((abs(item['t_crit_95'] - critical_95),
                           abs(item['ci95_low'] - (mean - regular)), abs(item['ci95_high'] - (mean + regular)),
                           abs(item['holm_ci_low'] - (mean - holm)), abs(item['holm_ci_high'] - (mean + holm))))
    for item in summary['families']['prose']:
        arm = item['arm']
        if arm in TREATMENTS and item['baseline'] == BASELINE:
            upper = item['mean_diff'] + critical_90 * item['se_diff']
            errors.append(abs(summary['decisions']['treatments'][arm]['prose_ci90_upper'] - upper))
    return max(errors)


def _audit_exact_payload(*, before_report=False):
    ordered, published = audit_journal(evidence=True, verify_published=not before_report)
    summary = independent_summary(ordered)
    rebuilt = dict(published, rows=ordered, summary=summary)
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
    require(max_error <= 1e-12, 'independent Student-t or Holm p-values differ by more than 1e-12')
    interval_error = _audit_intervals(summary, df)
    require(interval_error <= 1e-12, 'independent Student-t critical values or intervals differ by more than 1e-12')
    print(f'Byte-for-byte reconstruction SHA-256 {hashlib.sha256(encoded).hexdigest()}')
    print(f'Maximum absolute independent Student-t and Holm p-value error {max_error:.3g}')
    print(f'Maximum absolute independent Student-t critical-value and interval error {interval_error:.3g}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w57_bpe_surprisal_content_write_symmetry.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held-out', 'controls', 'audit'))
    parser.add_argument('--before-report', action='store_true', help='audit before the report commit exists')
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=(2,))
    parser.add_argument('--controls')
    parser.add_argument('--dev-artifact')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args(argv)
    if args.before_report and args.mode != 'audit':
        parser.error('--before-report requires audit mode')
    if args.mode != 'dev' and args.updates is not None:
        parser.error('--updates requires dev mode')
    if args.updates is not None and not 0 < args.updates <= MAX_UPDATES:
        parser.error(f'--updates must be between 1 and {MAX_UPDATES}')
    settings = replace(SETTINGS, updates=SETTINGS.updates if args.updates is None else args.updates)
    try:
        if args.mode == 'audit':
            if any((args.out, args.workers, args.lock, args.freeze, args.controls, args.dev_artifact)):
                parser.error('audit reads the pinned lock and journal')
            _audit_exact_payload(before_report=args.before_report)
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
