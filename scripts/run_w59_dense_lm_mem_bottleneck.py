"""Run or audit the Wave 59 dense-LM and memory-bottleneck experiment."""

import argparse
from dataclasses import replace
import hashlib
import math

from tmt.runtime.i48_benchmark import student_t_critical
from tmt.runtime.w59_dense_lm_mem_bottleneck import (
    ALPHA, ARMS, BEYOND, CALIBRATION, CONTRASTS, CONTROLS, DEVELOPMENT, FAMILIES, HELDOUT_SEEDS, LOCK, MAX_UPDATES,
    OUTPUT, RECALL_METRICS, SETTINGS, _json, audit_journal, gates_from_counts, registered_decisions,
    run_benchmark, run_calibration, run_controls, student_t_tail,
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
                decisions=registered_decisions(rows, arms, families))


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


def _beta_continued_fraction(a, b, x):
    """Modified Lentz evaluation of the incomplete-beta continued fraction."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 2000):
        m2 = 2 * m
        step = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + step * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + step / c
        c = c if abs(c) > tiny else tiny
        result *= d * c
        step = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + step * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + step / c
        c = c if abs(c) > tiny else tiny
        change = d * c
        result *= change
        if abs(change - 1.0) < 1e-16:
            return result
    raise ValidationError('incomplete beta continued fraction did not converge')


def _regularized_beta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    prefix = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return prefix * _beta_continued_fraction(a, b, x) / a
    return 1.0 - prefix * _beta_continued_fraction(b, a, 1.0 - x) / b


def _incomplete_beta_t_tail(statistic, df):
    """Two-sided Student-t tail as the regularized incomplete beta I_{df/(df+t^2)}(df/2, 1/2)."""
    if isinstance(statistic, str):
        return 0.0
    square = statistic * statistic
    # Use the complementary argument near zero so the tail near one keeps full precision.
    if square < df:
        return 1.0 - _regularized_beta(0.5, df / 2.0, square / (df + square))
    return _regularized_beta(df / 2.0, 0.5, df / (df + square))


def _audit_exact_payload(*, verify_published=True):
    if not isinstance(verify_published, bool):
        raise TypeError('verify_published must be a bool')
    ordered, published = audit_journal(evidence=True, verify_published=verify_published)
    summary = independent_summary(ordered)
    encoded = _json(dict(published, rows=ordered, summary=summary))
    require(encoded == _json(published), 'independent reconstruction differs from held-out payload')
    max_error = 0.0
    df = len(HELDOUT_SEEDS) - 1
    for entries in summary['families'].values():
        tails = [(_incomplete_beta_t_tail(item['t_stat'], df), _quadrature_t_tail(item['t_stat'], df), index, item)
                 for index, item in enumerate(entries)]
        adjusted = 0.0
        for rank, (tail, quadrature, _, item) in enumerate(sorted(tails, key=lambda row: row[0])):
            require(item['df'] == df, 'held-out test must have seven degrees of freedom')
            adjusted = min(1.0, max(adjusted, (len(entries) - rank) * tail))
            max_error = max(max_error, abs(tail - item['p_raw']), abs(quadrature - item['p_raw']),
                            abs(adjusted - item['p_holm']))
    require(max_error <= 1e-12, 'independent Student-t or Holm p-values differ by more than 1e-12')
    print(f'Byte-for-byte reconstruction SHA-256 {hashlib.sha256(encoded).hexdigest()}')
    print(f'Maximum absolute independent Student-t and Holm p-value error {max_error:.3g}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w59_dense_lm_mem_bottleneck.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held-out', 'controls', 'calibrate', 'audit'))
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
                parser.error('audit reads the pinned lock, journal and report')
            _audit_exact_payload()
            return
        if args.mode == 'calibrate':
            if any((args.lock, args.freeze, args.controls, args.dev_artifact, args.updates)):
                parser.error('calibration requires only --out and --workers')
            if args.out is None or args.workers is None:
                parser.error('calibration requires --out and --workers')
            best = run_calibration(args.workers, args.out)
            print(f"Published {args.out} with selected weights {best['weights']}", flush=True)
            return
        if args.mode == 'held-out':
            args.out = str(OUTPUT) if args.out is None else args.out
            args.lock = str(LOCK) if args.lock is None else args.lock
            args.controls = str(CONTROLS) if args.controls is None else args.controls
            args.dev_artifact = str(DEVELOPMENT) if args.dev_artifact is None else args.dev_artifact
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
        result = run_benchmark(args.mode.replace('-', '_'), args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     controls=args.controls, dev_artifact=args.dev_artifact, settings=settings)
    except (ValidationError, OSError, TimeoutError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
