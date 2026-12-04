"""Run or audit the Wave 50 recall and prose experiment."""

import argparse
from dataclasses import replace
import hashlib
import json
import math

from tmt.runtime.i48_benchmark import student_t_critical, student_t_two_sided_p
from tmt.runtime.w50_allcolon_convergence_slots import (
    ALPHA, ARMS, CALIBRATION_RATES, CONTRASTS, FAMILIES, GATE_LAGS, HELDOUT_SEEDS, SETTINGS,
    _read_journal_file, audit_journal, decode_json, run, run_controls,
)
from tmt.util.validation import ValidationError, require


def _audit_metrics(row):
    rates = {name: count['correct'] / count['total'] for name, count in row['counts'].items() if '/' not in name}
    prose = row['prose']
    return {
        **{f'recall@{lag}' if lag.isdigit() else lag: rate for lag, rate in rates.items()},
        'beyond_window': sum(rates[str(lag)] for lag in GATE_LAGS) / len(GATE_LAGS),
        'prose_bpb': prose['nll_nats'] / (prose['bytes'] * math.log(2)),
    }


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
        arms[arm]['untrained_max'] = max(row['untrained'][str(lag)]['correct'] / row['untrained'][str(lag)]['total']
                                        for row in group for lag in (16, *GATE_LAGS))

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
    return dict(arms=arms, spread=spread, families=families)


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
    parser = argparse.ArgumentParser(prog='run_w50_allcolon_convergence_slots.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'stability', 'held-out', 'controls', 'audit'))
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=(3,))
    parser.add_argument('--controls')
    parser.add_argument('--dev-artifact')
    parser.add_argument('--stability-artifact')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--learning-rate', type=float, choices=CALIBRATION_RATES)
    args = parser.parse_args(argv)
    if args.mode != 'dev' and args.updates is not None:
        parser.error('--updates requires dev mode')
    if args.mode not in ('dev', 'stability') and args.learning_rate is not None:
        parser.error('--learning-rate requires dev or stability mode')
    settings = replace(SETTINGS, updates=SETTINGS.updates if args.updates is None else args.updates,
                       learning_rate=SETTINGS.learning_rate if args.learning_rate is None else args.learning_rate)
    try:
        if args.mode == 'audit':
            if any((args.out, args.workers, args.lock, args.freeze, args.controls, args.dev_artifact,
                    args.stability_artifact)):
                parser.error('audit reads the pinned lock and journal')
            _audit_exact_payload()
            return
        if args.out is None or args.workers is None:
            parser.error('run requires --out and --workers')
        if args.mode == 'controls':
            if any((args.lock, args.freeze, args.controls, args.dev_artifact, args.stability_artifact)):
                parser.error('controls require only --out and --workers')
            maximum = run_controls(args.workers, args.out)
            print(f'Published {args.out} with maximum untrained recall {maximum:.2%}', flush=True)
            return
        if args.controls is None:
            parser.error('training runs require --controls')
        result = run(args.mode.replace('-', '_'), args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     controls=args.controls, dev_artifact=args.dev_artifact,
                     stability_artifact=args.stability_artifact, settings=settings)
    except (ValidationError, OSError) as exc:
        parser.error(str(exc))
    if args.mode == 'stability':
        print(f'Published {args.out}', flush=True)
    else:
        print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
