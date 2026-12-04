"""Run or audit the Wave 51 all-colon BPE reshead and sixteen-slot soft-KV experiment."""

import argparse
from dataclasses import replace
import hashlib
import json
import math

from tmt.runtime.i48_benchmark import student_t_critical, student_t_two_sided_p
from tmt.runtime.w51_bpe_reshead_allcolon_s16 import (
    ALPHA, ARMS, BARRIER_RECALL, COLLAPSE_RECALL, CONTRASTS, DF, FAMILIES, GATE_LAGS, HELDOUT_SEEDS, HELDOUT_WORKERS,
    JOURNAL, MAX_COLLAPSE_FRACTION, MIN_PROSE_GAIN, NONINFERIORITY_BPB, OUTPUT, SETTINGS, audit_journal, run,
    run_controls,
)
from tmt.util.validation import ValidationError, require


PRESERVE_MARGIN = 0.05


def _audit_metrics(row):
    rates = {name: count['correct'] / count['total'] for name, count in row['counts'].items()}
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
    seed_count = len(HELDOUT_SEEDS)
    parameter_fields = ('params', 'backbone_params')
    arms = {}
    for arm in ARMS:
        group = [row for row in rows if row['arm'] == arm]
        grams = [measurements[seed, arm] for seed in HELDOUT_SEEDS]
        arms[arm] = {field: group[0][field] for field in parameter_fields}
        arms[arm].update({field: sum(row[field] for row in grams) / seed_count for field in grams[0]})
        arms[arm]['beyond_window_sd'] = math.sqrt(sum(
            (row['beyond_window'] - arms[arm]['beyond_window']) ** 2 for row in grams) / (seed_count - 1))
        arms[arm]['collapses'] = len([row for row in grams if row['beyond_window'] < COLLAPSE_RECALL])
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
    backbones = [arms[arm]['backbone_params'] for arm in ARMS]
    totals = [arms[arm]['params'] for arm in ARMS]

    def relative(values):
        return (max(values) - min(values)) / min(values)

    outside = {arm: arms[arm]['params'] - arms[arm]['backbone_params'] for arm in ARMS}
    spread['untied_total_spread'] = relative(totals[:4])
    spread['s16_bank_backbone_spread'] = relative(backbones[3:])
    spread['soft_s8_vs_s16_backbone_spread'] = relative([backbones[2], backbones[3]])
    spread['full_vs_reshead_backbone_spread'] = relative([backbones[4], backbones[5]])
    spread['reshead_vs_untied_total_reduction'] = 1 - totals[5] / totals[3]
    spread['head_params_saved_reshead'] = outside[ARMS[3]] - outside[ARMS[5]]
    spread['head_params_saved_full'] = outside[ARMS[3]] - outside[ARMS[4]]
    return dict(arms=arms, spread=spread, families=families)


def _quadrature_t_tail(statistic, df):
    if isinstance(statistic, str):
        return 0.0
    # Substitute t = sqrt(df) * cot(theta) in the two-sided density integral.
    bound = math.atan2(math.sqrt(df), abs(statistic))
    intervals = 2048
    step = bound / intervals
    terms = ((4 if index % 2 else 2) * math.sin(index * step) ** (df - 1)
             for index in range(1, intervals))
    scale = 2 * math.gamma((df + 1) / 2) / (math.sqrt(math.pi) * math.gamma(df / 2))
    return scale * step * math.fsum([math.sin(bound) ** (df - 1), *terms]) / 3


def _bpb(nats, size):
    return nats / (size * math.log(2))


def decisions(summary, baselines=None):
    """Every registered Q1 and Q2 criterion, computed from an independently rebuilt summary.

    ``baselines`` is the held-out prose baseline record. Without it the prose gates cannot be checked and fail.
    """
    arms = summary['arms']
    tests = {(item['arm'], item['baseline'], item['metric']): item
             for family in summary['families'].values() for item in family}
    out = {}
    s16, hard, soft8, resh, full = ARMS[3], ARMS[1], ARMS[2], ARMS[5], ARMS[4]

    def contrast(left, right, metric):
        return tests[left, right, metric]

    def significant_gain(left, right):
        entry = contrast(left, right, 'beyond_window')
        return bool(entry['mean_diff'] > 0 and entry['p_holm'] < ALPHA)

    if baselines is None:
        gain_unigram = gain_bigram = False
    else:
        unigram = _bpb(baselines['unigram_nll_nats'], baselines['bytes'])
        bigram = _bpb(baselines['bigram_nll_nats'], baselines['bytes'])
        gain_unigram = bool(unigram - arms[s16]['prose_bpb'] >= MIN_PROSE_GAIN)
        gain_bigram = bool(arms[s16]['prose_bpb'] < bigram)
    q1 = {
        'recall_at_least_60': bool(arms[s16]['beyond_window'] >= BARRIER_RECALL),
        'beats_hard_s8_holm': significant_gain(s16, hard),
        'beats_soft_s8_holm': significant_gain(s16, soft8),
        'stale4_below_hard_s8': bool(arms[s16]['overwrite_stale'] < arms[hard]['overwrite_stale']),
        'stale4_below_soft_s8': bool(arms[s16]['overwrite_stale'] < arms[soft8]['overwrite_stale']),
        'prose_unigram_gain_at_least_0_50': gain_unigram,
        'prose_beats_bigram': gain_bigram,
    }
    out['q1_checks'] = q1
    out['q1_pass'] = out['q1_barrier_break'] = all(q1.values())

    entry = contrast(resh, full, 'prose_bpb')
    upper = entry['mean_diff'] + student_t_critical(2 * ALPHA, entry['df']) * entry['se_diff']
    out['q2_prose_upper90_vs_full'] = upper
    out['q2_noninferior_prose'] = bool(upper <= NONINFERIORITY_BPB)
    out['q2_collapse_rate'] = arms[resh]['collapses'] / len(HELDOUT_SEEDS)
    out['q2_improves_recall'] = {other: significant_gain(resh, other) for other in (s16, full)}
    q2 = {
        'recall_preserved_vs_s16_untied': bool(contrast(resh, s16, 'beyond_window')['mean_diff'] >= -PRESERVE_MARGIN),
        'recall_preserved_vs_tied_full': bool(contrast(resh, full, 'beyond_window')['mean_diff'] >= -PRESERVE_MARGIN),
        'prose_noninferior_vs_tied_full': out['q2_noninferior_prose'],
        'seed_stability': bool(out['q2_collapse_rate'] < MAX_COLLAPSE_FRACTION),
    }
    out['q2_checks'] = q2
    out['q2_pass'] = all(q2.values())
    out['barrier_arms'] = [arm for arm in ARMS if arms[arm]['beyond_window'] >= BARRIER_RECALL]
    return out


def _audit_exact_payload():
    audit_journal(evidence=True)
    raw = JOURNAL.read_bytes()
    *rows, trailer = map(json.loads, raw.splitlines())
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    summary = independent_summary(ordered)
    rebuilt = dict(trailer['run_metadata'], rows=ordered, summary=summary,
                   journal_sha256=hashlib.sha256(raw).hexdigest())
    encoded = (json.dumps(rebuilt, sort_keys=True, allow_nan=False) + '\n').encode()
    require(encoded == OUTPUT.read_bytes(), 'independent reconstruction differs from held-out payload')
    max_error = 0.0
    for entries in summary['families'].values():
        tails = [(_quadrature_t_tail(item['t_stat'], DF), index, item) for index, item in enumerate(entries)]
        adjusted = 0.0
        for rank, (tail, _, item) in enumerate(sorted(tails)):
            require(item['df'] == DF, f'held-out test must have {DF} degrees of freedom')
            adjusted = min(1.0, max(adjusted, (len(entries) - rank) * tail))
            max_error = max(max_error, abs(tail - item['p_raw']), abs(adjusted - item['p_holm']))
    require(max_error < 1e-12, 'independent Student-t or Holm p-values differ by at least 1e-12')
    print(f'Byte-for-byte reconstruction SHA-256 {hashlib.sha256(encoded).hexdigest()}')
    print(f'Maximum absolute independent Student-t and Holm p-value error {max_error:.3g}')
    print('Registered decisions', json.dumps(decisions(summary, ordered[0]['baselines']), sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w51_bpe_reshead_allcolon_s16.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held_out', 'controls', 'audit'))
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=range(1, HELDOUT_WORKERS + 1))
    parser.add_argument('--controls')
    parser.add_argument('--dev-artifact')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args(argv)
    if args.mode != 'dev' and args.updates is not None:
        parser.error('--updates requires dev mode')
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
        result = run(args.mode, args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     controls=args.controls, dev_artifact=args.dev_artifact, settings=settings)
    except (ValidationError, OSError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
