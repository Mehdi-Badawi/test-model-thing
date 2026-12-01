"""Validate the frozen TemporalWiki matrix and render its result tables."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from tmt.runtime.temporal_wiki import ARMS, CONFIGURATIONS, EWC, FULL, HELD_OUT_SEEDS, HYBRID, ONLINE, PLAIN


def table(headers, rows):
    for row in (headers, ('---',) * len(headers), *rows):
        print('|', ' | '.join(map(str, row)), '|')
    print()


def stat(values, scale=1, digits=2, signed=False):
    return f"{mean(values) * scale:{'+' if signed else ''}.{digits}f} ± {stdev(values) * scale:.{digits}f}"


def report(records):
    expected = {(seed, config) for seed in HELD_OUT_SEEDS for config in CONFIGURATIONS}
    keys = [(row['seed'], row['configuration']) for row in records]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError('expected exactly one row per held-out seed and configuration')
    if any(row['phase'] != 'held-out' or row['freeze_sha'] != records[0]['freeze_sha']
           or row['protocol'] != records[0]['protocol'] or row['vocab'] != records[0]['vocab']
           or set(row['arms']) != set(ARMS) for row in records):
        raise ValueError('held-out rows must share one freeze, protocol and vocabulary and contain every arm')
    for row in records:
        for stage in ('T1', 'T2'):
            phases = [arm[stage] for arm in row['arms'].values()]
            if len({(p['updates'], p['optimized_tokens']) for p in phases}) != 1:
                raise ValueError('the paired optimizer budgets differ')
            if row['arms'][HYBRID][stage]['prior_buffer_bytes'] * 10 != row['arms'][FULL][stage]['prior_buffer_bytes']:
                raise ValueError('hybrid historical payload is not exactly 10%')
    counts = [row['parameters'] for row in records]
    spread = max(counts) / min(counts) - 1
    if spread > 0.05:
        raise ValueError('parameter spread exceeds 5%')
    grouped = {config: [row for row in records if row['configuration'] == config] for config in CONFIGURATIONS}
    print(f"Frozen commit `{records[0]['freeze_sha']}`. Vocabulary {records[0]['vocab']}. "
          f"Total parameter spread across configurations {spread:.2%}.\n")
    print('### Warmup and parameter payload\n')
    rows = []
    for config, group in grouped.items():
        first = group[0]
        anchor = first['arms'][PLAIN]['T2']['anchor_weight_bytes']
        ewc = first['arms'][EWC]['T2']
        rows.append((config, f"{first['parameters']:,}", f"{first['adaptation_parameters']:,}", f'{anchor:,}',
                     f"{ewc['ewc_reference_bytes']:,} + {ewc['fisher_bytes']:,}",
                     stat([r['T0']['unchanged_accuracy'] for r in group], 100, 1),
                     stat([r['T0']['revised_accuracy'] for r in group], 100, 1),
                     stat([r['warmup_seconds'] for r in group], digits=1)))
    table(('Config', 'Total parameters', 'T1/T2 trainable', 'LwF teacher B', 'EWC reference + Fisher B',
           'T0 unchanged %', 'T0 later-revised %', 'Warmup s'), rows)

    print('### Replay and optimizer budget per shift\n')
    print('Fractional token and read counts are means across seeds. Buffer bytes are exact.\n')
    rows = []
    for stage in ('T1', 'T2'):
        for name in (ONLINE, HYBRID, FULL):
            phases = [row['arms'][name][stage] for row in records]
            first = phases[0]
            rows.append((stage, name, first['updates'], first['optimized_tokens'], first['wake_tokens'],
                         f"{first['prior_buffer_bytes']:,}", f"{first['current_buffer_bytes']:,}",
                         *(f'{mean(p[key] for p in phases):,.1f}' for key in
                           ('fresh_optimized_tokens', 'replay_tokens', 'stale_replay_tokens', 'replay_read_bytes'))))
    table(('Shift', 'Arm', 'Updates', 'Opt. tokens', 'Wake tokens', 'Historical B', 'Current B',
           'Fresh opt.', 'Replay opt.', 'Stale replay opt.', 'Historical B read'), rows)

    for config, group in grouped.items():
        print(f'### {config}\n')
        online = [r['arms'][ONLINE]['T2'] for r in group]
        rows = []
        for arm in ARMS:
            runs = [r['arms'][arm] for r in group]
            t2 = [r['T2'] for r in runs]
            accuracy = ('unchanged_accuracy', 'revised_accuracy')
            changes = [stat([r[key] - o[key] for r, o in zip(t2, online, strict=True)], 100, 1, signed=True)
                       for key in accuracy]
            rows.append((arm, *(stat([r[key] for r in t2], 100, 1) for key in accuracy), *changes,
                         *(stat([r[key] for r in t2]) for key in ('unchanged_nll', 'revised_nll',
                                                                  'current_minus_previous', 'current_minus_t0')),
                         stat([r['prose_delta_bpb'] for r in t2], signed=True),
                         stat([r['setup_seconds'] + r['T1']['wall_seconds'] + r['T2']['wall_seconds'] for r in runs],
                              digits=1)))
        table(('Arm', 'Unch. %', 'Rev. %', 'Paired Δ unch. pp', 'Paired Δ rev. pp', 'Unch. NLL', 'Rev. NLL',
               'Current − T1 nats', 'Current − T0 nats', 'Prose Δ BPB', 'Adapt s'), rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    report([json.loads(line) for line in args.results.read_text(encoding='utf-8').splitlines()])
