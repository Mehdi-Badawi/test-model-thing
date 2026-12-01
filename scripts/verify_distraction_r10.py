#!/usr/bin/env python3
"""Verify the R10 matrix artifacts and render their checkpoint tables."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean


ARMS = ('R10', 'R8', 'R9', 'R7', 'R2', 'R1', 'R0', 'FormatControl')
REGIMES = {
    'standard': 'Standard',
    'hard-adversarial': 'Hard Adversarial',
    'mixed': 'Mixed',
    'paraphrase': 'Same-Wrapper Cross-Paraphrase',
    'persistent': 'Same-Wrapper Persistent Boundary',
}
SEEDS = {'dev': (11, 22, 33), 'heldout': (44, 55, 66)}
BUDGETS = (0, 5, 10)


def check_audit(audit, split):
    assert set(audit['seeds']) == {str(seed) for seed in SEEDS[split]}
    for cells in audit['seeds'].values():
        assert set(cells) == set(REGIMES)
        for regime, cell in cells.items():
            for budget, reference in cell['reference'].items():
                digest = reference['schedule_and_training_input_sha256']
                for intervention in ('wrapper-permutation', 'wrapper-rekey', 'partition-shuffle'):
                    observed = cell['traces'][intervention][budget]
                    assert observed['schedule_and_training_input_sha256'] == digest
                if regime == 'persistent':
                    observed = cell['traces']['boundary-role-swap'][budget]
                    assert observed['schedule_and_training_input_sha256'] == digest
                    for key in ('arrivals', 'used', 'admitted'):
                        assert observed[key]['noise'] == reference[key]['novel_update']
                        assert observed[key]['novel_update'] == reference[key]['noise']
                    for partition, claims in cell['boundary'][budget].items():
                        assert len(claims) == 8 and all(claim['answers'] == 1 for claim in claims)
                        assert sum(claim['arrivals'] for claim in claims) == reference['arrivals'][partition]
            assert cell['changed']['wrapper-rekey'] == 2880
            assert cell['changed']['partition-shuffle'] > 0
            assert cell['first_token_changes']['wrapper-rekey'] > 0
            if regime in ('standard', 'mixed'):
                assert cell['changed']['wrapper-permutation'] > 0
                assert cell['first_token_changes']['wrapper-permutation'] > 0


def checked_rows(reports, split, audit):
    check_audit(audit, split)
    indexed = {}
    for report in reports:
        settings = report['settings']
        regime = settings['regime']
        assert regime in REGIMES and set(settings['arms']) <= set(ARMS), settings
        assert (settings['focus_epochs'], settings['warmup_epochs']) == (12, 6)
        assert tuple(settings['budgets']) == BUDGETS
        if 'R10' in settings['arms']:
            assert settings['r10'] == audit['settings']
        assert report['seeds'] == [run['seed'] for run in report['runs']]
        for run in report['runs']:
            seed = run['seed']
            assert seed in SEEDS[split]
            assert run['focus_target_tokens'] == 2592
            assert {(row['arm'], row['multiple']) for row in run['curve']} == {
                (arm, multiple) for arm in settings['arms'] for multiple in BUDGETS
            }
            for row in run['curve']:
                arm, multiple = row['arm'], row['multiple']
                key = seed, regime, arm, multiple
                assert key not in indexed, key
                indexed[key] = row
                arrivals = row['arrivals']
                used = row['trained_arrivals']
                assert sum(arrivals.values()) == row['stream_records'] == 288 * multiple
                assert all(0 <= used[partition] <= count for partition, count in arrivals.items())
                assert row['stream_target_tokens'] == 2592 * multiple
                updates = 0 if arm == 'R0' else 2592 * multiple
                assert row['updates'] == updates
                assert row['optimizer_step'] == 3888 + updates
                assert isfinite(row['metrics']['importance_filtering_ratio'])
                assert sum(row['trained_records'].values()) == updates // 9
                if 'sleep' in row:
                    assert row['sleep']['wake_updates'] == row['sleep']['sleep_updates'] == updates // 2
                if arm == 'R10' and multiple:
                    trace = audit['seeds'][str(seed)][regime]['reference'][str(multiple)]
                    for partition, count in arrivals.items():
                        assert trace['arrivals'].get(partition, 0) == count
                        assert trace['used'].get(partition, 0) == used[partition]
                        assert trace['admitted'].get(partition, 0) == row['sleep']['buffer_admitted_records'][partition]
    assert len(indexed) == len(SEEDS[split]) * len(REGIMES) * len(ARMS) * len(BUDGETS)
    for seed in SEEDS[split]:
        for regime in REGIMES:
            for multiple in BUDGETS:
                reference = indexed[seed, regime, 'R0', multiple]
                for arm in ARMS:
                    row = indexed[seed, regime, arm, multiple]
                    assert reference['arrivals'] == row['arrivals'], (seed, regime, arm, multiple)
                    if multiple == 0:
                        assert reference['metrics'] == row['metrics'], (seed, regime, arm)
    return indexed


def check_controls(reports, rows, split, settings):
    modes = {'hard-adversarial': 'R10-matched-schedule', 'paraphrase': 'R10-raw-training'}
    seen = set()
    for report in reports:
        protocol = report['settings']
        regime = protocol['regime']
        arm = modes[regime]
        expected = {**settings, 'normalize_training': arm != 'R10-raw-training'}
        if arm == 'R10-matched-schedule':
            expected.update(wake_limit=12, recent_limit=6)
        assert protocol['r10_variants'] == {arm: expected}
        assert tuple(protocol['budgets']) == BUDGETS
        for run in report['runs']:
            seed = run['seed']
            assert seed in SEEDS[split] and (seed, regime) not in seen
            seen.add((seed, regime))
            assert {(row['arm'], row['multiple']) for row in run['curve']} == {(arm, b) for b in BUDGETS}
            for row in run['curve']:
                reference = rows[seed, regime, 'R10', row['multiple']]
                for field in ('optimizer_step', 'updates', 'arrivals'):
                    assert row[field] == reference[field]
                for field in ('wake_updates', 'sleep_updates', 'buffer_admitted_records'):
                    assert row['sleep'][field] == reference['sleep'][field]
                if arm == 'R10-raw-training':
                    assert row['trained_arrivals'] == reference['trained_arrivals']
                assert isfinite(row['metrics']['importance_filtering_ratio'])
    assert seen == {(seed, regime) for seed in SEEDS[split] for regime in modes}


def format_means(rows):
    means = []
    for field, key in (
        ('metrics', 'stable_greedy_prefix_accuracy'),
        ('metrics', 'updated_greedy_prefix_accuracy'),
        ('metrics', 'novel_important_recall'),
        ('chatter_rejection', 'familiar'),
        ('chatter_rejection', 'novel'),
        ('chatter_rejection', 'standard'),
        ('metrics', 'importance_filtering_ratio'),
    ):
        values = [row[field].get(key) for row in rows]
        if all(value is None for value in values):
            if field == 'metrics' and key == 'importance_filtering_ratio':
                raise ValueError('IFR must be finite')
            means.append('—')
        else:
            assert all(value is not None for value in values)
            means.append(f'{mean(values):.4f}' if key == 'importance_filtering_ratio' else f'{100*mean(values):.2f}')
    return ' / '.join(means)


def render_tables(rows, split):
    print(f'## {split.capitalize()} checkpoint means\n')
    for regime, title in REGIMES.items():
        print(f'### {title}\n')
        print('| Arm | 5x | 10x |\n|---|---|---|')
        for arm in ARMS:
            cells = [
                format_means([rows[seed, regime, arm, multiple] for seed in SEEDS[split]])
                for multiple in (5, 10)
            ]
            print(f'| {arm} | {cells[0]} | {cells[1]} |')
        print()


def load_verified(path, expected_hash):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f'SHA-256 mismatch for {path.name}: {digest}')
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=SEEDS)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--matrix-sha256')
    parser.add_argument('--audit-sha256')
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--controls-sha256')
    args = parser.parse_args()
    matrix = load_verified(args.matrix, args.matrix_sha256)
    audit = load_verified(args.audit, args.audit_sha256)
    rows = checked_rows(matrix, args.split, audit)
    if args.controls is not None:
        check_controls(load_verified(args.controls, args.controls_sha256), rows, args.split, audit['settings'])
    render_tables(rows, args.split)


if __name__ == '__main__':
    main()
