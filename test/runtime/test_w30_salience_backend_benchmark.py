from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from tmt.runtime import w30_salience_backend_benchmark as w30
from tmt.util.validation import ValidationError


def test_exact_disjoint_cohorts(monkeypatch):
    w30.verify_cohort('dev', (11, 22, 33))
    w30.verify_cohort('held_out', (28201, 28212, 28223, 28234, 28245))
    for mode, seeds in (
        ('dev', (11, 22, 28201)), ('dev', (11, 22, 44)), ('held_out', w30.DEV_SEEDS),
        ('held_out', tuple(reversed(w30.HELDOUT_SEEDS))), ('held_out', w30.HELDOUT_SEEDS[:-1]),
    ):
        with pytest.raises(ValidationError, match='requires exact cohort'):
            w30.verify_cohort(mode, seeds)
    monkeypatch.setattr(w30, 'DEV_SEEDS', (11, 22, 28201))
    with pytest.raises(ValidationError, match='overlap'):
        w30.verify_cohort('held_out', w30.HELDOUT_SEEDS)


def test_single_winner_atomic_exclusive_lock(tmp_path):
    path = tmp_path / 'w30.lock'

    def attempt(i):
        try:
            w30.acquire_heldout_lock(path, str(i))
        except FileExistsError:
            return None
        return i

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [i for i in pool.map(attempt, range(24)) if i is not None]
    assert len(winners) == 1
    lock = json.loads(path.read_text())
    assert lock['seeds'] == list(w30.HELDOUT_SEEDS)
    assert lock['freeze'] == str(winners[0])
    with pytest.raises(FileExistsError):
        w30.acquire_heldout_lock(path, 'retry')


def test_paired_ci_and_holm_family():
    rows = [
        {'arms': {arm: {'metrics': {'m': value}} for arm, value in zip(w30.MODEL_ARMS, (0, e, c))}}
        for e, c in ((1, 3), (1, 5), (2, 5), (1, 6), (3, 8))
    ]
    tests = w30.paired_results(rows)['m']
    assert all(r['df'] == 4 and r['t_crit_95'] == pytest.approx(2.7764451052) for r in tests)
    ordered = sorted(tests, key=lambda r: r['p_raw'])
    assert [r['p_holm'] for r in ordered] == pytest.approx([
        min(1, max((3 - j) * ordered[j]['p_raw'] for j in range(i + 1))) for i in range(3)
    ])
    for row in tests:
        half = 2.7764451052 * row['se_diff']
        assert [row['ci95_low'], row['ci95_high']] == pytest.approx([row['mean_diff'] - half, row['mean_diff'] + half])
