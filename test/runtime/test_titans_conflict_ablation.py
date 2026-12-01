from collections import Counter

import mlx.core as mx
import pytest

from tmt.model.blocks import _titans_read
from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime import titans_conflict_ablation as ablation


def test_revised_and_unchanged_repeats_match_on_recency_and_old_value():
    for seed in ablation.DEV:
        latest = {}
        for night, session in enumerate(ablation.sessions(seed)):
            revised, unchanged = [], []
            seen = set()
            for group in session.groups:
                assert {value for _, value in group} == set(bench.VALUES)
                for key, value in group:
                    assert key not in bench.SPLITS['train'][0] and key not in seen
                    seen.add(key)
                    if key in latest:
                        (_, old) = latest[key]
                        (unchanged if old == value else revised).append(latest[key])
            assert len(revised) == len(unchanged) == (4 if night else 0)
            assert Counter(revised) == Counter(unchanged)
            latest.update({key: (night, value) for key, value in session.facts})
        assert len(latest) == 72


def test_detector_requires_a_prediction_mismatch_and_masks_only_the_predicted_old_value(model_init):
    model = model_init({'dim': 32, 'block': 'titans'})
    weights = mx.zeros_like(model.decoder.decode.weight)
    weights[bench.VALUES[0], 0] = 2
    model.decoder.decode.weight = weights
    trace = mx.zeros((2, 32))
    trace[0, 0] = 1
    prior = ablation.prior_reads(model, {144: trace, 145: trace}, mx.array([144, 145, 146]),
                                 mx.array([221, 220, 221]))
    assert prior.available.tolist() == [True, True, False]
    assert prior.predicted.tolist() == [220, 220, 220]
    assert prior.conflicts(0.0).tolist() == [True, False, False]
    assert prior.conflicts(2.0).tolist() == [False, False, False]

    logits = mx.zeros((3, model.aux['vocab']))
    masked = ablation._mask(logits, prior, prior.conflicts(0.0))
    assert mx.sum(masked != logits).item() == 1
    assert mx.exp(masked[0, 220]).item() == pytest.approx(ablation.MASK_MASS)


def test_active_erasure_reduces_addressed_memory_and_momentum_only(model_init, monkeypatch):
    model = model_init({'dim': 32, 'block': 'titans'})
    keys = mx.eye(32)[:4]
    monkeypatch.setattr(ablation, '_entity_keys', lambda *_: keys)
    bank = {144 + row: mx.stack((keys[row], 0.1 * keys[row])) for row in range(4)}
    ids = mx.arange(144, 148)
    prior = ablation.prior_reads(model, bank, ids, mx.array(bench.VALUES))
    flagged = mx.array([True, False, False, False])
    untreated, = ablation._initial_wake(model, ids, prior, flagged, 0.0, bench.PRESENTATIONS)
    treated, = ablation._initial_wake(model, ids, prior, flagged, 0.5, bench.PRESENTATIONS)
    for name in ablation.TRACE_FIELDS:
        before = _titans_read(untreated[name][0], keys)
        after = _titans_read(treated[name][0], keys)
        assert mx.array_equal(before[1:], after[1:]).item()
        assert mx.linalg.norm(after[0]).item() / mx.linalg.norm(before[0]).item() == pytest.approx(0.5, abs = 0.001)


def test_factorial_arms_share_budget_and_first_night(model_init):
    model = model_init({
        'dim': 32, 'layers': 1, 'block': 'titans', 'loss': 'ceonly',
        'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
    })
    stream = ablation.sessions(11)[:2]
    data = tuple(ablation.arrivals(model, stream, 11))
    assert not any(data[0].prior.available.tolist())
    assert sum(data[1].prior.available.tolist()) == 8
    first = data[0]
    teacher, raw = ablation._wake(model, first, first.prior.conflicts(0.0), 0.0, True)
    values = mx.array(bench.VALUES)
    other = mx.array([token for token in range(model.aux['vocab']) if token not in bench.VALUES])
    assert mx.array_equal(teacher[..., other], raw[..., other]).item()
    assert mx.allclose(mx.logsumexp(teacher[..., values], axis = -1),
                       mx.logsumexp(raw[..., values], axis = -1)).item()
    results = ablation.run_seed(model, 11, stream, data, 0.0, (0.5,), steps = 1,
                               memory_teacher = True, progress = lambda _: None)
    assert set(results) == set(ablation.ARMS)
    for rows in results.values():
        assert rows[0] == results['scoped_kl'][0]
        assert rows[1]['updates'] == 1
        assert rows[1]['untouched_drift'] == 0
    seen = ablation.detection_summary(ablation.detections(row, None) for row in data)
    assert (seen['tp'], seen['fp'], seen['tn'], seen['fn'], seen['novel_fp']) == (4, 4, 0, 0, 0)
