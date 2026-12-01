import pytest
import mlx.core as mx

from tmt.runtime import adapter_ood_margin as wave
from tmt.runtime import metal_router


def test_near_collision_pools_and_edit_distances():
    groups = wave.entities(11)
    all_keys = [entity.key for group in groups.values() for entity in group]
    assert len(all_keys) == len(set(all_keys))
    enrolled_chunks = {chunk for key, _ in groups['enrolled'] for chunk in key.split(b'-')}
    assert all(enrolled_chunks.isdisjoint(key.split(b'-')) for key, _ in groups['trained_ood'])
    for regime, distance, shared in (
        ('char_first', 1, 1), ('char_last', 1, 0),
        ('subword_prefix', 3, 1), ('subword_suffix', 3, 0),
    ):
        for original, near in zip(groups['enrolled'], groups[regime], strict=True):
            assert sum(a != b for a, b in zip(original.key, near.key, strict=True)) == distance
            assert original.key.split(b'-')[shared] == near.key.split(b'-')[shared]
            assert original.code == near.code


def test_contextual_near_collision_margin_bounds(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'block': 'tmt0', 'dim': 16})
        groups = wave.entities(11)
        enrollment = [e.row(wave.SAVE) for e in groups['enrolled']]
        negatives = [e.row(wave.SAVE) for e in groups['background']]
        router = wave.ContextRouter(model, wave.SLOTS, enrollment, negatives)
        exact = router.scores(enrollment)
        assert [s.prototype for s in exact] == list(range(len(enrollment)))
        assert min(s.cosine for s in exact) == pytest.approx(1., abs=1e-6)
        key = groups['enrolled'][0]
        assert not mx.array_equal(router.embed([key.row(wave.SAVE)]),
                                  router.embed([key.row(wave.JITTER)])).item()
        for name in wave.NEAR:
            rows = [e.row(wave.JITTER) for e in groups[name]]
            for score in router.scores(rows):
                assert -1. <= score.cosine <= 1.
                assert -1. <= score.background_cosine <= 1.
                assert -2. <= score.background_margin <= 2.
                assert score.background_margin == pytest.approx(
                    score.cosine - score.background_cosine, abs=1e-7)


def test_tied_ranking_and_quantiles():
    metrics = wave.ranking_metrics([.9, .5], [.5, .1])
    assert metrics['auroc'] == .875
    assert metrics['auprc_average_precision'] == pytest.approx(5 / 6)
    assert metrics['threshold_at_99_tpr'] == .5
    assert metrics['achieved_tpr'] == 1.
    assert metrics['fpr_at_99_tpr'] == .5
    assert wave.threshold_at_tpr(list(range(100))) == 1
    assert wave.quantiles([1., -1., 0.]) == pytest.approx({
        'min': -1., 'p05': -.9, 'median': 0., 'p95': .9, 'p99': .98, 'max': 1.,
    })


def test_logged_regimes_and_matched_ranking(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'block': 'tmt0', 'dim': 16})
        groups = wave.entities(22)
        router = wave.ContextRouter(model, wave.SLOTS, [e.row(wave.SAVE) for e in groups['enrolled']],
                                    [e.row(wave.SAVE) for e in groups['background']])
        probes = wave.probe_rows(groups, router)
        report = wave.summarize(probes, wave.Rule(1., .1))
    assert report['near_collision']['raw']['total'] == 256
    assert report['enrolled_contextual']['raw']['total'] == 64
    assert report['trained_ood']['raw']['ranking']['positives'] == 32
    assert report['char_last_jitter']['calibrated']['ranking']['negatives'] == 32
    assert report['all_ood']['raw']['ranking']['positives'] == 64
    near = wave.select_probes(probes, 'near_collision')
    assert report['near_collision']['cosine']['max'] == max(p['cosine'] for p in near)
    assert report['near_collision']['margin_to_0.99']['max'] == pytest.approx(
        report['near_collision']['cosine']['max'] - wave.COSINE_FLOOR)


def test_raw_floor_and_calibrated_acceptance():
    probe = {'cosine': .99, 'background_cosine': .79, 'background_margin': .2}
    assert wave.RAW.accepts(probe)
    assert wave.Rule(1., .19).accepts(probe)
    assert not wave.Rule(1., .21).accepts(probe)
    assert not wave.RAW.accepts({**probe, 'cosine': .9899})
    assert not wave.RAW.accepts({**probe, 'background_margin': 0.})


def test_detach_and_live_zero_gate_isolation(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'block': 'tmt0', 'dim': 16})
        reference = model_init({'block': 'tmt0', 'dim': 16})
        adapter = metal_router.SlotAdapter(model, wave.SLOTS, 11)
        # A nonzero readout makes gate leakage observable.
        adapter.up = mx.ones_like(adapter.up) * .03
        probes = [
            {'row_hex': row.hex(), 'cosine': score, 'background_cosine': .4,
             'background_margin': score - .4, 'slot': 0}
            for row, score in ((b'Read -> ABC-DEF1', 1.), (b'Read -> ABC-DEf1', .6))
        ]
        audit = wave.check_isolation(model, reference, adapter, probes, {'raw': wave.RAW})
    assert audit['checked_detached'] == 2
    assert audit['detach_max_abs_logit_difference'] == 0.
    assert audit['forced_active_max_abs_logit_difference'] > 0.
    assert audit['live']['raw'] == {
        'checked_unactivated': 1, 'unactivated_max_abs_logit_difference': 0.,
    }


def test_heldout_seeds_are_disjoint_and_cannot_enter_calibration():
    wave.validate_seeds('dev', wave.DEV_SEEDS)
    wave.validate_seeds('heldout', wave.HELDOUT_SEEDS)
    for seed in (11, 599):
        with pytest.raises(ValueError, match='exceed 599'):
            wave.validate_seeds('heldout', (seed, *wave.HELDOUT_SEEDS[1:]))
    for seed in (600, 999):
        with pytest.raises(ValueError, match='declared seeds'):
            wave.validate_seeds('heldout', (seed, *wave.HELDOUT_SEEDS[1:]))
    with pytest.raises(ValueError, match='development matrix'):
        wave.calibrate([{'dim': 256, 'seed': wave.HELDOUT_SEEDS[0]}])


def test_calibration_compares_margin_weights_at_dev_recall_floor():
    common = {'prototype': 0, 'slot': 0}
    positive = {**common, 'regime': 'enrolled', 'cosine': .90, 'background_cosine': .70,
                'background_margin': .20, 'expected_prototype': 0, 'expected_slot': 0}
    negative = {**common, 'regime': 'char_last', 'cosine': .95, 'background_cosine': .98,
                'background_margin': -.03, 'expected_prototype': None, 'expected_slot': None}
    rules, sweep = wave.calibrate([
        {'dim': dim, 'seed': seed, 'probes': [positive, negative]}
        for dim in wave.DIMS for seed in wave.DEV_SEEDS
    ])
    for dim in wave.DIMS:
        assert rules[dim].margin_weight == .25
        assert rules[dim].threshold == pytest.approx(.725)
        assert sweep[dim][0]['enrolled']['active'] == 0
        assert sweep[dim][1]['enrolled']['correct_slot'] == len(wave.DEV_SEEDS)
        assert sweep[dim][1]['near_collision']['active'] == 0


@pytest.mark.parametrize('head,status', [('a', ''), ('b', ''), ('a', ' M tracked\n'),
                                         ('a', '?? untracked\n')])
def test_verify_freeze_requires_windows_git_clean_head(monkeypatch, head, status):
    def git_output(args, *, text):
        assert args[:4] == ['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand']
        assert text
        return head * 40 + '\n' + status

    monkeypatch.setattr(wave.subprocess, 'check_output', git_output)
    if head == 'a' and not status:
        wave.verify_freeze('a' * 40)
    else:
        with pytest.raises(RuntimeError, match='clean working tree'):
            wave.verify_freeze('a' * 40)


def test_verify_freeze_rejects_abbreviations(forbid_call, monkeypatch):
    monkeypatch.setattr(wave.subprocess, 'check_output', forbid_call)
    with pytest.raises(ValueError, match='40-character'):
        wave.verify_freeze('abc123')


def test_heldout_checks_freeze_on_both_sides_of_worker_failure(monkeypatch):
    calls = []

    def fail(job):
        calls.append('worker')
        raise RuntimeError('worker error')

    monkeypatch.setattr(wave, 'CALIBRATION', dict.fromkeys(wave.DIMS, wave.Rule(1., .1)))
    monkeypatch.setattr(wave, 'verify_freeze', calls.append)
    monkeypatch.setattr(wave, '_evaluate_job', fail)
    freeze = 'a' * 40
    with pytest.raises(RuntimeError, match='worker error'):
        wave.evaluate('heldout', wave.HELDOUT_SEEDS, freeze)
    assert calls == [freeze, 'worker', freeze]
