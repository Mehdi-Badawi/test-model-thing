import math

import mlx.core as mx
import pytest

from tmt.runtime import adapter_ood_margin as base
from tmt.runtime import adapter_ood_negative_margin as wave


def probe(source='final', top1=.9, bg=.5, top2=.6, regime='enrolled', **extra):
    values = {f'{source}_top1': top1, f'{source}_bg': bg, f'{source}_top2': top2,
              f'{source}_slot': 0, f'{source}_proto': 0}
    return {'regime': regime, 'expected_slot': 0 if regime.startswith('enrolled') else None,
            'expected_prototype': 0 if regime.startswith('enrolled') else None,
            'cosine': top1, 'background_cosine': bg, 'expected_code': ord('2'), 'old_code': ord('1'),
            'leak_code': None, **values, **extra}


def make_router(model_init, seed=11):
    model = model_init({'block': 'tmt0', 'dim': 16})
    groups = base.entities(seed)
    router = wave.TokenRouter(model, wave.SLOTS, [e.row(wave.SAVE) for e in groups['enrolled']],
                              [e.row(wave.SAVE) for e in groups['background']])
    return model, groups, router


def test_final_source_matches_wave22_scores_and_exact_match_is_one(model_init):
    with mx.stream(mx.cpu):
        model, groups, router = make_router(model_init)
        reference = base.ContextRouter(model, wave.SLOTS, [e.row(wave.SAVE) for e in groups['enrolled']],
                                       [e.row(wave.SAVE) for e in groups['background']])
        rows = [e.row(wave.READ) for e in groups['char_first']]
        new, old = router.scores(rows), reference.scores(rows)
        enrolled = [e.row(wave.SAVE) for e in groups['enrolled']]
        exact = router.scores(enrolled)
    for a, b in zip(new, old, strict=True):
        assert a['cosine'] == pytest.approx(b.cosine, abs=1e-6)
        assert a['background_cosine'] == pytest.approx(b.background_cosine, abs=1e-6)
        assert a['final_proto'] == b.prototype and a['final_slot'] == b.slot
    for i, score in enumerate(exact):
        for source in wave.SOURCES:
            assert score[f'{source}_top1'] == pytest.approx(1., abs=1e-5)
        assert score['final_proto'] == i
        for source in wave.SOURCES:
            assert -1. <= score[f'{source}_top2'] <= 1.
            assert score[f'{source}_top2'] <= score[f'{source}_top1'] + 1e-6


def test_idf_weights_rank_shared_delimiter_below_unseen_bytes(model_init):
    with mx.stream(mx.cpu):
        _, groups, router = make_router(model_init)
    weights = router.idf.tolist()
    delimiter = weights[ord('-')]
    seen = {b for e in (*groups['enrolled'], *groups['background']) for b in e.key}
    assert delimiter == min(weights[b] for b in seen)
    assert weights[200] == max(weights) and weights[200] > delimiter
    assert all(w > 0 for w in weights)


def test_maxsim_scores_stay_bounded_on_every_regime(model_init):
    with mx.stream(mx.cpu):
        _, groups, router = make_router(model_init, 22)
        probes = wave.probe_rows(groups, router)
    assert len(probes) == 448
    for p in probes:
        for source in wave.SOURCES:
            assert -1. - 1e-6 <= p[f'{source}_top1'] <= 1. + 1e-6
            assert -1. - 1e-6 <= p[f'{source}_bg'] <= 1. + 1e-6
            assert p[f'{source}_top2'] <= p[f'{source}_top1'] + 1e-6
            assert 0 <= p[f'{source}_slot'] < wave.SLOTS
    enrolled = [p for p in probes if p['regime'] == 'enrolled']
    assert all(p['expected_code'] == wave.rotate(p['old_code']) for p in enrolled)
    assert wave.rotate(ord('4')) == ord('1') and wave.rotate(ord('1')) == ord('2')
    near = [p for p in probes if parts_name(p) in wave.NEAR]
    assert all(p['expected_code'] == p['old_code'] and p['leak_code'] == wave.rotate(p['old_code']) for p in near)
    untrained = [p for p in probes if p['regime'].startswith('untrained')]
    assert all(p['expected_code'] is None for p in untrained)


def parts_name(p):
    return wave.parts(p['regime'])[0]


def test_rule_two_stage_gate_and_margin_term():
    rule = wave.Wave24Rule('idf', .5, 1., True, .8, .2)
    inside = probe('idf', top1=.9, bg=.4, top2=.5)
    assert rule.score(inside) == pytest.approx(.9 - .2 + .4)
    assert rule.accepts(inside)
    assert not rule.accepts(probe('idf', top1=.79, bg=0., top2=0.))
    assert not rule.accepts(probe('idf', top1=.9, bg=2., top2=.9))
    single = rule._replace(two_stage=False, stage1=-2.)
    assert single.accepts(probe('idf', top1=.79, bg=0., top2=0.))


def test_fit_reaches_target_tpr_and_two_stage_floor():
    positives = [probe('flat', top1=1. - i / 1000, bg=.1, top2=.2) for i in range(200)]
    positives.append(probe('flat', top1=.1, bg=.1, top2=.2))
    rule = wave.fit(positives, 'flat', 0., 0., False)
    active = sum(rule.accepts(p) for p in positives)
    assert active / len(positives) >= wave.TARGET_TPR
    staged = wave.fit(positives, 'flat', 0., 0., True)
    # The first stage floor is the ceil(0.995 n)-th highest first-stage score.
    assert staged.stage1 == pytest.approx(1. - 199 / 1000)
    assert sum(staged.accepts(p) for p in positives) / len(positives) >= wave.TARGET_TPR
    assert not staged.accepts(positives[-1])


def test_member_groups_and_templates():
    probes = [probe(regime=r) for r in ('enrolled_exact', 'enrolled', 'enrolled_jitter')]
    probes.append(probe(regime='char_first'))
    probes.append(probe(regime='char_first_jitter'))
    probes.append(probe(regime='background_jitter'))
    assert len(wave.members(probes, 'enrolled')) == 2
    assert len(wave.members(probes, 'enrolled@save')) == 1
    assert len(wave.members(probes, 'enrolled@jitter')) == 1
    assert len(wave.members(probes, 'near_collision')) == 2
    assert len(wave.members(probes, 'near_collision@jitter')) == 1
    assert len(wave.members(probes, 'retained@jitter')) == 1


def synthetic_dev():
    positives = [probe('final', top1=.95 + i * 1e-4, bg=.3, top2=.4, regime='enrolled') for i in range(20)]
    positives += [probe('final', top1=.90 + i * 1e-4, bg=.3, top2=.4, regime='enrolled_jitter') for i in range(20)]
    negatives = [probe('final', top1=.5, bg=.9, top2=.4, regime=r)
                 for r in ('trained_ood', 'untrained_bytes', 'char_first', 'char_last')]
    probes = []
    for seed in wave.DEV_SEEDS:
        for item in (*positives, *negatives):
            for source in ('flat', 'idf'):
                item = {**item, f'{source}_top1': item['final_top1'], f'{source}_bg': item['final_bg'],
                        f'{source}_top2': item['final_top2'], f'{source}_slot': 0, f'{source}_proto': 0}
            probes.append(item)
    return [{'seed': seed, 'probes': probes} for seed in wave.DEV_SEEDS]


def test_calibration_requires_declared_dev_seeds_and_is_deterministic():
    with pytest.raises(ValueError, match='development matrix'):
        wave.calibrate([{'seed': 6601, 'probes': []}])
    selected, sweep = wave.calibrate(synthetic_dev())
    again, _ = wave.calibrate(synthetic_dev())
    assert selected == again
    assert set(selected) == {'new_contextual', 'control_contextual', 'new_read', 'control_read'}
    assert len(sweep['contextual']) == len(sweep['read']) == 54
    for row in sweep['contextual']:
        assert row['macro_fpr'] == 0.
        assert row['enrolled']['active'] / row['enrolled']['total'] >= wave.TARGET_TPR
    # The simplest candidate wins an exact tie on every dev criterion.
    assert selected['new_contextual'].source == 'final' and not selected['new_contextual'].two_stage
    assert selected['new_contextual'].bg_weight == 0. and selected['new_contextual'].margin_weight == 0.


def test_paired_student_t_interval_and_unsupported_sizes():
    result = wave.paired_ci([1., 2., 3.])
    assert result['mean'] == 2. and result['sd'] == 1.
    half = 4.302652729911275 / math.sqrt(3)
    assert result['ci95'] == pytest.approx([2. - half, 2. + half])
    with pytest.raises(ValueError):
        wave.paired_ci(list(range(40)))


@pytest.mark.parametrize('df,value', sorted(wave.T_CRITICAL.items()))
def test_t_table_matches_student_cdf(df, value):
    # Simpson integration of the Student-t density from -value to value must give 0.95.
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    n = 200000
    h = 2 * value / n
    total = f(-value) + f(value) + sum((4 if i % 2 else 2) * f(-value + i * h) for i in range(1, n))
    assert total * h / 3 == pytest.approx(.95, abs=2e-6)


def test_seed_and_attempt_guards(tmp_path):
    wave.validate_seeds('dev', wave.DEV_SEEDS)
    wave.validate_seeds('heldout', wave.HELDOUT_SEEDS)
    assert min(wave.HELDOUT_SEEDS) > wave.PRIOR_SEED_MAX
    for seed in (755, 6245):
        with pytest.raises(ValueError, match='exceed'):
            wave.validate_seeds('heldout', (seed, *wave.HELDOUT_SEEDS[1:]))
    with pytest.raises(ValueError, match='declared seeds'):
        wave.validate_seeds('heldout', (6700, *wave.HELDOUT_SEEDS[1:]))
    with pytest.raises(ValueError, match='declared seeds'):
        wave.validate_seeds('dev', (11, 22))
    marker = tmp_path / 'runs' / 'attempt'
    wave.claim_attempt(marker, 'a' * 40)
    assert marker.read_text() == 'a' * 40 + '\n'
    with pytest.raises(RuntimeError, match='already claimed'):
        wave.claim_attempt(marker, 'a' * 40)


def test_heldout_requires_freeze_attempt_and_checks_both_sides(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(wave, 'FROZEN', None)
    with pytest.raises(RuntimeError, match='not been frozen'):
        wave.evaluate('heldout', wave.HELDOUT_SEEDS, 'a' * 40, attempt=tmp_path / 'm')
    monkeypatch.setattr(wave, 'FROZEN', {})
    monkeypatch.setattr(wave, 'RECALL', {})
    monkeypatch.setattr(wave.base, 'verify_freeze', calls.append)

    def fail(job):
        calls.append('worker')
        raise RuntimeError('worker error')

    monkeypatch.setattr(wave, '_evaluate_job', fail)
    monkeypatch.setattr(wave, 'make_rules', lambda frozen: {})
    with pytest.raises(ValueError, match='attempt'):
        wave.evaluate('heldout', wave.HELDOUT_SEEDS, 'a' * 40)
    with pytest.raises(RuntimeError, match='worker error'):
        wave.evaluate('heldout', wave.HELDOUT_SEEDS, 'a' * 40, attempt=tmp_path / 'marker')
    assert calls == ['a' * 40, 'a' * 40, 'worker', 'a' * 40]
    with pytest.raises(RuntimeError, match='already claimed'):
        wave.evaluate('heldout', wave.HELDOUT_SEEDS, 'a' * 40, attempt=tmp_path / 'marker')
    with pytest.raises(ValueError, match='freeze'):
        wave.evaluate('dev', wave.DEV_SEEDS, 'a' * 40)


def test_fact_position_weighting_preserves_total_weight():
    losses = mx.ones((2, 16))
    weighted = wave.weighted_losses(losses, 14, 32.)
    assert weighted.sum().item() == pytest.approx(32.)
    assert weighted[0, 14].item() / weighted[0, 0].item() == pytest.approx(32.)
    assert mx.array_equal(wave.weighted_losses(losses, 14, 1.), losses).item()


def test_adapter_zero_init_zero_gate_exactness_and_detach_parity(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'block': 'tmt0', 'dim': 16})
        reference = model_init({'block': 'tmt0', 'dim': 16})
        groups = base.entities(11)
        rows = [e.row(wave.SAVE) for e in groups['enrolled'][:16]]
        schedule = tuple(wave.scaled.batches(
            [wave.base.Entity(e.key, bytes([wave.rotate(e.code[0])])).row(wave.SAVE)
             for e in groups['enrolled'][:16]], stop=True))
        contrast, logits = wave.contrast_features(model, rows)
        adapter = wave.KeyAdapter(model, 11, 4, .01)
        gates = (mx.arange(16)[:, None] % wave.SLOTS == mx.arange(wave.SLOTS)).astype(mx.float32)
        assert mx.max(mx.abs(adapter.readout(contrast, gates))).item() == 0.
        for step in range(8):
            adapter.train_step(logits, contrast, gates, schedule[0][1], 8.)
        assert adapter.steps == 8
        active = mx.max(mx.abs(adapter.readout(contrast, gates))).item()
        assert active > 0.
        off = mx.zeros((16, wave.SLOTS))
        assert mx.max(mx.abs(adapter.readout(contrast, off))).item() == 0.
        mixed = gates * (mx.arange(16) % 2 == 0).astype(mx.float32)[:, None]
        residual = adapter.readout(contrast, mixed)
        assert mx.max(mx.abs(residual[1::2])).item() == 0.
        assert wave.ood.assert_detached(model, reference, rows) == 0.


def test_fact_weight_changes_the_answer_position_gradient(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'block': 'tmt0', 'dim': 16})
        groups = base.entities(22)
        rows = [wave.base.Entity(e.key, bytes([wave.rotate(e.code[0])])).row(wave.SAVE)
                for e in groups['enrolled'][:16]]
        target = next(wave.scaled.batches(rows, stop=True))[1]
        contrast, logits = wave.contrast_features(model, rows)
        gates = mx.ones((16, wave.SLOTS)) * (mx.arange(wave.SLOTS) == 0)
        ups = []
        for weight in (1., 32.):
            adapter = wave.KeyAdapter(model, 22, 4, .01)
            adapter.train_step(logits, contrast, gates, target, weight)
            ups.append(adapter.readout.up)
    assert mx.max(mx.abs(ups[0])).item() > 0. and mx.max(mx.abs(ups[1])).item() > 0.
    assert not mx.array_equal(ups[0], ups[1]).item()


def test_recall_post_hoc_gating_and_metrics():
    probes = [
        probe(regime='enrolled', expected_code=ord('2'), old_code=ord('1')),
        probe(regime='enrolled_jitter', expected_code=ord('2'), old_code=ord('1')),
        probe(regime='char_first', expected_code=ord('1'), old_code=ord('1'), leak_code=ord('2')),
        probe(regime='background', expected_code=ord('3'), old_code=ord('3')),
    ]
    base_pred = [ord('1'), ord('1'), ord('1'), ord('3')]
    entry = {'kind': 'adapter', 'pred_by_slot': [[ord('2')] * 4, [ord('2')] * 4, [ord('2')] * 4, [ord('4')] * 4]}
    off = wave.final_predictions(entry, base_pred, probes, lambda p: None)
    assert off == base_pred
    forced = wave.final_predictions(entry, base_pred, probes, wave.forced_gate)
    assert forced == [ord('2'), ord('2'), ord('1'), ord('3')]
    leaky = wave.final_predictions(entry, base_pred, probes, lambda p: 0)
    metrics = wave.recall_metrics(probes, base_pred, leaky)
    assert metrics['enrolled@read'] == {'n': 1, 'correct': 1, 'correct_old': 0, 'leak_new': 0, 'changed_vs_base': 1}
    assert metrics['near_collision']['leak_new'] == 1 and metrics['near_collision']['changed_vs_base'] == 1
    assert metrics['retained@read']['correct'] == 0 and metrics['retained@read']['changed_vs_base'] == 1
    baseline = wave.recall_metrics(probes, base_pred, base_pred)
    assert baseline['near_collision']['leak_new'] == 0 and baseline['enrolled@jitter']['correct'] == 0


def test_arm_plan_requires_frozen_recall_config(monkeypatch):
    plan = wave.arm_plan('dev')
    assert len(plan['adapter']) == 6 and len(plan['online']) == 3 and len(plan['lwf']) == 3
    monkeypatch.setattr(wave, 'RECALL', None)
    with pytest.raises(RuntimeError, match='not been frozen'):
        wave.arm_plan('heldout')
    monkeypatch.setattr(wave, 'RECALL', {'adapter': (8., .003), 'online': (.003, 0.), 'lwf': (.003, 1.)})
    held = wave.arm_plan('heldout')
    assert held['adapter'] == ((1., .003), (8., .003)) and held['online'] == ((.003, 0.),)
    monkeypatch.setattr(wave, 'RECALL', {'adapter': (1., .003), 'online': (.003, 0.), 'lwf': (.003, 1.)})
    assert wave.arm_plan('heldout')['adapter'] == ((1., .003),)


def test_frozen_selection_is_complete_and_wellformed():
    assert set(wave.FROZEN) == {'new_contextual', 'control_contextual', 'new_read', 'control_read'}
    for name, rule in wave.FROZEN.items():
        assert rule.source in wave.SOURCES and rule.bg_weight in wave.BG_WEIGHTS
        assert rule.margin_weight in wave.MARGIN_WEIGHTS
        assert rule.two_stage == (rule.stage1 > -2.)
        assert name.startswith('control') <= (rule.bg_weight == 0. and rule.margin_weight == 0.
                                              and rule.source == 'final' and not rule.two_stage)
    assert wave.FROZEN['new_contextual'].threshold == wave.base.CALIBRATION[wave.DIM].threshold
    weight, rate = wave.RECALL['adapter']
    assert (weight, rate) in wave.ADAPTER_GRID
    assert wave.RECALL['online'][0] in wave.ONLINE_LRS and wave.RECALL['lwf'] in wave.LWF_GRID
    assert wave.arm_plan('heldout')['adapter'][-1] == (weight, rate)
