import sys
from types import ModuleType

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.runtime import adaptive_lwf as adaptive, adaptive_lwf_8night as bench, lwf_8night_stress as stress
from tmt.runtime.regularization import FrozenTeacher, kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import WRAPPER, scoped_stream
from tmt.util.validation import ValidationError


@pytest.mark.parametrize('rule', adaptive.RULES)
def test_conflict_rule_is_invariant_to_logit_offsets(rule):
    student = mx.array([2.0, 0.0, -1.0])
    teacher = mx.array([-1.0, 1.0, 0.0])

    def loss(logits, anchor):
        return adaptive.conflict_kl(logits, anchor, 0, rule)

    value, gradient = mx.value_and_grad(loss)(student, teacher)
    shifted, shifted_gradient = mx.value_and_grad(loss)(student + 8.0, teacher - 4.0)
    assert shifted.item() == pytest.approx(value.item(), abs = 3e-6)
    assert shifted_gradient.tolist() == pytest.approx(gradient.tolist(), abs = 3e-6)
    same_value, same_gradient = mx.value_and_grad(loss)(student, student)
    assert same_value.item() == pytest.approx(0.0, abs = 1e-6)
    assert same_gradient.tolist() == pytest.approx([0.0] * 3, abs = 1e-6)


@pytest.mark.parametrize('rule', ('overlap', 'kl-balance'))
def test_prediction_only_masks_are_target_independent_and_detached(rule):
    student = mx.array([-1.0, 1.0, 0.0])
    teacher = mx.array([2.0, 0.0, -1.0])
    plain, plain_gradient = mx.value_and_grad(lambda x: kl_divergence(log_probs(x), log_probs(teacher)))(student)

    observed = [
        mx.value_and_grad(lambda x: adaptive.conflict_kl(x, teacher, target, rule))(student)
        for target in range(3)
    ]
    weight = observed[0][0].item() / plain.item()
    assert 0 < weight < 1
    for value, gradient in observed:
        assert value.item() == pytest.approx(observed[0][0].item())
        assert gradient.tolist() == pytest.approx((weight * plain_gradient).tolist(), abs = 1e-6)


def test_projection_removes_only_opposing_logit_gradient():
    student = mx.array([2.0, 0.0, -1.0])
    teacher = mx.array([-1.0, 1.0, -1.0])
    p, q = mx.softmax(student), mx.softmax(teacher)
    plain = p - q
    for target in (0, 1):
        ce = p.at[target].add(-1.0)
        dot = mx.sum(plain * ce).item()
        gradient = mx.grad(lambda x: adaptive.conflict_kl(x, teacher, target, 'projection'))(student)
        assert mx.sum(ce * gradient).item() == pytest.approx(max(0.0, dot), abs = 1e-6)
        if dot >= 0:
            assert gradient.tolist() == pytest.approx(plain.tolist(), abs = 1e-6)
        else:
            assert 0 < mx.sum(mx.square(gradient)).item() < mx.sum(mx.square(plain)).item()


def test_conflict_budget_and_rank_interpolation():
    logits = mx.array([2.0, 0.0, -1.0])
    teacher = mx.array([-1.0, 1.0, -1.0])
    p, q = mx.softmax(logits), mx.softmax(teacher)
    ce = p.at[0].add(-1.0)
    raw_dot = mx.sum((p - q) * ce).item()
    assert raw_dot < 0

    def anchor_dot(rule, rank = 0.0):
        grad = mx.grad(lambda x: adaptive.conflict_kl(x, teacher, 0, rule, agreement_rank = rank))(logits)
        return mx.sum(grad * ce).item()

    assert 0 < -anchor_dot('gradient-budget') <= 0.25 * mx.sum(mx.square(ce)).item()
    for rank in (0.0, 0.25, 0.75, 1.0):
        assert anchor_dot('rank-projection', rank) == pytest.approx(rank * raw_dot, abs = 1e-6)
    with pytest.raises(ValidationError, match = 'target outside logit row'):
        adaptive.conflict_kl(logits, teacher, -1, 'rank-projection')


def test_seed_selection_rejects_incomplete_or_contaminated_matrix():
    matrix = [{'seed': seed, 'track': track, 'results': {}}
              for seed in bench.DEV_SEEDS for track in stress.TRACKS]
    assert set(bench.DEV_SEEDS).isdisjoint(bench.TEST_SEEDS)
    for seed in bench.TEST_SEEDS:
        with pytest.raises(ValidationError, match = 'complete dev matrix'):
            bench.select([*matrix[:-1], {**matrix[-1], 'seed': seed}])
    with pytest.raises(ValidationError, match = 'complete dev matrix'):
        bench.select(matrix[:-1])
    with pytest.raises(ValidationError, match = 'missing candidate nights'):
        bench.select(matrix)
    with pytest.raises(SystemExit):
        bench.main(['dev', '--seed', '99'])


def test_test_phase_uses_only_frozen_rule_and_fixed_test_seeds(monkeypatch):
    jobs = []
    frozen = ModuleType('tmt.runtime.adaptive_lwf_frozen')
    frozen.RULE = 'kl-balance'
    monkeypatch.setitem(sys.modules, frozen.__name__, frozen)

    def capture(seed, *, rules, dev):
        jobs.append((seed, rules, dev))
        return []

    monkeypatch.setattr(bench, 'seed_trials', capture)
    bench.main(['test'])
    assert jobs == [(seed, ('kl-balance',), False) for seed in (44, 55, 66, 77, 88, 99, 111, 122)]


def test_audited_runner_uses_only_current_stream(model_init, monkeypatch):
    seed = bench.DEV_SEEDS[0]
    monkeypatch.setattr(bench, 'pretrain', lambda *args: model_init({'loss': 'ceonly'}))
    updates, anchor_calls = [], []
    prefix = ()
    train_step, replay_prefix, teacher_logits = Model.train_step, Model.replay_prefix, FrozenTeacher.logits

    def capture_prefix(model, context):
        nonlocal prefix
        prefix = context
        return replay_prefix(model, context)

    def capture_step(model, inputs, *args, **kwargs):
        updates.append(((*prefix, inputs[0]), inputs[1]))
        return train_step(model, inputs, *args, **kwargs)

    def capture_teacher(teacher, context):
        anchor_calls.append(context)
        return teacher_logits(teacher, context)

    monkeypatch.setattr(Model, 'replay_prefix', capture_prefix)
    monkeypatch.setattr(Model, 'train_step', capture_step)
    monkeypatch.setattr(FrozenTeacher, 'logits', capture_teacher)
    rows = bench.seed_trials(seed, rules = ('overlap',), dev = False)
    expected_updates, expected_anchors = [], []
    for row in rows:
        track = row['track']
        stream = [
            example for night, current in enumerate(stress.sessions(seed, track))
            for example in scoped_stream(list(current), 4, seed + night * 100)
        ]
        expected_updates.extend(stream * 3)
        expected_anchors.extend([context for context, _ in stream] * 2)
        assert tuple(row['results']) == (*bench.BASELINES, 'overlap')
        for nights in row['results'].values():
            assert len(nights) == stress.NIGHTS
            assert all(night['slow_updates'] == 64 and night['prior_buffer_bytes'] == 0
                       and night['prior_buffer_reads'] == 0 for night in nights)
    assert updates == expected_updates
    assert anchor_calls == expected_anchors
    assert all(WRAPPER not in (*context, target) for context, target in updates)
