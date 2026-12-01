import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util
import pytest

from tmt.model.model import Model, Optimizer
from tmt.runtime.regularization import EWC, FrozenTeacher
from tmt.runtime.regularization_benchmark import (
    BUDGET, BUFFER_FREE_SLEEP, WRAPPER, clauses, learn, run_arm, stream,
)
from tmt.util.validation import ValidationError


def test_decoupled_ewc_applies_exact_pull_after_optimizer():
    model = nn.Linear(3, 1, bias=False)
    model.weight = mx.array([[2.0, 4.0, 8.0]])
    optimizer = Optimizer({'lr': (100, 200, 0.25)}, {})
    optimizer.opt = opt.SGD(learning_rate=optimizer.lr)
    anchor = EWC(
        {'weight': mx.array([[0.0, 0.0, 1.0]])},
        {'weight': mx.array([[0.0, 0.5, 4.0]])},
        2.0, decoupled=True,
    )

    # SGD first gives [1.75, 3.75, 7.75], followed by pull factors [0, 0.25, 1].
    optimizer.apply(model, {'weight': mx.ones_like(model.weight)}, anchor)
    assert model.weight.tolist() == [[1.75, 2.8125, 1.0]]
    assert optimizer.opt.step.item() == 1


def test_decoupled_ewc_does_not_enter_adamw_moments():
    plain, pulled = nn.Linear(2, 1, bias=False), nn.Linear(2, 1, bias=False)
    plain.weight = pulled.weight = mx.array([[2.0, 4.0]])
    config = {'lr': (0, 3, 0.125)}
    plain_opt, pull_opt = Optimizer(config, {}), Optimizer(config, {})
    anchor = EWC({'weight': mx.zeros_like(plain.weight)}, {'weight': mx.ones_like(plain.weight)}, 2.0, decoupled=True)
    grads = {'weight': mx.array([[0.25, -0.125]])}
    for expected_lr in (0.0875, 0.05):
        plain.weight = mx.array(pulled.weight)
        plain_opt.apply(plain, grads)
        pull_opt.apply(pulled, grads, anchor)
        assert pull_opt.opt.learning_rate.item() == pytest.approx(expected_lr)
        assert mx.allclose(pulled.weight, plain.weight * (1.0 - 2.0 * expected_lr)).item()
        assert {key: v.tolist() for key, v in util.tree_flatten(pull_opt.opt.state)} == {
            key: v.tolist() for key, v in util.tree_flatten(plain_opt.opt.state)
        }


@pytest.mark.parametrize(('reference', 'fisher', 'strength', 'error'), [
    (math.nan, 1.0, 1.0, 'reference must be finite'),
    (1.0, math.inf, 1.0, 'Fisher must be finite'),
    (1.0, -1.0, 1.0, 'Fisher must be nonnegative'),
    (1.0, 1.0, math.inf, 'strength.*finite'),
])
def test_invalid_ewc_anchor(reference, fisher, strength, error):
    with pytest.raises(ValidationError, match=error):
        EWC({'x': mx.array(reference)}, {'x': mx.array(fisher)}, strength, decoupled=True)


def test_ewc_rejects_nonfinite_runtime_and_rolls_back(model_init, model_snapshot, monkeypatch):
    model = model_init({'loss': 'ceonly'})
    model.train_step((4, 5, False))
    params = model.trainable_parameters()
    anchor = EWC(params, util.tree_map(mx.ones_like, params), 1.0, decoupled=True)
    before = model_snapshot(model)
    evaluate = model.optimizer.evaluate

    def bad_optimizer_update(updated):
        evaluate(updated)
        updated.optimizer.opt.state['learning_rate'] = mx.array(math.nan)

    with monkeypatch.context() as patch:
        patch.setattr(model.optimizer, 'evaluate', bad_optimizer_update)
        with pytest.raises(ValidationError, match='learning rate must be finite'):
            model.train_step((5, 6, False), ewc=anchor)
    assert model_snapshot(model) == before
    model.train_step((5, 6, False), ewc=anchor)
    assert model.optimizer.opt.step.item() == 2


def test_fisher_is_mean_of_per_example_squares_and_leaves_model_unchanged(model_init, model_snapshot):
    model = model_init({'loss': 'ceonly'})
    model.train_step((4, 5, False))
    before = model_snapshot(model)
    examples = [((1, 2), 4), ((1, 2), 5)]
    probabilities = mx.softmax(model.context_logits((1, 2)))
    expected = sum(mx.square(probabilities.at[y].add(-1.0)) for _, y in examples) / 2
    anchor = EWC.estimate(model, iter(examples), 2.0, decoupled=False)
    assert mx.allclose(anchor._fisher['decoder']['decode']['bias'], expected).item()
    assert model_snapshot(model) == before


def test_frozen_teacher_preserves_logits_and_rejects_nonfinite_weights(model_init):
    model = model_init()
    model.train_step((1, 2, False))
    expected = model.context_logits((2, 3))
    anchor = FrozenTeacher(model)
    model.decoder.decode.bias = model.decoder.decode.bias.at[17].add(8.0)
    assert not mx.array_equal(model.context_logits((2, 3)), expected).item()
    assert mx.array_equal(anchor.logits((2, 3)), expected).item()
    assert anchor._model.consolidation is None
    assert anchor._model.blocks[0].embedids.size == 0
    model.decoder.decode.bias = model.decoder.decode.bias.at[17].add(math.inf)
    with pytest.raises(ValidationError, match='anchor weights must be finite'):
        FrozenTeacher(model)


@pytest.mark.parametrize('arm', ['Online', 'Coupled AdamW-EWC', 'Decoupled EWC', 'SGD-EWC', 'LwF', BUFFER_FREE_SLEEP])
def test_benchmark_buffer_free_arms_use_only_new_episodes_after_boundary(model_init, monkeypatch, arm):
    prior, novel = clauses(b'abcdefgh'), clauses(b'ijklmnop')
    base = model_init({'loss': 'ceonly'})
    for context, target in stream(prior, 1, 11, b'A'):
        learn(base, context, target)
    arrivals = set(stream(novel, 4, 11, b'B'))
    train_calls = []
    anchor_calls = []
    train_step = Model.train_step
    anchor_logits = FrozenTeacher.logits

    def observe_training(model, inputs, *args, **kwargs):
        assert WRAPPER not in inputs[:2]
        train_calls.append(inputs[:2])
        if arm == BUFFER_FREE_SLEEP:
            assert all((ep.context, ep.target) in arrivals for ep in model.consolidation.memory.episodes)
            assert kwargs['logit_loss'] is not None
        else:
            assert model.consolidation is None
        return train_step(model, inputs, *args, **kwargs)

    def observe_teacher(teacher, context):
        anchor_calls.append(context)
        assert context in {x for x, _ in arrivals}
        return anchor_logits(teacher, context)

    monkeypatch.setattr(Model, 'train_step', observe_training)
    monkeypatch.setattr(FrozenTeacher, 'logits', observe_teacher)
    strength = 1 if 'EWC' in arm else None
    result = run_arm(base, arm, strength, 11, prior, novel)
    assert result.prior_buffer_bytes == 0
    assert result.slow_updates == len(train_calls) == BUDGET
    assert set(train_calls) <= {(context[-1], target) for context, target in arrivals}
    assert len(anchor_calls) == (BUDGET if arm in ('LwF', BUFFER_FREE_SLEEP) else 0)
