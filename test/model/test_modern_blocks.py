from __future__ import annotations

import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.modern_blocks import (
    LEVELS, ContinuumMemoryBlock, GatedDeltaNetBlock,
    continuum_targets, continuum_update, gated_delta,
)
from tmt.model.model import Model
from tmt.util.validation import ValidationError

MODERN = ('gdn', 'cms')

def test_modern_registry():
    assert BLOCKS['tmt0'].__name__ == 'TMT0Block'
    assert BLOCKS['gdn'] is GatedDeltaNetBlock
    assert BLOCKS['cms'] is ContinuumMemoryBlock
    assert LEVELS == ('fast', 'medium', 'slow')

def test_gated_delta_reference():
    memory = mx.array([[[1.0, 0.0], [0.0, 1.0]]])
    updated, erase = gated_delta(
        memory, mx.array([0.5]), mx.array([0.5]),
        mx.array([[1.0, 0.0]]), mx.array([[0.0, 2.0]]),
    )

    # M @ (I - 0.5 k k^T) * 0.5 + 0.5 v k^T
    assert mx.allclose(erase, mx.array([[[0.5, 0.0], [0.0, 1.0]]])).item()
    assert mx.allclose(updated, mx.array([[[0.25, 0.0], [1.0, 0.5]]])).item()

def test_gated_delta_per_head():
    memory = mx.arange(8, dtype = mx.float32).reshape((2, 2, 2))
    decay = mx.array([0.25, 0.75])
    beta = mx.array([0.2, 0.8])
    key = mx.array([[1.0, 0.0], [0.0, 1.0]])
    value = mx.array([[0.5, -1.0], [1.5, 0.25]])

    updated, _ = gated_delta(memory, decay, beta, key, value)
    for head in range(2):
        one, _ = gated_delta(
            memory[head:head + 1], decay[head:head + 1], beta[head:head + 1],
            key[head:head + 1], value[head:head + 1],
        )
        assert mx.allclose(updated[head], one[0]).item()

def test_gdn_block_applies_normalized_delta():
    block = GatedDeltaNetBlock({'dim': 4, 'spread': 4, 'rank': 2}, {'vocab': 257})
    enc = mx.array([0.2, -0.4, 0.6, 0.1])
    _, state, aux = block({'enc': enc, 'x': mx.zeros((4, ))}, block.probe())

    norm = mx.sqrt(mx.sum(aux['key'] * aux['key'], axis = -1))
    assert mx.allclose(norm, mx.ones_like(norm), atol = 1e-5).item()

    expected, _ = gated_delta(
        mx.zeros_like(block.memory), aux['decay'], aux['beta'], aux['key'], aux['value']
    )
    assert mx.allclose(state['memory'], expected).item()
    assert state['readout'].shape == (4, )
    assert mx.all(mx.isfinite(state['memory'])).item()

def test_continuum_residual_does_not_train_slow_state():
    features = mx.array([1.0, 0.0])
    states = mx.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.0]])
    targets = continuum_targets(features, states)

    assert mx.allclose(targets[0], mx.array([0.25, 0.0])).item()
    assert mx.allclose(targets[1], mx.array([0.5, 0.0])).item()
    assert mx.allclose(targets[2], features).item()

    gradient = mx.grad(lambda value: mx.sum(continuum_targets(features, value) ** 2))(states)
    assert mx.allclose(gradient, mx.zeros_like(states)).item()

def test_continuum_update_keeps_slow_features():
    decay = mx.array([0.5, 0.9, 0.99])
    beta = mx.ones((3, ))
    values = mx.ones((3, 2))
    updated, write = continuum_update(mx.zeros((3, 2)), decay, beta, values)

    assert mx.allclose(write, values).item()
    assert mx.allclose(updated, (1.0 - decay)[:, None] * values).item()
    assert float(mx.sum(mx.abs(updated[2])).item()) < float(mx.sum(mx.abs(updated[0])).item())

def test_cms_ordered_retention_and_slow_write():
    block = ContinuumMemoryBlock({'dim': 4, 'spread': 32}, {'vocab': 257})
    decay = mx.sigmoid(block.decay_logit)
    assert float(decay[0].item()) < float(decay[1].item()) < float(decay[2].item())

    # Constant gates so the step size is the half-life, not a random projection.
    block.beta_proj.weight = mx.zeros_like(block.beta_proj.weight)
    block.beta_proj.bias = mx.full((3, ), 8.0)
    held = mx.array([0.5, -1.25, 0.25, 1.0])
    shifted = mx.array([-1.0, 0.5, 1.25, -0.25])

    def step(vector):
        _, state, _ = block({'enc': vector, 'x': vector}, block.probe())
        block.commit(state, {})

    for _ in range(40): step(held)
    before = block.snapshot()
    step(shifted)

    deltas = [
        float(mx.sum(mx.abs(block.states[index] - before['states'][index])).item())
        for index in range(3)
    ]
    assert deltas[2] < deltas[1] < deltas[0], deltas

@pytest.mark.parametrize('block', MODERN)
def test_modern_schema(block, model_init):
    model: Model = model_init({'block': block, 'layers': 2})
    layer = model.blocks[0]

    assert layer.schema is not None
    assert layer.statefields + layer.tracefields == layer.fields()
    trainable = {name for name, _ in util.tree_flatten(layer.trainable_parameters())}
    assert trainable.isdisjoint(set(layer.fields()))
    assert 'decay_logit' in trainable

    features = layer.features(mx.zeros((model.config['dim'], )))
    assert tuple(features.shape) == (model.config['dim'], )

    buffers = sum(getattr(item, name).size for item in model.blocks for name in item.fields())
    paramcount = sum(value.size for _, value in util.tree_flatten(model.parameters()))
    assert model.count() == paramcount - buffers

    saved = model.snapshot()
    bad = [{**fields} for fields in saved]
    key = 'memory' if block == 'gdn' else 'states'
    bad[0][key] = mx.zeros((1, ))
    with pytest.raises(ValidationError, match = 'non-matching shape'): model.restore(bad)

    with pytest.raises(ValidationError, match = 'positive'):
        BLOCKS[block]({'dim': 4, 'spread': 4, 'rank': 0}, {'vocab': 257})

@pytest.mark.parametrize('block', MODERN)
def test_modern_reset_snapshot_restore(block, model_init, model_snapshot):
    model: Model = model_init({'block': block, 'layers': 2})
    model.train_step((65, 66, False))

    saved = model.snapshot()
    before = model_snapshot(model)
    recurrent = 'memory' if block == 'gdn' else 'states'
    assert not mx.all(getattr(model.blocks[0], recurrent) == 0).item()

    model.step(mx.array(90), frozen = True)
    model.evaluate()
    assert model_snapshot(model) != before

    model.restore(saved)
    assert model_snapshot(model) == before

    model.reset()
    for layer in model.blocks:
        for name in layer.fields():
            assert mx.all(getattr(layer, name) == 0).item(), name

    (first, _, _), _ = model.step(mx.array(65), frozen = True)
    model.reset()
    (again, _, _), _ = model.step(mx.array(65), frozen = True)
    assert mx.array_equal(first, again).item()

@pytest.mark.parametrize('block', MODERN)
def test_modern_gradients(block, monkeypatch, model_init, model_snapshot):
    model: Model = model_init({'block': block, 'layers': 2})
    initial = model_snapshot(model)

    gradients = []
    update = model.optimizer.apply

    def capture(model, grads):
        gradients.append(dict(util.tree_flatten(grads)))
        update(model, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)

    for current, target in ((65, 66), (66, 67), (67, 68)):
        loss, (output, _) = model.train_step((current, target, False))
        assert output.shape == (257, )
        assert mx.isfinite(loss).item()

    grads = gradients[-1]
    assert any(
        mx.any(value != 0).item() for name, value in grads.items() if name.startswith('blocks.')
    )
    assert any(
        mx.any(value != 0).item() for name, value in grads.items() if name.endswith('decay_logit')
    )
    for name, value in grads.items():
        assert mx.all(mx.isfinite(value)).item(), name

    final = model_snapshot(model)
    assert any(final[name] != value for name, value in initial.items() if name.startswith('parameters.blocks.'))
    assert not mx.all(model.blocks[0].decaytrace == 0).item()
    assert int(model.optimizer.opt.state['step'].item()) == 3

@pytest.mark.parametrize('block', MODERN)
def test_modern_checkpoint(block, tmp_path, model_init, model_snapshot):
    from tmt.runtime.benchmark import bpb_score, cola_rollout
    from tmt.runtime.checkpoint import load, save

    model: Model = model_init({'block': block, 'layers': 2})
    model.train_step((65, 66, False))
    model.train_step((66, 67, False))
    expected = model_snapshot(model)

    score = bpb_score(model, [b'ABCD'], windows = (1, 2))
    assert score['full']['targets'] == 3
    assert model_snapshot(model) == expected

    path = tmp_path / 'candidate.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    loaded, resolved = load(path)

    assert resolved == model.config
    assert model_snapshot(loaded) == expected

    state = loaded.snapshot()
    assert cola_rollout(loaded, b'ABC').shape == (model.config['dim'], )
    loaded.restore(state)
    assert model_snapshot(loaded) == expected

    loaded.train_step((67, 68, False))
    model.train_step((67, 68, False))
    assert model_snapshot(loaded) == model_snapshot(model)

def _smoke(model_init, block: str) -> tuple[int, list[float]]:
    tokens = list(range(65, 73))
    model: Model = model_init({'block': block, 'layers': 2, 'dim': 32, 'spread': 16}, model_seed = 11)
    losses = []
    for current, target in zip(tokens, tokens[1:]):
        loss, _ = model.train_step((current, target, False))
        losses.append(float(loss.item()))
    return model.count(), losses

def test_modern_param_matched_smoke(model_init):
    runs = {block: (_smoke(model_init, block), _smoke(model_init, block)) for block in ('tmt0', *MODERN)}
    for block, (first, second) in runs.items():
        assert first == second, block
        assert all(math.isfinite(loss) for loss in first[1])

    base = runs['tmt0'][0][0]
    for block, (first, _) in runs.items():
        params, losses = first
        if block != 'tmt0':
            assert params < base * 1.25, (block, params, base, losses[-1])
