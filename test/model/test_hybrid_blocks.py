from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.modern_blocks import GDNCMSBlock, GDNSMTBlock, GatedDeltaNetBlock, smt_step
from tmt.model.model import Model
from tmt.util.validation import ValidationError

HYBRIDS = ('gdn_smt', 'gdn_cms')

def hybrid_model(model_init, block: str, **overrides):
    return model_init({'block': block, 'loss': 'ceonly', 'dim': 8, 'spread': 16, 'rank': 2, 'smt_rank': 3, 'cms_rank': 2, **overrides})

def test_hybrid_registry():
    assert BLOCKS['gdn_smt'] is GDNSMTBlock
    assert BLOCKS['gdn_cms'] is GDNCMSBlock

def test_mix_scales_the_local_read_only():
    config = {'dim': 8, 'spread': 16, 'rank': 2}
    full = GatedDeltaNetBlock({**config, 'mix': 1.0}, {'vocab': 257})
    half = GatedDeltaNetBlock({**config, 'mix': 0.5}, {'vocab': 257})
    half.update(full.parameters())

    inputs = {'enc': mx.array([0.2, -0.4, 0.6, 0.1, 0.3, -0.2, 0.5, 0.0]), 'x': mx.zeros((8, ))}
    _, one, aux_one = full(inputs, full.probe())
    _, two, aux_two = half(inputs, half.probe())

    assert mx.allclose(two['memory'], one['memory']).item()
    assert mx.allclose(two['readout'], 0.5 * one['readout']).item()
    assert mx.allclose(aux_two['local_read'], 0.5 * aux_one['local_read']).item()

@pytest.mark.parametrize('mix', [0.0, -0.5, 1.5, float('nan'), float('inf'), 'a', True])
def test_mix_validation(mix):
    with pytest.raises(ValidationError): GatedDeltaNetBlock({'dim': 4, 'spread': 4, 'mix': mix}, {'vocab': 257})

def test_smt_step_reference_write():
    gates = mx.array([0.0, 0.0, 0.0])
    memory, momentum, read, surprise = smt_step(
        mx.zeros((2, 2)), mx.zeros((2, 2)), mx.array([1.0, 0.0]), mx.array([1.0, 0.0]), mx.array([0.0, 2.0]),
        gates, mx.array(0.0), 100.0
    )

    # error = v, eta = sigmoid(0) = 0.5: S = 0.5 * v k^T, M = keep * 0 + S
    assert mx.allclose(momentum, mx.array([[0.0, 0.0], [1.0, 0.0]])).item()
    assert mx.allclose(memory, momentum).item()
    assert mx.allclose(read, mx.array([0.0, 1.0])).item()
    assert abs(float(surprise.item()) - 2.0) < 1e-3

def test_smt_step_surprise_sets_the_write_step():
    args = (mx.zeros((2, 2)), mx.zeros((2, 2)), mx.array([1.0, 0.0]), mx.array([1.0, 0.0]), mx.array([0.0, 1.0]), mx.zeros((3, )))
    flat = smt_step(*args, mx.array(0.0), 100.0)[0]
    modifying = smt_step(*args, mx.array(2.0), 100.0)[0]

    assert float(mx.sum(modifying * modifying).item()) > float(mx.sum(flat * flat).item())

def test_smt_step_is_bounded():
    big = mx.ones((3, 3)) * 50.0
    memory, momentum, _, _ = smt_step(
        big, big, mx.array([1.0, 0.0, 0.0]), mx.array([0.0, 1.0, 0.0]), mx.array([9.0, 9.0, 9.0]),
        mx.zeros((3, )), mx.array(1.0), 2.0
    )

    assert float(mx.sqrt(mx.sum(memory * memory)).item()) <= 2.0 * 1.0001
    assert float(mx.sqrt(mx.sum(momentum * momentum)).item()) <= 2.0 * 1.0001

@pytest.mark.parametrize('block', HYBRIDS)
def test_hybrid_state_and_native_step(model_init, block):
    model = hybrid_model(model_init, block)
    model.reset()

    for token in (3, 17, 3, 200):
        (x, states, aux), (logits, _) = model.step(mx.array(token), frozen = True)
        assert mx.all(mx.isfinite(x)).item() and mx.all(mx.isfinite(logits)).item()
        assert 'local_read' in aux[0] and 'global_read' in aux[0]

    fields = model.blocks[0].statefields
    assert ('titans_M' in fields) == (block == 'gdn_smt')
    assert ('cms_states' in fields) == (block == 'gdn_cms')

    snapshot = model.snapshot()
    model.reset()
    model.restore(snapshot)
    again = model.snapshot()
    assert all(mx.array_equal(again[0][name], snapshot[0][name]).item() for name in snapshot[0])

@pytest.mark.parametrize('block', HYBRIDS)
def test_hybrid_native_train_step(model_init, block):
    model = hybrid_model(model_init, block)
    model.reset()

    loss = None
    for current, target in ((1, 2), (2, 3), (3, 4)):
        loss, _ = model.train_step((current, target, False))
        assert mx.isfinite(loss).item()

    for _, value in util.tree_flatten(model.trainable_parameters()): assert mx.all(mx.isfinite(value)).item()
    assert any(float(mx.sum(mx.abs(value)).item()) > 0 for value in model.snapshot()[0].values())

def test_smt_restore_rejects_unbounded_or_nonfinite_state(model_init):
    model = hybrid_model(model_init, 'gdn_smt')
    good = model.snapshot()

    bad = [{**good[0], 'titans_M': good[0]['titans_M'] + 1e3}]
    with pytest.raises(ValidationError): model.restore(bad)

    bad = [{**good[0], 'titans_S': good[0]['titans_S'] + float('nan')}]
    with pytest.raises(ValidationError): model.restore(bad)

def test_cms_control_has_no_titans_memory(model_init):
    model = hybrid_model(model_init, 'gdn_cms')
    names = {name for name, _ in util.tree_flatten(model.parameters())}

    assert not any('smt_' in name or 'titans' in name for name in names)
    assert model.blocks[0].statefields == ('memory', 'readout', 'cms_states')

def test_hybrids_add_parameters_over_gdn(model_init):
    base = hybrid_model(model_init, 'gdn').count()
    assert hybrid_model(model_init, 'gdn_smt').count() > base
    assert hybrid_model(model_init, 'gdn_cms').count() > base
