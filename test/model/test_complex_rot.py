from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.complex_rot import (
    ComplexRotBlock,
    batched_forward,
    halflives_from_logit,
    halflives_logspace,
)
from tmt.model.hybrid import build_stack_model
from tmt.model.model import Model
from tmt.runtime.i48_benchmark import forward_batched_logits
from tmt.runtime.w26_benchmark import ARM_ORDER, Hyperparams, build_arm_configs
from tmt.util.validation import ValidationError

COMPLEX_ARMS = ('complex_rotx3+swa', 'complex_rot')

def small_configs():
    hp = Hyperparams(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4, updates = 10, max_param_spread = 0.12)
    return build_arm_configs(hp)

def test_complex_rot_registry_and_fresh_import():
    assert BLOCKS['complex_rot'] is ComplexRotBlock

    src = Path(__file__).resolve().parents[2] / 'src'
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(src), env.get('PYTHONPATH', '')])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for first in ('tmt.model.complex_rot', 'tmt.model.blocks', 'tmt.model.model', 'tmt.model.modern_blocks', 'tmt.model.hybrid', 'tmt.runtime.w26_benchmark'):
        code = f'import {first}\nfrom tmt.model.blocks import BLOCKS\nassert BLOCKS["complex_rot"].__name__ == "ComplexRotBlock"'
        result = subprocess.run([sys.executable, '-c', code], env = env, capture_output = True, text = True)
        assert result.returncode == 0, (first, result.stderr)

def test_logspaced_halflife_parameterization_spans_one_to_ninety_six():
    block = ComplexRotBlock({'dim': 32, 'spread': 96, 'rot_halflife_max': 96.0}, {'vocab': 257})
    hls = block.halflives()

    assert len(hls) == 16
    assert hls[0] == pytest.approx(1.0, rel = 1e-3)
    assert hls[-1] == pytest.approx(96.0, rel = 1e-3)
    ratios = [b / a for a, b in zip(hls, hls[1:])]
    assert max(ratios) / min(ratios) == pytest.approx(1.0, abs = 2e-3), 'half-lives must be geometrically spaced'
    assert sorted(hls) == hls

    ref = halflives_logspace(96.0, 16).tolist()
    assert hls == pytest.approx(ref, rel = 1e-3)
    assert halflives_from_logit(block.decay_logit) == hls

def test_complex_rot_schema_and_validation():
    block = ComplexRotBlock({'dim': 8, 'spread': 96}, {'vocab': 257})
    block.create_schema()

    assert block.statefields == ('states', )
    assert block.tracefields == ()
    assert block.states.shape == (4, 2)
    trainable = {name for name, _ in util.tree_flatten(block.trainable_parameters())}
    assert trainable.isdisjoint(set(block.fields()))
    assert {'decay_logit', 'theta_base', 'w_g', 'b_g', 'w_theta', 'b_theta', 'weights.weight'} <= trainable

    with pytest.raises(ValidationError, match = 'even'):
        ComplexRotBlock({'dim': 7, 'spread': 96}, {'vocab': 257})
    with pytest.raises(ValidationError, match = 'half-life'):
        ComplexRotBlock({'dim': 8, 'spread': 96, 'rot_halflife_max': 1.0}, {'vocab': 257})
    with pytest.raises(ValidationError, match = 'theta'):
        ComplexRotBlock({'dim': 8, 'spread': 96, 'rot_theta_max': 9.0}, {'vocab': 257})

def test_phase_coupling_is_input_dependent():
    block = ComplexRotBlock({'dim': 8, 'spread': 96}, {'vocab': 257})
    block.w_theta = mx.ones((4,))

    def theta_for(vec):
        enc = mx.array(vec, dtype = mx.float32)
        _, _, aux = block({'enc': enc, 'x': enc}, block.probe())
        return aux['theta']

    a = theta_for([0.9, 0.3, -0.5, 0.7, 0.1, -0.2, 0.4, 0.8])
    b = theta_for([-0.9, -0.3, 0.5, -0.7, -0.1, 0.2, -0.4, -0.8])
    assert float(mx.max(mx.abs(a - b)).item()) > 1e-2

    block.w_theta = mx.zeros((4,))
    a0 = theta_for([0.9, 0.3, -0.5, 0.7, 0.1, -0.2, 0.4, 0.8])
    b0 = theta_for([-0.9, -0.3, 0.5, -0.7, -0.1, 0.2, -0.4, -0.8])
    assert float(mx.max(mx.abs(a0 - b0)).item()) == 0.0

@pytest.mark.parametrize('arm', ARM_ORDER)
def test_exact_zero_future_causality_step_and_vectorized(arm):
    model = build_stack_model(small_configs()[arm], model_seed = 17)

    seq_a = [ord(c) for c in 'ka=1;kb=2;kc=3;kd=4;calm;?kb=2']
    cutoff = 14
    seq_b = seq_a[:cutoff + 1] + [((tok + 13) % 90) + 33 for tok in seq_a[cutoff + 1:]]
    assert seq_a[cutoff + 1:] != seq_b[cutoff + 1:]

    def rollout(seq):
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    out_a, out_b = rollout(seq_a), rollout(seq_b)
    for t in range(cutoff + 1):
        delta = float(mx.max(mx.abs(out_a[t] - out_b[t])).item())
        assert delta == 0.0, f'{arm} step-by-step causality violation at t={t}: {delta}'
    assert float(mx.max(mx.abs(out_a[-1] - out_b[-1])).item()) > 0.0

    logits = forward_batched_logits(model, mx.array([seq_a, seq_b], dtype = mx.int32))
    mx.eval(logits)
    for t in range(cutoff + 1):
        delta = float(mx.max(mx.abs(logits[0, t] - logits[1, t])).item())
        assert delta == 0.0, f'{arm} vectorized causality violation at t={t}: {delta}'
    assert float(mx.max(mx.abs(logits[0, -1] - logits[1, -1])).item()) > 0.0

    parity = float(mx.max(mx.abs(logits[0] - mx.stack(out_a, axis = 0))).item())
    assert parity <= 1e-4, f'{arm} vectorized vs step parity {parity}'

def test_vectorized_matches_step_with_trained_phase_parameters():
    block = ComplexRotBlock({'dim': 12, 'spread': 96}, {'vocab': 257})
    block.w_theta = mx.array([0.9, -0.7, 1.3, 0.4, -1.1, 0.6])
    block.b_theta = mx.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1])
    block.w_g = mx.linspace(-1.0, 1.0, 12)
    block.b_g = mx.linspace(0.5, -0.5, 12)

    mx.random.seed(3)
    enc = mx.random.normal((2, 40, 12)) * 0.7
    x = mx.random.normal((2, 40, 12))

    batched = batched_forward(block, x, enc)
    for row in range(2):
        block.reset()
        for t in range(40):
            pred, state, _ = block({'enc': enc[row, t], 'x': x[row, t]}, block.probe())
            block.commit(state, {})
            assert float(mx.max(mx.abs(pred - batched[row, t])).item()) <= 1e-4, (row, t)

@pytest.mark.parametrize('arm', COMPLEX_ARMS)
def test_reset_snapshot_restore_and_checkpoint(arm, tmp_path, model_snapshot):
    from tmt.runtime.checkpoint import load, save

    model = build_stack_model(small_configs()[arm], model_seed = 19)
    for a, b in ((65, 66), (66, 67), (67, 68), (68, 69)):
        loss, (logits, _) = model.train_step((a, b, False))
        assert logits.shape == (257,)
        assert mx.isfinite(loss).item()

    first = model.blocks[0]
    assert isinstance(first, ComplexRotBlock)
    assert float(mx.max(mx.abs(first.states)).item()) > 0.0

    saved = model.snapshot()
    before = model_snapshot(model)

    model.step(mx.array(90), frozen = True)
    model.evaluate()
    assert model_snapshot(model) != before

    model.restore(saved)
    assert model_snapshot(model) == before

    path = tmp_path / f'{arm}.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    loaded, resolved = load(path)
    assert resolved == model.config
    assert model_snapshot(loaded) == before

    loaded.train_step((69, 70, False))
    model.train_step((69, 70, False))
    assert model_snapshot(loaded) == model_snapshot(model)

    model.reset()
    for layer in model.blocks:
        for name in layer.fields():
            assert mx.all(getattr(layer, name) == 0).item(), (arm, name)

@pytest.mark.parametrize('fault', ['nan', 'inf', 'shape', 'dtype'])
def test_runtime_validation_rejects_corrupt_state(fault):
    model = build_stack_model(small_configs()['complex_rot'], model_seed = 11)
    model.train_step((65, 66, False))

    block = model.blocks[0]
    saved = block.snapshot()
    bad = {**saved}
    if fault == 'nan': bad['states'] = mx.full(saved['states'].shape, float('nan'))
    elif fault == 'inf': bad['states'] = mx.full(saved['states'].shape, float('inf'))
    elif fault == 'shape': bad['states'] = mx.zeros((3, 3))
    else: bad['states'] = saved['states'].astype(mx.float16)

    with pytest.raises(ValidationError):
        block.restore(bad)
    assert mx.array_equal(block.states, saved['states']).item()

def test_online_train_step_updates_complex_parameters(monkeypatch):
    model = build_stack_model(small_configs()['complex_rotx3+swa'], model_seed = 11)
    captured = []
    orig = model.optimizer.apply

    def capture(m, grads):
        captured.append(dict(util.tree_flatten(grads)))
        orig(m, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)
    for a, b in ((65, 66), (66, 67), (67, 68), (68, 69)): model.train_step((a, b, False))

    grads = captured[-1]
    for key in ('blocks.0.decay_logit', 'blocks.0.w_g', 'blocks.0.b_g', 'blocks.0.weights.weight'):
        assert key in grads
        assert mx.all(mx.isfinite(grads[key])).item(), key
        assert mx.any(grads[key] != 0).item(), key

def test_bptt_gradients_reach_decay_phase_and_gate_parameters():
    model = build_stack_model(small_configs()['complex_rotx3+swa'], model_seed = 5)
    tokens = mx.array([[ord(c) for c in 'ka=1;kb=2;?kb=2;calm wind']], dtype = mx.int32)
    target = mx.array([[ord(c) for c in 'a=1;kb=2;?kb=2;calm wind.']], dtype = mx.int32)

    def loss_fn(params):
        model.update(params)
        logits = forward_batched_logits(model, tokens)
        picked = mx.take_along_axis(logits, target[..., None], axis = -1)[..., 0]
        return mx.mean(mx.logsumexp(logits, axis = -1) - picked)

    params = model.trainable_parameters()
    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    assert math.isfinite(float(loss.item()))

    flat = dict(util.tree_flatten(grads))
    for key in ('blocks.0.decay_logit', 'blocks.0.theta_base', 'blocks.0.w_g', 'blocks.0.b_g', 'blocks.0.w_theta', 'blocks.0.b_theta'):
        assert mx.all(mx.isfinite(flat[key])).item(), key
        assert float(mx.max(mx.abs(flat[key])).item()) > 0.0, key

def test_model_without_complex_block_unaffected_by_registration():
    from tmt.runtime.checkpoint import DEFAULT_CONFIG

    model = Model({**DEFAULT_CONFIG, 'dim': 8, 'layers': 2, 'spread': 4})
    assert all(type(b).__name__ == 'TMT0Block' for b in model.blocks)

@pytest.mark.parametrize('normalized', [True, False])
def test_input_gain_and_theta_ceiling_options(normalized):
    config = {'dim': 12, 'spread': 96, 'rot_input_norm': normalized, 'rot_theta_max': 0.3}
    block = ComplexRotBlock(config, {'vocab': 257})
    assert block.input_norm is normalized
    assert float(mx.max(block.theta_base).item()) == pytest.approx(0.3, abs = 1e-6)

    enc = mx.array([0.6, -0.4] * 6)
    _, state, _ = block({'enc': enc, 'x': enc}, block.probe())
    rho = mx.sigmoid(block.decay_logit)
    gain = mx.sqrt(1.0 - rho * rho) if normalized else mx.ones_like(rho)
    expected = gain[:, None] * 0.5 * enc.reshape((6, 2))  # zero state, gate 0.5
    assert float(mx.max(mx.abs(state['states'] - expected)).item()) <= 1e-6

    mx.random.seed(1)
    seq = mx.random.normal((1, 25, 12)) * 0.6
    batched = batched_forward(block, seq, seq)
    block.reset()
    for t in range(25):
        pred, st, _ = block({'enc': seq[0, t], 'x': seq[0, t]}, block.probe())
        block.commit(st, {})
        assert float(mx.max(mx.abs(pred - batched[0, t])).item()) <= 1e-4

    with pytest.raises(ValidationError):
        ComplexRotBlock({'dim': 12, 'spread': 96, 'rot_input_norm': 1}, {'vocab': 257})
