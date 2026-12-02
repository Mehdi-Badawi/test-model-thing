from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.dilated import (
    SCHEDULES,
    TAP_BUDGET,
    DilatedCausalSWABlock,
    batched_forward,
    estimate_block_params,
    validate_lags,
)
from tmt.model.hybrid import CausalSWABlock, build_stack_model, estimate_block_params as estimate_swa_params
from tmt.runtime.w28_benchmark import Hyperparams, arm_config, build_arm_configs, forward_logits, train_update
from tmt.util.validation import ValidationError

SMALL = {'dim': 8, 'spread': 8, 'swa_heads': 2, 'swa_head_dim': 4}

def make_block(lags: tuple[int, ...], dim: int = 8) -> DilatedCausalSWABlock:
    block = DilatedCausalSWABlock({**SMALL, 'dim': dim, 'dswa_lags': lags}, {'vocab': 257})
    block.create_schema()
    return block

def test_registry_and_schedule_budgets():
    assert BLOCKS['dilated_swa'] is DilatedCausalSWABlock
    assert TAP_BUDGET == 24
    for name, lags in SCHEDULES.items():
        assert validate_lags(lags) == lags, name
        assert len(lags) == TAP_BUDGET == 24, name  # identical per-token attention budget to the dense W=24 block
        assert lags[0] == 0 and all(lag >= 0 for lag in lags), name
        if name != 'dense24': assert lags[-1] >= 96, name  # reach the deep beyond-window distances

    assert SCHEDULES['dense24'] == tuple(range(24))
    assert SCHEDULES['local12_stride8'][:12] == tuple(range(12)) and SCHEDULES['local12_stride8'][12:] == tuple(range(12, 101, 8))

def test_lag_validation_rejects_future_taps_overbudget_and_malformed_schedules():
    for bad in [(0, -1, 3), tuple(range(25)), (0, 2, 2), (3, 2, 0), (1, 2, 3), (), [0, 1]]:
        with pytest.raises(ValidationError):
            validate_lags(bad)
    with pytest.raises(ValidationError):
        make_block(tuple(range(25)))
    with pytest.raises(ValidationError):
        make_block((0, -3))

def test_block_schema_state_shapes_and_registry_param_count():
    lags = SCHEDULES['local8_stride8']
    block = make_block(lags)
    slots = lags[-1] + 2
    assert block.statefields == ('window_x', 'window_filled', 'readout') and block.tracefields == ()
    assert block.window_x.shape == (slots, 8) and block.window_filled.shape == (slots,)
    assert block.num_taps == 24 and block.max_lag == 128

    trainable = {name for name, _ in util.tree_flatten(block.trainable_parameters())}
    assert trainable.isdisjoint(set(block.fields())) and 'rel_bias' in trainable

    count = sum(int(v.size) for _, v in util.tree_flatten(block.trainable_parameters()))
    assert count == estimate_block_params({**SMALL, 'dswa_lags': lags})

    # identical trainable budget to the dense W=24 block at the same width / heads
    dense = CausalSWABlock({**SMALL, 'swa_window': 24}, {'vocab': 257})
    dense_count = sum(int(v.size) for _, v in util.tree_flatten(dense.trainable_parameters()))
    assert count == dense_count == estimate_swa_params('swa', {**SMALL, 'swa_window': 24})

def test_unfilled_taps_contribute_exact_zero_even_with_corrupted_cache():
    block = make_block(SCHEDULES['local12_stride8'])
    vec = mx.array([0.5, -0.25, 0.75, 0.1, -0.6, 0.3, 0.2, -0.4])
    _, _, aux_clean = block({'enc': vec, 'x': vec}, block.probe())
    weights = aux_clean['weights']
    assert mx.all(weights[:, 1:] == 0.0).item() and mx.allclose(weights[:, 0], mx.ones((2,)), atol = 1e-6).item()

    pred_clean, _, _ = block({'enc': vec, 'x': vec}, block.probe())
    block.window_x = mx.full(block.window_x.shape, 1e4)
    block.window_filled = mx.zeros(block.window_filled.shape)
    pred_dirty, _, aux_dirty = block({'enc': vec, 'x': vec}, block.probe())
    assert mx.all(aux_dirty['weights'][:, 1:] == 0.0).item()
    assert float(mx.max(mx.abs(pred_clean - pred_dirty)).item()) == 0.0

@pytest.mark.parametrize('name', ['local12_stride8', 'local8_stride8', 'local17_stride16', 'geometric'])
def test_exact_tap_budget_and_zero_future_leakage_in_the_batched_path(name):
    """Output at `t` may depend on input `j` only via `j = t - lag` (tap) or `j = t - lag - 1` (2-tap key predecessor)."""

    lags = SCHEDULES[name]
    block = make_block(lags)
    mx.random.seed(5)
    seq_len, dim = 150, 8
    x = mx.random.normal((1, seq_len, dim))
    base = batched_forward(block, x)
    mx.eval(base)

    allowed = set(lags) | {lag + 1 for lag in lags}
    for j in (0, 3, 20, 61):
        bumped = mx.array(x)
        bumped[:, j, :] = mx.random.normal((1, dim)) * 3.0  # not a uniform shift: LayerNorm would cancel that
        delta = mx.max(mx.abs(batched_forward(block, bumped) - base), axis = -1)[0]
        mx.eval(delta)
        for t in range(seq_len):
            changed = float(delta[t].item()) > 0.0
            offset = t - j
            if offset < 0: assert not changed, f'{name}: future leakage j={j} t={t}'  # exactly 0.0
            elif offset in allowed: assert changed, f'{name}: tap lag {offset} unexpectedly dead (j={j}, t={t})'
            else: assert not changed, f'{name}: lag {offset} outside the schedule leaked into t={t}'

def test_per_token_attention_weight_support_is_at_most_24_taps():
    block = make_block(SCHEDULES['local8_stride8'])
    block.reset()
    mx.random.seed(2)
    for step in range(140):
        x = mx.random.normal((8,))
        _, state, aux = block({'enc': x, 'x': x}, block.probe())
        block.window_x, block.window_filled = state['window_x'], state['window_filled']
        assert aux['weights'].shape == (2, 24)
        assert int(mx.sum(aux['weights'][0] > 0.0).item()) <= 24
        assert int(mx.sum(aux['weights'][0] > 0.0).item()) <= min(24, sum(1 for lag in block.lags if lag <= step))

@pytest.mark.parametrize('arm', ['tmt0x3+dilated_swa', 'tmt0_multiscalex3+dilated_swa'])
def test_strict_future_token_causality_and_step_vs_batched_parity(arm):
    hp = Hyperparams(dswa_schedule = 'local8_stride8')
    model = build_stack_model(build_arm_configs(hp)[arm], model_seed = 17)

    cutoff = 100
    seq_a = [((7 * i + 3) % 90) + 33 for i in range(140)]
    seq_b = seq_a[:cutoff + 1] + [((tok + 13) % 90) + 33 for tok in seq_a[cutoff + 1:]]
    assert seq_a[cutoff + 1:] != seq_b[cutoff + 1:]

    def rollout(seq: list[int]) -> list[mx.array]:
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    out_a, out_b = rollout(seq_a), rollout(seq_b)
    for t in range(cutoff + 1):
        assert float(mx.max(mx.abs(out_a[t] - out_b[t])).item()) == 0.0, f'{arm} step causality violation at t={t}'

    logits_a = forward_logits(model, mx.array([seq_a], dtype = mx.int32))[0]
    logits_b = forward_logits(model, mx.array([seq_b], dtype = mx.int32))[0]
    mx.eval(logits_a, logits_b)
    assert float(mx.max(mx.abs(logits_a[:cutoff + 1] - logits_b[:cutoff + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(logits_a[cutoff + 1:] - logits_b[cutoff + 1:])).item()) > 0.0

    parity = float(mx.max(mx.abs(logits_a - mx.stack(out_a, axis = 0))).item())
    assert parity <= 1e-5, f'{arm} batched vs step parity {parity}'

def test_reset_snapshot_restore_roundtrip_and_validate_runtime():
    block = make_block(SCHEDULES['local12_stride8'])
    x = mx.arange(8, dtype = mx.float32)
    _, state, _ = block({'enc': x, 'x': x}, block.probe())
    block.validate_runtime(state)

    block.window_x, block.window_filled, block.readout = state['window_x'], state['window_filled'], state['readout']
    snap = block.snapshot()
    block.reset()
    assert float(mx.sum(block.window_filled).item()) == 0.0
    block.restore(snap)
    assert float(mx.sum(block.window_filled).item()) == 1.0

    bad = dict(state)
    bad['window_filled'] = mx.array([1.0] + [0.0] * (state['window_filled'].shape[0] - 1))
    with pytest.raises(ValidationError, match = 'monotonic'):
        block.validate_runtime(bad)

def test_forward_logits_defers_to_wave25_code_without_dilated_blocks():
    from tmt.runtime.i48_benchmark import forward_batched_logits

    hp = Hyperparams()
    model = build_stack_model(build_arm_configs(hp)['tmt0x3+swa'], model_seed = 3)
    ids = mx.array([[40, 41, 42, 43, 44, 45, 46, 47]], dtype = mx.int32)
    assert float(mx.max(mx.abs(forward_logits(model, ids) - forward_batched_logits(model, ids))).item()) == 0.0

def test_training_updates_flow_gradients_into_dilated_attention_and_stay_finite():
    hp = Hyperparams(updates = 4, batch_mult = 2, train_span_max = 40, eval_per_span = 4)
    from tmt.runtime.w26_benchmark import build_seed_datasets

    config = build_arm_configs(hp)['tmt0x3+dilated_swa']
    model = build_stack_model(config, model_seed = 4)
    block = model.blocks[-1]
    assert isinstance(block, DilatedCausalSWABlock)
    before = mx.array(block.rel_bias), mx.array(block.q_proj.weight)

    data = build_seed_datasets(11, hp)
    losses = [train_update(model, batch, grad_clip = 2.0)[0] for batch in data['batches']]
    assert all(l == l and abs(l) < 1e6 for l in losses)
    assert float(mx.max(mx.abs(block.q_proj.weight - before[1])).item()) > 0.0
    assert float(mx.max(mx.abs(block.rel_bias - before[0])).item()) > 0.0

def test_arm_config_wiring_for_dilated_and_dense_arms():
    hp = Hyperparams()
    cfg = arm_config('tmt0x3+dilated_swa', 48, hp, (10, 20, 5e-3))
    assert cfg['block_stack'] == ('tmt0', 'tmt0', 'tmt0', 'dilated_swa') and cfg['dswa_lags'] == SCHEDULES[hp.dswa_schedule]
    assert 'swa_window' not in cfg
    dense = arm_config('tmt0x3+swa', 48, hp, (10, 20, 5e-3))
    assert dense['swa_window'] == 24 and 'dswa_lags' not in dense
