from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.salience_kv import MODE_SALIENCE, SalienceKVSWABlock
from tmt.model.salience_kv import batched_forward as w29_forward
from tmt.model.salience_kv import estimate_block_params as w29_estimate
from tmt.model.salience_kv_v2 import (
    OverwriteKVSWABlock,
    batched_forward,
    estimate_block_params,
    overwrite_selection,
    ow_threshold,
    unit,
)
from tmt.util.validation import ValidationError

SMALL = {'dim': 8, 'swa_heads': 2, 'swa_head_dim': 4}

def make_block(*, window: int = 6, slots: int = 4, milli: int = 800, seed: int = 3) -> OverwriteKVSWABlock:
    block = OverwriteKVSWABlock({**SMALL, 'swa_window': window, 'kv_slots': slots, 'kv_ow_milli': milli}, {'vocab': 257})
    block.create_schema()
    mx.random.seed(seed)
    block.rel_bias = mx.random.normal(block.rel_bias.shape) * 0.5
    block.mem_bias = mx.random.normal(block.mem_bias.shape) * 0.5
    return block

def rollout(block: OverwriteKVSWABlock, x: mx.array) -> tuple[mx.array, list[mx.array]]:
    block.reset()
    outs, weights = [], []
    for t in range(int(x.shape[0])):
        pred, state, aux = block({'enc': x[t], 'x': x[t]}, block.probe())
        for name, value in state.items(): setattr(block, name, value)
        outs.append(pred)
        weights.append(aux['weights'])
    return mx.stack(outs), weights

def test_registry_options_and_zero_extra_parameters():
    assert BLOCKS['salience_kv_ow'] is OverwriteKVSWABlock
    assert ow_threshold({**SMALL}) == 0.95 and ow_threshold({**SMALL, 'kv_ow_milli': 650}) == 0.65
    with pytest.raises(ValidationError, match = 'below 1000'):
        ow_threshold({**SMALL, 'kv_ow_milli': 1000})
    with pytest.raises(ValidationError):
        ow_threshold({**SMALL, 'kv_ow_milli': 0})

    config = {**SMALL, 'kv_ow_milli': 700}
    block = OverwriteKVSWABlock(config, {'vocab': 257})
    block.create_schema()
    assert block.statefields[-1] == 'bank_a' and block.bank_a.shape == (16, 8) and block.window == 24 and block.slots == 16

    trainable = {name for name, _ in util.tree_flatten(block.trainable_parameters())}
    assert trainable.isdisjoint(set(block.fields()))
    count = sum(int(v.size) for _, v in util.tree_flatten(block.trainable_parameters()))
    assert count == estimate_block_params(config) == w29_estimate({**SMALL, 'kv_mode': MODE_SALIENCE})  # exact parameter match with salience_kv

    plain = SalienceKVSWABlock({**SMALL, 'kv_mode': MODE_SALIENCE}, {'vocab': 257})
    assert sum(int(v.size) for _, v in util.tree_flatten(plain.trainable_parameters())) == count

@pytest.mark.parametrize('window,slots,seq_len', [(6, 4, 45), (24, 16, 130)])
@pytest.mark.parametrize('milli', [300, 800])
def test_step_vs_batched_parity(window, slots, seq_len, milli):
    block = make_block(window = window, slots = slots, milli = milli)
    x = mx.random.normal((2, seq_len, 8))
    ref = batched_forward(block, x)
    for b in range(2):
        out, weights = rollout(block, x[b])
        assert float(mx.max(mx.abs(out - ref[b])).item()) <= 1e-5, f'W={window} M={slots} tau={milli}'
        assert all(int(mx.sum(w[0] > 0.0).item()) <= window + slots for w in weights)

def test_threshold_one_below_unit_never_overwrites_so_the_block_is_exactly_salience():
    """With an unreachable threshold the extra rule is dead code: outputs equal the Wave 29 salience block with the same weights."""

    ow = make_block(window = 6, slots = 4, milli = 999)
    plain = SalienceKVSWABlock({**SMALL, 'swa_window': 6, 'kv_slots': 4, 'kv_mode': MODE_SALIENCE}, {'vocab': 257})
    plain.update(ow.trainable_parameters(), strict = False)
    x = mx.random.normal((2, 50, 8)) * 0.1 + 1.0  # near-identical rows would overwrite at a low threshold
    assert float(mx.max(mx.abs(batched_forward(ow, x) - w29_forward(plain, x))).item()) <= 1e-6

def test_overwrite_replaces_the_slot_in_place_with_the_newer_token():
    window, slots, seq_len = 3, 4, 14
    score = mx.array([[1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]])  # older = more salient: a plain bank never admits 6
    # tokens 2 and 6 share an address, 4 and 9 share another, all others are mutually orthogonal one-hots
    eye = mx.eye(16)
    addr = mx.stack([eye[i] for i in range(seq_len)])[None]
    addr = mx.where((mx.arange(seq_len)[None, :, None] == 6), eye[2][None, None, :], addr)
    addr = mx.where((mx.arange(seq_len)[None, :, None] == 9), eye[4][None, None, :], addr)

    index, valid, over = overwrite_selection(score, addr, window, slots, 0.5)
    mx.eval(index, valid, over)
    bank = lambda t: sorted(int(i) for i, ok in zip(index[0, t].tolist(), valid[0, t].tolist()) if ok)

    assert bank(window) == [0]  # token 0 offered at step `window`
    assert bank(window + 3) == [0, 1, 2, 3]  # full: 0..3
    assert bank(window + 5) == [0, 1, 2, 3]  # 4 and 5 are less salient than every slot: not admitted
    # token 6 shares token 2's address: it replaces slot 2 in place although it is less salient; 9 matches nothing (4 was never admitted)
    assert bank(window + 6) == [0, 1, 3, 6] and bank(seq_len - 1) == [0, 1, 3, 6] and bank(window + 9) == [0, 1, 3, 6]
    assert float(over[0, window + 6].item()) == 1.0 and float(mx.sum(over).item()) == 1.0

    # an unreachable threshold reproduces the plain top-M selection
    from tmt.model.salience_kv import salience_selection

    idx2, val2, none = overwrite_selection(score, addr, window, slots, 1.5)
    ref_idx, ref_val = salience_selection(score, window, slots)
    for t in range(seq_len):
        got = sorted(int(i) for i, ok in zip(idx2[0, t].tolist(), val2[0, t].tolist()) if ok)
        want = sorted(int(i) for i, ok in zip(ref_idx[0, t].tolist(), ref_val[0, t].tolist()) if ok)
        assert got == want, t
    assert float(mx.sum(none).item()) == 0.0

def test_step_bank_matches_the_batched_selection_exactly():
    window, slots, seq_len = 5, 4, 60
    block = make_block(window = window, slots = slots, milli = 450)
    x = mx.random.normal((1, seq_len, 8))
    normed = block.norm(x)
    prev = mx.concatenate([mx.zeros((1, 1, 8)), normed[:, :-1]], axis = 1)
    index, valid, over = overwrite_selection(block.salience(normed, prev), block.address(prev), window, slots, block.threshold)
    mx.eval(index, valid, over)
    assert float(mx.sum(over).item()) > 0.0  # the test would be vacuous without any overwrite

    block.reset()
    for t in range(seq_len):
        _, state, _ = block({'enc': x[0, t], 'x': x[0, t]}, block.probe())
        for name, value in state.items(): setattr(block, name, value)
        if t + 1 < seq_len:
            got = sorted(int(p) for p, f in zip(block.bank_pos.tolist(), block.bank_filled.tolist()) if f > 0.5)
            want = sorted(int(i) for i, ok in zip(index[0, t + 1].tolist(), valid[0, t + 1].tolist()) if ok)
            assert got == want, f'step vs batched bank at t={t}'
            assert all(j <= t + 1 - window for j in got)

def test_zero_future_leakage_in_batched_and_step_paths_at_frozen_budget():
    block = make_block(window = 24, slots = 16, milli = 600)
    seq_len, cut = 110, 70
    x = mx.random.normal((1, seq_len, 8))
    future = mx.array(x)
    future[:, cut + 1:, :] = mx.random.normal((1, seq_len - cut - 1, 8)) * 3.0

    a, b = batched_forward(block, x), batched_forward(block, future)
    assert float(mx.max(mx.abs(a[:, :cut + 1] - b[:, :cut + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(a[:, cut + 1:] - b[:, cut + 1:])).item()) > 0.0

    step_a, _ = rollout(block, x[0])
    step_b, _ = rollout(block, future[0])
    assert float(mx.max(mx.abs(step_a[:cut + 1] - step_b[:cut + 1])).item()) == 0.0

    for j in (0, 17, 45):
        bumped = mx.array(x)
        bumped[:, j, :] = mx.random.normal((1, 8)) * 3.0
        delta = mx.max(mx.abs(batched_forward(block, bumped) - a), axis = -1)[0]
        mx.eval(delta)
        if j: assert float(mx.max(delta[:j]).item()) == 0.0
        assert float(delta[j].item()) > 0.0

def test_unfilled_bank_slots_contribute_exact_zero_even_with_corrupted_cache():
    block = make_block(window = 4, slots = 3)
    vec = mx.array([0.5, -0.25, 0.75, 0.1, -0.6, 0.3, 0.2, -0.4])
    clean, _, _ = block({'enc': vec, 'x': vec}, block.probe())

    for name in ('bank_k', 'bank_v', 'bank_a'): setattr(block, name, mx.full(getattr(block, name).shape, 1e4))
    block.bank_s = mx.zeros(block.bank_s.shape)
    block.bank_filled = mx.zeros(block.bank_filled.shape)
    block.window_x = mx.full(block.window_x.shape, 1e4)
    block.window_filled = mx.zeros(block.window_filled.shape)
    dirty, _, aux = block({'enc': vec, 'x': vec}, block.probe())
    assert mx.all(aux['weights'][:, 1:] == 0.0).item()
    assert float(mx.max(mx.abs(clean - dirty)).item()) == 0.0

def test_reset_snapshot_restore_roundtrip_and_validate_runtime():
    block = make_block(window = 4, slots = 3)
    rollout(block, mx.random.normal((12, 8)))
    snap = block.snapshot()
    assert 'bank_a' in snap
    block.validate_runtime(snap)
    block.reset()
    assert float(mx.sum(block.bank_filled).item()) == 0.0 and float(mx.sum(mx.abs(block.bank_a)).item()) == 0.0
    block.restore(snap)
    assert float(block.step_count[0].item()) == 12.0

def test_gradients_reach_the_memory_parameters_and_stay_finite():
    block = make_block(window = 4, slots = 4, milli = 500)
    x = mx.random.normal((2, 30, 8))

    def loss(params):
        block.update(params)
        return mx.sum(batched_forward(block, x) ** 2)

    flat = dict(util.tree_flatten(mx.grad(loss)(block.trainable_parameters())))
    for name in ('sal_cur.weight', 'sal_prev.weight', 'mem_bias', 'k_prev_proj.weight', 'v_proj.weight'):
        assert float(mx.max(mx.abs(flat[name])).item()) > 0.0, f'{name} received no gradient'
    assert all(bool(mx.all(mx.isfinite(g)).item()) for g in flat.values())

def test_unit_normalisation():
    v = unit(mx.array([[3.0, 4.0], [0.0, 0.0]]))
    assert abs(float(v[0, 0].item()) - 0.6) < 1e-6 and float(mx.sum(mx.abs(v[1])).item()) == 0.0
