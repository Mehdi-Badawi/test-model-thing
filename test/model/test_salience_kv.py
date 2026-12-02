from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.hybrid import CausalSWABlock, build_stack_model
from tmt.model.hybrid import estimate_block_params as estimate_swa_params
from tmt.model.salience_kv import (
    LOCAL_WINDOW,
    MAX_SLOTS,
    MODE_SALIENCE,
    MODE_SLOT,
    MODE_STRIDE,
    MODES,
    SalienceKVSWABlock,
    batched_forward,
    block_options,
    estimate_block_params,
    salience_selection,
    stride_selection,
)
from tmt.util.validation import ValidationError

SMALL = {'dim': 8, 'swa_heads': 2, 'swa_head_dim': 4}
MODE_IDS = tuple(MODES.values())

def make_block(mode: int, *, window: int = 6, slots: int = 4, stride: int = 3, dim: int = 8, seed: int = 3) -> SalienceKVSWABlock:
    block = SalienceKVSWABlock({**SMALL, 'dim': dim, 'kv_mode': mode, 'swa_window': window, 'kv_slots': slots, 'kv_stride': stride}, {'vocab': 257})
    block.create_schema()
    mx.random.seed(seed)
    block.rel_bias = mx.random.normal(block.rel_bias.shape) * 0.5  # zero-initialised biases would hide wiring bugs
    block.mem_bias = mx.random.normal(block.mem_bias.shape) * 0.5
    return block

def rollout(block: SalienceKVSWABlock, x: mx.array) -> tuple[mx.array, list[dict]]:
    """Unroll the step path over `(T, dim)` from a reset state; returns outputs and the per-step weights."""

    block.reset()
    outs, weights = [], []
    for t in range(int(x.shape[0])):
        pred, state, aux = block({'enc': x[t], 'x': x[t]}, block.probe())
        for name, value in state.items(): setattr(block, name, value)
        outs.append(pred)
        weights.append(aux['weights'])
    return mx.stack(outs), weights

def test_registry_budget_and_option_validation():
    assert BLOCKS['salience_kv'] is SalienceKVSWABlock
    assert LOCAL_WINDOW == 24 and MAX_SLOTS == 16 and LOCAL_WINDOW + MAX_SLOTS == 40
    assert set(MODES) == {'salience', 'slot', 'stride'} and len(set(MODES.values())) == 3

    default = block_options({**SMALL, 'kv_mode': MODE_SALIENCE})
    assert default['window'] == 24 and default['slots'] == 16
    with pytest.raises(ValidationError, match = 'bank bound'):
        block_options({**SMALL, 'kv_slots': 17})
    with pytest.raises(ValidationError, match = '40-key budget'):
        block_options({**SMALL, 'swa_window': 25, 'kv_slots': 16})
    with pytest.raises(ValidationError, match = 'unknown kv_mode'):
        block_options({**SMALL, 'kv_mode': 9})

@pytest.mark.parametrize('mode', MODE_IDS)
def test_schema_param_count_and_frozen_state(mode):
    config = {**SMALL, 'kv_mode': mode}
    block = SalienceKVSWABlock(config, {'vocab': 257})
    block.create_schema()
    assert block.statefields == ('window_x', 'window_filled', 'readout', 'step_count', 'bank_k', 'bank_v', 'bank_s', 'bank_pos', 'bank_filled')
    assert block.bank_k.shape == (16, 8) and block.window_x.shape == (25, 8)

    trainable = {name for name, _ in util.tree_flatten(block.trainable_parameters())}
    assert trainable.isdisjoint(set(block.fields())) and 'rel_bias' in trainable and 'mem_bias' in trainable
    count = sum(int(v.size) for _, v in util.tree_flatten(block.trainable_parameters()))
    assert count == estimate_block_params(config)

    dense = CausalSWABlock({**SMALL, 'swa_window': 24}, {'vocab': 257})
    dense_count = sum(int(v.size) for _, v in util.tree_flatten(dense.trainable_parameters()))
    assert dense_count == estimate_swa_params('swa', {**SMALL, 'swa_window': 24})
    assert count > dense_count  # the memory parameters are the only difference to the dense W=24 block

@pytest.mark.parametrize('mode', MODE_IDS)
@pytest.mark.parametrize('window,slots', [(6, 4), (24, 16)])
def test_step_vs_batched_parity(mode, window, slots):
    block = make_block(mode, window = window, slots = slots, stride = 3 if window == 6 else 8)
    seq_len = 40 if window == 6 else 130
    x = mx.random.normal((2, seq_len, 8))
    ref = batched_forward(block, x)
    for b in range(2):
        out, weights = rollout(block, x[b])
        assert float(mx.max(mx.abs(out - ref[b])).item()) <= 1e-5, f'mode {mode} W={window} M={slots}: batched vs step parity'
        assert all(int(mx.sum(w[0] > 0.0).item()) <= window + slots for w in weights)  # <= 40 attended keys per step

@pytest.mark.parametrize('mode', MODE_IDS)
def test_zero_future_leakage_in_batched_and_step_paths_at_frozen_budget(mode):
    block = make_block(mode, window = 24, slots = 16, stride = 8)
    seq_len, cut = 110, 70
    x = mx.random.normal((1, seq_len, 8))
    future = mx.array(x)
    future[:, cut + 1:, :] = mx.random.normal((1, seq_len - cut - 1, 8)) * 3.0  # not a uniform shift: LayerNorm would cancel that

    a, b = batched_forward(block, x), batched_forward(block, future)
    assert float(mx.max(mx.abs(a[:, :cut + 1] - b[:, :cut + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(a[:, cut + 1:] - b[:, cut + 1:])).item()) > 0.0

    step_a, _ = rollout(block, x[0])
    step_b, _ = rollout(block, future[0])
    assert float(mx.max(mx.abs(step_a[:cut + 1] - step_b[:cut + 1])).item()) == 0.0

    # every single position j influences only t >= j: bump one token and read the earlier outputs
    for j in (0, 17, 45):
        bumped = mx.array(x)
        bumped[:, j, :] = mx.random.normal((1, 8)) * 3.0
        delta = mx.max(mx.abs(batched_forward(block, bumped) - a), axis = -1)[0]
        mx.eval(delta)
        assert float(mx.max(delta[:j]).item()) == 0.0 if j else True
        assert float(delta[j].item()) > 0.0

@pytest.mark.parametrize('mode', MODE_IDS)
def test_bank_carries_information_beyond_the_local_window(mode):
    window = 6
    block = make_block(mode, window = window, slots = 8, stride = 2)
    x = mx.random.normal((1, 36, 8))
    base = batched_forward(block, x)
    reached = 0.0
    for j in (0, 2, 4, 6):  # stride mode only stores even absolute positions
        bumped = mx.array(x)
        bumped[:, j, :] = mx.random.normal((1, 8)) * 3.0
        delta = mx.max(mx.abs(batched_forward(block, bumped) - base), axis = -1)[0]
        reached = max(reached, float(mx.max(delta[j + window + 2:]).item()))  # beyond the window and its 2-tap key predecessor
    assert reached > 0.0, f'mode {mode}: no influence beyond the local window'

def test_local_only_reproduces_when_the_bank_is_empty():
    """Before any token has left the window the block is exactly a dense causal SWA over `<= W` taps."""

    block = make_block(MODE_SALIENCE, window = 10, slots = 4)
    x = mx.random.normal((1, 10, 8))
    out, weights = rollout(block, x[0])
    assert all(int(mx.sum(w[:, 10:] > 0.0).item()) == 0 for w in weights)  # no memory weight yet (first offer lands at step W)
    assert float(mx.max(mx.abs(out - batched_forward(block, x)[0])).item()) <= 1e-5

def test_salience_bank_is_the_exact_online_top_m_of_offered_tokens():
    window, slots, seq_len = 5, 4, 40
    block = make_block(MODE_SALIENCE, window = window, slots = slots)
    x = mx.random.normal((1, seq_len, 8))
    normed = block.norm(x)
    prev = mx.concatenate([mx.zeros((1, 1, 8)), normed[:, :-1]], axis = 1)
    score = [float(s) for s in block.salience(normed, prev)[0].tolist()]

    index, valid = salience_selection(block.salience(normed, prev), window, slots)
    mx.eval(index, valid)

    block.reset()
    for t in range(seq_len):
        _, state, _ = block({'enc': x[0, t], 'x': x[0, t]}, block.probe())
        for name, value in state.items(): setattr(block, name, value)

        offered = [j for j in range(seq_len) if j <= t - (window - 1)]  # lag W - 1 is offered at step t
        want = sorted(sorted(offered, key = lambda j: (-score[j], j))[:slots])
        got = sorted(int(p) for p, f in zip(block.bank_pos.tolist(), block.bank_filled.tolist()) if f > 0.5)
        assert got == want, f'step bank at t={t}'

        if t + 1 < seq_len:  # the batched selection used by position t + 1 sees tokens j <= t + 1 - W: the same offered set
            picked = sorted(int(i) for i, ok in zip(index[0, t + 1].tolist(), valid[0, t + 1].tolist()) if ok)
            assert picked == want, f'batched selection at t={t + 1}'
        assert all(j <= t + 1 - window for j in got), 'bank must only hold tokens that left the window'

def test_stride_bank_holds_the_latest_lattice_positions():
    window, slots, stride, seq_len = 6, 4, 3, 50
    block = make_block(MODE_STRIDE, window = window, slots = slots, stride = stride)
    index, valid = stride_selection(seq_len, window, slots, stride)
    mx.eval(index, valid)

    x = mx.random.normal((seq_len, 8))
    block.reset()
    for t in range(seq_len):
        _, state, _ = block({'enc': x[t], 'x': x[t]}, block.probe())
        for name, value in state.items(): setattr(block, name, value)

        want = [j for j in range(0, t - (window - 1) + 1, stride)][-slots:]
        got = [int(p) for p, f in zip(block.bank_pos.tolist(), block.bank_filled.tolist()) if f > 0.5]
        assert got == want, f't={t}'
        if t + 1 < seq_len:
            picked = [int(i) for i, ok in zip(index[t + 1].tolist(), valid[t + 1].tolist()) if ok]
            assert picked == want

@pytest.mark.parametrize('mode', MODE_IDS)
def test_unfilled_bank_slots_contribute_exact_zero_even_with_corrupted_cache(mode):
    block = make_block(mode, window = 4, slots = 3)
    vec = mx.array([0.5, -0.25, 0.75, 0.1, -0.6, 0.3, 0.2, -0.4])
    clean, _, _ = block({'enc': vec, 'x': vec}, block.probe())

    block.bank_k = mx.full(block.bank_k.shape, 1e4)
    block.bank_v = mx.full(block.bank_v.shape, 1e4)
    block.bank_s = mx.zeros(block.bank_s.shape)
    block.bank_filled = mx.zeros(block.bank_filled.shape)
    block.window_x = mx.full(block.window_x.shape, 1e4)
    block.window_filled = mx.zeros(block.window_filled.shape)
    dirty, _, aux = block({'enc': vec, 'x': vec}, block.probe())
    assert mx.all(aux['weights'][:, 1:] == 0.0).item()
    assert float(mx.max(mx.abs(clean - dirty)).item()) == 0.0

@pytest.mark.parametrize('mode', MODE_IDS)
def test_reset_snapshot_restore_roundtrip_and_validate_runtime(mode):
    block = make_block(mode, window = 4, slots = 3, stride = 2)
    x = mx.random.normal((12, 8))
    rollout(block, x)
    snap = block.snapshot()
    block.validate_runtime(snap)
    assert float(snap['step_count'][0].item()) == 12.0

    block.reset()
    assert float(mx.sum(block.window_filled).item()) == 0.0 and float(mx.sum(block.bank_filled).item()) == 0.0
    assert float(block.step_count[0].item()) == 0.0
    block.restore(snap)
    assert float(block.step_count[0].item()) == 12.0

    bad = dict(snap)
    bad['bank_filled'] = mx.full(snap['bank_filled'].shape, 0.5)
    with pytest.raises(ValidationError, match = 'only 0.0 or 1.0'):
        block.validate_runtime(bad)
    bad = dict(snap)
    bad['window_filled'] = mx.array([1.0] + [0.0] * (snap['window_filled'].shape[0] - 1))
    with pytest.raises(ValidationError, match = 'monotonic'):
        block.validate_runtime(bad)

@pytest.mark.parametrize('mode', MODE_IDS)
def test_gradients_reach_the_memory_parameters(mode):
    block = make_block(mode, window = 4, slots = 4, stride = 2)
    x = mx.random.normal((2, 30, 8))

    def loss(params):
        block.update(params)
        return mx.sum(batched_forward(block, x) ** 2)

    grads = mx.grad(loss)(block.trainable_parameters())
    flat = dict(util.tree_flatten(grads))
    names = {MODE_SALIENCE: ('sal_cur.weight', 'sal_prev.weight', 'mem_bias'), MODE_SLOT: ('addr.weight', 'write_gate.weight', 'mem_bias'), MODE_STRIDE: ('mem_bias',)}[mode]
    for name in names:
        assert float(mx.max(mx.abs(flat[name])).item()) > 0.0, f'{name} received no gradient'
    assert all(bool(mx.all(mx.isfinite(g)).item()) for g in flat.values())

@pytest.mark.parametrize('mode', MODE_IDS)
def test_model_level_step_causality_and_batched_parity(mode):
    from tmt.runtime.w29_kv_swa_benchmark import Hyperparams, arm_config, forward_logits

    hp = Hyperparams(kv_variant = {v: k for k, v in MODES.items()}[mode])
    config = arm_config('tmt0x3+swa+salience_kv', 32, hp, (10, 20, 5e-3))
    model = build_stack_model(config, model_seed = 17)
    assert isinstance(model.blocks[-1], SalienceKVSWABlock)

    cutoff = 100
    seq_a = [((7 * i + 3) % 90) + 33 for i in range(140)]
    seq_b = seq_a[:cutoff + 1] + [((tok + 13) % 90) + 33 for tok in seq_a[cutoff + 1:]]

    def run(seq: list[int]) -> list[mx.array]:
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    out_a, out_b = run(seq_a), run(seq_b)
    for t in range(cutoff + 1):
        assert float(mx.max(mx.abs(out_a[t] - out_b[t])).item()) == 0.0, f'step causality violation at t={t}'

    logits_a = forward_logits(model, mx.array([seq_a], dtype = mx.int32))[0]
    logits_b = forward_logits(model, mx.array([seq_b], dtype = mx.int32))[0]
    mx.eval(logits_a, logits_b)
    assert float(mx.max(mx.abs(logits_a[:cutoff + 1] - logits_b[:cutoff + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(logits_a[cutoff + 1:] - logits_b[cutoff + 1:])).item()) > 0.0
    parity = float(mx.max(mx.abs(logits_a - mx.stack(out_a, axis = 0))).item())
    assert parity <= 1e-4, f'model-level batched vs step parity {parity}'
