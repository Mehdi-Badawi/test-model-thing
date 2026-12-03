from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import MODES, SalienceKVSWABlock, batched_forward
from tmt.ops import CompiledChunkedBackend, get_dispatch_stats, reset_dispatch_stats
from tmt.ops.protocol import UnsupportedOpError, probe_device


def make_blocks(mode, *, window=6, slots=4, backend=None):
    config = {'dim': 8, 'swa_heads': 2, 'swa_head_dim': 4, 'swa_window': window,
              'kv_slots': slots, 'kv_stride': 3, 'kv_mode': mode}
    mx.random.seed(22)
    ref = SalienceKVSWABlock(config, {'vocab': 257})
    ref.rel_bias = mx.random.normal(ref.rel_bias.shape) * 0.5
    ref.mem_bias = mx.random.normal(ref.mem_bias.shape) * 0.5
    fixed = SalienceKVSWABlock({**config, 'kv_fixed_buffer': True}, {'vocab': 257})
    fixed.update(ref.trainable_parameters())
    fixed._ops_backend = backend
    return ref, fixed


def rollout(block, x, *, reuse_projections=False):
    block.reset()
    state = block.fields_for_step()
    projected = ()
    pred = []
    for t in range(x.shape[1]):
        token = x[:, t]
        if block.fixed_backend is not None:
            if t == 0:
                state = {name: mx.broadcast_to(val, (x.shape[0], *val.shape)) for name, val in state.items()}
            if reuse_projections:
                (value, state, _), projected = block._fixed_transition(
                    token, mx.zeros_like(token), state, block._step_params(), projected,
                )
            else:
                value, state, _ = block.fixed_step(token, mx.zeros_like(token), state)
        else:
            value, state, _ = block({'x': token[0]}, block.probe())
            for name, val in state.items():
                setattr(block, name, val)
            value = value[None]
        pred.append(value)
    return mx.stack(pred, axis=1)


def max_delta(a, b):
    return mx.max(mx.abs(a - b)).item()


@pytest.mark.parametrize('mode', MODES.values(), ids=tuple(MODES))
@pytest.mark.parametrize('window,slots', [(1, 1), (6, 4), (24, 16)])
def test_backends_forward_step_and_future_causality(mode, window, slots):
    ref, fixed = make_blocks(mode, window=window, slots=slots)
    x = mx.random.normal((2, 76, 8))
    cut = 43
    future = mx.concatenate((x[:, :cut], mx.random.normal(x[:, cut:].shape)), axis=1)
    expected = batched_forward(ref, x)
    assert max_delta(expected[:, :cut], batched_forward(ref, future)[:, :cut]) == 0.0
    ref_step = mx.concatenate([rollout(ref, x[i:i + 1]) for i in range(2)])
    for i in range(2):
        assert max_delta(ref_step[i:i + 1, :cut], rollout(ref, future[i:i + 1])[:, :cut]) == 0.0
    assert max_delta(ref_step, expected) <= 1e-5
    reset_dispatch_stats()
    for backend in ('generic_mlx', CompiledChunkedBackend()):
        fixed._ops_backend = backend
        forward = batched_forward(fixed, x)
        step = rollout(fixed, x)
        assert max_delta(expected, forward) <= 1e-5
        assert max_delta(ref_step, step) <= 1e-5
        assert max_delta(forward, step) <= 1e-5
        assert max_delta(forward[:, :cut], batched_forward(fixed, future)[:, :cut]) == 0.0
        assert max_delta(step[:, :cut], rollout(fixed, future)[:, :cut]) == 0.0
        if window == 6:
            projected = rollout(fixed, x, reuse_projections=True)
            assert max_delta(ref_step, projected) <= 1e-5
            assert max_delta(projected[:, :cut], rollout(fixed, future, reuse_projections=True)[:, :cut]) == 0.0
    if probe_device().compile_available:
        assert get_dispatch_stats()['fallback_count'] == 0


@pytest.mark.parametrize('mode', [MODES['salience'], MODES['stride']])
def test_gradients_through_unrolled_step_and_forward(mode):
    ref, fixed = make_blocks(mode)
    x = mx.random.normal((1, 25, 8))
    target = mx.random.normal(x.shape)

    def grads(block, fn):
        def objective(params, inputs):
            block.update(params)
            return mx.mean(fn(block, inputs) * target)

        params = block.trainable_parameters()
        try:
            return dict(tree_flatten(mx.grad(objective, argnums=(0, 1))(params, x)))
        finally:
            block.update(params)
            block.reset()

    expected = grads(ref, batched_forward)
    for block, backend in ((ref, None), (fixed, 'generic_mlx'), (fixed, CompiledChunkedBackend())):
        block._ops_backend = backend
        for fn in (batched_forward, rollout):
            actual = grads(block, fn)
            assert actual.keys() == expected.keys()
            for name, val in actual.items():
                assert max_delta(val, expected[name]) <= 1e-5, name


def test_single_lane_model_entry_points_and_legacy_snapshot():
    config = {'dim': 8, 'layers': 1, 'spread': 4, 'block': 'salience_kv', 'loss': 'ceonly',
              'temp': 0.75, 'lr': (1, 2, 0.001), 'swa_window': 6, 'kv_slots': 4}
    ref = build_stack_model(config, model_seed=11)
    compiled = build_stack_model({**config, 'ops_backend': 'compiled_chunked'}, model_seed=11)
    assert compiled.blocks[0].fixed_backend == 'compiled_chunked'
    compiled.ops_backend = 'generic_mlx'
    assert compiled.blocks[0].fixed_backend is None
    compiled.ops_backend = 'compiled_chunked'
    tokens = mx.arange(24)[None]
    batch = compiled.forward_batched(tokens)
    assert max_delta(batch, ref.forward_batched(tokens)) <= 1e-5
    for token in tokens[0, :9]:
        ref.step(token, frozen=True)
    compiled.restore(ref.snapshot())
    for t, token in enumerate(tokens[0, 9:], start=9):
        logits, _ = compiled.step(token, frozen=True)[1]
        assert max_delta(logits, batch[0, t]) <= 1e-5
    compiled.restore(ref.snapshot())
    logits, _ = compiled.step(tokens[0, 9], frozen=True)[1]
    assert max_delta(logits, batch[0, 9]) <= 1e-5

    weight = compiled.blocks[0].k_proj.weight * 0.5
    compiled.blocks[0].k_proj.weight = weight
    ref.step(tokens[0, 9], frozen=True)
    ref.blocks[0].k_proj.weight = weight
    logits, _ = compiled.step(tokens[0, 10], frozen=True)[1]
    expected, _ = ref.step(tokens[0, 10], frozen=True)[1]
    assert max_delta(logits, expected) <= 1e-5


def test_salience_lru_and_dispatch_fallback():
    backend = CompiledChunkedBackend(max_cache_size=2)
    _, block = make_blocks(MODES['salience'], backend=backend)
    x = mx.zeros((1, 9, 8))
    if probe_device().compile_available:
        batched_forward(block, x[:, :7])
        batched_forward(block, x[:, :8])
        original = tuple(backend._salience_kernels)
        batched_forward(block, x[:, :7])
        block({'x': x[0, 0]}, block.probe())
        assert len(backend._salience_kernels) == 2
        assert tuple(backend._salience_kernels)[0] == original[0]
        assert original[1] not in backend._salience_kernels
        backend.clear_cache()
        assert len(backend._salience_kernels) == 0

    class DecliningBackend(CompiledChunkedBackend):
        def supports(self, name, **meta):
            return name == 'salience_kv_attention'

        def salience_kv_attention(self, *args):
            raise UnsupportedOpError('test fallback')

    expected = batched_forward(block, x, backend='generic_mlx')
    reset_dispatch_stats()
    block._ops_backend = DecliningBackend()
    block({'x': x[0, 0]}, block.probe())
    assert max_delta(expected, batched_forward(block, x)) == 0.0
    stats = get_dispatch_stats()
    assert stats['fallback_count'] == 2
    assert stats['by_op']['salience_kv_step'] == stats['by_op']['salience_kv_attention'] == 1
    assert stats['by_reason']['supports_false'] == stats['by_reason']['UnsupportedOpError'] == 1
    reset_dispatch_stats()
    assert get_dispatch_stats()['fallback_count'] == 0
