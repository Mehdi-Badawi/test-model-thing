from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_matched_stack_configs, build_stack_model
from tmt.model.model import Model
from tmt.ops import (
    COMPILED_CHUNKED_BACKEND,
    GENERIC_MLX_BACKEND,
    BackendOps,
    CompiledChunkedBackend,
    DeviceInfo,
    UnsupportedOpError,
    dispatch_batched_lm_head,
    dispatch_causal_swa_attention,
    dispatch_trace_scan,
    forward_batched_logits_ops,
    get_backend,
    get_dispatch_stats,
    has_backend,
    list_backends,
    probe_device,
    register_backend,
    reset_dispatch_stats,
    resolve_backend,
    unregister_backend,
)
from tmt.runtime.checkpoint import load, save
from tmt.util.validation import ValidationError

TARGET_ARCHS = ('tmt0', 'gdn', 'tmt0x3+swa')


def _unit(x: mx.array) -> mx.array:
    return x / mx.sqrt(mx.maximum(mx.sum(x * x, axis = -1, keepdims = True), 1e-12))


def test_probe_device_and_builtin_registry():
    info = probe_device()
    assert isinstance(info, DeviceInfo)
    assert info.device_type in ('cpu', 'gpu', 'metal', 'cuda')
    assert info.cpu_count >= 1
    assert isinstance(info.mlx_version, str) and len(info.mlx_version) > 0
    assert isinstance(info.compile_available, bool)

    backends = list_backends()
    assert 'generic_mlx' in backends
    assert 'compiled_chunked' in backends
    assert has_backend('generic_mlx')
    assert has_backend('compiled_chunked')
    assert get_backend() is GENERIC_MLX_BACKEND
    assert get_backend('generic_mlx') is GENERIC_MLX_BACKEND
    assert get_backend('compiled_chunked') is COMPILED_CHUNKED_BACKEND
    assert isinstance(GENERIC_MLX_BACKEND, BackendOps)
    assert isinstance(COMPILED_CHUNKED_BACKEND, BackendOps)


def test_dynamic_plugin_registration_and_fallback():
    class CountingPlugin:
        name = 'counting_plugin'

        def __init__(self) -> None:
            self.calls: list[str] = []

        def supports(self, op_name: str, **meta) -> bool:
            # Decline large batch sizes to exercise graceful shape fallback
            shape = meta.get('shape')
            if shape is not None and len(shape) >= 1 and shape[0] > 2:
                return False
            return True

        def trace_scan(self, inputs, decay, *, init_state = None, mode = 'tmt0', key = None, query = None, beta = None):
            self.calls.append(f'trace_scan:{mode}')
            return GENERIC_MLX_BACKEND.trace_scan(
                inputs, decay, init_state = init_state, mode = mode, key = key, query = query, beta = beta,
            )

        def causal_swa_attention(self, q, k, v, rel_bias, *, window, valid_mask = None):
            self.calls.append('causal_swa_attention:fallback')
            raise UnsupportedOpError('simulated hardware limitation')

        def batched_lm_head(self, x, weight, bias = None):
            self.calls.append('batched_lm_head')
            return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)

    plugin = CountingPlugin()
    register_backend('counting_plugin', plugin)
    try:
        assert has_backend('counting_plugin')
        assert get_backend('counting_plugin') is plugin

        with pytest.raises(ValidationError, match = 'already registered'):
            register_backend('counting_plugin', plugin)
        register_backend('counting_plugin', plugin, overwrite = True)

        # Invalid plugin rejected
        with pytest.raises(ValidationError, match = 'BackendOps'):
            register_backend('invalid_plugin', object())  # type: ignore[arg-type]

        # Unknown backend: graceful fallback when fallback=True, error when fallback=False
        resolved, fell_back, reason = resolve_backend('nonexistent_hw_backend', fallback = True)
        assert resolved is GENERIC_MLX_BACKEND
        assert fell_back is True
        assert reason is not None and 'nonexistent_hw_backend' in reason

        with pytest.raises(ValidationError, match = 'unknown ops backend'):
            get_backend('nonexistent_hw_backend', fallback = False)

        # Built-in backends cannot be unregistered
        with pytest.raises(ValidationError, match = 'built-in'):
            unregister_backend('generic_mlx')

        # Supported batch (B=2) calls plugin; unsupported batch (B=4) falls back cleanly to generic_mlx
        mx.random.seed(7)
        x_small = mx.random.normal((2, 8, 12))
        x_large = mx.random.normal((4, 8, 12))
        decay = mx.sigmoid(mx.random.normal((12,)))

        out_small = dispatch_trace_scan('counting_plugin', x_small, decay, mode = 'tmt0')
        out_large = dispatch_trace_scan('counting_plugin', x_large, decay, mode = 'tmt0')
        ref_large = GENERIC_MLX_BACKEND.trace_scan(x_large, decay, mode = 'tmt0')
        mx.eval(out_small, out_large, ref_large)

        assert plugin.calls == ['trace_scan:tmt0']
        assert float(mx.max(mx.abs(out_large - ref_large)).item()) == 0.0

        # Runtime UnsupportedOpError triggers transparent fallback to generic_mlx
        q = mx.random.normal((2, 2, 6, 4))
        k = mx.random.normal((2, 2, 6, 4))
        v = mx.random.normal((2, 2, 6, 4))
        rb = mx.random.normal((2, 8))
        swa_out = dispatch_causal_swa_attention('counting_plugin', q, k, v, rb, window = 8)
        swa_ref = GENERIC_MLX_BACKEND.causal_swa_attention(q, k, v, rb, window = 8)
        mx.eval(swa_out, swa_ref)
        assert 'causal_swa_attention:fallback' in plugin.calls
        assert float(mx.max(mx.abs(swa_out - swa_ref)).item()) == 0.0
    finally:
        removed = unregister_backend('counting_plugin')
        assert removed is plugin
        assert not has_backend('counting_plugin')


def test_compiled_chunked_graceful_fallback_edge_cases():
    # compile_enabled=False cleanly falls back to generic_mlx
    disabled = CompiledChunkedBackend(compile_enabled = False)
    mx.random.seed(13)
    x = mx.random.normal((2, 10, 16))
    decay = mx.sigmoid(mx.random.normal((16,)))
    y_dis = disabled.trace_scan(x, decay, mode = 'tmt0')
    y_ref = GENERIC_MLX_BACKEND.trace_scan(x, decay, mode = 'tmt0')
    mx.eval(y_dis, y_ref)
    assert disabled.fallback_count == 1
    assert float(mx.max(mx.abs(y_dis - y_ref)).item()) == 0.0

    # Unsupported 1D shape on batched_lm_head and valid_mask on causal_swa_attention fall back cleanly
    backend = CompiledChunkedBackend(tmt0_chunk_size = 8, gdn_chunk_size = 8, swa_chunk_size = 8, lm_chunk_tokens = 16)
    w = mx.random.normal((32, 16))
    b = mx.random.normal((32,))
    x1d = mx.random.normal((16,))
    lm1d = backend.batched_lm_head(x1d, w, bias = b)
    lm1d_ref = GENERIC_MLX_BACKEND.batched_lm_head(x1d, w, bias = b)
    mx.eval(lm1d, lm1d_ref)
    assert backend.fallback_count >= 1
    assert float(mx.max(mx.abs(lm1d - lm1d_ref)).item()) == 0.0

    # Cached single-step valid_mask mode on causal_swa_attention falls back cleanly
    q1 = mx.random.normal((1, 2, 1, 4))
    kw = mx.random.normal((1, 2, 6, 4))
    vw = mx.random.normal((1, 2, 6, 4))
    rb = mx.random.normal((2, 6))
    vm = mx.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    s_out = backend.causal_swa_attention(q1, kw, vw, rb, window = 6, valid_mask = vm)
    s_ref = GENERIC_MLX_BACKEND.causal_swa_attention(q1, kw, vw, rb, window = 6, valid_mask = vm)
    mx.eval(s_out, s_ref)
    assert float(mx.max(mx.abs(s_out - s_ref)).item()) == 0.0

    # Empty sequence T=0 falls back cleanly without crashing
    empty_out = backend.trace_scan(mx.zeros((2, 0, 16)), decay, mode = 'tmt0')
    assert empty_out.shape == (2, 0, 16)


def _assert_dispatch_stats_zero() -> None:
    stats = get_dispatch_stats()
    assert stats['fallback_count'] == 0
    assert stats['by_op'] == {
        'trace_scan': 0,
        'causal_swa_attention': 0,
        'batched_lm_head': 0,
    }
    assert stats['by_reason'] == {
        'supports_false': 0,
        'UnsupportedOpError': 0,
        'NotImplementedError': 0,
    }


def test_dispatch_stats_supported_batched_ops_stay_zero():
    reset_dispatch_stats()
    mx.random.seed(41)
    x = mx.random.normal((2, 8, 12))
    decay = mx.sigmoid(mx.random.normal((12,)))
    q = mx.random.normal((2, 2, 6, 4))
    k = mx.random.normal((2, 2, 6, 4))
    v = mx.random.normal((2, 2, 6, 4))
    rb = mx.random.normal((2, 8))
    weight = mx.random.normal((32, 12))

    y = dispatch_trace_scan('compiled_chunked', x, decay, mode = 'tmt0')
    y_inst = dispatch_trace_scan(COMPILED_CHUNKED_BACKEND, x, decay, mode = 'tmt0')
    y_gen = dispatch_trace_scan('generic_mlx', x, decay, mode = 'tmt0')
    swa = dispatch_causal_swa_attention('compiled_chunked', q, k, v, rb, window = 8)
    lm = dispatch_batched_lm_head('compiled_chunked', x, weight)
    mx.eval(y, y_inst, y_gen, swa, lm)
    _assert_dispatch_stats_zero()
    reset_dispatch_stats()


def test_dispatch_stats_unsupported_routes_and_reset():
    reset_dispatch_stats()

    class PartialBackend:
        name = 'partial_obs'

        def supports(self, op_name: str, **meta) -> bool:
            if op_name == 'trace_scan' and meta.get('mode') == 'gdn':
                return False
            if op_name == 'batched_lm_head':
                return False
            return True

        def trace_scan(self, inputs, decay, *, init_state = None, mode = 'tmt0', key = None, query = None, beta = None):
            raise NotImplementedError('partial backend has no trace_scan kernel')

        def causal_swa_attention(self, q, k, v, rel_bias, *, window, valid_mask = None):
            raise UnsupportedOpError('partial backend has no attention kernel')

        def batched_lm_head(self, x, weight, bias = None):
            raise AssertionError('supports() is false; dispatch must not call batched_lm_head')

    plugin = PartialBackend()
    register_backend('partial_obs', plugin)
    compiled_before = COMPILED_CHUNKED_BACKEND.fallback_count
    try:
        configs = build_matched_stack_configs(base_dim = 24, swa_window = 8, swa_heads = 2, swa_head_dim = 4)
        model = build_stack_model(configs['tmt0'], model_seed = 5)
        model.ops_backend = 'compiled_chunked'
        (hidden, _, _), (logits, stop) = model.step(mx.array(65))
        ref_logits = GENERIC_MLX_BACKEND.batched_lm_head(
            hidden,
            model.decoder.decode.weight,
            bias = getattr(model.decoder.decode, 'bias', None),
        )
        mx.eval(logits, stop, ref_logits)
        assert logits.ndim == 1
        assert float(mx.max(mx.abs(logits - ref_logits)).item()) == 0.0
        assert COMPILED_CHUNKED_BACKEND.fallback_count == compiled_before

        q1 = mx.random.normal((1, 2, 1, 4))
        kw = mx.random.normal((1, 2, 6, 4))
        vw = mx.random.normal((1, 2, 6, 4))
        rb = mx.random.normal((2, 6))
        vm = mx.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        swa = dispatch_causal_swa_attention(
            'compiled_chunked', q1, kw, vw, rb, window = 6, valid_mask = vm,
        )
        swa_ref = GENERIC_MLX_BACKEND.causal_swa_attention(q1, kw, vw, rb, window = 6, valid_mask = vm)
        mx.eval(swa, swa_ref)
        assert float(mx.max(mx.abs(swa - swa_ref)).item()) == 0.0
        assert COMPILED_CHUNKED_BACKEND.fallback_count == compiled_before

        x = mx.random.normal((2, 6, 8))
        decay = mx.sigmoid(mx.random.normal((8,)))
        scan = dispatch_trace_scan('partial_obs', x, decay, mode = 'tmt0')
        scan_ref = GENERIC_MLX_BACKEND.trace_scan(x, decay, mode = 'tmt0')

        v_gdn = mx.random.normal((1, 4, 1, 2))
        q_gdn = _unit(mx.random.normal((1, 4, 1, 2)))
        k_gdn = _unit(mx.random.normal((1, 4, 1, 2)))
        beta = mx.sigmoid(mx.random.normal((1, 4, 1)))
        g_decay = mx.sigmoid(mx.random.normal((1,)))
        gdn = dispatch_trace_scan(
            plugin, v_gdn, g_decay, mode = 'gdn', key = k_gdn, query = q_gdn, beta = beta,
        )
        gdn_ref = GENERIC_MLX_BACKEND.trace_scan(
            v_gdn, g_decay, mode = 'gdn', key = k_gdn, query = q_gdn, beta = beta,
        )

        q = mx.random.normal((2, 2, 6, 4))
        k = mx.random.normal((2, 2, 6, 4))
        v = mx.random.normal((2, 2, 6, 4))
        attn_bias = mx.random.normal((2, 8))
        attn = dispatch_causal_swa_attention(plugin, q, k, v, attn_bias, window = 8)
        attn_ref = GENERIC_MLX_BACKEND.causal_swa_attention(q, k, v, attn_bias, window = 8)

        weight = mx.random.normal((16, 8))
        lm = dispatch_batched_lm_head(plugin, x, weight)
        lm_ref = GENERIC_MLX_BACKEND.batched_lm_head(x, weight)
        mx.eval(scan, scan_ref, gdn, gdn_ref, attn, attn_ref, lm, lm_ref)
        assert float(mx.max(mx.abs(scan - scan_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(gdn - gdn_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(attn - attn_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(lm - lm_ref)).item()) == 0.0

        stats = get_dispatch_stats()
        assert stats['fallback_count'] == 6
        assert stats['by_op'] == {
            'trace_scan': 2,
            'causal_swa_attention': 2,
            'batched_lm_head': 2,
        }
        assert stats['by_reason']['supports_false'] == 4
        assert stats['by_reason']['NotImplementedError'] == 1
        assert stats['by_reason']['UnsupportedOpError'] == 1
    finally:
        unregister_backend('partial_obs')
        reset_dispatch_stats()
        _assert_dispatch_stats_zero()


def test_compiled_cache_lru_eviction_clear_and_reset():
    mx.random.seed(77)
    backend = CompiledChunkedBackend(
        tmt0_chunk_size = 32,
        gdn_chunk_size = 8,
        swa_chunk_size = 2,
        lm_chunk_tokens = 32,
        max_cache_size = 2,
    )
    assert COMPILED_CHUNKED_BACKEND.max_cache_size == 64
    dim = 8
    decay = mx.sigmoid(mx.random.normal((dim,)))

    for n in range(1, 6):
        y = backend.trace_scan(mx.random.normal((2, n, dim)), decay, mode = 'tmt0')
        mx.eval(y)
    assert len(backend._tmt0_kernels) <= backend.max_cache_size

    for n in range(1, 4):
        v = mx.random.normal((1, n, 1, 2))
        q = _unit(mx.random.normal((1, n, 1, 2)))
        k = _unit(mx.random.normal((1, n, 1, 2)))
        beta = mx.sigmoid(mx.random.normal((1, n, 1)))
        g_decay = mx.sigmoid(mx.random.normal((1,)))
        yg = backend.trace_scan(v, g_decay, mode = 'gdn', key = k, query = q, beta = beta)
        mx.eval(yg)
    assert len(backend._gdn_kernels) <= backend.max_cache_size

    for t in range(1, 5):
        q = mx.random.normal((1, 2, t, 4))
        k = mx.random.normal((1, 2, t, 4))
        v = mx.random.normal((1, 2, t, 4))
        rb = mx.random.normal((2, 8))
        ys = backend.causal_swa_attention(q, k, v, rb, window = 8)
        mx.eval(ys)
    assert len(backend._swa_whole_kernels) <= backend.max_cache_size

    for t in (6, 8, 10, 12):
        q = mx.random.normal((1, 1, t, 4))
        k = mx.random.normal((1, 1, t, 4))
        v = mx.random.normal((1, 1, t, 4))
        rb = mx.random.normal((1, 4))
        ys = backend.causal_swa_attention(q, k, v, rb, window = 4)
        mx.eval(ys)
    assert len(backend._swa_chunk_kernels) <= backend.max_cache_size

    x = mx.random.normal((2, 5, dim))
    y = backend.trace_scan(x, decay, mode = 'tmt0')
    y_ref = GENERIC_MLX_BACKEND.trace_scan(x, decay, mode = 'tmt0')
    seq = mx.random.normal((2, 8, dim))
    future = mx.random.normal((2, 3, dim))
    alt = mx.concatenate([seq[:, :5, :], future], axis = 1)
    ya = backend.trace_scan(seq, decay, mode = 'tmt0')
    yb = backend.trace_scan(alt, decay, mode = 'tmt0')
    mx.eval(y, y_ref, ya, yb)
    assert float(mx.max(mx.abs(y - y_ref)).item()) <= 1e-5
    assert float(mx.max(mx.abs(ya[:, :5, :] - yb[:, :5, :])).item()) == 0.0

    backend.trace_scan(mx.zeros((2, 0, dim)), decay, mode = 'tmt0')
    assert backend.fallback_count >= 1
    assert backend.last_fallback_reason is not None
    backend.clear_cache()
    assert len(backend._tmt0_kernels) == 0
    assert len(backend._gdn_kernels) == 0
    assert len(backend._swa_whole_kernels) == 0
    assert len(backend._swa_chunk_kernels) == 0
    assert backend._lm_bias_kernel is None
    assert backend.fallback_count >= 1

    backend.reset_state()
    assert backend.fallback_count == 0
    assert backend.last_fallback_reason is None
    assert len(backend._tmt0_kernels) == 0

    y2 = backend.trace_scan(x, decay, mode = 'tmt0')
    ya2 = backend.trace_scan(seq, decay, mode = 'tmt0')
    yb2 = backend.trace_scan(alt, decay, mode = 'tmt0')
    mx.eval(y2, ya2, yb2)
    assert float(mx.max(mx.abs(y2 - y_ref)).item()) <= 1e-5
    assert float(mx.max(mx.abs(ya2[:, :5, :] - yb2[:, :5, :])).item()) == 0.0

    configs = build_matched_stack_configs(base_dim = 24, swa_window = 8, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs['tmt0'], model_seed = 9)
    tokens_a = mx.array([[65, 66, 67, 68, 69, 70, 71, 72]], dtype = mx.int32)
    tokens_b = mx.array([[65, 66, 67, 68, 90, 91, 92, 93]], dtype = mx.int32)
    backend.reset_state()
    out_a = forward_batched_logits_ops(model, tokens_a, ops_backend = backend)
    out_b = forward_batched_logits_ops(model, tokens_b, ops_backend = backend)
    out_ref = forward_batched_logits_ops(model, tokens_a, ops_backend = 'generic_mlx')
    mx.eval(out_a, out_b, out_ref)
    assert float(mx.max(mx.abs(out_a - out_ref)).item()) <= 1e-5
    assert float(mx.max(mx.abs(out_a[:, :4, :] - out_b[:, :4, :])).item()) == 0.0


@pytest.mark.parametrize('seq_len', [7, 16, 19, 32])
def test_operator_forward_and_backward_parity(seq_len):
    mx.random.seed(101 + seq_len)
    backend = CompiledChunkedBackend(tmt0_chunk_size = 8, gdn_chunk_size = 8, swa_chunk_size = 8, lm_chunk_tokens = 32)
    bsz, dim, heads, rank = 4, 24, 2, 4

    # 1) trace_scan (tmt0) with non-zero init_state
    enc = mx.random.normal((bsz, seq_len, dim)) * 0.25
    decay = mx.sigmoid(mx.random.normal((dim,)))
    init = mx.random.normal((bsz, dim)) * 0.1
    mx.eval(enc, decay, init)

    y_ref = GENERIC_MLX_BACKEND.trace_scan(enc, decay, init_state = init, mode = 'tmt0')
    y_cmp = backend.trace_scan(enc, decay, init_state = init, mode = 'tmt0')
    mx.eval(y_ref, y_cmp)
    assert float(mx.max(mx.abs(y_ref - y_cmp)).item()) <= 1e-5

    def loss_tmt0(be, e, d, s0):
        return mx.mean(be.trace_scan(e, d, init_state = s0, mode = 'tmt0') ** 2)

    l_r, g_r = mx.value_and_grad(lambda e, d, s0: loss_tmt0(GENERIC_MLX_BACKEND, e, d, s0), argnums = (0, 1, 2))(enc, decay, init)
    l_c, g_c = mx.value_and_grad(lambda e, d, s0: loss_tmt0(backend, e, d, s0), argnums = (0, 1, 2))(enc, decay, init)
    mx.eval(l_r, l_c, g_r, g_c)
    assert abs(float(l_r.item()) - float(l_c.item())) <= 1e-5
    for gr, gc in zip(g_r, g_c):
        assert float(mx.max(mx.abs(gr - gc)).item()) <= 1e-5

    # 2) trace_scan (gdn) with non-zero init_state
    q = _unit(mx.random.normal((bsz, seq_len, heads, rank)))
    k = _unit(mx.random.normal((bsz, seq_len, heads, rank)))
    v = mx.random.normal((bsz, seq_len, heads, rank)) * 0.25
    beta = mx.sigmoid(mx.random.normal((bsz, seq_len, heads)))
    g_decay = mx.sigmoid(mx.random.normal((heads,)))
    m0 = mx.random.normal((bsz, heads, rank, rank)) * 0.1
    mx.eval(q, k, v, beta, g_decay, m0)

    yg_ref = GENERIC_MLX_BACKEND.trace_scan(v, g_decay, init_state = m0, mode = 'gdn', key = k, query = q, beta = beta)
    yg_cmp = backend.trace_scan(v, g_decay, init_state = m0, mode = 'gdn', key = k, query = q, beta = beta)
    mx.eval(yg_ref, yg_cmp)
    assert float(mx.max(mx.abs(yg_ref - yg_cmp)).item()) <= 1e-5

    def loss_gdn(be, v_, d_, k_, q_, b_, m_):
        return mx.mean(be.trace_scan(v_, d_, init_state = m_, mode = 'gdn', key = k_, query = q_, beta = b_) ** 2)

    lg_r, gg_r = mx.value_and_grad(lambda *a: loss_gdn(GENERIC_MLX_BACKEND, *a), argnums = (0, 1, 2, 3, 4, 5))(v, g_decay, k, q, beta, m0)
    lg_c, gg_c = mx.value_and_grad(lambda *a: loss_gdn(backend, *a), argnums = (0, 1, 2, 3, 4, 5))(v, g_decay, k, q, beta, m0)
    mx.eval(lg_r, lg_c, gg_r, gg_c)
    assert abs(float(lg_r.item()) - float(lg_c.item())) <= 1e-5
    for gr, gc in zip(gg_r, gg_c):
        assert float(mx.max(mx.abs(gr - gc)).item()) <= 1e-5

    # 3) causal_swa_attention (test both T <= W and T > W chunked path via W=12)
    head_dim = 6
    window = 12
    qs = mx.random.normal((bsz, heads, seq_len, head_dim)) * 0.25
    ks = mx.random.normal((bsz, heads, seq_len, head_dim)) * 0.25
    vs = mx.random.normal((bsz, heads, seq_len, head_dim)) * 0.25
    rb = mx.random.normal((heads, window)) * 0.1
    mx.eval(qs, ks, vs, rb)

    ys_ref = GENERIC_MLX_BACKEND.causal_swa_attention(qs, ks, vs, rb, window = window)
    ys_cmp = backend.causal_swa_attention(qs, ks, vs, rb, window = window)
    mx.eval(ys_ref, ys_cmp)
    assert float(mx.max(mx.abs(ys_ref - ys_cmp)).item()) <= 1e-5

    def loss_swa(be, q_, k_, v_, b_):
        return mx.mean(be.causal_swa_attention(q_, k_, v_, b_, window = window) ** 2)

    ls_r, gs_r = mx.value_and_grad(lambda *a: loss_swa(GENERIC_MLX_BACKEND, *a), argnums = (0, 1, 2, 3))(qs, ks, vs, rb)
    ls_c, gs_c = mx.value_and_grad(lambda *a: loss_swa(backend, *a), argnums = (0, 1, 2, 3))(qs, ks, vs, rb)
    mx.eval(ls_r, ls_c, gs_r, gs_c)
    assert abs(float(ls_r.item()) - float(ls_c.item())) <= 1e-5
    for gr, gc in zip(gs_r, gs_c):
        assert float(mx.max(mx.abs(gr - gc)).item()) <= 1e-5

    # 4) batched_lm_head (both biased and unbiased; B*T > lm_chunk_tokens=32 exercised when seq_len >= 16)
    vocab = 64
    weight = mx.random.normal((vocab, dim)) * 0.1
    bias = mx.random.normal((vocab,)) * 0.05
    mx.eval(weight, bias)

    for use_bias in (True, False):
        b_arg = bias if use_bias else None
        yl_ref = GENERIC_MLX_BACKEND.batched_lm_head(enc, weight, bias = b_arg)
        yl_cmp = backend.batched_lm_head(enc, weight, bias = b_arg)
        mx.eval(yl_ref, yl_cmp)
        assert float(mx.max(mx.abs(yl_ref - yl_cmp)).item()) <= 1e-5

        def loss_lm(be, x_, w_, b_):
            return mx.mean(be.batched_lm_head(x_, w_, bias = b_) ** 2)

        if use_bias:
            ll_r, gl_r = mx.value_and_grad(lambda x_, w_, b_: loss_lm(GENERIC_MLX_BACKEND, x_, w_, b_), argnums = (0, 1, 2))(enc, weight, bias)
            ll_c, gl_c = mx.value_and_grad(lambda x_, w_, b_: loss_lm(backend, x_, w_, b_), argnums = (0, 1, 2))(enc, weight, bias)
        else:
            ll_r, gl_r = mx.value_and_grad(lambda x_, w_: loss_lm(GENERIC_MLX_BACKEND, x_, w_, None), argnums = (0, 1))(enc, weight)
            ll_c, gl_c = mx.value_and_grad(lambda x_, w_: loss_lm(backend, x_, w_, None), argnums = (0, 1))(enc, weight)
        mx.eval(ll_r, ll_c, gl_r, gl_c)
        assert abs(float(ll_r.item()) - float(ll_c.item())) <= 1e-5
        for gr, gc in zip(gl_r, gl_c):
            assert float(mx.max(mx.abs(gr - gc)).item()) <= 1e-5


@pytest.mark.parametrize('arch', TARGET_ARCHS)
@pytest.mark.parametrize(('bsz', 'seq_len'), [(1, 16), (4, 19), (8, 32)])
def test_model_end_to_end_forward_and_backward_parity(arch, bsz, seq_len):
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 16, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs[arch], model_seed = 17)
    params = model.trainable_parameters()

    mx.random.seed(202 + bsz * 10 + seq_len)
    tokens = mx.random.randint(32, 126, shape = (bsz, seq_len), dtype = mx.int32)
    targets = mx.random.randint(32, 126, shape = (bsz, seq_len), dtype = mx.int32)
    mx.eval(tokens, targets)

    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]

    def run(backend):
        def loss_fn(p):
            model.update(p)
            logits = forward_batched_logits_ops(model, tokens, ops_backend = backend)
            nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, targets]
            return mx.mean(nll), logits

        (loss, logits), grads = mx.value_and_grad(loss_fn, argnums = 0)(params)
        model.update(params)
        mx.eval(loss, logits, grads)
        return float(loss.item()), logits, dict(util.tree_flatten(grads))

    loss_dir, lg_dir, g_dir = run(None)
    loss_gen, lg_gen, g_gen = run('generic_mlx')
    loss_cmp, lg_cmp, g_cmp = run('compiled_chunked')

    assert abs(loss_dir - loss_gen) <= 1e-6
    assert float(mx.max(mx.abs(lg_dir - lg_gen)).item()) <= 1e-6
    for k in g_dir:
        assert float(mx.max(mx.abs(g_dir[k] - g_gen[k])).item()) <= 1e-6, (arch, k)

    assert abs(loss_gen - loss_cmp) <= 1e-5
    assert float(mx.max(mx.abs(lg_gen - lg_cmp)).item()) <= 1e-5
    for k in g_gen:
        assert float(mx.max(mx.abs(g_gen[k] - g_cmp[k])).item()) <= 1e-5, (arch, k)


@pytest.mark.parametrize('arch', TARGET_ARCHS)
@pytest.mark.parametrize('backend', [None, 'generic_mlx', 'compiled_chunked'])
def test_strict_future_token_causality_all_backends(arch, backend):
    # Use swa_window=12 and seq_len=36 so both T <= W and T > W chunked SWA paths are exercised
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs[arch], model_seed = 23)

    seq_a = [ord(c) for c in 'ka=1;kb=2;kc=3;kd=4;calm wind;?kb=2!']
    cutoff = 17
    seq_b = seq_a[:cutoff + 1] + [((tok + 19) % 90) + 33 for tok in seq_a[cutoff + 1:]]
    assert len(seq_a) == len(seq_b) == 36
    assert seq_a[:cutoff + 1] == seq_b[:cutoff + 1]
    assert seq_a[cutoff + 1:] != seq_b[cutoff + 1:]

    tok_a = mx.array([seq_a, seq_a], dtype = mx.int32)
    tok_b = mx.array([seq_b, seq_b], dtype = mx.int32)

    out_a = forward_batched_logits_ops(model, tok_a, ops_backend = backend)
    out_b = forward_batched_logits_ops(model, tok_b, ops_backend = backend)
    mx.eval(out_a, out_b)

    prefix_delta = float(mx.max(mx.abs(out_a[:, :cutoff + 1, :] - out_b[:, :cutoff + 1, :])).item())
    future_delta = float(mx.max(mx.abs(out_a[:, cutoff + 1:, :] - out_b[:, cutoff + 1:, :])).item())
    assert prefix_delta == 0.0, f'{arch}/{backend} causality violation: {prefix_delta}'
    assert future_delta > 0.0


@pytest.mark.parametrize('arch', TARGET_ARCHS)
def test_model_opt_in_zero_silent_behavioral_change(arch, tmp_path, model_snapshot):
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4)
    cfg = configs[arch]

    m_default = build_stack_model(cfg, model_seed = 31)
    assert m_default.ops_backend is None

    mx.random.seed(31)
    m_gen = Model(cfg, ops_backend = 'generic_mlx')
    mx.random.seed(31)
    m_cmp = Model(cfg, ops_backend = 'compiled_chunked')

    assert m_default.count() == m_gen.count() == m_cmp.count()

    for tok_in, tok_tgt in ((65, 66), (66, 67), (67, 68)):
        l0, (o0, s0) = m_default.train_step((tok_in, tok_tgt, False))
        l1, (o1, s1) = m_gen.train_step((tok_in, tok_tgt, False))
        l2, (o2, s2) = m_cmp.train_step((tok_in, tok_tgt, False))
        mx.eval(l0, l1, l2, o0, o1, o2, s0, s1, s2)
        assert abs(float(l0.item()) - float(l1.item())) <= 1e-6
        assert abs(float(l0.item()) - float(l2.item())) <= 1e-6
        assert float(mx.max(mx.abs(o0 - o1)).item()) <= 1e-6
        assert float(mx.max(mx.abs(o0 - o2)).item()) <= 1e-6

    # Opt-in config['ops_backend'] and Model.forward_batched parity
    cfg_opt = {**cfg, 'ops_backend': 'compiled_chunked'}
    mx.random.seed(31)
    m_cfg_opt = Model(cfg_opt)
    assert m_cfg_opt.ops_backend == 'compiled_chunked'
    assert m_cfg_opt.count() == m_default.count()
    tok_sample = mx.array([[65, 66, 67, 68, 69, 70, 71, 72]], dtype = mx.int32)
    lg_def = m_default.forward_batched(tok_sample)
    lg_cmp_same = m_default.forward_batched(tok_sample, ops_backend = 'compiled_chunked')
    lg_opt = m_cfg_opt.forward_batched(tok_sample)
    mx.eval(lg_def, lg_cmp_same, lg_opt)
    assert lg_def.shape == lg_opt.shape == (1, 8, 257)
    assert float(mx.max(mx.abs(lg_def - lg_cmp_same)).item()) <= 1e-5

    # Checkpoint round-trip on default model remains untouched
    ckpt = tmp_path / f'{arch}_default.safetensors'
    before = model_snapshot(m_default)
    save(ckpt, m_default, m_default.config, m_default.tokenizer.mergelist())
    loaded, resolved = load(ckpt)
    assert resolved == m_default.config
    assert loaded.ops_backend is None
    assert model_snapshot(loaded) == before


def test_ops_benchmark_seed_guards_and_o_excl_lock(tmp_path):
    from tmt.runtime.ops_benchmark import (
        DEV_SEEDS,
        HELD_OUT_SEEDS,
        OpsBenchmarkConfig,
        acquire_held_out_lock,
        build_ops_training_dataset,
        verify_ops_seed_split,
    )

    assert verify_ops_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_ops_seed_split(HELD_OUT_SEEDS, 'held_out') == HELD_OUT_SEEDS
    assert set(DEV_SEEDS).isdisjoint(set(HELD_OUT_SEEDS))
    assert HELD_OUT_SEEDS == (26901, 26912, 26923, 26934, 26945)

    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_ops_seed_split((11, 26901), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_ops_seed_split((11, 22, 33), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_ops_seed_split((26901, 26912, 26923), 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'):
        verify_ops_seed_split((11, 11, 22), 'dev')

    lock_path = tmp_path / 'held_out.lock'
    out_path = tmp_path / 'held_out.json'
    acquired = acquire_held_out_lock(lock_path, seeds = HELD_OUT_SEEDS, output_path = out_path)
    assert acquired == lock_path
    assert lock_path.exists()

    # Second attempt must fail atomically via O_EXCL
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        acquire_held_out_lock(lock_path, seeds = HELD_OUT_SEEDS, output_path = out_path)

    # Dataset determinism check
    cfg = OpsBenchmarkConfig(train_updates = 6, eval_assoc_count = 8, eval_multihop_count = 8, eval_prose_docs = 2)
    d1 = build_ops_training_dataset(11, cfg)
    d2 = build_ops_training_dataset(11, cfg)
    assert d1 == d2

