from __future__ import annotations

import math
from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Literal

import mlx.core as mx

import tmt.util.validation as validation
from tmt.ops.generic import GENERIC_MLX_BACKEND
from tmt.ops.protocol import UnsupportedOpError, probe_device
from tmt.ops.salience import SalienceStep, salience_attention, salience_step

_FLOAT_DTYPES = (mx.float32, mx.float16, mx.bfloat16)


class CompiledChunkedBackend:
    """MLX-compiled chunked/fused operator backend with graceful reference fallback.

    Compiled kernels are cached in bounded LRU maps (`max_cache_size`, default 64)
    so varying shapes cannot grow the cache without limit.
    """

    name: str = 'compiled_chunked'

    def __init__(
        self,
        *,
        tmt0_chunk_size: int = 8,
        gdn_chunk_size: int = 16,
        swa_chunk_size: int = 16,
        lm_chunk_tokens: int = 2048,
        compile_enabled: bool = True,
        max_cache_size: int = 64,
    ) -> None:
        validation.positive(tmt0_chunk_size, 'tmt0_chunk_size')
        validation.positive(gdn_chunk_size, 'gdn_chunk_size')
        validation.positive(swa_chunk_size, 'swa_chunk_size')
        validation.positive(lm_chunk_tokens, 'lm_chunk_tokens')
        validation.positive(max_cache_size, 'max_cache_size')

        self.tmt0_chunk_size = int(tmt0_chunk_size)
        self.gdn_chunk_size = int(gdn_chunk_size)
        self.swa_chunk_size = int(swa_chunk_size)
        self.lm_chunk_tokens = int(lm_chunk_tokens)
        self.compile_enabled = bool(compile_enabled)
        self.max_cache_size = int(max_cache_size)
        self._compile_available = probe_device().compile_available

        self._tmt0_kernels: OrderedDict[tuple[int, Any], Callable[..., Any]] = OrderedDict()
        self._gdn_kernels: OrderedDict[int, Callable[..., Any]] = OrderedDict()
        self._swa_whole_kernels: OrderedDict[tuple[int, int, int], Callable[..., Any]] = OrderedDict()
        self._swa_chunk_kernels: OrderedDict[tuple[int, int, int, int, int], Callable[..., Any]] = OrderedDict()
        self._salience_kernels: OrderedDict[tuple, Callable[..., Any]] = OrderedDict()
        self._lm_bias_kernel: Callable[..., Any] | None = None
        self._lm_nobias_kernel: Callable[..., Any] | None = None

        self.fallback_count: int = 0
        self.last_fallback_reason: str | None = None

    def _can_compile(self) -> bool:
        return self.compile_enabled and self._compile_available

    def _record_fallback(self, reason: str) -> None:
        self.fallback_count += 1
        self.last_fallback_reason = reason

    def _cache_lookup(self, cache: OrderedDict[Any, Any], key: Any) -> Any | None:
        fn = cache.get(key)
        if fn is not None:
            cache.move_to_end(key)
        return fn

    def _cache_store(self, cache: OrderedDict[Any, Any], key: Any, fn: Any) -> Any:
        cache[key] = fn
        cache.move_to_end(key)
        while len(cache) > self.max_cache_size:
            cache.popitem(last = False)
        return fn

    def clear_cache(self) -> None:
        """Drop every compiled kernel. Fallback counters are left unchanged."""

        self._tmt0_kernels.clear()
        self._gdn_kernels.clear()
        self._swa_whole_kernels.clear()
        self._swa_chunk_kernels.clear()
        self._salience_kernels.clear()
        self._lm_bias_kernel = None
        self._lm_nobias_kernel = None

    def reset_state(self) -> None:
        """Drop compiled kernels and zero fallback counters."""

        self.clear_cache()
        self.fallback_count = 0
        self.last_fallback_reason = None

    def supports(self, op_name: str, **meta: Any) -> bool:
        if not self._can_compile():
            return False

        dtype = meta.get('dtype')
        if dtype is not None and dtype not in _FLOAT_DTYPES:
            return False

        if op_name in ('salience_kv_step', 'salience_kv_attention'):
            return True

        if op_name == 'trace_scan':
            mode = meta.get('mode', 'tmt0')
            shape = meta.get('shape')
            if mode == 'tmt0':
                if shape is not None:
                    return len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] > 0
                return True
            if mode == 'gdn':
                if shape is not None:
                    return len(shape) == 4 and shape[0] > 0 and shape[1] > 0 and shape[2] > 0 and shape[3] > 0
                return True
            return False

        if op_name == 'causal_swa_attention':
            if meta.get('has_valid_mask', False):
                return False
            shape = meta.get('shape')
            if shape is not None:
                return len(shape) == 4 and shape[0] > 0 and shape[1] > 0 and shape[2] > 0 and shape[3] > 0
            return True

        if op_name == 'batched_lm_head':
            shape = meta.get('shape')
            if shape is not None:
                return len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] > 0
            return True

        return False

    # --- Compiled kernel builders ---

    def salience_kv_step(
        self, spec: SalienceStep, x: mx.array, probe: mx.array, state: tuple, params: tuple, projected: tuple | None,
    ) -> tuple:
        key = ('step', spec, x.shape, x.dtype, None if projected is None else bool(projected))
        fn = self._cache_lookup(self._salience_kernels, key)
        if fn is None:
            fn = self._cache_store(self._salience_kernels, key, mx.compile(partial(salience_step, spec)))
        return fn(x, probe, state, params, projected)

    def salience_kv_attention(self, q: mx.array, *args: mx.array) -> mx.array:
        key = ('attention', tuple((a.shape, a.dtype) for a in (q, *args)))
        fn = self._cache_lookup(self._salience_kernels, key)
        if fn is None:
            def attention(query, *operands):
                return salience_attention(query, *operands)

            fn = self._cache_store(self._salience_kernels, key, mx.compile(attention))
        return fn(q, *args)

    def _get_tmt0_kernel(self, chunk_len: int, dtype: Any) -> Callable[..., Any]:
        key = (chunk_len, dtype)
        fn = self._cache_lookup(self._tmt0_kernels, key)
        if fn is None:
            idx = mx.arange(chunk_len, dtype = mx.int32)
            dist = idx[:, None] - idx[None, :]
            mask = dist >= 0
            nonneg = mx.maximum(dist, 0).astype(dtype)
            pows = mx.arange(1, chunk_len + 1, dtype = dtype)[:, None]
            zero = mx.array(0.0, dtype = dtype)

            def chunk_fn(chunk: mx.array, decay: mx.array, carry: mx.array) -> tuple[mx.array, mx.array]:
                log_d = mx.log(mx.maximum(decay, 1e-12))
                kernel = mx.where(mask[:, :, None], mx.exp(nonneg[:, :, None] * log_d[None, None, :]), zero)
                local = mx.transpose(
                    mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(chunk, (2, 1, 0))),
                    (2, 1, 0),
                )
                carry_decay = mx.exp(pows * log_d[None, :])
                out = local + carry[:, None, :] * carry_decay[None, :, :]
                return out, out[:, -1, :]

            fn = self._cache_store(self._tmt0_kernels, key, mx.compile(chunk_fn))
        return fn

    def _get_gdn_kernel(self, chunk_len: int) -> Callable[..., Any]:
        fn = self._cache_lookup(self._gdn_kernels, chunk_len)
        if fn is None:
            def chunk_fn(
                q: mx.array,
                k: mx.array,
                v: mx.array,
                beta: mx.array,
                decay: mx.array,
                memory: mx.array,
            ) -> tuple[mx.array, mx.array]:
                bsz, _, heads, rank = q.shape
                d_scale = decay[None, :, None, None]
                d_vec = decay[None, :, None]
                reads = []
                for t in range(chunk_len):
                    kt = k[:, t]
                    vt = v[:, t]
                    qt = q[:, t]
                    bt = beta[:, t, :, None]
                    mk = mx.sum(memory * kt[:, :, None, :], axis = -1)
                    update_v = bt * (vt - d_vec * mk)
                    memory = d_scale * memory + update_v[:, :, :, None] * kt[:, :, None, :]
                    read = mx.sum(memory * qt[:, :, None, :], axis = -1).reshape((bsz, heads * rank))
                    reads.append(read)
                return mx.stack(reads, axis = 1), memory

            fn = self._cache_store(self._gdn_kernels, chunk_len, mx.compile(chunk_fn))
        return fn

    def _get_swa_whole_kernel(self, seq_len: int, window: int, head_dim: int) -> Callable[..., Any]:
        key = (seq_len, window, head_dim)
        fn = self._cache_lookup(self._swa_whole_kernels, key)
        if fn is None:
            idx = mx.arange(seq_len, dtype = mx.int32)
            dist = idx[:, None] - idx[None, :]
            valid = (dist >= 0) & (dist < window)
            slot_idx = mx.clip((window - 1) - dist, 0, window - 1)
            scale = 1.0 / math.sqrt(float(head_dim))

            def whole_fn(q: mx.array, k: mx.array, v: mx.array, rel_bias: mx.array) -> mx.array:
                bsz, heads, _, _ = q.shape
                scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * scale
                scores = scores + rel_bias[:, slot_idx][None, :, :, :]
                masked = mx.where(valid[None, None, :, :], scores, mx.array(-1e9, dtype = scores.dtype))
                weights = mx.softmax(masked, axis = -1) * valid.astype(scores.dtype)[None, None, :, :]
                weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)
                return mx.transpose(mx.matmul(weights, v), (0, 2, 1, 3)).reshape((bsz, seq_len, heads * head_dim))

            fn = self._cache_store(self._swa_whole_kernels, key, mx.compile(whole_fn))
        return fn

    def _get_swa_chunk_kernel(
        self,
        q_start: int,
        q_len: int,
        k_start: int,
        k_len: int,
        window: int,
        head_dim: int,
    ) -> Callable[..., Any]:
        # Relative geometry depends only on (q_start - k_start, q_len, k_len, window, head_dim)
        offset = q_start - k_start
        key = (offset, q_len, k_len, window, head_dim)
        fn = self._cache_lookup(self._swa_chunk_kernels, key)
        if fn is None:
            q_pos = mx.arange(offset, offset + q_len, dtype = mx.int32)[:, None]
            k_pos = mx.arange(0, k_len, dtype = mx.int32)[None, :]
            dist = q_pos - k_pos
            valid = (dist >= 0) & (dist < window)
            slot_idx = mx.clip((window - 1) - dist, 0, window - 1)
            scale = 1.0 / math.sqrt(float(head_dim))

            def chunk_fn(qc: mx.array, kc: mx.array, vc: mx.array, rel_bias: mx.array) -> mx.array:
                bsz, heads, _, _ = qc.shape
                scores = mx.matmul(qc, mx.transpose(kc, (0, 1, 3, 2))) * scale
                scores = scores + rel_bias[:, slot_idx][None, :, :, :]
                masked = mx.where(valid[None, None, :, :], scores, mx.array(-1e9, dtype = scores.dtype))
                weights = mx.softmax(masked, axis = -1) * valid.astype(scores.dtype)[None, None, :, :]
                weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)
                return mx.transpose(mx.matmul(weights, vc), (0, 2, 1, 3)).reshape((bsz, q_len, heads * head_dim))

            fn = self._cache_store(self._swa_chunk_kernels, key, mx.compile(chunk_fn))
        return fn

    def _get_lm_kernel(self, has_bias: bool) -> Callable[..., Any]:
        if has_bias:
            if self._lm_bias_kernel is None:
                def lm_bias(x_2d: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
                    return mx.addmm(bias, x_2d, mx.transpose(weight))

                self._lm_bias_kernel = mx.compile(lm_bias)
            return self._lm_bias_kernel
        if self._lm_nobias_kernel is None:
            def lm_nobias(x_2d: mx.array, weight: mx.array) -> mx.array:
                return mx.matmul(x_2d, mx.transpose(weight))

            self._lm_nobias_kernel = mx.compile(lm_nobias)
        return self._lm_nobias_kernel

    # --- Public BackendOps interface ---

    def trace_scan(
        self,
        inputs: mx.array,
        decay: mx.array,
        *,
        init_state: mx.array | None = None,
        mode: Literal['tmt0', 'gdn'] = 'tmt0',
        key: mx.array | None = None,
        query: mx.array | None = None,
        beta: mx.array | None = None,
    ) -> mx.array:
        if not self.supports('trace_scan', mode = mode, shape = inputs.shape, dtype = inputs.dtype):
            self._record_fallback(f'trace_scan({mode}) unsupported shape={inputs.shape} dtype={inputs.dtype}')
            return GENERIC_MLX_BACKEND.trace_scan(
                inputs,
                decay,
                init_state = init_state,
                mode = mode,
                key = key,
                query = query,
                beta = beta,
            )

        try:
            if mode == 'tmt0':
                bsz, seq_len, dim = int(inputs.shape[0]), int(inputs.shape[1]), int(inputs.shape[2])
                validation.require(decay.shape == (dim,), f'tmt0 trace_scan decay shape {decay.shape} != ({dim},)')
                carry = mx.zeros((bsz, dim), dtype = inputs.dtype) if init_state is None else init_state
                validation.require(
                    carry.shape == (bsz, dim),
                    f'tmt0 trace_scan init_state shape {carry.shape} != ({bsz}, {dim})',
                )
                c = min(self.tmt0_chunk_size, seq_len)
                outs: list[mx.array] = []
                pos = 0
                while pos < seq_len:
                    step = min(c, seq_len - pos)
                    fn = self._get_tmt0_kernel(step, inputs.dtype)
                    out_chunk, carry = fn(inputs[:, pos:pos + step, :], decay, carry)
                    outs.append(out_chunk)
                    pos += step
                return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis = 1)

            if mode == 'gdn':
                validation.require(
                    key is not None and query is not None and beta is not None,
                    'gdn trace_scan requires key, query, and beta',
                )
                bsz, seq_len, heads, rank = (
                    int(inputs.shape[0]),
                    int(inputs.shape[1]),
                    int(inputs.shape[2]),
                    int(inputs.shape[3]),
                )
                validation.require(key.shape == inputs.shape, f'gdn key shape {key.shape} != {inputs.shape}')
                validation.require(query.shape == inputs.shape, f'gdn query shape {query.shape} != {inputs.shape}')
                validation.require(beta.shape == (bsz, seq_len, heads), f'gdn beta shape mismatch: {beta.shape}')
                validation.require(decay.shape == (heads,), f'gdn decay shape {decay.shape} != ({heads},)')

                memory = mx.zeros((bsz, heads, rank, rank), dtype = inputs.dtype) if init_state is None else init_state
                validation.require(
                    memory.shape == (bsz, heads, rank, rank),
                    f'gdn init_state shape {memory.shape} != ({bsz}, {heads}, {rank}, {rank})',
                )
                c = min(self.gdn_chunk_size, seq_len)
                outs = []
                pos = 0
                while pos < seq_len:
                    step = min(c, seq_len - pos)
                    fn = self._get_gdn_kernel(step)
                    out_chunk, memory = fn(
                        query[:, pos:pos + step],
                        key[:, pos:pos + step],
                        inputs[:, pos:pos + step],
                        beta[:, pos:pos + step],
                        decay,
                        memory,
                    )
                    outs.append(out_chunk)
                    pos += step
                return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis = 1)

            raise validation.ValidationError(f'unknown trace_scan mode {mode!r}')
        except UnsupportedOpError as exc:
            self._record_fallback(f'trace_scan({mode}) runtime fallback: {exc}')
            return GENERIC_MLX_BACKEND.trace_scan(
                inputs,
                decay,
                init_state = init_state,
                mode = mode,
                key = key,
                query = query,
                beta = beta,
            )

    def causal_swa_attention(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        rel_bias: mx.array,
        *,
        window: int,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        if not self.supports(
            'causal_swa_attention',
            shape = q.shape,
            dtype = q.dtype,
            window = window,
            has_valid_mask = (valid_mask is not None),
        ):
            self._record_fallback(
                f'causal_swa_attention unsupported shape={q.shape} dtype={q.dtype} has_mask={valid_mask is not None}'
            )
            return GENERIC_MLX_BACKEND.causal_swa_attention(
                q, k, v, rel_bias, window = window, valid_mask = valid_mask,
            )

        bsz, heads, seq_len, head_dim = (
            int(q.shape[0]),
            int(q.shape[1]),
            int(q.shape[2]),
            int(q.shape[3]),
        )
        validation.require(k.shape == q.shape and v.shape == q.shape, 'sequence SWA requires matching q, k, v shapes')
        validation.require(rel_bias.shape == (heads, window), f'rel_bias shape {rel_bias.shape} != ({heads}, {window})')

        try:
            if seq_len <= window or seq_len <= self.swa_chunk_size:
                fn = self._get_swa_whole_kernel(seq_len, window, head_dim)
                return fn(q, k, v, rel_bias)

            outs: list[mx.array] = []
            c = self.swa_chunk_size
            for q_start in range(0, seq_len, c):
                q_end = min(seq_len, q_start + c)
                k_start = max(0, q_start - window + 1)
                fn = self._get_swa_chunk_kernel(
                    q_start = q_start,
                    q_len = q_end - q_start,
                    k_start = k_start,
                    k_len = q_end - k_start,
                    window = window,
                    head_dim = head_dim,
                )
                outs.append(fn(q[:, :, q_start:q_end, :], k[:, :, k_start:q_end, :], v[:, :, k_start:q_end, :], rel_bias))
            return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis = 1)
        except UnsupportedOpError as exc:
            self._record_fallback(f'causal_swa_attention runtime fallback: {exc}')
            return GENERIC_MLX_BACKEND.causal_swa_attention(
                q, k, v, rel_bias, window = window, valid_mask = valid_mask,
            )

    def batched_lm_head(
        self,
        x: mx.array,
        weight: mx.array,
        bias: mx.array | None = None,
    ) -> mx.array:
        if not self.supports('batched_lm_head', shape = x.shape, dtype = x.dtype):
            self._record_fallback(f'batched_lm_head unsupported shape={x.shape} dtype={x.dtype}')
            return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)

        bsz, seq_len, dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        vocab = int(weight.shape[0])
        validation.require(weight.ndim == 2 and weight.shape[1] == dim, f'weight shape {weight.shape} incompatible with dim {dim}')
        if bias is not None:
            validation.require(bias.shape == (vocab,), f'bias shape {bias.shape} != ({vocab},)')

        try:
            total_tokens = bsz * seq_len
            x_2d = x.reshape((total_tokens, dim))
            fn = self._get_lm_kernel(bias is not None)

            if total_tokens <= self.lm_chunk_tokens:
                out_2d = fn(x_2d, weight, bias) if bias is not None else fn(x_2d, weight)
                return out_2d.reshape((bsz, seq_len, vocab))

            chunks: list[mx.array] = []
            for start in range(0, total_tokens, self.lm_chunk_tokens):
                part = x_2d[start:start + self.lm_chunk_tokens]
                chunks.append(fn(part, weight, bias) if bias is not None else fn(part, weight))
            return mx.concatenate(chunks, axis = 0).reshape((bsz, seq_len, vocab))
        except UnsupportedOpError as exc:
            self._record_fallback(f'batched_lm_head runtime fallback: {exc}')
            return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)


COMPILED_CHUNKED_BACKEND = CompiledChunkedBackend()
