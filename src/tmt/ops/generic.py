from __future__ import annotations

from tmt.ops.salience import salience_attention, salience_step

import math
from typing import Any, Literal

import mlx.core as mx

import tmt.util.validation as validation


def generic_trace_scan_tmt0(
    inputs: mx.array,
    decay: mx.array,
    *,
    init_state: mx.array | None = None,
) -> mx.array:
    """Reference diagonal causal EMA recurrence: s_t = decay * s_{t-1} + inputs_t.

    Supports `(B, T, D)` inputs, `(D,)` decay in `(0, 1)`, and optional `(B, D)`
    initial state `s_{-1}`.
    """

    validation.array(inputs)
    validation.array(decay)
    validation.require(inputs.ndim == 3, f'tmt0 trace_scan expects 3D (B, T, D) inputs, got {inputs.shape}')
    bsz, seq_len, dim = int(inputs.shape[0]), int(inputs.shape[1]), int(inputs.shape[2])
    validation.require(decay.shape == (dim,), f'tmt0 trace_scan decay shape {decay.shape} != ({dim},)')
    if init_state is not None:
        validation.array(init_state)
        validation.require(
            init_state.shape == (bsz, dim),
            f'tmt0 trace_scan init_state shape {init_state.shape} != ({bsz}, {dim})',
        )

    if seq_len == 0:
        return mx.zeros((bsz, 0, dim), dtype = inputs.dtype)

    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(inputs.dtype)
    log_d = mx.log(mx.maximum(decay, 1e-12))

    kernel = mx.where(
        causal_mask[:, :, None],
        mx.exp(nonneg_dist[:, :, None] * log_d[None, None, :]),
        mx.array(0.0, dtype = inputs.dtype),
    )
    # (D, T, T) @ (D, T, B) -> (D, T, B) -> (B, T, D)
    states = mx.transpose(
        mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(inputs, (2, 1, 0))),
        (2, 1, 0),
    )

    if init_state is not None:
        pows = mx.arange(1, seq_len + 1, dtype = inputs.dtype)[:, None]
        carry_decay = mx.exp(pows * log_d[None, :])
        states = states + init_state[:, None, :] * carry_decay[None, :, :]

    return states


def generic_trace_scan_gdn(
    values: mx.array,
    decay: mx.array,
    *,
    key: mx.array,
    query: mx.array,
    beta: mx.array,
    init_state: mx.array | None = None,
) -> mx.array:
    """Reference gated delta recurrence scan over `(B, T, H, R)` -> `(B, T, H * R)`."""

    validation.array(values)
    validation.array(decay)
    validation.array(key)
    validation.array(query)
    validation.array(beta)
    validation.require(values.ndim == 4, f'gdn trace_scan expects 4D (B, T, H, R) values, got {values.shape}')
    bsz, seq_len, heads, rank = (
        int(values.shape[0]),
        int(values.shape[1]),
        int(values.shape[2]),
        int(values.shape[3]),
    )
    validation.require(key.shape == values.shape, f'gdn key shape {key.shape} != {values.shape}')
    validation.require(query.shape == values.shape, f'gdn query shape {query.shape} != {values.shape}')
    validation.require(beta.shape == (bsz, seq_len, heads), f'gdn beta shape {beta.shape} != ({bsz}, {seq_len}, {heads})')
    validation.require(decay.shape == (heads,), f'gdn decay shape {decay.shape} != ({heads},)')

    if seq_len == 0:
        return mx.zeros((bsz, 0, heads * rank), dtype = values.dtype)

    if init_state is None:
        memory = mx.zeros((bsz, heads, rank, rank), dtype = values.dtype)
    else:
        validation.array(init_state)
        validation.require(
            init_state.shape == (bsz, heads, rank, rank),
            f'gdn init_state shape {init_state.shape} != ({bsz}, {heads}, {rank}, {rank})',
        )
        memory = init_state

    d_scale = decay[None, :, None, None]
    d_vec = decay[None, :, None]
    reads: list[mx.array] = []
    for t in range(seq_len):
        kt = key[:, t]
        vt = values[:, t]
        qt = query[:, t]
        bt = beta[:, t, :, None]
        mk = mx.sum(memory * kt[:, :, None, :], axis = -1)
        update_v = bt * (vt - d_vec * mk)
        memory = d_scale * memory + update_v[:, :, :, None] * kt[:, :, None, :]
        read = mx.sum(memory * qt[:, :, None, :], axis = -1).reshape((bsz, heads * rank))
        reads.append(read)

    return mx.stack(reads, axis = 1)


def generic_causal_swa_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel_bias: mx.array,
    *,
    window: int,
    valid_mask: mx.array | None = None,
) -> mx.array:
    """Reference strictly causal sliding-window multi-head self-attention.

    Standard sequence mode (`valid_mask is None`):
      - `q, k, v`: `(B, H, T, Dh)`
      - `rel_bias`: `(H, W)`
      - Returns `(B, T, H * Dh)`.

    Cached single-step mode (`valid_mask is not None`):
      - `q`: `(B, H, 1, Dh)`, `k, v`: `(B, H, W, Dh)`
      - `rel_bias`: `(H, W)`, `valid_mask`: `(W,)` or `(B, W)`
      - Returns `(B, 1, H * Dh)`.
    """

    validation.array(q)
    validation.array(k)
    validation.array(v)
    validation.array(rel_bias)
    validation.positive(window, 'window')
    validation.require(q.ndim == 4 and k.ndim == 4 and v.ndim == 4, 'causal_swa_attention expects 4D (B, H, T, Dh) tensors')

    bsz, heads, q_len, head_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(q.shape[3]),
    )
    k_len = int(k.shape[2])
    validation.require(k.shape == (bsz, heads, k_len, head_dim), f'k shape mismatch: {k.shape}')
    validation.require(v.shape == (bsz, heads, k_len, head_dim), f'v shape mismatch: {v.shape}')
    validation.require(rel_bias.shape == (heads, window), f'rel_bias shape {rel_bias.shape} != ({heads}, {window})')

    if q_len == 0:
        return mx.zeros((bsz, 0, heads * head_dim), dtype = q.dtype)

    scale = 1.0 / math.sqrt(float(head_dim))
    scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * scale

    if valid_mask is not None:
        validation.array(valid_mask)
        validation.require(q_len == 1 and k_len == window, 'valid_mask mode requires q_len == 1 and k_len == window')
        scores = scores + rel_bias[None, :, None, :]
        if valid_mask.ndim == 1:
            validation.require(valid_mask.shape == (window,), f'valid_mask shape {valid_mask.shape} != ({window},)')
            vm = valid_mask[None, None, None, :]
        else:
            validation.require(valid_mask.shape == (bsz, window), f'valid_mask shape {valid_mask.shape} != ({bsz}, {window})')
            vm = valid_mask[:, None, None, :]
        valid_bool = vm > 0.5
        valid_f = vm.astype(scores.dtype)
        masked = mx.where(valid_bool, scores, mx.array(-1e9, dtype = scores.dtype))
        weights = mx.softmax(masked, axis = -1) * valid_f
        weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)
        return mx.transpose(mx.matmul(weights, v), (0, 2, 1, 3)).reshape((bsz, 1, heads * head_dim))

    validation.require(q_len == k_len, f'sequence SWA requires q_len ({q_len}) == k_len ({k_len})')
    idx = mx.arange(q_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    valid = (dist >= 0) & (dist < window)
    slot_idx = mx.clip((window - 1) - dist, 0, window - 1)
    scores = scores + rel_bias[:, slot_idx][None, :, :, :]

    masked = mx.where(valid[None, None, :, :], scores, mx.array(-1e9, dtype = scores.dtype))
    weights = mx.softmax(masked, axis = -1) * valid.astype(scores.dtype)[None, None, :, :]
    weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)
    return mx.transpose(mx.matmul(weights, v), (0, 2, 1, 3)).reshape((bsz, q_len, heads * head_dim))


def generic_batched_lm_head(
    x: mx.array,
    weight: mx.array,
    bias: mx.array | None = None,
) -> mx.array:
    """Reference untied projection `x @ weight.T + bias`."""

    validation.array(x)
    validation.array(weight)
    validation.require(weight.ndim == 2, f'batched_lm_head weight must be 2D (V, D), got {weight.shape}')
    validation.require(x.ndim >= 1 and x.shape[-1] == weight.shape[1], f'x shape {x.shape} incompatible with weight {weight.shape}')

    logits = mx.matmul(x, mx.transpose(weight))
    if bias is not None:
        validation.array(bias)
        validation.require(bias.shape == (weight.shape[0],), f'bias shape {bias.shape} != ({weight.shape[0]},)')
        logits = logits + bias
    return logits


class GenericMLXBackend:
    """Pure portable MLX reference backend (CPU/Metal/CUDA)."""

    name: str = 'generic_mlx'
    salience_kv_step = staticmethod(salience_step)
    salience_kv_attention = staticmethod(salience_attention)

    def supports(self, op_name: str, **meta: Any) -> bool:
        return op_name in ('trace_scan', 'causal_swa_attention', 'batched_lm_head', 'salience_kv_step', 'salience_kv_attention')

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
        if mode == 'tmt0':
            return generic_trace_scan_tmt0(inputs, decay, init_state = init_state)
        if mode == 'gdn':
            validation.require(
                key is not None and query is not None and beta is not None,
                'gdn trace_scan requires key, query, and beta',
            )
            return generic_trace_scan_gdn(
                inputs,
                decay,
                key = key,
                query = query,
                beta = beta,
                init_state = init_state,
            )
        raise validation.ValidationError(f'unknown trace_scan mode {mode!r}')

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
        return generic_causal_swa_attention(q, k, v, rel_bias, window = window, valid_mask = valid_mask)

    def batched_lm_head(
        self,
        x: mx.array,
        weight: mx.array,
        bias: mx.array | None = None,
    ) -> mx.array:
        return generic_batched_lm_head(x, weight, bias = bias)


GENERIC_MLX_BACKEND = GenericMLXBackend()
