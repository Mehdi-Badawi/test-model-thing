from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx

import tmt.util.validation as validation
from tmt.ops.generic import (
    generic_batched_lm_head,
    generic_causal_swa_attention,
    generic_trace_scan_gdn,
    generic_trace_scan_tmt0,
)
from tmt.ops.protocol import BackendOps
from tmt.ops.registry import (
    dispatch_batched_lm_head,
    dispatch_causal_swa_attention,
    dispatch_trace_scan,
)

if TYPE_CHECKING:
    from tmt.model.model import Model


def _unit_batched(x: mx.array) -> mx.array:
    square = mx.sum(x * x, axis = -1, keepdims = True)
    return x / mx.sqrt(mx.maximum(square, 1e-12))


def forward_batched_logits_direct(model: Model, token_ids: mx.array) -> mx.array:
    """Direct-call no-registry batched causal forward over `(B, T)` int32 tokens -> `(B, T, V)`.

    Invokes the exact same pure MLX reference kernels as `generic_mlx` directly
    with zero registry lookups, zero `supports()` probes, and zero dispatch
    indirection, cleanly isolating registry dispatch overhead in `us/step`.
    """

    from tmt.model.blocks import TMT0Block
    from tmt.model.hybrid import CausalSWABlock
    from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock
    from tmt.model.salience_kv import SalienceKVSWABlock, batched_forward

    bsz, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    x = enc

    for block in model.blocks:
        if isinstance(block, TMT0Block):
            decay = mx.sigmoid(block.decay)
            all_states = generic_trace_scan_tmt0(enc, decay)
            x = x + block.silu(block.weights(block.norm(all_states)))

        elif isinstance(block, GatedDeltaNetBlock):
            heads, rank, _ = block.memory.shape
            hidden = block.norm(enc)
            q_all = _unit_batched(block.q_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            k_all = _unit_batched(block.k_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            v_all = block.v_proj(hidden).reshape((bsz, seq_len, heads, rank))
            beta_all = mx.sigmoid(block.beta_proj(hidden))
            decay = mx.sigmoid(block.decay_logit)

            all_reads = generic_trace_scan_gdn(
                v_all,
                decay,
                key = k_all,
                query = q_all,
                beta = beta_all,
            )
            readout = block.out_proj(all_reads)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, ContinuumMemoryBlock):
            features = block.norm(enc)
            decay = mx.sigmoid(block.decay_logit)
            beta_all = mx.sigmoid(block.beta_proj(features))
            dim = int(enc.shape[-1])
            zero_step = mx.zeros((bsz, 1, dim), dtype = enc.dtype)

            u2 = (1.0 - decay[2]) * (beta_all[:, :, 2:3] * features)
            s2 = generic_trace_scan_tmt0(u2, mx.broadcast_to(decay[2:3], (dim,)))
            s2_prev = mx.concatenate([zero_step, s2[:, :-1, :]], axis = 1)

            u1 = (1.0 - decay[1]) * (beta_all[:, :, 1:2] * (features - mx.stop_gradient(s2_prev)))
            s1 = generic_trace_scan_tmt0(u1, mx.broadcast_to(decay[1:2], (dim,)))
            s1_prev = mx.concatenate([zero_step, s1[:, :-1, :]], axis = 1)

            u0 = (1.0 - decay[0]) * (beta_all[:, :, 0:1] * (features - mx.stop_gradient(s2_prev + s1_prev)))
            s0 = generic_trace_scan_tmt0(u0, mx.broadcast_to(decay[0:1], (dim,)))

            readout = (
                block.down_fast(block.silu(block.up_fast(s0)))
                + block.down_medium(block.silu(block.up_medium(s1)))
                + block.down_slow(block.silu(block.up_slow(s2)))
            )
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, SalienceKVSWABlock):
            x = batched_forward(block, x)

        elif isinstance(block, CausalSWABlock):
            w = block.window_size
            heads = block.num_heads
            head_dim = block.head_dim
            normed = block.norm(x)
            normed_prev = mx.concatenate(
                [mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]],
                axis = 1,
            )
            q = mx.transpose(block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))
            k = mx.transpose(
                (block.k_proj(normed) + block.k_prev_proj(normed_prev)).reshape((bsz, seq_len, heads, head_dim)),
                (0, 2, 1, 3),
            )
            v = mx.transpose(block.v_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))

            ctx = generic_causal_swa_attention(q, k, v, block.rel_bias, window = w)
            readout = block.out_proj(ctx)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))
        else:
            raise validation.ValidationError(f'unsupported block type in batched forward: {type(block).__name__}')

    hidden, weight, bias = model.decoder.lm_head_inputs(x)
    return generic_batched_lm_head(hidden, weight, bias = bias)


def forward_batched_logits_ops(
    model: Model,
    token_ids: mx.array,
    *,
    ops_backend: str | BackendOps | None = None,
) -> mx.array:
    """Batched causal forward over `(B, T)` int32 tokens -> `(B, T, V)`.

    When `ops_backend` (and `model.ops_backend`) is `None`, executes the
    direct-call no-registry baseline with zero dispatch overhead.
    Otherwise dispatches `trace_scan`, `causal_swa_attention`, and
    `batched_lm_head` through `tmt.ops`.
    """

    selected = ops_backend if ops_backend is not None else getattr(model, 'ops_backend', None)
    if selected is None:
        return forward_batched_logits_direct(model, token_ids)

    from tmt.model.blocks import TMT0Block
    from tmt.model.hybrid import CausalSWABlock
    from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock
    from tmt.model.salience_kv import SalienceKVSWABlock, batched_forward

    bsz, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    x = enc

    for block in model.blocks:
        if isinstance(block, TMT0Block):
            decay = mx.sigmoid(block.decay)
            all_states = dispatch_trace_scan(selected, enc, decay, mode = 'tmt0')
            x = x + block.silu(block.weights(block.norm(all_states)))

        elif isinstance(block, GatedDeltaNetBlock):
            heads, rank, _ = block.memory.shape
            hidden = block.norm(enc)
            q_all = _unit_batched(block.q_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            k_all = _unit_batched(block.k_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            v_all = block.v_proj(hidden).reshape((bsz, seq_len, heads, rank))
            beta_all = mx.sigmoid(block.beta_proj(hidden))
            decay = mx.sigmoid(block.decay_logit)

            all_reads = dispatch_trace_scan(
                selected,
                v_all,
                decay,
                mode = 'gdn',
                key = k_all,
                query = q_all,
                beta = beta_all,
            )
            readout = block.out_proj(all_reads)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, ContinuumMemoryBlock):
            features = block.norm(enc)
            decay = mx.sigmoid(block.decay_logit)
            beta_all = mx.sigmoid(block.beta_proj(features))
            dim = int(enc.shape[-1])
            zero_step = mx.zeros((bsz, 1, dim), dtype = enc.dtype)

            u2 = (1.0 - decay[2]) * (beta_all[:, :, 2:3] * features)
            s2 = dispatch_trace_scan(selected, u2, mx.broadcast_to(decay[2:3], (dim,)), mode = 'tmt0')
            s2_prev = mx.concatenate([zero_step, s2[:, :-1, :]], axis = 1)

            u1 = (1.0 - decay[1]) * (beta_all[:, :, 1:2] * (features - mx.stop_gradient(s2_prev)))
            s1 = dispatch_trace_scan(selected, u1, mx.broadcast_to(decay[1:2], (dim,)), mode = 'tmt0')
            s1_prev = mx.concatenate([zero_step, s1[:, :-1, :]], axis = 1)

            u0 = (1.0 - decay[0]) * (beta_all[:, :, 0:1] * (features - mx.stop_gradient(s2_prev + s1_prev)))
            s0 = dispatch_trace_scan(selected, u0, mx.broadcast_to(decay[0:1], (dim,)), mode = 'tmt0')

            readout = (
                block.down_fast(block.silu(block.up_fast(s0)))
                + block.down_medium(block.silu(block.up_medium(s1)))
                + block.down_slow(block.silu(block.up_slow(s2)))
            )
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, SalienceKVSWABlock):
            use_dispatch = block.fixed_backend is not None or getattr(selected, 'name', selected) == 'compiled_chunked'
            x = batched_forward(block, x, backend=selected if use_dispatch else None)

        elif isinstance(block, CausalSWABlock):
            w = block.window_size
            heads = block.num_heads
            head_dim = block.head_dim
            normed = block.norm(x)
            normed_prev = mx.concatenate(
                [mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]],
                axis = 1,
            )
            q = mx.transpose(block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))
            k = mx.transpose(
                (block.k_proj(normed) + block.k_prev_proj(normed_prev)).reshape((bsz, seq_len, heads, head_dim)),
                (0, 2, 1, 3),
            )
            v = mx.transpose(block.v_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))

            ctx = dispatch_causal_swa_attention(
                selected,
                q,
                k,
                v,
                block.rel_bias,
                window = w,
            )
            readout = block.out_proj(ctx)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        else:
            raise validation.ValidationError(f'unsupported block type in batched forward: {type(block).__name__}')

    hidden, weight, bias = model.decoder.lm_head_inputs(x)
    return dispatch_batched_lm_head(selected, hidden, weight, bias = bias)
