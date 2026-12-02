"""Pure MLX operators for the fixed-capacity salience KV path."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class SalienceStep:
    mode: int
    stride: int
    window: int
    slots: int
    heads: int
    head_dim: int


def masked_weights(scores: mx.array, valid: mx.array, axis: int) -> mx.array:
    masked = mx.where(valid > 0.5, scores, mx.array(-1e9, dtype=scores.dtype))
    weights = mx.softmax(masked, axis=axis) * valid
    return weights / mx.maximum(mx.sum(weights, axis=axis, keepdims=True), 1e-12)


def salience_attention(
    q: mx.array, k_local: mx.array, v_local: mx.array, rel_bias: mx.array, local_valid: mx.array,
    k_bank: mx.array, v_bank: mx.array, bank_bias: mx.array, bank_valid: mx.array,
) -> mx.array:
    """Joint attention over gathered (B, T, W/M, H, D) windows and banks."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    query = q[:, :, None]
    local_scores = mx.sum(query * k_local, axis=-1) * scale + rel_bias
    bank_scores = mx.sum(query * k_bank, axis=-1) * scale + bank_bias
    valid = mx.concatenate((local_valid, bank_valid), axis=2)[..., None]
    weights = masked_weights(mx.concatenate((local_scores, bank_scores), axis=2), valid, 2)
    values = mx.concatenate((v_local, v_bank), axis=2)
    return mx.sum(weights[..., None] * values, axis=2).reshape((*q.shape[:2], -1))


def salience_step(
    spec: SalienceStep, x: mx.array, probe: mx.array, state: tuple, params: tuple, projected: tuple | None = None,
) -> tuple:
    """One transition, with optional leading lane axis on the input and state."""
    from tmt.model.salience_kv import MASS_EPS, MODE_SALIENCE, MODE_SLOT, log_sigmoid, slot_write

    wx, wf, count, bk, bv, bs, bp, bf = state
    norm_w, norm_b, qw, kw, pw, vw, ow, rel, mem, fn_w, fn_b, fw, *writer = params
    window, slots, heads, head_dim = spec.window, spec.slots, spec.heads, spec.head_dim
    prefix = x.shape[:-1]
    buf_x = mx.concatenate((wx[..., 1:, :], x[..., None, :]), axis=-2)
    buf_filled = mx.concatenate((wf[..., 1:], mx.ones((*prefix, 1), dtype=wf.dtype)), axis=-1)
    valid = buf_filled[..., :0:-1]
    packed = prev_key = bs[..., :0]
    if projected:
        prev_norm, old_k, old_v, old_scores, packed, old_prev_key = projected
        current = mx.fast.layer_norm(x[..., None, :], norm_w, norm_b, 1e-5)
        previous = prev_norm * wf[..., -1:, None]
        q, key, value, prev_key = mx.split(current @ packed, 4, axis=-1)
        k = mx.concatenate((key + old_prev_key * wf[..., -1:, None], old_k[..., :-1, :]), axis=-2)
        v = mx.concatenate((value, old_v[..., :-1, :]), axis=-2)
    else:
        normed = mx.fast.layer_norm(buf_x, norm_w, norm_b, 1e-5)
        current = normed[..., -1:, :]
        taps = normed[..., :0:-1, :]
        prev = normed[..., -2::-1, :] * buf_filled[..., -2::-1, None]
        k = taps @ kw.T + prev @ pw.T
        v = taps @ vw.T
        q = current @ qw.T
        if projected is not None:
            packed = mx.concatenate((qw, kw, vw, pw), axis=0).T
            prev_key = current @ pw.T
    q = q.reshape((*prefix, heads, head_dim))
    scale = 1.0 / math.sqrt(head_dim)
    q = q[..., :, None, :]
    local_k = mx.swapaxes(k.reshape((*prefix, window, heads, head_dim)), -3, -2)
    local_v = mx.swapaxes(v.reshape((*prefix, window, heads, head_dim)), -3, -2)
    mem_k = mx.swapaxes(bk.reshape((*prefix, slots, heads, head_dim)), -3, -2)
    mem_v = mx.swapaxes(bv.reshape((*prefix, slots, heads, head_dim)), -3, -2)

    bank_bias, bank_valid = mem, bf
    if spec.mode == MODE_SALIENCE:
        bank_bias = mem[:, None] + log_sigmoid(bs)[..., None, :]
    elif spec.mode == MODE_SLOT:
        bank_bias = mem[:, None] + mx.log(bs + MASS_EPS)[..., None, :]
        bank_valid = (bs > 0).astype(bs.dtype)

    keys = mx.concatenate((local_k, mem_k), axis=-2)
    bias = mx.concatenate((
        mx.broadcast_to(rel, (*prefix, heads, window)),
        mx.broadcast_to(bank_bias, (*prefix, heads, slots)),
    ), axis=-1)
    scores = (q @ mx.swapaxes(keys, -1, -2))[..., 0, :] * scale + bias
    mask = mx.concatenate((valid, bank_valid), axis=-1)[..., None, :]
    # The current token supplies one valid row even at startup.
    weights = mx.softmax(mx.where(mask > 0.5, scores, float('-inf')), axis=-1)
    values = mx.concatenate((local_v, mem_v), axis=-2)
    ctx = (weights[..., None, :] @ values)[..., 0, :]
    readout = ctx.reshape((*prefix, heads * head_dim)) @ ow.T + probe
    pred = x + readout
    hidden = mx.fast.layer_norm(pred, fn_w, fn_b, 1e-5) @ fw.T
    pred = pred + hidden * mx.sigmoid(hidden)

    cand_pos = count[..., 0] - (window - 1)
    cand_valid = valid[..., -1] > 0.5
    cand_k, cand_v = k[..., -1, :], v[..., -1, :]
    scores_by_tap = bs[..., :0]
    if spec.mode == MODE_SLOT:
        addr_w, addr_b, gate_w, gate_b = writer
        alpha = slot_write(mx.addmm(addr_b, cand_k[..., None, :], addr_w.T)[..., 0, :],
                           mx.addmm(gate_b, cand_k[..., None, :], gate_w.T)[..., 0, :])
        alpha = alpha * valid[..., -1, None]
        keep = 1.0 - alpha
        bk = keep[..., None] * bk + alpha[..., None] * cand_k[..., None, :]
        bv = keep[..., None] * bv + alpha[..., None] * cand_v[..., None, :]
        bs = keep * bs + alpha
    elif spec.mode == MODE_SALIENCE:
        cur_w, cur_b, prev_w = writer
        if projected:
            newest = (mx.addmm(cur_b, current, cur_w.T) + previous @ prev_w.T)[..., 0]
            scores_by_tap = mx.concatenate((newest, old_scores[..., :-1]), axis=-1)
        elif projected is not None:
            scores_by_tap = (mx.addmm(cur_b, taps, cur_w.T) + prev @ prev_w.T)[..., 0]
        if projected is None:
            cand_s = (mx.addmm(cur_b, taps[..., -1:, :], cur_w.T) + prev[..., -1:, :] @ prev_w.T)[..., 0, 0]
        else:
            cand_s = scores_by_tap[..., -1]
        # Empty slots always win. Among occupied slots, evict the newest minimum.
        priorities = mx.where(bf > 0.5, bs, float('-inf'))
        low = mx.min(priorities, axis=-1, keepdims=True)
        ties = priorities == low
        tie_rank = mx.where(bf > 0.5, bp, 0.0)
        target = mx.argmax(mx.where(ties, tie_rank, float('-inf')), axis=-1)
        hot = (mx.arange(slots) == target[..., None]) & (cand_s[..., None] > low) & cand_valid[..., None]
        bk = mx.where(hot[..., None], cand_k[..., None, :], bk)
        bv = mx.where(hot[..., None], cand_v[..., None, :], bv)
        bs = mx.where(hot, cand_s[..., None], bs)
        bp = mx.where(hot, cand_pos[..., None], bp)
        bf = mx.where(hot, 1.0, bf)
    else:
        write = cand_valid & (mx.remainder(cand_pos, spec.stride) == 0)
        bk = mx.where(write[..., None, None], mx.concatenate((bk[..., 1:, :], cand_k[..., None, :]), axis=-2), bk)
        bv = mx.where(write[..., None, None], mx.concatenate((bv[..., 1:, :], cand_v[..., None, :]), axis=-2), bv)
        bp = mx.where(write[..., None], mx.concatenate((bp[..., 1:], cand_pos[..., None]), axis=-1), bp)
        bf = mx.where(write[..., None], mx.concatenate((bf[..., 1:], valid[..., -1:]), axis=-1), bf)

    next_projected = (current, k, v, scores_by_tap, packed, prev_key)
    return pred, (buf_x, buf_filled, count + 1.0, bk, bv, bs, bp, bf), readout, weights, next_projected
