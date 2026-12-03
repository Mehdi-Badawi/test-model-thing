from __future__ import annotations

import math

import mlx.core as mx

import tmt.util.validation as validation
from tmt.model.blocks import Config, FieldNames, Fields, FwdOutput
from tmt.model.salience_kv import (
    NEG,
    MODE_SALIENCE,
    SalienceKVSWABlock,
    _gather_tokens,
    _option,
    block_options,
    log_sigmoid,
    salience_selection,
)
from tmt.model.salience_kv import estimate_block_params as estimate_salience_params

# Wave 30 additive extension of the Wave 29 bank (`salience_kv.py` is untouched): `salience_kv_ow` is the salience bank plus
# content-addressed in-place key revision. A token leaving the local window is first compared (cosine, strictly causal: only
# against tokens already in the bank) with the address of every filled slot; if the best match exceeds the threshold the
# candidate OVERWRITES that slot in place (it is the newer definition of the same address), otherwise the ordinary Wave 29
# top-`M` salience insertion applies. The address of token `j` is the unit-normalised previous-token key component
# `k_prev_proj(LN(x_{j-1}))` that the 2-tap key already contains, so the block has exactly the parameters of `salience_kv`.

DEFAULT_OW_MILLI = 950  # overwrite cosine threshold x 1000, dev-calibrated on seeds (11, 22, 33): see docs/w30-d52-salience-kv-overload-multibind-prereg.md
ADDR_EPS = 1e-6

def ow_threshold(config: Config) -> float:
    milli = _option(config, 'kv_ow_milli', DEFAULT_OW_MILLI)
    validation.require(milli < 1000, f'kv_ow_milli {milli} must be below 1000 (cosine <= 1)')
    return milli / 1000.0

def estimate_block_params(config: Config) -> int:
    """Identical to `salience_kv` (mode `salience`): the overwrite rule adds no parameter."""

    ow_threshold(config)
    return estimate_salience_params({**config, 'kv_mode': MODE_SALIENCE})

def unit(vec: mx.array) -> mx.array:
    """Unit-normalise over the last axis (zero vectors stay zero)."""

    return vec / mx.maximum(mx.sqrt(mx.sum(vec * vec, axis = -1, keepdims = True)), ADDR_EPS)

class OverwriteKVSWABlock(SalienceKVSWABlock):
    """`SalienceKVSWABlock` (salience bank) with causal content-addressed in-place overwrite (`bank_a` holds slot addresses)."""

    def __init__(self, config: Config, aux: Config) -> None:
        validation.require(block_options(config)['mode'] == MODE_SALIENCE, 'salience_kv_ow is a salience-bank variant')
        threshold = ow_threshold(config)
        super().__init__(config, aux)
        self.threshold = threshold

        self.bank_a = mx.zeros((self.slots, self.num_heads * self.head_dim))
        self.freezeall()

    @property
    def statefields(self) -> FieldNames:
        base = super().statefields
        return base + ('bank_a',) if hasattr(self, 'bank_a') else base

    def address(self, normed_prev: mx.array) -> mx.array: return unit(self.k_prev_proj(normed_prev))

    def update_bank(self, cand_k: mx.array, cand_v: mx.array, cand_normed: mx.array, cand_prev: mx.array, cand_filled: mx.array) -> Fields:
        slots = self.slots
        cand_pos = self.step_count[0] - float(self.window - 1)
        bank_k, bank_v, bank_s, bank_pos, bank_filled, bank_a = self.bank_k, self.bank_v, self.bank_s, self.bank_pos, self.bank_filled, self.bank_a

        cand_s = self.salience(cand_normed, cand_prev)
        cand_a = self.address(cand_prev)
        sims = mx.where(bank_filled > 0.5, mx.sum(bank_a * cand_a[None, :], axis = -1), mx.array(-float('inf'), dtype = bank_a.dtype))
        best = mx.argmax(sims)
        do_ow = mx.max(sims) > self.threshold

        has_empty = mx.min(bank_filled) < 0.5
        first_empty = mx.argmax(1.0 - bank_filled)
        min_s = mx.min(mx.where(bank_filled > 0.5, bank_s, mx.array(float('inf'), dtype = bank_s.dtype)))
        ties = (bank_filled > 0.5) & (bank_s == min_s)
        victim = mx.argmax(mx.where(ties, bank_pos, mx.array(-1.0, dtype = bank_pos.dtype)))
        target = mx.where(do_ow, best, mx.where(has_empty, first_empty, victim))
        write = do_ow | has_empty | (cand_s > min_s)
        hot = (mx.arange(slots, dtype = mx.int32) == target) & write & (cand_filled > 0.5)

        bank_k = mx.where(hot[:, None], cand_k[None, :], bank_k)
        bank_v = mx.where(hot[:, None], cand_v[None, :], bank_v)
        bank_a = mx.where(hot[:, None], cand_a[None, :], bank_a)
        bank_s = mx.where(hot, cand_s, bank_s)
        bank_pos = mx.where(hot, cand_pos, bank_pos)
        bank_filled = mx.where(hot, mx.array(1.0, dtype = bank_filled.dtype), bank_filled)
        return {'bank_k': bank_k, 'bank_v': bank_v, 'bank_s': bank_s, 'bank_pos': bank_pos, 'bank_filled': bank_filled, 'bank_a': bank_a}

def overwrite_selection(score: mx.array, addr: mx.array, window: int, slots: int, threshold: float) -> tuple[mx.array, mx.array, mx.array]:
    """Exact batched replay of `OverwriteKVSWABlock.update_bank` (selection only, no gradient): `(index, valid, overwrites)`.

    `score (B, T)`, `addr (B, T, A)` unit address of every token. Row `t` of `index (B, T, M)` is the bank state after token
    `t - window` was offered, exactly the bank the step path attends at step `t` (rows `t < window` are empty).
    `overwrites (B, T)` counts the in-place overwrites performed by the offer of token `u` (diagnostics).
    """

    bsz, seq_len = int(score.shape[0]), int(score.shape[1])
    inf = mx.array(float('inf'), dtype = score.dtype)
    ids = mx.arange(slots, dtype = mx.int32)[None, :]

    idx = mx.zeros((bsz, slots), dtype = mx.int32)
    sal = mx.zeros((bsz, slots), dtype = score.dtype)
    filled = mx.zeros((bsz, slots), dtype = score.dtype)
    bank_a = mx.zeros((bsz, slots, int(addr.shape[-1])), dtype = score.dtype)

    snaps_idx, snaps_valid, snaps_ow = [], [], []
    for u in range(max(seq_len - window, 0)):
        cand_s, cand_a = score[:, u], addr[:, u, :]
        sims = mx.where(filled > 0.5, mx.sum(bank_a * cand_a[:, None, :], axis = -1), -inf)
        best, do_ow = mx.argmax(sims, axis = -1), mx.max(sims, axis = -1) > threshold

        has_empty = mx.min(filled, axis = -1) < 0.5
        first_empty = mx.argmax(1.0 - filled, axis = -1)
        min_s = mx.min(mx.where(filled > 0.5, sal, inf), axis = -1)
        ties = (filled > 0.5) & (sal == min_s[:, None])
        victim = mx.argmax(mx.where(ties, idx.astype(score.dtype), -1.0), axis = -1)
        target = mx.where(do_ow, best, mx.where(has_empty, first_empty, victim)).astype(mx.int32)
        write = do_ow | has_empty | (cand_s > min_s)
        hot = (ids == target[:, None]) & write[:, None]

        sal = mx.where(hot, cand_s[:, None], sal)
        idx = mx.where(hot, u, idx)
        filled = mx.where(hot, mx.array(1.0, dtype = filled.dtype), filled)
        bank_a = mx.where(hot[..., None], cand_a[:, None, :], bank_a)
        snaps_idx.append(idx)
        snaps_valid.append(filled)
        snaps_ow.append((do_ow & write).astype(mx.float32))

    lead = min(window, seq_len)
    if not snaps_idx:
        return mx.zeros((bsz, seq_len, slots), dtype = mx.int32), mx.zeros((bsz, seq_len, slots), dtype = mx.bool_), mx.zeros((bsz, seq_len))

    index = mx.concatenate([mx.zeros((bsz, lead, slots), dtype = mx.int32), mx.stack(snaps_idx, axis = 1)], axis = 1)
    valid = mx.concatenate([mx.zeros((bsz, lead, slots), dtype = filled.dtype), mx.stack(snaps_valid, axis = 1)], axis = 1) > 0.5
    over = mx.concatenate([mx.zeros((bsz, lead)), mx.stack(snaps_ow, axis = 1)], axis = 1)
    return index, valid, over

def batched_forward(block: OverwriteKVSWABlock, x: mx.array) -> mx.array:
    """Vectorised causal forward over `(B, T, dim)`; equals unrolling `OverwriteKVSWABlock.__call__` per token."""

    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    window, slots, heads, head_dim = block.window, block.slots, block.num_heads, block.head_dim

    normed = block.norm(x)
    normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
    q = block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim))
    k_flat = block.k_proj(normed) + block.k_prev_proj(normed_prev)
    v_flat = block.v_proj(normed)

    lags = mx.arange(window, dtype = mx.int32)
    pos = mx.arange(seq_len, dtype = mx.int32)
    src = pos[:, None] - lags[None, :]
    local_valid = (src >= 0).astype(x.dtype)
    src = mx.maximum(src, 0)
    k_local = k_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]
    v_local = v_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]

    scale = 1.0 / math.sqrt(float(head_dim))
    local_scores = mx.sum(q[:, :, None, :, :] * k_local, axis = -1) * scale + mx.transpose(block.rel_bias)[None, None, :, :]

    score = block.salience(normed, normed_prev)
    index, valid, _ = overwrite_selection(mx.stop_gradient(score), mx.stop_gradient(block.address(normed_prev)), window, slots, block.threshold)
    mem_k_flat, mem_v_flat = _gather_tokens(k_flat, index), _gather_tokens(v_flat, index)
    gate = mx.take_along_axis(score, index.reshape((bsz, seq_len * slots)), axis = 1).reshape((bsz, seq_len, slots))
    mem_valid = valid.astype(x.dtype)
    mem_extra = block.mem_bias[None, None, None, :] + log_sigmoid(gate)[..., None]

    mem_k = mem_k_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    mem_v = mem_v_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    mem_scores = mx.sum(q[:, :, None, :, :] * mem_k, axis = -1) * scale + mem_extra

    scores = mx.concatenate([local_scores, mem_scores], axis = 2)
    mask = mx.concatenate([mx.broadcast_to(local_valid[None], (bsz, seq_len, window)), mem_valid], axis = 2)[..., None]
    masked = mx.where(mask > 0.5, scores, mx.array(NEG, dtype = scores.dtype))
    weights = mx.softmax(masked, axis = 2) * mask
    weights = weights / mx.maximum(mx.sum(weights, axis = 2, keepdims = True), 1e-12)

    values = mx.concatenate([v_local, mem_v], axis = 2)
    ctx = mx.sum(weights[..., None] * values, axis = 2).reshape((bsz, seq_len, heads * head_dim))
    pred = x + block.out_proj(ctx)
    return pred + block.silu(block.ffn(block.ffn_norm(pred)))

def bank_selection(block: SalienceKVSWABlock, x: mx.array) -> tuple[mx.array, mx.array]:
    """`(index, valid)` of the salience-family bank of any block variant (for diagnostics): `(B, T, M)` each."""

    bsz = int(x.shape[0])
    normed = block.norm(x)
    normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
    score = block.salience(normed, normed_prev)
    if isinstance(block, OverwriteKVSWABlock):
        index, valid, _ = overwrite_selection(score, block.address(normed_prev), block.window, block.slots, block.threshold)
        return index, valid
    return salience_selection(score, block.window, block.slots)

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['salience_kv_ow'] = OverwriteKVSWABlock

_register()
