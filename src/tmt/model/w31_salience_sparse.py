"""Sparse write admission and margin-gated replacement for the D#52 bank."""

from __future__ import annotations

import mlx.core as mx

from tmt.model.blocks import BLOCKS, Fields
from tmt.model.salience_kv import log_sigmoid
from tmt.model.salience_kv_v2 import OverwriteKVSWABlock

WRITE_LOGIT = 0.0
ADDRESS_MARGIN = 0.05


def sparse_target(score, address, bank_score, bank_address, index, valid, threshold):
    """Choose the destination for one offer per row in either execution path."""
    sims = mx.where(valid, mx.sum(bank_address * address[..., None, :], axis=-1), -2.0)
    best = mx.argmax(sims, axis=-1)
    top = mx.max(sims, axis=-1)
    other = mx.arange(sims.shape[-1]) != best[..., None]
    second = mx.max(mx.where(other, sims, -2.0), axis=-1)
    overwrite = (top > threshold) & (top - second >= ADDRESS_MARGIN)

    lowest = mx.min(mx.where(valid, bank_score, float('inf')), axis=-1)
    victim = mx.argmax(mx.where(valid & (bank_score == lowest[..., None]), index, -1), axis=-1)
    empty = ~mx.all(valid, axis=-1)
    first_empty = mx.argmax(~valid, axis=-1)
    target = mx.where(overwrite, best, mx.where(empty, first_empty, victim))
    write = (score >= WRITE_LOGIT) & (overwrite | empty | (score > lowest))
    return target.astype(mx.int32), write


class SparseOverwriteKVSWABlock(OverwriteKVSWABlock):
    """Admission rejects low-salience offers even if a slot is empty or matches."""

    def address(self, normed_prev: mx.array) -> mx.array:
        projected = self.k_prev_proj(normed_prev)
        squared_norm = mx.sum(projected * projected, axis=-1, keepdims=True)
        return projected / mx.sqrt(mx.maximum(squared_norm, 1e-12))

    def update_bank(self, cand_k, cand_v, cand_normed, cand_prev, cand_filled) -> Fields:
        pos = self.step_count[0] - float(self.window - 1)
        score = self.salience(cand_normed, cand_prev)
        address = self.address(cand_prev)
        target, write = sparse_target(
            score, address, self.bank_s, self.bank_a, self.bank_pos,
            self.bank_filled > 0.5, self.threshold,
        )
        hot = (mx.arange(self.slots) == target) & write & (cand_filled > 0.5)
        return {
            'bank_k': mx.where(hot[:, None], cand_k, self.bank_k),
            'bank_v': mx.where(hot[:, None], cand_v, self.bank_v),
            'bank_a': mx.where(hot[:, None], address, self.bank_a),
            'bank_s': mx.where(hot, score, self.bank_s),
            'bank_pos': mx.where(hot, pos, self.bank_pos),
            'bank_filled': mx.where(hot, 1.0, self.bank_filled),
        }


def sparse_selection(score, address, window, slots, threshold):
    """Return (positions, validity) after each causally available offer."""
    batch, length = score.shape
    index = mx.zeros((batch, slots), dtype=mx.int32)
    valid = mx.zeros_like(index).astype(mx.bool_)
    bank_score = mx.zeros((batch, slots), dtype=score.dtype)
    bank_address = mx.zeros((batch, slots, address.shape[-1]), dtype=address.dtype)
    positions, masks = [index] * min(window, length), [valid] * min(window, length)
    slot_ids = mx.arange(slots)
    for pos in range(length - window):
        cand_score, cand_address = score[:, pos], address[:, pos]
        target, write = sparse_target(
            cand_score, cand_address, bank_score, bank_address, index, valid, threshold,
        )
        hot = (slot_ids == target[:, None]) & write[:, None]
        index = mx.where(hot, pos, index)
        valid = valid | hot
        bank_score = mx.where(hot, cand_score[:, None], bank_score)
        bank_address = mx.where(hot[..., None], cand_address[:, None], bank_address)
        positions.append(index)
        masks.append(valid)
    return mx.stack(positions, axis=1), mx.stack(masks, axis=1)


def write_budget_loss(score, is_definition, eligible):
    """Balanced admission supervision plus L1 pressure on soft write mass."""
    negative = eligible & ~is_definition
    positive_loss = -mx.sum(mx.where(is_definition, log_sigmoid(score), 0.0))
    negative_loss = -mx.sum(mx.where(negative, log_sigmoid(-score), 0.0))
    mass = mx.sum(mx.where(eligible, mx.sigmoid(score), 0.0))
    return (
        positive_loss / mx.maximum(is_definition.sum(), 1)
        + negative_loss / mx.maximum(negative.sum(), 1)
        + 0.1 * mass / mx.maximum(eligible.sum(), 1)
    )


def address_margin_loss(addresses, symbols):
    """Pull matching definition addresses together and separate distinct keys."""
    similarity = addresses @ addresses.swapaxes(-1, -2)
    n = symbols.shape[-1]
    valid = symbols >= 0
    ordered = mx.arange(n)[:, None] > mx.arange(n)[None, :]
    pairs = valid[:, :, None] & valid[:, None, :] & ordered
    same = symbols[:, :, None] == symbols[:, None, :]
    loss = mx.where(same, mx.maximum(0.99 - similarity, 0.0), mx.maximum(similarity - 0.75, 0.0))
    return mx.sum(mx.where(pairs, loss, 0.0)) / mx.maximum(pairs.sum(), 1)


BLOCKS['salience_kv_sparse_ow'] = SparseOverwriteKVSWABlock
