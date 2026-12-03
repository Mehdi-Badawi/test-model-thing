"""Label-free sparse admission and margin-gated replacement for the D#52 bank."""

from __future__ import annotations

import mlx.core as mx

from tmt.model.blocks import BLOCKS, Fields
from tmt.model.salience_kv_v2 import OverwriteKVSWABlock

BLOCK_KIND = 'salience_kv_unsup_sparse_ow'


def sparse_target(score, address, bank_score, bank_address, index, valid, threshold, margin, cutoff):
    """Choose the destination for one offer per row in either execution path."""
    sims = mx.where(valid, mx.sum(bank_address * address[..., None, :], axis=-1), -2.0)
    best = mx.argmax(sims, axis=-1)
    top = mx.max(sims, axis=-1)
    other = mx.arange(sims.shape[-1]) != best[..., None]
    second = mx.max(mx.where(other, sims, -2.0), axis=-1)
    overwrite = (top > threshold) & (top - second >= margin)

    lowest = mx.min(mx.where(valid, bank_score, float('inf')), axis=-1)
    victim = mx.argmax(mx.where(valid & (bank_score == lowest[..., None]), index, -1), axis=-1)
    empty = ~mx.all(valid, axis=-1)
    first_empty = mx.argmax(~valid, axis=-1)
    target = mx.where(overwrite, best, mx.where(empty, first_empty, victim))
    write = (score >= cutoff) & (overwrite | empty | (score > lowest))
    return target.astype(mx.int32), write


class UnsupervisedSparseOverwriteKVSWABlock(OverwriteKVSWABlock):
    """Admission rejects low-salience offers even if a slot is empty or matches."""

    def __init__(self, config, aux):
        super().__init__(config, aux)
        self.margin = config['kv_unsup_margin_milli'] / 1000
        self.cutoff = config['kv_unsup_cutoff_milli'] / 1000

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
            self.bank_filled > 0.5, self.threshold, self.margin, self.cutoff,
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


def sparse_selection(score, address, block):
    """Return (positions, validity) after each causally available offer."""
    batch, length = score.shape
    window, slots = block.window, block.slots
    index = mx.zeros((batch, slots), dtype=mx.int32)
    valid = mx.zeros_like(index).astype(mx.bool_)
    bank_score = mx.zeros((batch, slots), dtype=score.dtype)
    bank_address = mx.zeros((batch, slots, address.shape[-1]), dtype=address.dtype)
    positions, masks = [index] * min(window, length), [valid] * min(window, length)
    slot_ids = mx.arange(slots)
    for pos in range(length - window):
        cand_score, cand_address = score[:, pos], address[:, pos]
        target, write = sparse_target(
            cand_score, cand_address, bank_score, bank_address, index, valid, block.threshold, block.margin, block.cutoff,
        )
        hot = (slot_ids == target[:, None]) & write[:, None]
        index = mx.where(hot, pos, index)
        valid = valid | hot
        bank_score = mx.where(hot, cand_score[:, None], bank_score)
        bank_address = mx.where(hot[..., None], cand_address[:, None], bank_address)
        positions.append(index)
        masks.append(valid)
    return mx.stack(positions, axis=1), mx.stack(masks, axis=1)


def write_budget_loss(scores, eligible, cutoff, target_rate, *, hard_budget=False):
    """Penalize mean soft admission mass and deviation from an offer-rate budget."""
    mass = mx.sigmoid(2.0 * (scores - cutoff))
    offers = mx.maximum(eligible.sum(), 1)
    rate = mx.sum(mx.where(eligible, mass, 0.0)) / offers
    if hard_budget:
        realized = (eligible & (scores >= cutoff)).sum() / offers
        rate = rate + mx.stop_gradient(realized - rate)
    return (rate - target_rate) ** 2 + 0.02 * rate


BLOCKS[BLOCK_KIND] = UnsupervisedSparseOverwriteKVSWABlock
