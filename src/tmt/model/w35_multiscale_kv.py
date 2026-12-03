"""Overlap-resistant branch admission and a parameter-matched newest-match reader.

The writer has no learned weights. A byte type is eligible when its
count-weighted mean of ``p * -log p`` sits in the top gap cluster. An
occurrence is offered only when one of the preceding context bytes is a
training predecessor of that cluster (a witness). Digits that recur inside
overlap text without a witness stay at score 0.

The reader keeps one query, key, value table, and decoder. Among slots that
match the newest-match rule, the newer slot outranks any cosine gap. Its
parameter count matches the carried reader and the context reader.
"""

from collections import Counter, defaultdict
from math import log

import mlx.core as mx
import mlx.nn as nn

from tmt.model.w32b_retention_neural import weighted_mean

CONTEXT = 4
SUPPORT = 20
VOCAB = 256
ORDER = CONTEXT
WINDOW = 24


def normalized(vector):
    return vector / mx.sqrt(mx.maximum((vector * vector).sum(axis=-1, keepdims=True), 1e-12))


def ending_windows(tokens, width=CONTEXT):
    """Return the ``width`` bytes ending at each index, left-padded with zeros."""
    zeros = mx.zeros((tokens.shape[0], width - 1), dtype=tokens.dtype)
    padded = mx.concatenate([zeros, tokens], axis=1)
    length = tokens.shape[1]
    return mx.stack([padded[:, shift:shift + length] for shift in range(width)], axis=-1)


def overlap_scores(query_windows, slot_windows, rarity):
    """Rarity-weighted multiset intersection. Byte identity is not a fixed offset."""
    vocab = mx.arange(rarity.shape[0])

    def counts(windows):
        return (windows[..., None] == vocab).astype(mx.float32).sum(axis=-2)

    shared = mx.minimum(counts(query_windows)[..., None, :], counts(slot_windows))
    return (shared * rarity).sum(axis=-1)


def _bag(embed, windows, rarity):
    weight = rarity[windows] * (windows != 0)
    return normalized((embed(windows) * weight[..., None]).sum(axis=-2))


def _branch_utility(probability):
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return probability * -log(probability)


def _as_positions(slots):
    """Signed positions. Unsigned subtraction would wrap a zero slot to 2**32-1."""
    return slots.astype(mx.int64)


class BranchProfile:
    """Label-free admission from multi-order branch utility. No learned parameters."""

    def __init__(self, streams, support=SUPPORT, order=ORDER):
        if support < 2 or not 1 <= order <= CONTEXT:
            raise ValueError('branch profile support and order are outside the frozen range')
        counts = [defaultdict(Counter) for _ in range(order + 1)]
        streams = tuple(streams)
        for stream in streams:
            for end in range(1, len(stream)):
                nxt = stream[end]
                counts[0][b''][nxt] += 1
                for size in range(1, min(order, end) + 1):
                    counts[size][stream[end - size:end]][nxt] += 1
        self.support = support
        self.order = order
        numerator = [0.0] * VOCAB
        denominator = [0] * VOCAB
        for level in counts[1:]:
            for row in level.values():
                total = sum(row.values())
                if total < support:
                    continue
                for byte, count in row.items():
                    numerator[byte] += _branch_utility(count / total) * count
                    denominator[byte] += count
        self.profile = [
            numerator[byte] / denominator[byte] if denominator[byte] >= support else 0.0
            for byte in range(VOCAB)
        ]
        ranked = sorted({self.profile[byte] for byte in range(VOCAB) if denominator[byte] >= support}, reverse=True)
        if len(ranked) < 2:
            self.gap = 0.0
            self.cutoff = (ranked[0] + 1.0) if ranked else 1.0
        else:
            gap_at = max(range(len(ranked) - 1), key=lambda index: (ranked[index] - ranked[index + 1], -index))
            self.gap = ranked[gap_at] - ranked[gap_at + 1]
            self.cutoff = (ranked[gap_at] + ranked[gap_at + 1]) / 2.0
        self.admitted_types = sum(value >= self.cutoff for value in self.profile)
        witnesses = [0] * VOCAB
        for stream in streams:
            for end in range(1, len(stream)):
                if self.profile[stream[end]] < self.cutoff:
                    continue
                witnesses[stream[end - 1]] += 1
        self.witness = [1.0 if witnesses[byte] >= support else 0.0 for byte in range(VOCAB)]
        self.witness_types = int(sum(self.witness))
        unigram = counts[0][b'']
        total = sum(unigram.values()) or 1
        self.rarity = [0.0] * VOCAB
        for byte in range(1, VOCAB):
            self.rarity[byte] = -log((unigram[byte] + 1) / (total + VOCAB))

    def offers(self, streams, length):
        """Tied score 1 only for an admitted type that sees a witness in its left context."""
        table = []
        span = self.order
        for stream in streams:
            scores = [0.0] * length
            limit = min(len(stream), length)
            for end in range(1, limit):
                if self.profile[stream[end]] < self.cutoff:
                    continue
                start = max(0, end - span)
                if any(self.witness[stream[index]] for index in range(start, end)):
                    scores[end] = 1.0
            table.append(scores)
        return mx.array(table)


def teacher_index(query_windows, slot_windows, query_byte, predecessor, slots, valid, rarity, *, identity=True):
    """Newest positive overlap, or the newest exact predecessor when one exists.

    Overlap does not outrank a newer match. The null slot is returned when
    nothing qualifies. Slot arithmetic uses signed positions.
    """
    slots_i = _as_positions(slots)
    live = valid & (slots_i > 0)
    positive = live & (overlap_scores(query_windows, slot_windows, rarity) > 0)
    exact = live & (predecessor == query_byte[..., None])
    if identity:
        chosen = mx.where(mx.any(exact, axis=-1, keepdims=True), exact, positive)
    else:
        chosen = positive
    score = mx.where(chosen, slots_i, mx.array(-1, dtype=mx.int64))
    best = mx.max(score, axis=-1)
    choice = mx.argmax(score, axis=-1)
    return mx.where(best > 0, choice, slots.shape[-1])


class MultiScaleReader(nn.Module):
    """Newest matching slot, with the one-byte branch preferred when it hits."""

    def __init__(self, vocab, width):
        super().__init__()
        self.query = nn.Embedding(vocab, width)
        self.key = nn.Embedding(vocab, width)
        self.value = nn.Embedding(vocab, width)
        self.decode = nn.Linear(width, vocab, bias=False)
        self.log_scale = mx.array(3.0)
        self.null_cosine = mx.array(0.60)

    def byte_keys(self):
        return normalized(self.key.weight)

    def values(self):
        return self.decode(self.value.weight)

    def addresses(self, tokens, rarity):
        """Concatenate the preceding byte with the bag of bytes strictly before the offer."""
        rarity = mx.stop_gradient(rarity)
        previous = mx.concatenate([mx.zeros_like(tokens[:, :1]), tokens[:, :-1]], axis=1)
        one = normalized(self.key(previous))
        bags = _bag(self.key, ending_windows(tokens), rarity)
        pad = mx.zeros((tokens.shape[0], 1, bags.shape[-1]))
        bag = mx.concatenate([pad, bags[:, :-1]], axis=1)
        return normalized(mx.concatenate([one, bag], axis=-1))

    def representation_loss(self, tokens, rarity):
        previous, successors = tokens[:, :-1], tokens[:, 1:]
        identity_logits = 20.0 * normalized(self.query(previous)) @ self.byte_keys().T
        identity = nn.losses.cross_entropy(identity_logits, previous)
        windows = ending_windows(tokens)[:, :-1]
        align = 1.0 - mx.sum(
            _bag(self.query, windows, rarity) * _bag(self.key, windows, rarity), axis=-1,
        )
        reconstruction = nn.losses.cross_entropy(self.values()[successors], successors)
        context = nn.losses.cross_entropy(self.decode(_bag(self.value, windows, rarity)), successors)
        return weighted_mean(identity + align + reconstruction + context, successors)

    def _prepared(self, tokens, rarity, witness):
        rarity = mx.stop_gradient(rarity)
        if witness is None:
            return ending_windows(tokens), rarity, rarity
        gate = rarity * mx.stop_gradient(witness)
        return ending_windows(tokens), rarity, gate

    def attention_logits(self, tokens, positions, slots, valid, rarity, *, identity=True, witness=None):
        windows, rarity, gate = self._prepared(tokens, rarity, witness)
        rows = mx.arange(tokens.shape[0])[:, None]
        pos_i = _as_positions(positions)
        slot_i = _as_positions(slots)
        query_byte = tokens[rows, pos_i]
        one_query = normalized(self.query(query_byte))
        slot_rows = mx.arange(tokens.shape[0])[:, None, None]
        pred_at = mx.maximum(slot_i - 1, 0)
        predecessor = tokens[slot_rows, pred_at]
        one_key = normalized(self.key(predecessor))
        one = mx.sum(one_query[..., None, :] * one_key, axis=-1)
        query_bag = _bag(self.query, windows[rows, pos_i], rarity)
        slot_windows = windows[slot_rows, pred_at]
        key_bag = _bag(self.key, slot_windows, rarity)
        bag = mx.sum(query_bag[..., None, :] * key_bag, axis=-1)
        # Invalid and null slots carry a placeholder predecessor (position 0). They must
        # not count as an exact match, or one could suppress every valid overlap match.
        eligible = valid & (slot_i > 0)
        exact = eligible & (predecessor == query_byte[..., None])
        cosine = mx.where(exact, one, bag) if identity else bag
        scale = mx.exp(mx.clip(self.log_scale, 2.0, 4.0))
        # A one-step newer match beats any cosine gap inside the clipped scale.
        ranked = slot_i.astype(mx.float32) * (2.0 * scale + 1.0) + scale * cosine
        overlap = overlap_scores(windows[rows, pos_i], slot_windows, gate)
        positive = overlap > 0
        if identity:
            matched = mx.where(mx.any(exact, axis=-1, keepdims=True), exact, positive)
        else:
            matched = positive
        live = eligible & matched
        memory = mx.where(live, ranked, -1e9)
        null = mx.broadcast_to(scale * mx.clip(self.null_cosine, 0.0, 1.0), (*positions.shape, 1))
        return mx.concatenate([memory, null], axis=-1)

    def teachers(self, inputs, positions, slots, valid, rarity, witness=None):
        """The bag and identity teacher choices over ``inputs`` (null slot index is the last)."""
        windows, rarity, gate = self._prepared(inputs, rarity, witness)
        rows = mx.arange(inputs.shape[0])[:, None]
        slot_rows = mx.arange(inputs.shape[0])[:, None, None]
        slot_i = _as_positions(slots)
        pred_at = mx.maximum(slot_i - 1, 0)
        query_windows = windows[rows, _as_positions(positions)]
        slot_windows = windows[slot_rows, pred_at]
        query_byte = inputs[rows, _as_positions(positions)]
        predecessor = inputs[slot_rows, pred_at]
        bag_teacher = mx.stop_gradient(teacher_index(
            query_windows, slot_windows, query_byte, predecessor, slots, valid, gate, identity=False,
        ))
        identity_teacher = mx.stop_gradient(teacher_index(
            query_windows, slot_windows, query_byte, predecessor, slots, valid, gate, identity=True,
        ))
        return bag_teacher, identity_teacher

    def distillation_loss(self, tokens, positions, slots, valid, rarity, witness=None):
        inputs, successors = tokens[:, :-1], tokens[:, 1:]
        bag_teacher, identity_teacher = self.teachers(inputs, positions, slots, valid, rarity, witness)
        rarity = mx.stop_gradient(rarity)
        bag_logits = self.attention_logits(
            inputs, positions, slots, valid, rarity, identity=False, witness=witness,
        )
        identity_logits = self.attention_logits(
            inputs, positions, slots, valid, rarity, identity=True, witness=witness,
        )
        loss = nn.losses.cross_entropy(bag_logits, bag_teacher) + nn.losses.cross_entropy(identity_logits, identity_teacher)
        return weighted_mean(loss, successors)

    def __call__(self, base_logits, tokens, positions, slots, valid, rarity, *, window=WINDOW, witness=None):
        if type(window) is not int or window < 1:
            raise ValueError('causal window must be a positive integer')
        if (positions.ndim != 2 or slots.ndim != 3 or positions.shape != slots.shape[:-1]
                or valid.shape != slots.shape or valid.dtype != mx.bool_
                or not mx.issubdtype(positions.dtype, mx.integer)
                or not mx.issubdtype(slots.dtype, mx.integer)):
            raise ValueError('causal masking requires integer positions and a boolean slot mask of matching shape')
        pos_i = _as_positions(positions)
        slot_i = _as_positions(slots)
        cutoff = pos_i[..., None] - window
        live = valid & (slot_i > 0) & (slot_i <= cutoff) & (slot_i < tokens.shape[1])
        safe_slots = mx.where(live, slot_i, mx.zeros((), dtype=mx.int64))
        weights = mx.softmax(
            self.attention_logits(tokens, pos_i, safe_slots, live, rarity, witness=witness), axis=-1,
        )
        rows = mx.arange(tokens.shape[0])[:, None, None]
        stored = mx.softmax(self.values(), axis=-1)[tokens[rows, safe_slots]]
        memory = mx.sum(weights[..., :-1, None] * stored, axis=-2)
        return memory + weights[..., -1, None] * mx.softmax(base_logits, axis=-1)
