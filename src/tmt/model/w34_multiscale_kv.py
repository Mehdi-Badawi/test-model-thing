"""Tied branch-cluster admission and a parameter-matched two-scale reader.

The writer has no learned weights. It scores each byte by the count-weighted
mean of ``p * -log p`` under supported left contexts of length 1 through 4.
That product is zero for a deterministic continuation and for a rare spike, and
it peaks on a moderate branch. A single gap in the training profile distribution
sets the cutoff. Admitted bytes share one tied score, so a full bank changes
only when addresses match.

The reader reuses one query, key, and value table for a one-byte identity and a
four-byte rarity-weighted bag. Its parameter count matches the carried reader
and the context reader.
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


class BranchProfile:
    """Label-free admission from multi-order branch utility. No learned parameters."""

    def __init__(self, streams, support=SUPPORT, order=ORDER):
        if support < 2 or not 1 <= order <= CONTEXT:
            raise ValueError('branch profile support and order are outside the frozen range')
        counts = [defaultdict(Counter) for _ in range(order + 1)]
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
        unigram = counts[0][b'']
        total = sum(unigram.values()) or 1
        self.rarity = [0.0] * VOCAB
        for byte in range(1, VOCAB):
            self.rarity[byte] = -log((unigram[byte] + 1) / (total + VOCAB))

    def offers(self, streams, length):
        """Tied score: 1 inside the top cluster, 0 outside. Past bytes do not see the future."""
        table = []
        for stream in streams:
            scores = [0.0] * length
            for end in range(1, min(len(stream), length)):
                if self.profile[stream[end]] >= self.cutoff:
                    scores[end] = 1.0
            table.append(scores)
        return mx.array(table)


def teacher_index(query_windows, slot_windows, query_byte, predecessor, slots, valid, rarity, *, identity=True):
    """Rank by weighted overlap, with an identity bonus and a small recency term."""
    live = valid & (slots > 0)
    bag = overlap_scores(query_windows, slot_windows, rarity)
    one = predecessor == query_byte[..., None]
    score = bag + (mx.where(one, 1.0e3, 0.0) if identity else 0.0)
    score = mx.where(live, score + slots.astype(mx.float32) * 1e-6, -1.0)
    best = mx.max(score, axis=-1)
    choice = mx.argmax(score, axis=-1)
    return mx.where(best > 0.0, choice, slots.shape[-1])


class MultiScaleReader(nn.Module):
    """Use the one-byte cosine on an exact predecessor hit, otherwise the bag cosine."""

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

    def _prepared(self, tokens, rarity):
        return ending_windows(tokens), mx.stop_gradient(rarity)

    def attention_logits(self, tokens, positions, slots, valid, rarity, *, identity=True):
        windows, rarity = self._prepared(tokens, rarity)
        rows = mx.arange(tokens.shape[0])[:, None]
        query_byte = tokens[rows, positions]
        one_query = normalized(self.query(query_byte))
        slot_rows = mx.arange(tokens.shape[0])[:, None, None]
        predecessor = tokens[slot_rows, mx.maximum(slots - 1, 0)]
        one_key = normalized(self.key(predecessor))
        one = mx.sum(one_query[..., None, :] * one_key, axis=-1)
        query_bag = _bag(self.query, windows[rows, positions], rarity)
        slot_windows = windows[slot_rows, mx.maximum(slots - 1, 0)]
        key_bag = _bag(self.key, slot_windows, rarity)
        bag = mx.sum(query_bag[..., None, :] * key_bag, axis=-1)
        exact = predecessor == query_byte[..., None]
        cosine = mx.where(exact, one, bag) if identity else bag
        lag = mx.maximum(positions[..., None] - slots, 0)
        scale = mx.exp(mx.clip(self.log_scale, 2.0, 4.0))
        memory = scale * cosine - mx.log1p(lag) / 2
        null = mx.broadcast_to(scale * mx.clip(self.null_cosine, 0.0, 1.0), (*positions.shape, 1))
        return mx.concatenate([mx.where(valid & (slots > 0), memory, -1e9), null], axis=-1)

    def distillation_loss(self, tokens, positions, slots, valid, rarity):
        inputs, successors = tokens[:, :-1], tokens[:, 1:]
        windows, rarity = self._prepared(inputs, rarity)
        rows = mx.arange(inputs.shape[0])[:, None]
        slot_rows = mx.arange(inputs.shape[0])[:, None, None]
        query_windows = windows[rows, positions]
        slot_windows = windows[slot_rows, mx.maximum(slots - 1, 0)]
        query_byte = inputs[rows, positions]
        predecessor = inputs[slot_rows, mx.maximum(slots - 1, 0)]
        bag_teacher = mx.stop_gradient(teacher_index(
            query_windows, slot_windows, query_byte, predecessor, slots, valid, rarity, identity=False,
        ))
        identity_teacher = mx.stop_gradient(teacher_index(
            query_windows, slot_windows, query_byte, predecessor, slots, valid, rarity, identity=True,
        ))
        bag_logits = self.attention_logits(inputs, positions, slots, valid, rarity, identity=False)
        identity_logits = self.attention_logits(inputs, positions, slots, valid, rarity, identity=True)
        loss = nn.losses.cross_entropy(bag_logits, bag_teacher) + nn.losses.cross_entropy(identity_logits, identity_teacher)
        return weighted_mean(loss, successors)

    def __call__(self, base_logits, tokens, positions, slots, valid, rarity, *, window=WINDOW):
        if type(window) is not int or window < 1:
            raise ValueError('causal window must be a positive integer')
        if (positions.ndim != 2 or slots.ndim != 3 or positions.shape != slots.shape[:-1]
                or valid.shape != slots.shape or valid.dtype != mx.bool_
                or not mx.issubdtype(positions.dtype, mx.integer)
                or not mx.issubdtype(slots.dtype, mx.integer)):
            raise ValueError('causal masking requires integer positions and a boolean slot mask of matching shape')
        # Cast before subtraction so early queries cannot underflow unsigned indices.
        cutoff = positions.astype(mx.int64)[..., None] - window
        live = valid & (slots > 0) & (slots <= cutoff) & (slots < tokens.shape[1])
        safe_slots = mx.where(live, slots, 0)
        weights = mx.softmax(self.attention_logits(tokens, positions, safe_slots, live, rarity), axis=-1)
        rows = mx.arange(tokens.shape[0])[:, None, None]
        stored = mx.softmax(self.values(), axis=-1)[tokens[rows, safe_slots]]
        memory = mx.sum(weights[..., :-1, None] * stored, axis=-2)
        return memory + weights[..., -1, None] * mx.softmax(base_logits, axis=-1)
