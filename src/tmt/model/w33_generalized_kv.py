"""Context-window admission and a bag-aligned reader for non-adjacent bindings.

Counts, rarity, and embeddings are functions of the raw bytes only. Padding is the
zero id already used by the uniform successor weights. No marker, keyword, or
letter-class constant enters the writer or the reader.
"""

from collections import Counter, defaultdict
from math import log

import mlx.core as mx
import mlx.nn as nn

from tmt.model.w32b_retention_neural import weighted_mean

CONTEXT = 4
VOCAB = 256
_MIN_P = 1e-12


def normalized(vector):
    return vector / mx.sqrt(mx.maximum((vector * vector).sum(axis=-1, keepdims=True), 1e-12))


def ending_windows(tokens, width=CONTEXT):
    """Return the ``width`` bytes ending at each index, left-padded with zeros."""
    zeros = mx.zeros((tokens.shape[0], width - 1), dtype=tokens.dtype)
    padded = mx.concatenate([zeros, tokens], axis=1)
    length = tokens.shape[1]
    return mx.stack([padded[:, shift:shift + length] for shift in range(width)], axis=-1)


class ContextSurprise:
    """Witten-Bell surprise of a byte given its left context, fit with unit counts."""

    def __init__(self, streams, order=CONTEXT):
        counts = [defaultdict(Counter) for _ in range(order + 1)]
        for stream in streams:
            for end in range(1, len(stream)):
                nxt = stream[end]
                counts[0][b''][nxt] += 1
                for size in range(1, min(order, end) + 1):
                    counts[size][stream[end - size:end]][nxt] += 1
        self.order = order
        self.counts = counts
        self.totals = [{ctx: sum(row.values()) for ctx, row in level.items()} for level in counts]
        self.types = [{ctx: len(row) for ctx, row in level.items()} for level in counts]
        unigram = counts[0][b'']
        total = sum(unigram.values())
        self.unigram = [(unigram[byte] + 1) / (total + VOCAB) for byte in range(VOCAB)]
        rarity = [-log(prob) for prob in self.unigram]
        rarity[0] = 0.0
        self.rarity = rarity
        self.cutoff = None

    def probability(self, context, byte):
        if context == b'':
            return self.unigram[byte]
        level = len(context)
        row = self.counts[level].get(context)
        if row is None:
            return self.probability(context[1:], byte)
        total = self.totals[level][context]
        types = self.types[level][context]
        backed = self.probability(context[1:], byte)
        return (row[byte] + types * backed) / (total + types)

    def surprise(self, stream, end):
        size = min(self.order, end)
        prob = self.probability(stream[end - size:end], stream[end])
        return -log(max(prob, _MIN_P))

    def fit_cutoff(self, streams, window, rate):
        """Label-free write budget: the training quantile that admits ``rate`` of the offers."""
        if not 0 < rate < 1:
            raise ValueError('write rate must be in (0, 1)')
        sample = [
            self.surprise(stream, end)
            for stream in streams
            for end in range(window, len(stream))
        ]
        if len(sample) < 2:
            raise ValueError('cutoff requires at least two eligible training offers')
        sample.sort()
        pos = (1.0 - rate) * (len(sample) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(sample) - 1)
        mix = pos - lo
        self.cutoff = sample[lo] * (1.0 - mix) + sample[hi] * mix
        return self.cutoff

    def offers(self, streams, length):
        table = []
        for stream in streams:
            scores = [0.0] * length
            for end in range(1, min(len(stream), length)):
                scores[end] = self.surprise(stream, end)
            table.append(scores)
        return mx.array(table)


def overlap_scores(query_windows, slot_windows, rarity):
    """Rarity-weighted multiset intersection. Byte identity is not a fixed offset."""
    vocab = mx.arange(rarity.shape[0])

    def counts(windows):
        return (windows[..., None] == vocab).astype(mx.float32).sum(axis=-2)

    shared = mx.minimum(counts(query_windows)[..., None, :], counts(slot_windows))
    return (shared * rarity).sum(axis=-1)


def teacher_index(query_windows, slot_windows, slots, valid, rarity):
    """Newest sufficiently overlapping slot, or the null slot when nothing overlaps."""
    live = valid & (slots > 0)
    score = overlap_scores(query_windows, slot_windows, rarity)
    score = mx.where(live, score + slots.astype(mx.float32) * 1e-6, -1.0)
    best = mx.max(score, axis=-1)
    choice = mx.argmax(score, axis=-1)
    return mx.where(best > 0.0, choice, slots.shape[-1])


def _bag(embed, windows, rarity):
    weight = rarity[windows] * (windows != 0)
    return normalized((embed(windows) * weight[..., None]).sum(axis=-2))


class ContextReader(nn.Module):
    """Match a rarity-weighted bag of the left context and copy the stored byte."""

    def __init__(self, vocab, width):
        super().__init__()
        self.query = nn.Embedding(vocab, width)
        self.key = nn.Embedding(vocab, width)
        self.value = nn.Embedding(vocab, width)
        self.decode = nn.Linear(width, vocab, bias=False)
        self.log_scale = mx.array(3.0)
        self.null_cosine = mx.array(0.60)

    def values(self):
        return self.decode(self.value.weight)

    def addresses(self, tokens, rarity):
        """Bag of the bytes strictly before each offer. Position 0 has no context."""
        bags = _bag(self.key, ending_windows(tokens), rarity)
        zeros = mx.zeros((tokens.shape[0], 1, bags.shape[-1]))
        return mx.concatenate([zeros, bags[:, :-1]], axis=1)

    def representation_loss(self, tokens, rarity):
        windows = ending_windows(tokens)[:, :-1]
        successors = tokens[:, 1:]
        align = 1.0 - mx.sum(
            _bag(self.query, windows, rarity) * _bag(self.key, windows, rarity), axis=-1,
        )
        reconstruction = nn.losses.cross_entropy(self.values()[successors], successors)
        context = nn.losses.cross_entropy(self.decode(_bag(self.value, windows, rarity)), successors)
        return weighted_mean(align + reconstruction + context, successors)

    def _windows(self, tokens, rarity):
        return ending_windows(tokens), mx.stop_gradient(rarity)

    def attention_logits(self, tokens, positions, slots, valid, rarity):
        windows, rarity = self._windows(tokens, rarity)
        rows = mx.arange(tokens.shape[0])[:, None]
        query = _bag(self.query, windows[rows, positions], rarity)
        slot_rows = mx.arange(tokens.shape[0])[:, None, None]
        slot_windows = windows[slot_rows, mx.maximum(slots - 1, 0)]
        keys = _bag(self.key, slot_windows, rarity)
        cosine = mx.sum(query[..., None, :] * keys, axis=-1)
        lag = mx.maximum(positions[..., None] - slots, 0)
        scale = mx.exp(mx.clip(self.log_scale, 2.0, 4.0))
        memory = scale * cosine - mx.log1p(lag) / 2
        null = mx.broadcast_to(scale * mx.clip(self.null_cosine, 0.0, 1.0), (*positions.shape, 1))
        return mx.concatenate([mx.where(valid & (slots > 0), memory, -1e9), null], axis=-1)

    def distillation_loss(self, tokens, positions, slots, valid, rarity):
        inputs, successors = tokens[:, :-1], tokens[:, 1:]
        windows, rarity = self._windows(inputs, rarity)
        rows = mx.arange(inputs.shape[0])[:, None]
        slot_rows = mx.arange(inputs.shape[0])[:, None, None]
        teacher = mx.stop_gradient(teacher_index(
            windows[rows, positions],
            windows[slot_rows, mx.maximum(slots - 1, 0)],
            slots, valid, rarity,
        ))
        logits = self.attention_logits(inputs, positions, slots, valid, rarity)
        return weighted_mean(nn.losses.cross_entropy(logits, teacher), successors)

    def __call__(self, base_logits, tokens, positions, slots, valid, rarity):
        weights = mx.softmax(self.attention_logits(tokens, positions, slots, valid, rarity), axis=-1)
        rows = mx.arange(tokens.shape[0])[:, None, None]
        stored = mx.softmax(self.values(), axis=-1)[tokens[rows, mx.maximum(slots, 0)]]
        memory = mx.sum(weights[..., :-1, None] * stored, axis=-2)
        return memory + weights[..., -1, None] * mx.softmax(base_logits, axis=-1)
