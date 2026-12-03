"""Raw transition admission and differentiable reads from a causal sparse bank."""

from collections import Counter, defaultdict
from math import log

import mlx.core as mx
import mlx.nn as nn

from tmt.model.w32_reader_alignment import uniform_byte_weights


class TransitionUtility:
    """Estimate the payoff of caching a byte that the local context leaves uncertain."""

    def __init__(self, streams, *, support=20):
        counts = defaultdict(Counter)
        for stream in streams:
            for end in range(1, len(stream)):
                for order in range(1, min(end, 3) + 1):
                    counts[stream[end - order:end]][stream[end]] += 1
        totals = {context: sum(row.values()) for context, row in counts.items()}
        self.scores = {}
        for context, row in counts.items():
            total = totals[context]
            if total < support:
                continue
            short = context[-1:]
            marginal = counts[short]
            marginal_total = totals[short]
            overlap = sum(min(count / total, marginal[byte] / marginal_total) for byte, count in row.items())
            reliability = total / (total + support)
            self.scores[context] = {
                byte: -log(count / total) * min(count / total, marginal[byte] / marginal_total)
                * overlap * reliability
                for byte, count in row.items()
            }

    def offers(self, streams, length):
        """Score each offer using only the bytes up to and including that offer."""
        batch = []
        for stream in streams:
            scores = [0.0] * length
            for end in range(1, min(len(stream), length)):
                for order in range(min(end, 3), 0, -1):
                    row = self.scores.get(stream[end - order:end])
                    if row is not None:
                        scores[end] = row.get(stream[end], 0.0)
                        break
            batch.append(scores)
        return mx.array(batch)


def normalized(vector):
    return vector / mx.sqrt(mx.maximum((vector * vector).sum(axis=-1, keepdims=True), 1e-12))


def weighted_mean(loss, successors):
    weights = uniform_byte_weights(successors)
    return mx.sum(loss * weights) / mx.maximum(weights.sum(), 1)


class NeuralReader(nn.Module):
    """Learn distinct query and key projections and a byte value decoder."""

    def __init__(self, vocab, width):
        super().__init__()
        self.query = nn.Embedding(vocab, width)
        self.key = nn.Embedding(vocab, width)
        self.value = nn.Embedding(vocab, width)
        self.decode = nn.Linear(width, vocab, bias=False)
        self.log_scale = mx.array(3.0)
        self.null_cosine = mx.array(0.60)

    def keys(self):
        return normalized(self.key.weight)

    def values(self):
        return self.decode(self.value.weight)

    def representation_loss(self, tokens):
        previous, successors = tokens[:, :-1], tokens[:, 1:]
        match = 20.0 * normalized(self.query(previous)) @ self.keys().T
        identity = nn.losses.cross_entropy(match, previous)
        reconstruction = nn.losses.cross_entropy(self.values()[successors], successors)
        return weighted_mean(identity + reconstruction, successors)

    def attention_logits(self, tokens, positions, slots, valid):
        rows = mx.arange(tokens.shape[0])[:, None]
        query = normalized(self.query(tokens[rows, positions]))
        predecessor = tokens[rows[..., None], mx.maximum(slots - 1, 0)]
        keys = self.keys()[predecessor]
        cosine = mx.sum(query[..., None, :] * keys, axis=-1)
        lag = mx.maximum(positions[..., None] - slots, 0)
        scale = mx.exp(mx.clip(self.log_scale, 2.0, 4.0))
        memory = scale * cosine - mx.log1p(lag) / 2
        null = mx.broadcast_to(scale * mx.clip(self.null_cosine, 0.0, 1.0), (*positions.shape, 1))
        return mx.concatenate([mx.where(valid & (slots > 0), memory, -1e9), null], axis=-1)

    def distillation_loss(self, tokens, positions, slots, valid):
        """Supervise the pointer with a raw-prefix teacher only during training."""
        rows = mx.arange(tokens.shape[0])[:, None]
        inputs, successors = tokens[:, :-1], tokens[:, 1:]
        query = inputs[rows, positions]
        predecessor = inputs[rows[..., None], mx.maximum(slots - 1, 0)]
        matches = valid & (slots > 0) & (predecessor == query[..., None])
        teacher = mx.argmax(mx.where(matches, slots, -1), axis=-1)
        teacher = mx.where(mx.any(matches, axis=-1), teacher, slots.shape[-1])
        logits = self.attention_logits(inputs, positions, slots, valid)
        return weighted_mean(nn.losses.cross_entropy(logits, teacher), successors)

    def __call__(self, base_logits, tokens, positions, slots, valid):
        weights = mx.softmax(self.attention_logits(tokens, positions, slots, valid), axis=-1)
        rows = mx.arange(tokens.shape[0])[:, None, None]
        values = mx.softmax(self.values(), axis=-1)[tokens[rows, slots]]
        memory = mx.sum(weights[..., :-1, None] * values, axis=-2)
        return memory + weights[..., -1, None] * mx.softmax(base_logits, axis=-1)
