"""Token-level late-interaction routing over frozen model representations.

The caller supplies tokenized prose, including the warmup-only background bank.
No token positions, entity labels, or decoded text are used by the router.
"""
from __future__ import annotations

import mlx.core as mx


def _normalize(vectors):
    return vectors / mx.maximum(mx.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


class MaxSimRouter:
    """Compare salient per-token model vectors with enrolled token bags.

    ``model`` must remain frozen after construction. Each enrollment document
    is a prototype bag; deterministic farthest-first clustering assigns bags
    to slots without requiring names or labels. The score for a bag averages
    its token-wise maximum cosine to the query, less the matched query token's
    cosine to its nearest warmup-background token, weighted by ``background_weight``.
    Embedding contrast subtracts the stop-token embedding from each token
    embedding; unlike hidden-state mode, it is independent of context.
    """
    def __init__(self, model, slots, enrollment, background, *, top_tokens=4,
                 suppression=.98, background_weight=.25, threshold=.5, representation="hidden"):
        if not 1 <= slots <= len(enrollment) or top_tokens < 1:
            raise ValueError('invalid slot or token count')
        if not background or any(not row for row in (*enrollment, *background)):
            raise ValueError('enrollment and background rows must be nonempty')
        if not -1 <= suppression <= 1 or background_weight < 0:
            raise ValueError('invalid background parameters')
        if representation not in ("hidden", "embedding_contrast"):
            raise ValueError("invalid representation")
        self.model, self.slots = model, slots
        self.representation = representation
        self.top_tokens, self.suppression = top_tokens, suppression
        self.background_weight, self.threshold = background_weight, threshold
        self.background = mx.concatenate(self._features(background), axis=0)
        self.prototypes = [self._select(row)[0] for row in self._features(enrollment)]
        dim = self.background.shape[1]
        self._prototype_lengths = [len(row) for row in self.prototypes]
        self._padded = mx.stack([mx.concatenate([row, mx.zeros((top_tokens - len(row), dim))])
                                 for row in self.prototypes])
        self._mask = mx.arange(top_tokens)[None, :] < mx.array(self._prototype_lengths)[:, None]
        similarities = [[self._pair(a, b)[0] for b in self.prototypes] for a in self.prototypes]
        centers = [0]
        while len(centers) < slots:
            centers.append(min((i for i in range(len(enrollment)) if i not in centers),
                               key=lambda i: max(similarities[i][c] for c in centers)))
        self.assignments = [max(range(slots), key=lambda s: similarities[i][centers[s]])
                            for i in range(len(enrollment))]
        # Each chosen center owns its slot even when prototype bags tie.
        for slot, index in enumerate(centers):
            self.assignments[index] = slot
        mx.eval(self.background, self._padded, self._mask, *self.prototypes)

    def _features(self, rows):
        rows = [list(row) for row in rows]
        if any(not row for row in rows):
            raise ValueError('empty query row')
        if self.representation == "embedding_contrast":
            neutral = self.model.encoder(mx.array([256]))[0]
            return [_normalize(self.model.encoder(mx.array(row)) - neutral) for row in rows]
        features, _ = self.model.rollout_window(rows, reset=True, fast=False)
        return [_normalize(features[i, :len(row)]) for i, row in enumerate(rows)]

    def _select(self, tokens):
        background = mx.max(tokens @ self.background.T, axis=1)
        background_values = background.tolist()
        eligible = [i for i, value in enumerate(background_values) if value < self.suppression]
        eligible.sort(key=background_values.__getitem__)
        indices = eligible[:self.top_tokens]
        if not indices:
            return tokens[:0], background[:0]
        indices = mx.array(indices)
        return tokens[indices], background[indices]

    def _pair(self, prototype, query, background=None):
        if len(prototype) == 0 or len(query) == 0:
            return -1., 1., -1. - self.background_weight
        similarities = prototype @ query.T
        best = mx.argmax(similarities, axis=1)
        raw = mx.mean(mx.max(similarities, axis=1)).item()
        if background is None:
            background = mx.max(query @ self.background.T, axis=1)
        penalty = mx.mean(background[best]).item()
        return raw, penalty, raw - self.background_weight * penalty

    def scores(self, rows):
        """Return best prototype's raw cosine, background cosine and margin per row."""
        result = []
        for features in self._features(rows):
            query, background = self._select(features)
            if len(query):
                similarities = self._padded @ query.T
                nearest = mx.argmax(similarities, axis=-1)
                counts = mx.maximum(mx.array(self._prototype_lengths), 1)
                raw = mx.sum(mx.where(self._mask, mx.max(similarities, axis=-1), 0.), axis=-1) / counts
                bg = mx.sum(mx.where(self._mask, background[nearest], 0.), axis=-1) / counts
                values = mx.stack([raw, bg, raw - self.background_weight * bg], axis=-1).tolist()
                comparisons = [tuple(value) if length else (-1., 1., -1. - self.background_weight)
                               for value, length in zip(values, self._prototype_lengths, strict=True)]
            else:
                comparisons = [(-1., 1., -1. - self.background_weight)] * len(self.prototypes)
            index = max(range(len(comparisons)), key=lambda i: comparisons[i][2])
            raw, bg, score = comparisons[index]
            slot_cosines = [max((comparisons[i][0] for i, assignment in enumerate(self.assignments)
                                 if assignment == slot and len(self.prototypes[i]) and len(query)),
                                default=None) for slot in range(self.slots)]
            result.append({'cosine': raw, 'background_cosine': bg, 'score': score,
                           'slot_cosines': slot_cosines, 'slot': self.assignments[index],
                           'active': len(query) > 0 and len(self.prototypes[index]) > 0 and score >= self.threshold})
        return result

    def gates(self, rows):
        scores = self.scores(rows)
        return mx.array([[float(row['active'] and row['slot'] == slot) for slot in range(self.slots)]
                         for row in scores])
