"""Small replay memory selected by observed next-token surprisal.

The selection rule uses only token equality and model probabilities.  It has no
knowledge of vocabulary IDs, delimiters, textual structure, or token positions.
"""
from __future__ import annotations

from array import array
import math
import sys

import mlx.core as mx


def mean_surprisal(logits, targets):
    """Mean next-token NLL for one observed document, in natural units."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0] or not targets.shape[0]:
        raise ValueError('expected one nonempty target for each logit row')
    nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
    return mx.mean(nll)


class SalienceReplay:
    """Retain up to ``capacity`` distinct observed token sequences by NLL.

    Ties favor earlier observations. Scores are measured on arrival and are not
    comparable across different models or calibrated across time.  This is an
    experimental heuristic, not an estimate of a fact's importance.
    """
    def __init__(self, capacity, seed):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError('capacity must be a positive integer')
        self.capacity = capacity
        self.rng_state = (int(seed) & 0xffffffff) or 1
        self.items = []

    def observe(self, tokens, salience):
        tokens = array('I', tokens)
        score = float(salience)
        if not tokens or not math.isfinite(score):
            raise ValueError('observation requires tokens and finite salience')
        for index, (old, _) in enumerate(self.items):
            if old == tokens:
                self.items[index] = (tokens, score)
                return
        if len(self.items) < self.capacity:
            self.items.append((tokens, score))
        else:
            index = min(range(len(self.items)), key=lambda i: self.items[i][1])
            if score > self.items[index][1]:
                self.items[index] = (tokens, score)

    def sample(self):
        if not self.items:
            raise ValueError('cannot replay before an observation')
        # Small state, independent of token IDs and document content.
        state = self.rng_state
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        self.rng_state = state
        return tuple(self.items[state % len(self.items)][0])

    def resident_bytes(self):
        """Estimate owned Python objects, including packed token storage."""
        return (sys.getsizeof(self) + sys.getsizeof(self.__dict__) + sys.getsizeof(self.rng_state)
                + sys.getsizeof(self.items) + sum(sys.getsizeof(entry) + sys.getsizeof(entry[0])
                                                 + sys.getsizeof(entry[1]) for entry in self.items))
