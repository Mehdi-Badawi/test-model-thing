"""Causal GDN and gated PPR arms for the Wave 40 preservation comparison."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.modern_blocks import GatedDeltaNetBlock, _unit
from tmt.model.salience_kv import LOCAL_WINDOW
from tmt.util.validation import ValidationError

ARMS = ('gdn_base', 'gdn_ppr_unreg', 'gdn_ppr_prose_cal', 'gdn_ppr_entropy_gated')
VOCAB = 257
DIM = 24
RANK = 4
# Residual MLP widths pay for the PPR reader so the four arms stay within 2%.
WIDTHS = (128, 100, 100, 100)
PARAM_COUNTS = (21619, 21623, 21623, 21597)
GATE_SCALE = 20.0
PEAK_CENTER = 0.40
ENTROPY_SCALE = 2.0
ALPHA = 0.85
SCORE_SCALE = 6.0
RECENCY_DIVISOR = 64.0
CHUNK = 8


def gdn_forward(block, hidden, final_only):
    """Batched GDN with the repository's delta transition and zero initial state."""
    normed = block.norm(hidden)
    q, k = _unit(block.q_proj(normed)), _unit(block.k_proj(normed))
    v, beta = block.v_proj(normed), mx.sigmoid(block.beta_proj(normed))[..., None]
    erase = mx.sigmoid(block.decay_logit) * (mx.eye(RANK) - beta * k[..., :, None] * k[..., None, :])
    write = beta * v[..., :, None] * k[..., None, :]
    stride = 1
    while stride < hidden.shape[1]:
        write = mx.concatenate((write[:, :stride], write[:, :-stride] @ erase[:, stride:] + write[:, stride:]), axis=1)
        erase = mx.concatenate((erase[:, :stride], erase[:, :-stride] @ erase[:, stride:]), axis=1)
        stride *= 2
    if final_only:
        hidden, write, q = hidden[:, -1:], write[:, -1:], q[:, -1:]
    residual = hidden + block.out_proj((write @ q[..., None])[..., 0])
    return residual + block.silu(block.ffn(block.ffn_norm(residual)))


def masked_distribution(scores, allowed):
    return mx.softmax(mx.where(allowed, scores, -1e9), axis=-1) * allowed


def _walk_parts(module, spans, hidden, positions):
    current, previous, earlier = spans
    source = _unit(module.source(earlier))
    destination = _unit(module.destination(current))
    relation = _unit(module.relation(previous))
    first = source[:, positions] @ source.swapaxes(-1, -2)
    first += relation[:, positions] @ relation.swapaxes(-1, -2)
    transition = destination @ source.swapaxes(-1, -2)
    second = _unit(module.relation(current[:, positions])) @ relation.swapaxes(-1, -2)
    index = mx.arange(current.shape[1])
    age = positions[:, None] - index[None, :]
    allowed = (age >= LOCAL_WINDOW) & (index[None, :] >= 2)
    freshness = mx.exp(module.recency) * (index / RECENCY_DIVISOR)
    pair = masked_distribution(
        SCORE_SCALE * (transition[:, None] + second[:, :, None, :]) + freshness, allowed[:, None, :],
    )
    one = masked_distribution(SCORE_SCALE * first + freshness, allowed)
    two = (one[:, :, None, :] @ pair)[:, :, 0, :]
    query = hidden[:, positions]
    depth = mx.sigmoid(module.depth(query))
    mix = (1.0 - depth) * one + depth * two
    walk = (1.0 - depth) * (ALPHA * (1.0 - ALPHA)) * one + depth * (ALPHA ** 2) * two
    concentration = (1.0 - depth) * mx.max(one, axis=-1, keepdims=True) + depth * mx.max(two, axis=-1, keepdims=True)
    peak = mx.max(mix, axis=-1, keepdims=True)
    safe = mx.maximum(mix, 1e-12)
    entropy = -mx.sum(mix * mx.log(safe), axis=-1, keepdims=True)
    support = mx.maximum(mx.sum(allowed, axis=-1, keepdims=True), 1.0)
    norm_entropy = entropy / mx.log(mx.maximum(support, 2.0))
    return query, walk, concentration, peak, norm_entropy


class LearnedPPR(nn.Module):
    """Two-step relation-conditioned walk with a learned or entropy gate."""

    def __init__(self, entropy):
        super().__init__()
        self.entropy = bool(entropy)
        self.source = nn.Linear(DIM, 10, bias=False)
        self.destination = nn.Linear(DIM, 10, bias=False)
        self.relation = nn.Linear(DIM, 10, bias=False)
        self.value = nn.Linear(DIM, DIM, bias=False)
        self.gate = None if self.entropy else nn.Linear(DIM + 1, 1)
        self.depth = nn.Linear(DIM, 1)
        self.norm = nn.LayerNorm(DIM, affine=False)
        self.recency = mx.array(0.0)

    def __call__(self, spans, hidden, positions):
        query, walk, concentration, peak, norm_entropy = _walk_parts(self, spans, hidden, positions)
        if self.entropy:
            logit = GATE_SCALE * (peak - PEAK_CENTER) - ENTROPY_SCALE * norm_entropy
            openness = mx.sigmoid(logit)
        else:
            logit = self.gate(mx.concatenate((query, concentration), axis=-1))
            openness = mx.sigmoid(logit) * concentration
        return openness * self.norm(walk @ self.value(spans[0])), openness, logit


class RecallModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValidationError(f'unknown arm {arm}')
        self.arm = arm
        width = WIDTHS[ARMS.index(arm)]
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.context = nn.Linear(3 * DIM, DIM)
        self.gdn = GatedDeltaNetBlock({'dim': DIM, 'rank': RANK, 'spread': 4096}, {})
        self.expand = nn.Linear(DIM, width, bias=False)
        self.contract = nn.Linear(width, DIM, bias=False)
        self.norm = nn.LayerNorm(DIM)
        self.decoder = nn.Linear(DIM, VOCAB)
        self.ppr = None if arm == 'gdn_base' else LearnedPPR(entropy=arm == 'gdn_ppr_entropy_gated')

    def encode(self, tokens):
        current = self.embedding(tokens)
        padded = mx.pad(current, [(0, 0), (2, 0), (0, 0)])
        spans = (current, padded[:, 1:-1], padded[:, :-2])
        return spans, current + self.context(mx.concatenate(spans, axis=-1))

    def _read(self, spans, hidden, final_only):
        start = hidden.shape[1] - 1 if final_only else 0
        positions = mx.arange(start, hidden.shape[1])
        query = hidden[:, start:]
        if self.ppr is None:
            zeros = mx.zeros_like(query[..., :1])
            return mx.zeros_like(query), zeros, zeros
        parts = [self.ppr(spans, hidden, positions[i:i + CHUNK]) for i in range(0, positions.size, CHUNK)]
        return (mx.concatenate(part, axis=1) for part in zip(*parts, strict=True))

    def __call__(self, tokens, *, final_only, return_gate=False):
        spans, hidden = self.encode(tokens)
        read, openness, logit = self._read(spans, hidden, final_only)
        residual = gdn_forward(self.gdn, hidden, final_only) + read
        logits = self.decoder(self.norm(residual + self.contract(nn.silu(self.expand(residual)))))
        if return_gate:
            return logits, openness, logit
        return logits


def parameter_count(model):
    return sum(value.size for _, value in tree_flatten(model.trainable_parameters()))


def validate_parameter_match(counts):
    if type(counts) is not tuple and type(counts) is not list:
        raise ValidationError('parameter counts must be a plain tuple or list')
    frozen = tuple(counts)
    if len(frozen) != len(ARMS) or any(type(value) is not int or value <= 0 for value in frozen):
        raise ValidationError('expected four positive integer parameter counts')
    if (max(frozen) - min(frozen)) * 50 > min(frozen):
        raise ValidationError('parameter spread exceeds 2%')
    return frozen
