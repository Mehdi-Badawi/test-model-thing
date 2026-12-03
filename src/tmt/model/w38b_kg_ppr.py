"""Causal byte models for the Wave 38b factorial comparison."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.modern_blocks import GatedDeltaNetBlock, _unit
from tmt.model.salience_kv import LOCAL_WINDOW, SalienceKVSWABlock, _gather_tokens, log_sigmoid, salience_selection
from tmt.ops.salience import salience_attention
from tmt.util.validation import ValidationError

ARMS = ('gdn_base', 'gdn_ppr_gated', 'gdn_salience_kv', 'gdn_ppr_salience_kv')
VOCAB = 257
DIM = 24
RANK = 4
# Adjust the active residual MLP width to pay for each optional reader.
WIDTHS = (128, 100, 105, 77)
PARAM_COUNTS = (21619, 21623, 21621, 21625)
ALPHA = 0.85


def gdn_forward(block, hidden, final_only):
    """Batched GDN with the repository's delta transition and zero initial state."""
    normed = block.norm(hidden)
    q, k = _unit(block.q_proj(normed)), _unit(block.k_proj(normed))
    v, beta = block.v_proj(normed), mx.sigmoid(block.beta_proj(normed))[..., None]
    erase = mx.sigmoid(block.decay_logit) * (mx.eye(RANK) - beta * k[..., :, None] * k[..., None, :])
    write = beta * v[..., :, None] * k[..., None, :]
    # Inclusive associative scan of affine maps M -> M @ erase + write.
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


def kv_retrieval(block, hidden, positions, bridge):
    """Read the standard top-salience bank with a PPR-conditioned query."""
    batch = hidden.shape[0]
    normed = block.norm(hidden)
    previous = mx.concatenate((mx.zeros_like(normed[:, :1]), normed[:, :-1]), axis=1)
    keys = block.k_proj(normed) + block.k_prev_proj(previous)
    values = block.v_proj(normed)
    query = hidden[:, positions] + bridge
    q = block.q_proj(block.norm(query)).reshape(batch, positions.size, block.num_heads, block.head_dim)
    local = positions[:, None] - mx.arange(block.window)[None, :]
    local_valid = mx.broadcast_to(local[None] >= 0, (batch, *local.shape))
    local = mx.maximum(local, 0)
    score = block.salience(normed, previous)
    index, valid = salience_selection(mx.stop_gradient(score), block.window, block.slots)
    index, valid = index[:, positions], valid[:, positions]
    bias = block.mem_bias + log_sigmoid(_gather_tokens(score[..., None], index))

    def split_heads(x):
        return x.reshape(*x.shape[:-1], block.num_heads, block.head_dim)

    ctx = salience_attention(
        q, split_heads(keys[:, local]), split_heads(values[:, local]), block.rel_bias.T, local_valid,
        split_heads(_gather_tokens(keys, index)), split_heads(_gather_tokens(values, index)), bias, valid,
    )
    readout = block.out_proj(ctx)
    return readout + block.silu(block.ffn(block.ffn_norm(query + readout)))


class LearnedPPR(nn.Module):
    """Two relation-conditioned transitions on a graph of hidden prefix spans."""

    def __init__(self):
        super().__init__()
        self.source = nn.Linear(DIM, 10, bias=False)
        self.destination = nn.Linear(DIM, 10, bias=False)
        self.relation = nn.Linear(DIM, 10, bias=False)
        self.value = nn.Linear(DIM, DIM, bias=False)
        self.gate = nn.Linear(DIM + 1, 1)
        self.depth = nn.Linear(DIM, 1)
        self.norm = nn.LayerNorm(DIM, affine=False)
        self.recency = mx.array(0.0)

    def __call__(self, spans, hidden, positions):
        current, previous, earlier = spans
        source = _unit(self.source(earlier))
        destination = _unit(self.destination(current))
        relation = _unit(self.relation(previous))
        # Query span is (source, relation 1, relation 2 / stop marker).
        first = source[:, positions] @ source.swapaxes(-1, -2)
        first += relation[:, positions] @ relation.swapaxes(-1, -2)
        transition = destination @ source.swapaxes(-1, -2)
        second = _unit(self.relation(current[:, positions])) @ relation.swapaxes(-1, -2)
        index = mx.arange(current.shape[1])
        age = positions[:, None] - index[None, :]
        allowed = (age >= LOCAL_WINDOW) & (index[None, :] >= 2)
        freshness = mx.exp(self.recency) * (index / 64)
        pair = masked_distribution(6 * (transition[:, None] + second[:, :, None, :]) + freshness, allowed[:, None, :])
        one = masked_distribution(6 * first + freshness, allowed)
        two = (one[:, :, None, :] @ pair)[:, :, 0, :]
        query = hidden[:, positions]
        depth = mx.sigmoid(self.depth(query))
        walk = (1 - depth) * (ALPHA * (1 - ALPHA)) * one + depth * ALPHA**2 * two
        concentration = (1 - depth) * mx.max(one, axis=-1, keepdims=True) + depth * mx.max(two, axis=-1, keepdims=True)
        confidence = mx.sigmoid(self.gate(mx.concatenate((query, concentration), axis=-1))) * concentration
        value = self.value(current)
        return confidence * self.norm(walk @ value), confidence


class RecallModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        width = WIDTHS[ARMS.index(arm)]
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.context = nn.Linear(3 * DIM, DIM)
        self.gdn = GatedDeltaNetBlock({'dim': DIM, 'rank': RANK, 'spread': 4096}, {})
        self.expand = nn.Linear(DIM, width, bias=False)
        self.contract = nn.Linear(width, DIM, bias=False)
        self.norm = nn.LayerNorm(DIM)
        self.decoder = nn.Linear(DIM, VOCAB)
        self.ppr = LearnedPPR() if 'ppr' in arm else None
        self.kv = SalienceKVSWABlock({'dim': DIM, 'swa_heads': 1, 'swa_head_dim': 3}, {}) if 'kv' in arm else None

    def encode(self, tokens):
        current = self.embedding(tokens)
        padded = mx.pad(current, [(0, 0), (2, 0), (0, 0)])
        spans = (current, padded[:, 1:-1], padded[:, :-2])
        return spans, current + self.context(mx.concatenate(spans, axis=-1))

    def retrieval(self, spans, hidden, final_only):
        start = hidden.shape[1] - 1 if final_only else 0
        positions = mx.arange(start, hidden.shape[1])
        query = hidden[:, start:]
        ppr, confidence = mx.zeros_like(query), mx.zeros_like(query[..., :1])
        if self.ppr is not None:
            # Chunk the full causal prose pass to bound query-by-edge-by-edge memory.
            chunks = [self.ppr(spans, hidden, positions[i:i + 8]) for i in range(0, positions.size, 8)]
            ppr, confidence = (mx.concatenate(part, axis=1) for part in zip(*chunks, strict=True))
        kv = mx.zeros_like(query)
        if self.kv is not None:
            kv = kv_retrieval(self.kv, hidden, positions, ppr)
            if self.ppr is not None:
                kv = confidence * kv
        return ppr, kv

    def __call__(self, tokens, *, final_only):
        spans, hidden = self.encode(tokens)
        ppr, kv = self.retrieval(spans, hidden, final_only)
        residual = gdn_forward(self.gdn, hidden, final_only) + ppr + kv
        return self.decoder(self.norm(residual + self.contract(nn.silu(self.expand(residual)))))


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
