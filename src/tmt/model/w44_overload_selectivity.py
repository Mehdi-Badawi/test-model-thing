"""Wave 44 byte models for capacity-limited recall and prose modeling."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.blocks import TMT0Block
from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn', 'gdn_salience_kv_e2e', 'gdn_salience_kv_sup',
    'tmt0_swa', 'tmt0_swa_salience_kv_sup', 'tmt0_global_attn',
)
DIM = 24
VOCAB = 257
WINDOW = 32
SLOTS = 8
SUPERVISED = ('gdn_salience_kv_sup', 'tmt0_swa_salience_kv_sup')
BANK_ARMS = ('gdn_salience_kv_e2e', *SUPERVISED)
GDN_BANK_ARMS = BANK_ARMS[:2]
RECENCY = 0.004
KEY_DIM = 10
BANK_CHUNK = 32
MAX_PARAM_SPREAD = 0.02
SPREAD = 128
GDN_RANK = 6
PREVIOUS_WEIGHT = 0.5
EMBEDDING_SCALE = 0.2
QUERY_WEIGHT = 1.0
PROSE_WEIGHT = 2.5
ADDRESS_WEIGHT = 1.0
SALIENCE_WEIGHT = 1.0


def _ema(x, decay):
    """Work-efficient prefix scan for the zero-initialized diagonal recurrence."""
    pairs = x.shape[1] // 2
    if not pairs:
        return x
    even, odd = x[:, ::2], x[:, 1::2]
    odd_states = _ema(decay * even[:, :pairs] + odd, decay * decay)
    previous = mx.concatenate([mx.zeros_like(odd_states[:, :1]), odd_states], axis=1)
    even_states = decay * previous[:, :even.shape[1]] + even
    paired = mx.stack([even_states[:, :pairs], odd_states], axis=2).reshape(x.shape[0], 2 * pairs, DIM)
    return mx.concatenate([paired, even_states[:, pairs:]], axis=1)


def _matrix_scan(a, b):
    """Inclusive prefixes of the right-acting affine updates M -> M @ a + b."""
    pairs = a.shape[1] // 2
    if not pairs:
        return b
    even_a, odd_a = a[:, ::2], a[:, 1::2]
    even_b, odd_b = b[:, ::2], b[:, 1::2]
    odd_states = _matrix_scan(even_a[:, :pairs] @ odd_a, even_b[:, :pairs] @ odd_a + odd_b)
    previous = mx.concatenate([mx.zeros_like(odd_states[:, :1]), odd_states], axis=1)
    even_states = previous[:, :even_a.shape[1]] @ even_a + even_b
    paired = mx.stack([even_states[:, :pairs], odd_states], axis=2).reshape(
        b.shape[0], 2 * pairs, *b.shape[2:],
    )
    return mx.concatenate([paired, even_states[:, pairs:]], axis=1)


class TMT0(TMT0Block):
    def sequence(self, x, enc):
        return self.read(x, _ema(enc, mx.sigmoid(self.decay)))

    def read(self, x, state):
        return x + self.silu(self.weights(self.norm(state)))

    def step(self, x, enc, state):
        state = mx.sigmoid(self.decay) * state + enc
        return self.read(x, state), state


class GDN(GatedDeltaNetBlock):
    def sequence(self, x, enc):
        hidden = self.norm(enc)
        q, k, v = (project(hidden) for project in (self.q_proj, self.k_proj, self.v_proj))
        q = q / mx.sqrt(mx.maximum(mx.sum(q * q, axis=-1, keepdims=True), 1e-12))
        k = k / mx.sqrt(mx.maximum(mx.sum(k * k, axis=-1, keepdims=True), 1e-12))
        beta = mx.sigmoid(self.beta_proj(hidden))[..., None]
        decay = mx.sigmoid(self.decay_logit)
        a = decay * (mx.eye(k.shape[-1]) - beta * k[..., :, None] * k[..., None, :])
        b = beta * v[..., :, None] * k[..., None, :]
        states = _matrix_scan(a, b)
        pred = x + self.out_proj((states @ q[..., None])[..., 0])
        return pred + self.silu(self.ffn(self.ffn_norm(pred)))

    def step(self, x, enc, state):
        # Keep stream state external to the trainable module.
        hidden = self.norm(enc)
        q, k, v = (project(hidden) for project in (self.q_proj, self.k_proj, self.v_proj))
        q = q / mx.sqrt(mx.maximum(mx.sum(q * q), 1e-12))
        k = k / mx.sqrt(mx.maximum(mx.sum(k * k), 1e-12))
        beta = mx.sigmoid(self.beta_proj(hidden))
        decayed = mx.sigmoid(self.decay_logit) * state
        state = decayed + (beta * (v - decayed @ k))[:, None] * k[None, :]
        pred = x + self.out_proj(state @ q)
        return pred + self.silu(self.ffn(self.ffn_norm(pred))), state


def _softmax_read(q, k, v, bias):
    scores = (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :] / math.sqrt(KEY_DIM)
    return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]


def _empty_bank(batch):
    return (mx.zeros((batch, SLOTS, KEY_DIM)), mx.zeros((batch, SLOTS, KEY_DIM)),
            mx.full((batch, SLOTS), -mx.inf), mx.zeros((batch, SLOTS), dtype=mx.int32))


def _bank_prefix(bank, k, v, score, offered_positions):
    """Every prefix of one chunk, plus the last prefix for the next chunk."""
    size = score.shape[1]
    keys = mx.concatenate([bank[0], k], axis=1)
    values = mx.concatenate([bank[1], v], axis=1)
    scores = mx.concatenate([bank[2], score], axis=1)
    positions = mx.concatenate([bank[3], mx.broadcast_to(offered_positions, score.shape)], axis=1)
    valid = mx.arange(SLOTS + size)[None, :] <= SLOTS + mx.arange(size)[:, None]
    # Quantize only the ranking. Tie breaks prefer the newer offer. Existing
    # slots are stored chronologically and new offers arrive in stream order.
    ranking_scores = mx.stop_gradient(scores)
    ranks = mx.round(mx.clip(ranking_scores, -32, 32) * 1024).astype(mx.int32)
    ranks = mx.where(mx.isfinite(ranking_scores), ranks, -32769)
    order = mx.arange(SLOTS + size)
    ranked = (SLOTS + BANK_CHUNK) * ranks[:, None, :] + order
    ranked = mx.where(valid, ranked, -2**30)
    indices = mx.sort(mx.argsort(-ranked, axis=-1)[..., :SLOTS], axis=-1)
    bank_rows = keys[mx.arange(k.shape[0])[:, None, None], indices]
    value_rows = values[mx.arange(k.shape[0])[:, None, None], indices]
    score_rows = scores[mx.arange(k.shape[0])[:, None, None], indices]
    return bank_rows, value_rows, score_rows, positions[mx.arange(k.shape[0])[:, None, None], indices]


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self._global = arm == 'tmt0_global_attn'
        self._bank = arm in BANK_ARMS
        self._bank_only = arm in GDN_BANK_ARMS
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        if self._bank:
            self.sal_cur = nn.Linear(DIM, 1, bias=False)
            self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def project(self, x, previous):
        h = self.norm(x)
        prior = self.norm(previous)
        score = (self.sal_cur(h) + self.sal_prev(prior))[..., 0] if self._bank else None
        return self.q(h), self.k(h) + self.k_prev(prior), self.v(h), score

    def bank_read(self, q, bank, position):
        k, v, salience, positions = bank
        # The zero-valued null slot keeps softmax defined before the first offer.
        keys = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        values = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        null_bias = mx.where(mx.any(mx.isfinite(salience), axis=-1, keepdims=True), -mx.inf, 0.0)
        bias = mx.concatenate([-nn.softplus(-salience) + RECENCY * (positions - position), null_bias], axis=-1)
        return _softmax_read(q, keys, values, bias)

    def sequence(self, q, k, v, score):
        size = q.shape[1]
        positions = mx.arange(size)
        if self._global:
            scores = q @ mx.swapaxes(k, -1, -2) / math.sqrt(KEY_DIM)
            mask = positions[:, None] >= positions[None, :]
            scores = scores + RECENCY * (positions[None, :] - positions[:, None])
            return self.out(mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1) @ v)
        bank = None
        if self._bank:
            # GDN offers the previous item. Windowed arms offer at the window boundary.
            expired = positions - (1 if self._bank_only else WINDOW)
            safe = mx.maximum(expired, 0)
            offered = mx.where(expired[None, :] >= 0, score[:, safe], -mx.inf)
            carry = _empty_bank(q.shape[0])
            prefixes = []
            for left in range(0, size, BANK_CHUNK):
                chunk = slice(left, left + BANK_CHUNK)
                rows = _bank_prefix(carry, k[:, safe[chunk]], v[:, safe[chunk]], offered[:, chunk], expired[chunk])
                carry = tuple(part[:, -1] for part in rows)
                prefixes.append(rows)
            bank = tuple(mx.concatenate(parts, axis=1) for parts in zip(*prefixes, strict=True))
        if self._bank_only:
            read = self.bank_read(q, bank, positions[:, None])
        else:
            taps = positions[:, None] - mx.arange(WINDOW)[None, :]
            kk, vv = k[:, mx.maximum(taps, 0)], v[:, mx.maximum(taps, 0)]
            bias = mx.broadcast_to(mx.where(taps >= 0, -RECENCY * mx.arange(WINDOW), -mx.inf), kk.shape[:-1])
            if bank is not None:
                kk = mx.concatenate([kk, bank[0]], axis=-2)
                vv = mx.concatenate([vv, bank[1]], axis=-2)
                bias = mx.concatenate([bias, -nn.softplus(-bank[2]) + RECENCY * (bank[3] - positions[:, None])], axis=-1)
            read = _softmax_read(q, kk, vv, bias)
        return self.out(read)

    def initial_state(self):
        cache = (mx.zeros((0, KEY_DIM)), mx.zeros((0, KEY_DIM)))
        pending = mx.zeros((0,)) if self._bank else None
        bank = tuple(part[0] for part in _empty_bank(1)) if self._bank else None
        return mx.zeros((DIM,)), cache, pending, bank, mx.array(0, dtype=mx.int32)

    def step(self, x, state):
        previous, (keys, values), pending, bank, position = state
        q, k, v, score = self.project(x, previous)
        capacity = 1 if self._bank_only else WINDOW
        if self._bank:
            if pending.size == capacity:
                bank = tuple(part[0, 0] for part in _bank_prefix(
                    tuple(part[None, ...] for part in bank), keys[None, :1],
                    values[None, :1], pending[None, :1], (position - capacity)[None],
                ))
            pending = mx.concatenate([pending, score[None]])[-capacity:]
        keys = mx.concatenate([keys, k[None, :]], axis=0)
        values = mx.concatenate([values, v[None, :]], axis=0)
        if not self._global:
            keys, values = keys[-capacity:], values[-capacity:]
        if self._bank_only:
            read = self.bank_read(q, bank, position)
        else:
            bias = RECENCY * (mx.arange(keys.shape[0]) - keys.shape[0] + 1)
            kk, vv = keys, values
            if self._bank:
                kk = mx.concatenate([keys, bank[0]])
                vv = mx.concatenate([values, bank[1]])
                bias = mx.concatenate([bias, -nn.softplus(-bank[2]) + RECENCY * (bank[3] - position)])
            read = _softmax_read(q, kk, vv, bias)
        return self.out(read), (x, (keys, values), pending, bank, position + 1)


class ByteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 44 arm {arm!r}')
        self._supervised = arm in SUPERVISED
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.embedding.weight = self.embedding.weight * EMBEDDING_SCALE
        config = {'dim': DIM, 'spread': SPREAD, 'heads': 1, 'rank': GDN_RANK}
        block = GDN if arm == 'pure_gdn' or arm in GDN_BANK_ARMS else TMT0
        self.blocks = [block(config, {}) for _ in range(1 if arm in GDN_BANK_ARMS else 2)]
        if block is GDN:
            # A trainable output bias in the shared first GDN block closes the budget gap.
            self.blocks[0].ffn.bias = mx.zeros((DIM,))
        self.attention = None if arm == 'pure_gdn' else Attention(arm)
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def __call__(self, tokens, *, projections=False):
        lexical = x = self.embedding(tokens)
        previous = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
        enc = x + PREVIOUS_WEIGHT * previous
        for block in self.blocks:
            x = block.sequence(x, enc)
        attention_inputs = None
        if self.attention is not None:
            attention_inputs = self.attention.project(lexical, previous)
            x = x + self.attention.sequence(*attention_inputs)
        logits = self.head(self.norm(x))
        return (logits, attention_inputs) if projections else logits

    def initial_state(self):
        blocks = [block.memory[0] if isinstance(block, GDN) else block.states for block in self.blocks]
        return mx.zeros((DIM,)), blocks, self.attention.initial_state() if self.attention is not None else None

    def step(self, token, state):
        previous, states, attention = state
        embedding = self.embedding(token)
        enc = embedding + PREVIOUS_WEIGHT * previous
        x = embedding
        updated = []
        for block, prior in zip(self.blocks, states, strict=True):
            x, next_state = block.step(x, enc, prior)
            updated.append(next_state)
        if self.attention is not None:
            read, attention = self.attention.step(embedding, attention)
            x = x + read
        return self.head(self.norm(x)), (embedding, updated, attention)


def parameter_count(model, *, backbone_only=False):
    return sum(value.size for name, value in tree_flatten(model.trainable_parameters())
               if not backbone_only or name.startswith(('blocks.', 'attention.')))


def enforce_spread(counts):
    require(len(counts) == len(ARMS) and min(counts) > 0, 'six positive parameter counts are required')
    low, high = min(counts), max(counts)
    spread = (high - low) / low
    require(spread <= MAX_PARAM_SPREAD, 'parameter spread exceeds 2.00%')
    return spread


def training_loss(model, recall, targets, prose, choices, supports, address_targets, latest):
    """Training-only answer, prose, key matching and bank salience losses."""
    logits, projections = (model(recall, projections=True) if model._supervised else (model(recall), None))
    recall_logits = logits[:, -1, choices]
    prose_logits = model(prose[:, :-1])
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(recall_logits, targets, reduction='mean')
    loss = loss + PROSE_WEIGHT * nn.losses.cross_entropy(
        prose_logits, prose[:, 1:], reduction='mean',
    )
    if model._supervised:
        q, k, _, salience = projections
        keys = k[mx.arange(k.shape[0])[:, None], supports]
        scores = mx.sum(q[:, -1:, :] * keys, axis=-1) / math.sqrt(KEY_DIM)
        scores = scores + RECENCY * (supports - recall.shape[1] + 1)
        loss = loss + ADDRESS_WEIGHT * nn.losses.cross_entropy(scores, address_targets, reduction='mean')

        # Teach admission on every position, including stale and decoy negatives.
        positive = mx.any(mx.arange(recall.shape[1])[None, :, None] == latest[:, None, :], axis=-1)
        positive_loss = mx.sum(mx.where(positive, nn.softplus(-salience), 0.0)) / latest.size
        negative_loss = mx.sum(mx.where(positive, 0.0, nn.softplus(salience))) / (salience.size - latest.size)
        loss = loss + SALIENCE_WEIGHT * (positive_loss + negative_loss) / 2
    return loss
