"""Wave 51 BPE token models: hard, soft eight-slot and soft sixteen-slot KV banks with tied residual-adapter heads."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn_untied', 'gdn_hard_kv_s8_untied', 'gdn_soft_kv_s8_untied',
    'gdn_soft_kv_s16_untied', 'gdn_soft_kv_s16_tied_full', 'gdn_soft_kv_s16_tied_reshead',
)
PURE_UNTIED, HARD_S8, SOFT_S8, SOFT_S16, SOFT_S16_FULL, SOFT_S16_RESHEAD = ARMS
BANK_ARMS = ARMS[1:]
SOFT_ARMS = ARMS[2:]
UNTIED_ARMS = ARMS[:4]
STOP = 256
MERGES = 768
VOCAB = 257 + MERGES
DIM = 14
SPREAD = 128
# Each plan is (depth, delta-memory rank, bank slots, key dimension, head kind).
# S16 gives the sixteen Hadamard anchors a sixteen-dimensional key space, so it changes capacity and anchor
# dimensionality together. The projections therefore grow with the key dimension.
PLAN = {
    PURE_UNTIED: (2, 7, 0, 0, 'untied'),
    HARD_S8: (1, 5, 8, 10, 'untied'),
    SOFT_S8: (1, 5, 8, 10, 'untied'),
    SOFT_S16: (1, 5, 16, 16, 'untied'),
    SOFT_S16_FULL: (1, 5, 16, 16, 'full'),
    SOFT_S16_RESHEAD: (1, 5, 16, 16, 'reshead'),
}
HEADS = {arm: plan[4] for arm, plan in PLAN.items()}
MAX_PARAM_SPREAD = 0.02
RESHEAD_RANK = 4
NORM_EPS = 1e-6
ORTHO_TEMPERATURE = 4.0
ORTHO_GATE_OFFSET = -1.2
SOFT_CURRENT_KEY_WEIGHT = 0.25
PREVIOUS_WEIGHT = 0.5
DELIMITER_WEIGHT = 0.5
EMBEDDING_SCALE = 0.2
QUERY_WEIGHT = 3.0
PROSE_WEIGHT = 2.5
PROSE_SMOOTHING = 0.1
RECENCY = 0.004
BANK_CHUNK = 32


def slots_of(arm):
    return PLAN[arm][2]


def key_dim_of(arm):
    return PLAN[arm][3]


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


def _affine_scan(a, b):
    """Inclusive parallel scan of elementwise affine updates from zero."""
    pairs = a.shape[1] // 2
    if not pairs:
        return b
    even_a, odd_a = a[:, ::2], a[:, 1::2]
    even_b, odd_b = b[:, ::2], b[:, 1::2]
    odd_states = _affine_scan(even_a[:, :pairs] * odd_a, even_b[:, :pairs] * odd_a + odd_b)
    previous = mx.concatenate([mx.zeros_like(odd_states[:, :1]), odd_states], axis=1)
    even_states = previous[:, :even_a.shape[1]] * even_a + even_b
    paired = mx.stack([even_states[:, :pairs], odd_states], axis=2).reshape(
        b.shape[0], 2 * pairs, *b.shape[2:],
    )
    return mx.concatenate([paired, even_states[:, pairs:]], axis=1)


def rms_norm(x):
    """Parameter-free RMS normalisation over the last axis."""
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + NORM_EPS)


class GDN(GatedDeltaNetBlock):
    """Gated delta block. The first block reads the encoder, later blocks read the residual stream."""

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
    scores = (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :] / math.sqrt(k.shape[-1])
    return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]


def _unit(x):
    return x / mx.sqrt(mx.maximum(mx.sum(mx.square(x), axis=-1, keepdims=True), 1e-12))


def hadamard_anchors(slots, key_dim):
    """Rows of Sylvester H_slots, scaled to unit norm and zero-padded to the key dimension."""
    require(slots > 0 and slots & (slots - 1) == 0 and key_dim >= slots, 'Hadamard anchors need 2^n rows')
    signs = [[(-1.0) ** ((row & col).bit_count()) for col in range(slots)] for row in range(slots)]
    return mx.pad(mx.array(signs) / math.sqrt(slots), [(0, 0), (0, key_dim - slots)])


def _empty_bank(batch, slots, key_dim):
    return (mx.zeros((batch, slots, key_dim)), mx.zeros((batch, slots, key_dim)),
            mx.full((batch, slots), -mx.inf), mx.zeros((batch, slots), dtype=mx.int32))


def _bank_prefix(bank, k, v, score, offered_positions):
    """Every prefix of one chunk of the hard top-slots bank, plus the last prefix for the next chunk."""
    slots = bank[0].shape[1]
    size = score.shape[1]
    keys = mx.concatenate([bank[0], k], axis=1)
    values = mx.concatenate([bank[1], v], axis=1)
    scores = mx.concatenate([bank[2], score], axis=1)
    positions = mx.concatenate([bank[3], mx.broadcast_to(offered_positions, score.shape)], axis=1)
    valid = mx.arange(slots + size)[None, :] <= slots + mx.arange(size)[:, None]
    # Quantize only the ranking. Tie breaks prefer the newer offer.
    ranking_scores = mx.stop_gradient(scores)
    ranks = mx.round(mx.clip(ranking_scores, -32, 32) * 1024).astype(mx.int32)
    ranks = mx.where(mx.isfinite(ranking_scores), ranks, -32769)
    order = mx.arange(slots + size)
    ranked = (slots + BANK_CHUNK) * ranks[:, None, :] + order
    ranked = mx.where(valid, ranked, -2**30)
    indices = mx.sort(mx.argsort(-ranked, axis=-1)[..., :slots], axis=-1)
    batch = mx.arange(k.shape[0])[:, None, None]
    return keys[batch, indices], values[batch, indices], scores[batch, indices], positions[batch, indices]


class Attention(nn.Module):
    """Label-free KV bank. Hard mode keeps the top-S offers. Soft mode writes with fixed Hadamard anchors."""

    def __init__(self, arm):
        super().__init__()
        self.slots, self.key_dim = slots_of(arm), key_dim_of(arm)
        self._soft = arm in SOFT_ARMS
        if self._soft:
            self._anchors = hadamard_anchors(self.slots, self.key_dim)
            self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, self.key_dim, bias=False)
        self.k = nn.Linear(DIM, self.key_dim, bias=False)
        self.k_prev = nn.Linear(DIM, self.key_dim, bias=False)
        self.v = nn.Linear(DIM, self.key_dim, bias=False)
        self.out = nn.Linear(self.key_dim, DIM, bias=False)
        self.sal_cur = nn.Linear(DIM, 1, bias=False)
        self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0]
        current_key = self.k(h)
        key = SOFT_CURRENT_KEY_WEIGHT * current_key if self._soft else current_key
        return self.q(h), key + self.k_prev(prior), self.v(h), score

    # Soft bank ---------------------------------------------------------------------------
    def soft_rates(self, k, score):
        temperature = nn.softplus(self.log_temperature) + 1e-6
        distribution = mx.softmax(temperature * (_unit(k) @ self._anchors.T), axis=-1)
        return mx.sigmoid(score + ORTHO_GATE_OFFSET)[..., None] * distribution

    def soft_offer(self, k, v, score):
        rate = self.soft_rates(k, score)[..., None]
        content = mx.concatenate([k, v, mx.ones_like(score[..., None])], axis=-1)
        return rate, content[..., None, :]

    def soft_read(self, q, bank):
        mass = bank[..., -1:]
        k, v = mx.split(bank[..., :-1] / (mass + 1e-6), 2, axis=-1)
        k = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        v = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        return _softmax_read(q, k, v, bias)

    # Hard bank ---------------------------------------------------------------------------
    def bank_read(self, q, bank, position):
        k, v, salience, positions = bank
        # The zero-valued null slot keeps softmax defined before the first offer.
        keys = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        values = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        null_bias = mx.where(mx.any(mx.isfinite(salience), axis=-1, keepdims=True), -mx.inf, 0.0)
        bias = mx.concatenate([-nn.softplus(-salience) + RECENCY * (positions - position), null_bias], axis=-1)
        return _softmax_read(q, keys, values, bias)

    def sequence(self, q, k, v, score):
        if self._soft:
            rate, content = self.soft_offer(k, v, score)
            written = _affine_scan(1 - rate, rate * content)
            prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
            return self.out(self.soft_read(q, prior))
        size = q.shape[1]
        positions = mx.arange(size)
        expired = positions - 1
        safe = mx.maximum(expired, 0)
        offered = mx.where(expired[None, :] >= 0, score[:, safe], -mx.inf)
        carry = _empty_bank(q.shape[0], self.slots, self.key_dim)
        prefixes = []
        for left in range(0, size, BANK_CHUNK):
            chunk = slice(left, left + BANK_CHUNK)
            rows = _bank_prefix(carry, k[:, safe[chunk]], v[:, safe[chunk]], offered[:, chunk], expired[chunk])
            carry = tuple(part[:, -1] for part in rows)
            prefixes.append(rows)
        bank = tuple(mx.concatenate(parts, axis=1) for parts in zip(*prefixes, strict=True))
        return self.out(self.bank_read(q, bank, positions[:, None]))

    def initial_state(self):
        if self._soft:
            return mx.zeros((DIM,)), mx.zeros((self.slots, 2 * self.key_dim + 1))
        cache = (mx.zeros((0, self.key_dim)), mx.zeros((0, self.key_dim)))
        bank = tuple(part[0] for part in _empty_bank(1, self.slots, self.key_dim))
        return mx.zeros((DIM,)), cache, mx.zeros((0,)), bank, mx.array(0, dtype=mx.int32)

    def step(self, x, previous, state):
        if self._soft:
            older, bank = state
            q, k, v, score = self.project(x, previous, older)
            rate, content = self.soft_offer(k, v, score)
            return self.out(self.soft_read(q, bank)), (previous, (1 - rate) * bank + rate * content)
        older, (keys, values), pending, bank, position = state
        q, k, v, score = self.project(x, previous, older)
        if pending.size:
            bank = tuple(part[0, 0] for part in _bank_prefix(
                tuple(part[None, ...] for part in bank), keys[None, :1],
                values[None, :1], pending[None, :1], (position - 1)[None],
            ))
        read = self.bank_read(q, bank, position)
        return self.out(read), (previous, (k[None, :], v[None, :]), score[None], bank, position + 1)

    def used_slots(self, state):
        """Number of occupied slots in a streaming state."""
        if self._soft:
            return int(mx.sum(state[1][:, -1] > 0).item())
        return int(mx.sum(mx.isfinite(state[3][2])).item())


class TokenModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 51 arm {arm!r}')
        self._head_mode = HEADS[arm]
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.embedding.weight = self.embedding.weight * EMBEDDING_SCALE
        depth, rank, _, _, _ = PLAN[arm]
        config = {'dim': DIM, 'spread': SPREAD, 'heads': 1, 'rank': rank}
        self.blocks = [GDN(config, {}) for _ in range(depth)]
        # A trainable output bias in the first GDN block closes the matched-backbone budget gap.
        self.blocks[0].ffn.bias = mx.zeros((DIM,))
        self.attention = Attention(arm) if arm in BANK_ARMS else None
        self.norm = nn.LayerNorm(DIM)
        if self._head_mode == 'untied':
            self.head = nn.Linear(DIM, VOCAB)
            # The untied head starts as a copy of the embedding and then trains separately.
            self.head.weight = mx.array(self.embedding.weight)
        elif self._head_mode == 'reshead':
            # Tied embedding plus a zero-initialised low-rank residual adapter: V = 0, so at step 0 the head
            # equals the plain tied head up to RMS rescaling of an already normalised vector.
            self.bias = mx.zeros((VOCAB,))
            self.gain = mx.ones((DIM,))
            self.res_u = mx.random.normal(shape=(DIM, RESHEAD_RANK), scale=1.0 / math.sqrt(DIM))
            self.res_v = mx.zeros((RESHEAD_RANK, DIM))

    def decode(self, hidden):
        if self._head_mode == 'untied':
            return self.head(hidden)
        if self._head_mode == 'full':
            return self.embedding.as_linear(hidden)
        adapted = rms_norm(hidden) * self.gain + mx.matmul(mx.matmul(hidden, self.res_u), self.res_v)
        return self.embedding.as_linear(adapted) + self.bias

    def features(self, tokens):
        lexical = x = self.embedding(tokens)
        previous = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
        enc = x + PREVIOUS_WEIGHT * previous
        for index, block in enumerate(self.blocks):
            x = block.sequence(x, x if index else enc)
        if self.attention is not None:
            older = mx.concatenate([mx.zeros_like(previous[:, :1]), previous[:, :-1]], axis=1)
            x = x + self.attention.sequence(*self.attention.project(lexical, previous, older))
        return self.norm(x)

    def __call__(self, tokens):
        return self.decode(self.features(tokens))

    def initial_state(self):
        blocks = [block.memory[0] for block in self.blocks]
        return mx.zeros((DIM,)), blocks, self.attention.initial_state() if self.attention is not None else None

    def step(self, token, state):
        previous, states, attention = state
        embedding = self.embedding(token)
        enc = embedding + PREVIOUS_WEIGHT * previous
        x = embedding
        updated = []
        for index, (block, prior) in enumerate(zip(self.blocks, states, strict=True)):
            x, next_state = block.step(x, x if index else enc, prior)
            updated.append(next_state)
        if self.attention is not None:
            read, attention = self.attention.step(embedding, previous, attention)
            x = x + read
        return self.decode(self.norm(x)), (embedding, updated, attention)


def parameter_count(model, *, backbone_only=False):
    return sum(value.size for name, value in tree_flatten(model.trainable_parameters())
               if not backbone_only or name.startswith(('blocks.', 'attention.')))


def non_backbone_count(arm):
    """Embedding, final norm and output head parameters for one arm."""
    head = {'untied': VOCAB * DIM + VOCAB, 'full': 0,
            'reshead': VOCAB + DIM + 2 * DIM * RESHEAD_RANK}[HEADS[arm]]
    return VOCAB * DIM + 2 * DIM + head


def spread(counts):
    return (max(counts) - min(counts)) / min(counts)


def gates_from_counts(totals, backbones):
    """Registered budgets: untied totals and tied backbones each within 2.00%, plus disclosed head savings."""
    require(len(totals) == len(backbones) == len(ARMS), 'six parameter counts are required')
    require(min(totals) > 0 and min(backbones) > 0, 'parameter counts must be positive')
    index = {arm: position for position, arm in enumerate(ARMS)}
    untied = [totals[index[arm]] for arm in UNTIED_ARMS]
    gates = {
        'untied_total_spread': spread(untied),
        's16_bank_backbone_spread': spread([backbones[index[arm]] for arm in ARMS[3:]]),
        'soft_s8_vs_s16_backbone_spread': spread([backbones[index[SOFT_S8]], backbones[index[SOFT_S16]]]),
        'full_vs_reshead_backbone_spread': spread([backbones[index[SOFT_S16_FULL]],
                                                   backbones[index[SOFT_S16_RESHEAD]]]),
        'reshead_vs_untied_total_reduction': 1 - totals[index[SOFT_S16_RESHEAD]] / totals[index[SOFT_S16]],
        'head_params_saved_reshead': non_backbone_count(SOFT_S16) - non_backbone_count(SOFT_S16_RESHEAD),
        'head_params_saved_full': non_backbone_count(SOFT_S16) - non_backbone_count(SOFT_S16_FULL),
    }
    require(gates['untied_total_spread'] <= MAX_PARAM_SPREAD, 'untied total spread exceeds 2.00%')
    require(gates['s16_bank_backbone_spread'] <= MAX_PARAM_SPREAD, 'S16 backbone spread exceeds 2.00%')
    return gates


def parameter_gates(models):
    return gates_from_counts([parameter_count(model) for model in models],
                             [parameter_count(model, backbone_only=True) for model in models])


def training_loss(model, recall, targets, prose, choices):
    """Training answer and prose next-token losses only. No arm receives an auxiliary teacher."""
    # Only the final query position is scored, so decode that position alone.
    logits = model.decode(model.features(recall)[:, -1])[:, choices]
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(logits, targets, reduction='mean')
    return loss + PROSE_WEIGHT * nn.losses.cross_entropy(
        model(prose[:, :-1]), prose[:, 1:], reduction='mean', label_smoothing=PROSE_SMOOTHING,
    )
