"""Wave 55 byte models: horizon, curriculum and normalized key-query soft KV for exchangeable all-colon recall."""

import math
import operator

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn', 'gdn_soft_kv_s16_horizon', 'gdn_soft_kv_s16_curriculum', 'gdn_soft_kv_s16_normkey',
    'gdn_soft_kv_s16_normkey_curriculum', 'gdn_salience_kv_sup_inplace_s16',
)
DIM = 24
VOCAB = 257
SUPERVISED = ARMS[-1:]
BANK_ARMS = ARMS[1:]
SOFT_ARMS = ARMS[1:5]
NORMKEY_ARMS = (ARMS[3], ARMS[4])
CURRICULUM_ARMS = (ARMS[2], ARMS[4])
CAPACITY = dict(zip(ARMS, (0, 16, 16, 16, 16, 16), strict=True))
INPLACE_ARM = SUPERVISED[0]
MATCH_COSINE = 0.80
ORTHO_TEMPERATURE = 4.0
SOFT_GATE = -1.2
NORMKEY_GATE = 0.4
GATE_OFFSET = dict(zip(SOFT_ARMS, (SOFT_GATE, SOFT_GATE, NORMKEY_GATE, NORMKEY_GATE), strict=True))
# The normalized read uses a bounded positive inverse temperature: scale = MIN + (MAX - MIN) * sigmoid(logit).
READ_SCALE_MIN = 1.0
READ_SCALE_MAX = 32.0
READ_SCALE_INIT = 8.0
DELIMITER_WEIGHT = 0.5
SOFT_CURRENT_KEY_WEIGHT = 0.25
RECENCY = 0.004
KEY_DIM = 10
MAX_PARAM_SPREAD = 0.02
SPREAD = 128
GDN_RANK = 6
PREVIOUS_WEIGHT = 0.5
EMBEDDING_SCALE = 0.2
QUERY_WEIGHT = 3.0
PROSE_WEIGHT = 2.5
ADDRESS_WEIGHT = 1.0
SALIENCE_WEIGHT = 1.0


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


def _softmax_read(q, k, v, bias, scale=1 / math.sqrt(KEY_DIM)):
    scores = scale * (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :]
    return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]


def _empty_bank(slots):
    return (mx.zeros((slots, KEY_DIM)), mx.zeros((slots, KEY_DIM)),
            mx.full((slots,), -mx.inf), mx.full((slots,), -1, dtype=mx.int32))


def _unit(x):
    return x / mx.sqrt(mx.maximum(mx.sum(mx.square(x), axis=-1, keepdims=True), 1e-12))


def _ranks(score):
    score = mx.stop_gradient(score)
    return mx.where(mx.isfinite(score), mx.round(mx.clip(score, -32, 32) * 1024), -32769).astype(mx.int32)


def _inplace_admit(indices, offer, keys, ranks, positions):
    """Apply the top-slot admission criterion before testing for a key match."""
    weakest = min(range(len(indices)), key=lambda slot: (ranks[indices[slot]], positions[indices[slot]]))
    if ranks[offer] < ranks[indices[weakest]]:
        return indices
    key = keys[offer]
    matches = ((sum(map(operator.mul, key, keys[index])), positions[index], slot)
               for slot, index in enumerate(indices) if ranks[index] > -32769)
    similarity, _, best = max(matches, default=(-math.inf, 0, weakest))
    destination = best if similarity > MATCH_COSINE else weakest
    return indices[:destination] + [offer] + indices[destination + 1:]


def _inplace_sequence(k, v, score, slots):
    # Positive indices denote past offers. Index zero is the empty sentinel.
    k = mx.concatenate([mx.zeros_like(k[:, :1]), k], axis=1)
    v = mx.concatenate([mx.zeros_like(v[:, :1]), v], axis=1)
    score = mx.concatenate([mx.full_like(score[:, :1], -mx.inf), score], axis=1)
    rows = []
    for keys, ranks in zip(_unit(mx.stop_gradient(k)).tolist(), _ranks(score).tolist(), strict=True):
        indices = [0] * slots
        prefixes = [indices]
        order = range(len(keys))
        for offer in range(1, len(keys) - 1):
            indices = _inplace_admit(indices, offer, keys, ranks, order)
            prefixes.append(sorted(indices))
        rows.append(prefixes)
    indices = mx.array(rows)
    batch = mx.arange(k.shape[0])[:, None, None]
    return k[batch, indices], v[batch, indices], score[batch, indices], indices - 1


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


def _hadamard_anchors(slots, width):
    signs = [[(-1.0) ** ((row & col).bit_count()) for col in range(slots)] for row in range(slots)]
    return mx.pad(mx.array(signs) / math.sqrt(slots), [(0, 0), (0, width - slots)])


def _read_logit():
    fraction = (READ_SCALE_INIT - READ_SCALE_MIN) / (READ_SCALE_MAX - READ_SCALE_MIN)
    return mx.array(math.log(fraction / (1 - fraction)))


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self._soft = arm in SOFT_ARMS
        self._normkey = arm in NORMKEY_ARMS
        self._slots = CAPACITY[arm]
        if self._soft:
            self._gate = GATE_OFFSET[arm]
            self._anchors = _hadamard_anchors(self._slots, 16)
            self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        if self._normkey:
            self.read_logit = _read_logit()
        self._inplace = arm == INPLACE_ARM
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        self.sal_cur = nn.Linear(DIM, 1, bias=False)
        self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def read_scale(self):
        """Bounded positive inverse temperature of the normalized key-query dot product."""
        return READ_SCALE_MIN + (READ_SCALE_MAX - READ_SCALE_MIN) * mx.sigmoid(self.read_logit)

    def project(self, x, previous, older, *, normalized_previous=None, normalized_current=None):
        h = self.norm(x) if normalized_current is None else normalized_current
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        prev = self.norm(previous) if normalized_previous is None else normalized_previous
        score = (self.sal_cur(h) + self.sal_prev(prev))[..., 0]
        current_key = self.k(h)
        key = self.k_prev(prior) + (SOFT_CURRENT_KEY_WEIGHT * current_key if self._soft else current_key)
        route = key
        if self._soft:
            # Independent lexical coordinates give H16 a full 16-D address space.
            suffix = prior[..., :6] + SOFT_CURRENT_KEY_WEIGHT * h[..., :6]
            route = mx.concatenate([key, SOFT_CURRENT_KEY_WEIGHT * suffix], axis=-1)
        return self.q(h), key, self.v(h), score, route

    def bank_read(self, q, bank, position):
        k, v, salience, positions = bank
        # The zero-valued null slot keeps softmax defined before the first offer.
        keys = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        values = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        null_bias = mx.where(mx.any(mx.isfinite(salience), axis=-1, keepdims=True), -mx.inf, 0.0)
        bias = mx.concatenate([-nn.softplus(-salience) + RECENCY * (positions - position), null_bias], axis=-1)
        return _softmax_read(q, keys, values, bias)

    def sequence(self, q, k, v, score, route):
        positions = mx.arange(q.shape[1])
        if self._soft:
            rate, content = self.soft_offer(k, v, score, route)
            written = _affine_scan(1 - rate, rate * content)
            prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
            return self.out(self.soft_read(q, prior))
        bank = _inplace_sequence(k, v, score, self._slots)
        return self.out(self.bank_read(q, bank, positions[:, None]))

    def soft_rates(self, route, score):
        temperature = nn.softplus(self.log_temperature) + 1e-6
        distribution = mx.softmax(temperature * (_unit(route) @ self._anchors.T), axis=-1)
        return mx.sigmoid(score + self._gate)[..., None] * distribution

    def soft_offer(self, k, v, score, route):
        rate = self.soft_rates(route, score)[..., None]
        content = mx.concatenate([k, v, mx.ones_like(score[..., None])], axis=-1)
        return rate, content[..., None, :]

    def soft_read(self, q, bank):
        mass = bank[..., -1:]
        k, v = mx.split(bank[..., :-1] / (mass + 1e-6), 2, axis=-1)
        k = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        v = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        if self._normkey:
            # Unit keys and queries make the dot product a bounded cosine. Empty slots stay at zero.
            return _softmax_read(_unit(q), _unit(k), v, bias, self.read_scale())
        return _softmax_read(q, k, v, bias)

    def initial_state(self):
        if self._soft:
            # Cache the last normalized embedding for the next salience score.
            return mx.zeros((DIM,)), mx.zeros((self._slots, 2 * KEY_DIM + 1)), self.norm(mx.zeros((DIM,)))
        cache = (mx.zeros((0, KEY_DIM)), mx.zeros((0, KEY_DIM)))
        return mx.zeros((DIM,)), cache, mx.zeros((0,)), _empty_bank(self._slots), mx.array(0, dtype=mx.int32)

    def step(self, x, previous, state):
        if self._soft:
            older, bank, cached = state
            current = self.norm(x)
            q, k, v, score, route = self.project(
                x, previous, older, normalized_current=current, normalized_previous=cached,
            )
            rate, content = self.soft_offer(k, v, score, route)
            return self.out(self.soft_read(q, bank)), (previous, (1 - rate) * bank + rate * content, current)
        older, (keys, values), pending, bank, position = state
        q, k, v, score, _ = self.project(x, previous, older)
        if pending.size:
            offered_keys = mx.concatenate([bank[0], keys], axis=0)
            offered_scores = mx.concatenate([bank[2], pending])
            offered_positions = mx.concatenate([bank[3], (position - 1)[None]])
            indices = mx.array(_inplace_admit(
                list(range(self._slots)), self._slots, _unit(offered_keys).tolist(),
                _ranks(offered_scores).tolist(), offered_positions.tolist(),
            ))
            bank = (offered_keys[indices], mx.concatenate([bank[1], values])[indices],
                    offered_scores[indices], offered_positions[indices])
        # The slot indices stay stable. Read in chronological order to match the batch reduction.
        order = mx.argsort(bank[3])
        read = self.bank_read(q, tuple(part[order] for part in bank), position)
        keys, values, pending = k[None, :], v[None, :], score[None]
        return self.out(read), (previous, (keys, values), pending, bank, position + 1)


class ByteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 55 arm {arm!r}')
        self._supervised = arm in SUPERVISED
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.embedding.weight = self.embedding.weight * EMBEDDING_SCALE
        config = {'dim': DIM, 'spread': SPREAD, 'heads': 1, 'rank': GDN_RANK}
        self.blocks = [GDN(config, {}) for _ in range(1 if arm in BANK_ARMS else 2)]
        # A trainable output bias in the shared first GDN block closes the budget gap.
        self.blocks[0].ffn.bias = mx.zeros((DIM,))
        self.attention = None if arm == 'pure_gdn' else Attention(arm)
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def __call__(self, tokens, *, projections=False):
        x = self.embedding(tokens)
        lexical = x
        previous = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
        enc = x + PREVIOUS_WEIGHT * previous
        for block in self.blocks:
            x = block.sequence(x, enc)
        attention_inputs = None
        if self.attention is not None:
            attention_inputs = self.attention.project(lexical, previous, mx.concatenate(
                [mx.zeros_like(previous[:, :1]), previous[:, :-1]], axis=1,
            ))
            x = x + self.attention.sequence(*attention_inputs)
        logits = self.head(self.norm(x))
        return (logits, attention_inputs) if projections else logits

    def initial_state(self):
        blocks = [block.memory[0] for block in self.blocks]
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
            read, attention = self.attention.step(embedding, previous, attention)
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


def training_loss(model, recall, targets, prose, choices, supports=None, address_targets=None, latest=None):
    """Apply answer and prose losses. Only the supervised reference may receive teacher labels."""
    teachers = (supports, address_targets, latest)
    if model._supervised:
        require(all(teacher is not None for teacher in teachers), 'supervised loss requires all teachers')
        logits, projections = model(recall, projections=True)
    else:
        require(all(teacher is None for teacher in teachers), 'label-free arm received a teacher')
        logits = model(recall)
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(logits[:, -1, choices], targets, reduction='mean')
    loss = loss + PROSE_WEIGHT * nn.losses.cross_entropy(
        model(prose[:, :-1]), prose[:, 1:], reduction='mean',
    )
    if model._supervised:
        q, k, _, salience, _ = projections
        keys = k[mx.arange(k.shape[0])[:, None], supports]
        scores = mx.sum(q[:, -1:, :] * keys, axis=-1) / math.sqrt(KEY_DIM)
        scores = scores + RECENCY * (supports - recall.shape[1] + 1)
        loss = loss + ADDRESS_WEIGHT * nn.losses.cross_entropy(scores, address_targets, reduction='mean')

        positive = mx.any(mx.arange(recall.shape[1])[None, :, None] == latest[:, None, :], axis=-1)
        offers = mx.any(recall[..., None] == choices, axis=-1)
        negative = offers & ~positive
        positive_loss = mx.sum(mx.where(positive, nn.softplus(-salience), 0.0)) / latest.size
        negative_loss = mx.sum(mx.where(negative, nn.softplus(salience), 0.0)) / (2 * latest.size)
        loss = loss + SALIENCE_WEIGHT * (positive_loss + negative_loss) / 2
    return loss
