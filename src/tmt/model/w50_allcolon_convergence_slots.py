"""Wave 50 byte models for capacity-limited recall and prose modeling."""

import math
import operator

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.blocks import TMT0Block
from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn', 'tmt0_global_attn', 'gdn_salience_kv_e2e_s8',
    'gdn_soft_kv_e2e_ortho_s8', 'gdn_soft_kv_e2e_ortho_s16', 'gdn_salience_kv_sup_inplace_s8',
)
DIM = 24
VOCAB = 257
SLOTS = 8
SUPERVISED = ARMS[-1:]
BANK_ARMS = ARMS[2:]
SOFT_ARMS = ARMS[3:5]
WIDE_ARM = SOFT_ARMS[1]
CAPACITY = dict(zip(ARMS, (0, 0, 8, 8, 16, 8), strict=True))
INPLACE_ARM = SUPERVISED[0]
MATCH_COSINE = 0.80
ORTHO_TEMPERATURE = 4.0
ORTHO_GATE_OFFSET = -0.4
DELIMITER_WEIGHT = 0.5
SOFT_CURRENT_KEY_WEIGHT = 0.25
RECENCY = 0.004
KEY_DIM = 10
BANK_CHUNK = 32
MAX_PARAM_SPREAD = 0.02
SPREAD = 128
GDN_RANK = 6
PREVIOUS_WEIGHT = 0.5
EMBEDDING_SCALE = 0.2
QUERY_WEIGHT = 3.0
SLOT_BALANCE_WEIGHT = 0.05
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


def _unit(x):
    return x / mx.sqrt(mx.maximum(mx.sum(mx.square(x), axis=-1, keepdims=True), 1e-12))


def _ranks(score):
    score = mx.stop_gradient(score)
    return mx.where(mx.isfinite(score), mx.round(mx.clip(score, -32, 32) * 1024), -32769).astype(mx.int32)


def _inplace_admit(indices, offer, keys, ranks, positions):
    """Apply the same top-eight admission criterion before testing for a key match."""
    weakest = min(range(SLOTS), key=lambda slot: (ranks[indices[slot]], positions[indices[slot]]))
    if ranks[offer] < ranks[indices[weakest]]:
        return indices
    key = keys[offer]
    matches = ((sum(map(operator.mul, key, keys[index])), positions[index], slot)
               for slot, index in enumerate(indices) if ranks[index] > -32769)
    similarity, _, best = max(matches, default=(-math.inf, 0, weakest))
    destination = best if similarity > MATCH_COSINE else weakest
    return indices[:destination] + [offer] + indices[destination + 1:]


def _inplace_sequence(k, v, score):
    # Positive indices denote past offers. Index zero is the empty sentinel.
    k = mx.concatenate([mx.zeros_like(k[:, :1]), k], axis=1)
    v = mx.concatenate([mx.zeros_like(v[:, :1]), v], axis=1)
    score = mx.concatenate([mx.full_like(score[:, :1], -mx.inf), score], axis=1)
    rows = []
    for keys, ranks in zip(_unit(mx.stop_gradient(k)).tolist(), _ranks(score).tolist(), strict=True):
        indices = [0] * SLOTS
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


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self._global = arm == 'tmt0_global_attn'
        self._bank = arm in BANK_ARMS
        self._soft = arm in SOFT_ARMS
        self._wide = arm == WIDE_ARM
        self._slots = CAPACITY[arm]
        if self._soft:
            self._anchors = _hadamard_anchors(self._slots, 16 if self._wide else KEY_DIM)
            self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        if self._global:
            self.score_scale = mx.array(1.0)
        self._inplace = arm == INPLACE_ARM
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        if self._bank:
            self.sal_cur = nn.Linear(DIM, 1, bias=False)
            self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def project(self, x, previous, older, *, normalized_previous=None, normalized_current=None):
        h = self.norm(x) if normalized_current is None else normalized_current
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        score = None
        if self._bank:
            prev = self.norm(previous) if normalized_previous is None else normalized_previous
            score = (self.sal_cur(h) + self.sal_prev(prev))[..., 0]
        current_key = self.k(h)
        key = self.k_prev(prior) + (SOFT_CURRENT_KEY_WEIGHT * current_key if self._soft else current_key)
        route = key
        if self._wide:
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
        size = q.shape[1]
        positions = mx.arange(size)
        if self._global:
            scores = q @ mx.swapaxes(k, -1, -2) / math.sqrt(KEY_DIM)
            mask = positions[:, None] >= positions[None, :]
            scores = scores + RECENCY * (positions[None, :] - positions[:, None])
            return self.score_scale * self.out(mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1) @ v)
        if self._soft:
            rate, content = self.soft_offer(k, v, score, route)
            written = _affine_scan(1 - rate, rate * content)
            prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
            return self.out(self.soft_read(q, prior))
        if self._inplace:
            bank = _inplace_sequence(k, v, score)
        else:
            expired = positions - 1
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
        return self.out(self.bank_read(q, bank, positions[:, None]))

    def soft_rates(self, route, score):
        temperature = nn.softplus(self.log_temperature) + 1e-6
        distribution = mx.softmax(temperature * (_unit(route) @ self._anchors.T), axis=-1)
        return mx.sigmoid(score + ORTHO_GATE_OFFSET)[..., None] * distribution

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
        return _softmax_read(q, k, v, bias)

    def initial_state(self):
        if self._soft:
            state = mx.zeros((DIM,)), mx.zeros((self._slots, 2 * KEY_DIM + 1))
            # Cache the last normalized embedding for the next salience score.
            return (*state, self.norm(mx.zeros((DIM,)))) if self._wide else state
        cache = (mx.zeros((0, KEY_DIM)), mx.zeros((0, KEY_DIM)))
        pending = mx.zeros((0,)) if self._bank else None
        bank = tuple(part[0] for part in _empty_bank(1)) if self._bank else None
        if self._inplace:
            bank = (*bank[:3], mx.full_like(bank[3], -1))
        return mx.zeros((DIM,)), cache, pending, bank, mx.array(0, dtype=mx.int32)

    def step(self, x, previous, state):
        if self._soft:
            older, bank, *cached = state
            current = self.norm(x) if self._wide else None
            q, k, v, score, route = self.project(
                x, previous, older, normalized_current=current, normalized_previous=cached[0] if cached else None,
            )
            rate, content = self.soft_offer(k, v, score, route)
            updated = (previous, (1 - rate) * bank + rate * content)
            return self.out(self.soft_read(q, bank)), (*updated, current) if self._wide else updated
        older, (keys, values), pending, bank, position = state
        q, k, v, score, _ = self.project(x, previous, older)
        if self._global:
            keys = mx.concatenate([keys, k[None, :]], axis=0)
            values = mx.concatenate([values, v[None, :]], axis=0)
            bias = RECENCY * (mx.arange(keys.shape[0]) - keys.shape[0] + 1)
            read = self.score_scale * _softmax_read(q, keys, values, bias)
        else:
            if pending.size and self._inplace:
                offered_keys = mx.concatenate([bank[0], keys], axis=0)
                offered_scores = mx.concatenate([bank[2], pending])
                offered_positions = mx.concatenate([bank[3], (position - 1)[None]])
                indices = mx.array(_inplace_admit(
                    list(range(SLOTS)), SLOTS, _unit(offered_keys).tolist(),
                    _ranks(offered_scores).tolist(), offered_positions.tolist(),
                ))
                bank = (offered_keys[indices], mx.concatenate([bank[1], values])[indices],
                        offered_scores[indices], offered_positions[indices])
            elif pending.size:
                bank = tuple(part[0, 0] for part in _bank_prefix(
                    tuple(part[None, ...] for part in bank), keys[None, :1],
                    values[None, :1], pending[None, :1], (position - 1)[None],
                ))
            # The slot indices stay stable. Read in chronological order to match the batch reduction.
            order = mx.argsort(bank[3]) if self._inplace else None
            visible = tuple(part[order] for part in bank) if order is not None else bank
            read = self.bank_read(q, visible, position)
            keys, values, pending = k[None, :], v[None, :], score[None]
        return self.out(read), (previous, (keys, values), pending, bank, position + 1)


class ByteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 50 arm {arm!r}')
        self._supervised = arm in SUPERVISED
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.embedding.weight = self.embedding.weight * EMBEDDING_SCALE
        config = {'dim': DIM, 'spread': SPREAD, 'heads': 1, 'rank': GDN_RANK}
        block = GDN if arm == 'pure_gdn' or arm in BANK_ARMS else TMT0
        self.blocks = [block(config, {}) for _ in range(1 if arm in BANK_ARMS else 2)]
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
            attention_inputs = self.attention.project(lexical, previous, mx.concatenate(
                [mx.zeros_like(previous[:, :1]), previous[:, :-1]], axis=1,
            ))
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
    """Apply answer and prose losses and the arm's registered regularization or supervision."""
    teachers = (supports, address_targets, latest)
    soft = model.attention is not None and model.attention._soft
    if model._supervised:
        require(all(teacher is not None for teacher in teachers), 'supervised loss requires all teachers')
        logits, projections = model(recall, projections=True)
    else:
        require(all(teacher is None for teacher in teachers), 'label-free arm received a teacher')
        if soft:
            logits, projections = model(recall, projections=True)
        else:
            logits = model(recall)
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(logits[:, -1, choices], targets, reduction='mean')
    loss = loss + PROSE_WEIGHT * nn.losses.cross_entropy(
        model(prose[:, :-1]), prose[:, 1:], reduction='mean',
    )
    if soft:
        _, _, _, score, route = projections
        rates = model.attention.soft_rates(route, score)
        marginal = mx.mean(rates, axis=(0, 1))
        loss = loss + SLOT_BALANCE_WEIGHT * mx.sum(mx.square(marginal - 1 / rates.shape[-1]))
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
