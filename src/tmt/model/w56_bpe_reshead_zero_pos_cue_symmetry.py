"""Wave 56 tied ResHead and causal sixteen-slot write/read ablations."""

import math
import random

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.w48_zero_role_cue import GDN, _affine_scan, _unit
from tmt.util.validation import require


ARMS = (
    'pure_gdn_untied',
    'reshead_s16_baseline',
    'reshead_s16_normkey_ortho',
    'reshead_s16_lag_curriculum',
    'reshead_s16_normkey_curriculum',
    'sup_inplace_s16_reshead',
)
PURE_UNTIED, BASELINE, NORMKEY, CURRICULUM, COMBINED, ORACLE = ARMS
BANK_ARMS = ARMS[1:]
NORMKEY_ARMS = (NORMKEY, COMBINED)
CURRICULUM_ARMS = (CURRICULUM, COMBINED)
STOP = 256
MERGES = 768
VOCAB = 257 + MERGES
DIM = 14
SPREAD = 128
SLOTS = KEY_DIM = 16
PLAN = {PURE_UNTIED: (2, 7, 0, 0, 'untied'),
        **{arm: (1, 5, SLOTS, KEY_DIM, 'reshead') for arm in BANK_ARMS}}
HEADS = {arm: plan[4] for arm, plan in PLAN.items()}
KEY_START, COLON, VALUE_START = ord('A'), ord(':'), ord('W')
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
ADDRESS_WEIGHT = 1.0
SALIENCE_WEIGHT = 1.0


def slots_of(arm):
    return PLAN[arm][2]


def key_dim_of(arm):
    return PLAN[arm][3]


def rms_norm(x):
    """Parameter-free RMS normalisation over the last axis."""
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + NORM_EPS)


def hadamard_anchors(slots, key_dim):
    """Rows of Sylvester H_slots, scaled to unit norm and zero-padded to the key dimension."""
    require(slots > 0 and slots & (slots - 1) == 0 and key_dim >= slots, 'Hadamard anchors need 2^n rows')
    signs = [[(-1.0) ** ((row & col).bit_count()) for col in range(slots)] for row in range(slots)]
    return mx.pad(mx.array(signs) / math.sqrt(slots), [(0, 0), (0, key_dim - slots)])


def orthogonal_basis():
    """Use a separate fixed RNG so changing the basis leaves shared trainable tensors paired."""
    rng = random.Random(56)
    rows = []
    for _ in range(SLOTS):
        row = [rng.gauss(0, 1) for _ in range(KEY_DIM)]
        for previous in rows:
            dot = math.fsum(left * right for left, right in zip(row, previous, strict=True))
            row = [left - dot * right for left, right in zip(row, previous, strict=True)]
        norm = math.sqrt(math.fsum(value * value for value in row))
        rows.append([value / norm for value in row])
    return mx.array(rows)


def _writer_slot(token, previous, older):
    """The oracle alone receives the exact lexical K:V rule, including on evaluation."""
    slot = older - KEY_START
    value = token - VALUE_START
    return mx.where((previous == COLON) & (slot >= 0) & (slot < SLOTS)
                    & (value >= 0) & (value < 4), slot, -1)


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self._normkey = arm in NORMKEY_ARMS
        self._oracle = arm == ORACLE
        self._anchors = hadamard_anchors(SLOTS, KEY_DIM)
        self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        self.sal_cur = nn.Linear(DIM, 1, bias=False)
        self.sal_prev = nn.Linear(DIM, 1, bias=False)
        if self._normkey:
            self.key_basis = orthogonal_basis()
            self.log_inverse_temperature = mx.array(math.log(math.expm1(4.0)))
        if self._oracle:
            # Use the baseline's scalar budget for the oracle's learned read temperature.
            self.log_inverse_temperature = self.log_temperature
            del self['log_temperature']

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0]
        key = SOFT_CURRENT_KEY_WEIGHT * self.k(h) + self.k_prev(prior)
        query = self.q(h)
        if self._normkey:
            key, query = _unit(key), _unit(query)
        return query, key, self.v(h), score

    def offer(self, k, v, score):
        gate = mx.sigmoid(score + ORTHO_GATE_OFFSET)[..., None]
        content = mx.concatenate([k, v, mx.ones_like(gate)], axis=-1)
        return gate, content

    def soft_offer(self, k, v, score):
        gate, content = self.offer(k, v, score)
        temperature = nn.softplus(self.log_temperature) + 1e-6
        basis = _unit(self.key_basis) if self._normkey else self._anchors
        distribution = mx.softmax(temperature * (_unit(k) @ basis.T), axis=-1)
        return (gate * distribution)[..., None], content[..., None, :]

    def read(self, q, bank):
        mass = bank[..., -1:]
        k, v = mx.split(bank[..., :-1] / (mass + 1e-6), 2, axis=-1)
        if self._normkey:
            k = _unit(k)
        k = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        v = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        if self._normkey or self._oracle:
            scale = nn.softplus(self.log_inverse_temperature) + 1e-6
            scores = scale * (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :]
        else:
            scores = (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :] / math.sqrt(KEY_DIM)
        return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]

    def sequence(self, q, k, v, score, *, write_slots=None):
        if self._oracle:
            gate, content = self.offer(k, v, score)
            positions = mx.arange(1, k.shape[1] + 1)[None, :, None]
            indices = mx.cummax(mx.where(write_slots[..., None] == mx.arange(SLOTS), positions, 0), axis=1)
            indices = mx.concatenate([mx.zeros_like(indices[:, :1]), indices[:, :-1]], axis=1)
            values = mx.concatenate([mx.zeros_like(content[:, :1]), gate * content], axis=1)
            prior = values[mx.arange(k.shape[0])[:, None, None], indices]
        else:
            rate, content = self.soft_offer(k, v, score)
            written = _affine_scan(1 - rate, rate * content)
            prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
        return self.out(self.read(q, prior))

    def initial_state(self):
        state = (mx.zeros((DIM,)), mx.zeros((SLOTS, 2 * KEY_DIM + 1)))
        return (*state, mx.full((2,), -1, dtype=mx.int32)) if self._oracle else state

    def step(self, x, previous, state, token):
        older, bank = state[:2]
        q, k, v, score = self.project(x, previous, older)
        read = self.out(self.read(q, bank))
        if self._oracle:
            slot = _writer_slot(token, state[2][1], state[2][0])
            gate, content = self.offer(k, v, score)
            updated = mx.where((mx.arange(SLOTS) == slot)[:, None], gate * content, bank)
            return read, (previous, updated, mx.stack([state[2][1], token]))
        rate, content = self.soft_offer(k, v, score)
        return read, (previous, (1 - rate) * bank + rate * content)

    def used_slots(self, state):
        return int(mx.sum(state[1][:, -1] > 0).item())


class TokenModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 56 arm {arm!r}')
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
        adapted = rms_norm(hidden) * self.gain + mx.matmul(mx.matmul(hidden, self.res_u), self.res_v)
        return self.embedding.as_linear(adapted) + self.bias

    def features(self, tokens, *, teacher=None):
        lexical = x = self.embedding(tokens)
        previous = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
        enc = x + PREVIOUS_WEIGHT * previous
        for index, block in enumerate(self.blocks):
            x = block.sequence(x, x if index else enc)
        if self.attention is None:
            return self.norm(x)
        older = mx.concatenate([mx.zeros_like(previous[:, :1]), previous[:, :-1]], axis=1)
        projections = self.attention.project(lexical, previous, older)
        write_slots = None
        if self.attention._oracle:
            prev_ids = mx.concatenate([mx.full_like(tokens[:, :1], -1), tokens[:, :-1]], axis=1)
            old_ids = mx.concatenate([mx.full_like(prev_ids[:, :1], -1), prev_ids[:, :-1]], axis=1)
            write_slots = _writer_slot(tokens, prev_ids, old_ids) if teacher is None else teacher
        x = self.norm(x + self.attention.sequence(*projections, write_slots=write_slots))
        return (x, projections) if teacher is not None else x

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
            read, attention = self.attention.step(embedding, previous, attention, token)
            x = x + read
        return self.decode(self.norm(x)), (embedding, updated, attention)


def parameter_count(model, *, backbone_only=False):
    return sum(value.size for name, value in tree_flatten(model.trainable_parameters())
               if not backbone_only or name.startswith(('blocks.', 'attention.')))


def gates_from_counts(totals, backbones):
    require(len(totals) == len(backbones) == len(ARMS), 'six parameter counts are required')
    require(min(totals) > 0 and min(backbones) > 0, 'parameter counts must be positive')
    require(totals[1] == totals[3] == totals[5] and totals[2] == totals[4],
            'unexpected curriculum or oracle parameter difference')
    return {
        'baseline_vs_pure_reduction': 1 - totals[1] / totals[0],
        'normkey_extra_parameters': totals[2] - totals[1],
        's16_backbone_spread': (max(backbones[1:]) - min(backbones[1:])) / min(backbones[1:]),
    }


def parameter_gates(models):
    return gates_from_counts([parameter_count(model) for model in models],
                             [parameter_count(model, backbone_only=True) for model in models])


def training_loss(model, recall, targets, prose, choices, teacher=None):
    """Answer and prose cross-entropy, with write and address supervision only for the oracle."""
    feature = model.features(recall, teacher=None if teacher is None else teacher[0])
    if teacher is not None:
        feature, (q, k, _, salience) = feature
    logits = model.decode(feature[:, -1])[:, choices]
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(logits, targets, reduction='mean')
    loss += PROSE_WEIGHT * nn.losses.cross_entropy(
        model(prose[:, :-1]), prose[:, 1:], reduction='mean', label_smoothing=PROSE_SMOOTHING,
    )
    if teacher is not None:
        slots, supports, address = teacher
        keys = k[mx.arange(k.shape[0])[:, None], supports]
        scores = mx.sum(q[:, -1:, :] * keys, axis=-1)
        loss += ADDRESS_WEIGHT * nn.losses.cross_entropy(scores, address, reduction='mean')
        positive = slots >= 0
        positive_loss = mx.sum(mx.where(positive, nn.softplus(-salience), 0)) / supports.size
        negative_loss = mx.sum(mx.where(positive, 0, nn.softplus(salience))) / (slots.size - supports.size)
        loss += SALIENCE_WEIGHT * (positive_loss + negative_loss) / 2
    return loss
