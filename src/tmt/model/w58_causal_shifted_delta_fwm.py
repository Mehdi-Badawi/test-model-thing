"""Wave 58's tied ResHead, capped Soft-KV and causal delta memory."""

import math

import mlx.core as mx
import mlx.nn as nn

from tmt.model import w56_bpe_reshead_zero_pos_cue_symmetry as w56
from tmt.model.w48_zero_role_cue import _affine_scan, _matrix_scan, _unit
from tmt.util.validation import require

PURE, SOFT, SAME, SHIFTED, PRIMARY, ORACLE = ARMS = (
    'pure_gdn_untied',
    'reshead_soft_kv_s16',
    'reshead_delta_fwm_same',
    'reshead_delta_fwm_shifted',
    'reshead_delta_fwm_shifted_curr',
    'sup_inplace_s16_reshead',
)
DELTA_ARMS = (SAME, SHIFTED, PRIMARY)
DIM, VOCAB = w56.DIM, w56.VOCAB
DK, DV = 8, 16
SLOT_VALUE_DIM = 6
GAMMA_MIN, GAMMA_INIT = 0.98, 0.998
SPARSITY_WEIGHT, DECAY_WEIGHT = 0.01, 1.0


def _previous(x):
    return mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)


class SlotAttention(w56.Attention):
    """Wave 56 slot equations with six value channels and a lexical prefix query."""

    def __init__(self, oracle):
        super().__init__(w56.ORACLE if oracle else w56.BASELINE)
        self.v = nn.Linear(DIM, SLOT_VALUE_DIM, bias=False)
        self.out = nn.Linear(SLOT_VALUE_DIM, DIM, bias=False)

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + w56.DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0]
        key = w56.SOFT_CURRENT_KEY_WEIGHT * self.k(h) + self.k_prev(prior)
        query = self.q(self.norm(x + w56.PREVIOUS_WEIGHT * previous))
        return query, key, self.v(h), score

    def read(self, q, bank):
        mass = bank[..., -1:]
        keys, values = mx.split(bank[..., :-1] / (mass + 1e-6), [w56.KEY_DIM], axis=-1)
        keys = mx.concatenate([keys, mx.zeros_like(keys[..., :1, :])], axis=-2)
        values = mx.concatenate([values, mx.zeros_like(values[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        scale = (nn.softplus(self.log_inverse_temperature) + 1e-6 if self._oracle
                 else 1 / math.sqrt(w56.KEY_DIM))
        scores = scale * (q[..., None, :] @ mx.swapaxes(keys, -1, -2))[..., 0, :]
        return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ values)[..., 0, :]

    def initial_state(self):
        dtype = self.q.weight.dtype
        state = (mx.zeros((DIM,), dtype=dtype),
                 mx.zeros((w56.SLOTS, w56.KEY_DIM + SLOT_VALUE_DIM + 1), dtype=dtype))
        return (*state, mx.full((2,), -1, dtype=mx.int32)) if self._oracle else state

    def prefixes(self, key, val, score, slots):
        if self._oracle:
            beta, contents = self.offer(key, val, score)
            positions = mx.arange(1, key.shape[1] + 1)[None, :, None]
            indices = mx.cummax(mx.where(slots[..., None] == mx.arange(w56.SLOTS), positions, 0), axis=1)
            values = mx.concatenate([mx.zeros_like(contents[:, :1]), beta * contents], axis=1)
            written = values[mx.arange(key.shape[0])[:, None, None], indices]
        else:
            rate, contents = self.soft_offer(key, val, score)
            written = _affine_scan(1 - rate, rate * contents)
        return written, mx.sigmoid(score + w56.ORTHO_GATE_OFFSET)

    def step(self, x, previous, state, token):
        older, bank = state[:2]
        query, key, value, score = self.project(x, previous, older)
        read = self.read(query, bank)
        if self._oracle:
            slot = w56._writer_slot(token, state[2][1], state[2][0])
            gate, content = self.offer(key, value, score)
            written = mx.where((mx.arange(w56.SLOTS) == slot)[:, None], gate * content, bank)
            updated = (previous, written, mx.stack([state[2][1], token]))
        else:
            rate, content = self.soft_offer(key, value, score)
            written = (1 - rate) * bank + rate * content
            updated = (previous, written)
        return updated, mx.sigmoid(score + w56.ORTHO_GATE_OFFSET), read


class DeltaAttention(nn.Module):
    """Store transposed M internally so the recurrent affine transform acts on the right."""

    def __init__(self, shifted):
        super().__init__()
        self._shifted = shifted
        self.k = nn.Linear(DIM, DK, bias=False)
        self.v = nn.Linear(DIM, DV, bias=False)
        self.gate = nn.Linear(2 * DIM, 1)
        self.gate.bias = mx.full((1,), -1.2)
        ratio = (GAMMA_INIT - GAMMA_MIN) / (1 - GAMMA_MIN)
        self.decay_logit = mx.array(math.log(ratio / (1 - ratio)))
        self.out = nn.Linear(DV, DIM, bias=False)
        if not shifted:
            self.q = nn.Linear(DIM, DK, bias=False)

    def gamma(self):
        return GAMMA_MIN + (1 - GAMMA_MIN) * mx.sigmoid(self.decay_logit)

    def project(self, hidden, previous, has_previous, *, batched=False):
        current_key = _unit(self.k(hidden))
        if self._shifted:
            key = _previous(current_key) if batched else _unit(self.k(previous))
            query = current_key
        else:
            key, query = current_key, _unit(self.q(hidden))
        beta = mx.sigmoid(self.gate(mx.concatenate([previous, hidden], axis=-1)))[..., 0]
        return key, query, self.v(hidden), mx.where(has_previous, beta, 0)

    def sequence(self, hidden):
        previous = _previous(hidden)
        key, query, value, beta = self.project(hidden, previous, mx.arange(hidden.shape[1]) > 0, batched=True)
        weighted_key = beta[..., None] * key
        a = self.gamma() * mx.eye(DK, dtype=hidden.dtype) - key[..., :, None] * weighted_key[..., None, :]
        b = value[..., :, None] * weighted_key[..., None, :]
        states = _matrix_scan(a, b)
        read = (states @ query[..., None])[..., 0]
        return states, beta, read

    def initial_state(self):
        dtype = self.k.weight.dtype
        return mx.zeros((DV, DK), dtype=dtype), mx.zeros((DIM,), dtype=dtype), mx.array(False)

    def step(self, hidden, state):
        prior, previous, has_previous = state
        key, query, value, beta = self.project(hidden, previous, has_previous)
        error = value - prior @ key
        written = self.gamma() * prior + (beta * error)[:, None] * key[None, :]
        return (written, hidden, mx.array(True)), beta, written @ query


class TokenModel(w56.TokenModel):
    """Reuse the Wave 56 backbone and tied residual vocabulary projection."""

    def __init__(self, arm):
        require(arm in ARMS, f'unknown Wave 58 arm {arm!r}')
        delta = arm in DELTA_ARMS
        super().__init__(w56.PURE_UNTIED if arm == PURE else w56.BASELINE)
        if delta:
            self.attention = DeltaAttention(arm != SAME)
        elif arm != PURE:
            self.attention = SlotAttention(arm == ORACLE)
        self._arm = arm

    def features(self, tokens, *, teacher=None, diagnostics=False, regularized=False):
        lexical = self.embedding(tokens)
        previous = _previous(lexical)
        enc = lexical + w56.PREVIOUS_WEIGHT * previous
        hidden = lexical
        for index, block in enumerate(self.blocks):
            hidden = block.sequence(hidden, hidden if index else enc)
        projections = None
        if self._arm in DELTA_ARMS:
            memory, beta, read = self.attention.sequence(hidden)
            hidden = hidden + self.attention.out(read)
        elif self.attention is not None:
            projections = self.attention.project(lexical, previous, _previous(previous))
            query, key, value, score = projections
            slots = None
            if self._arm == ORACLE:
                prev_ids = mx.concatenate([mx.full_like(tokens[:, :1], -1), tokens[:, :-1]], axis=1)
                old_ids = mx.concatenate([mx.full_like(prev_ids[:, :1], -1), prev_ids[:, :-1]], axis=1)
                slots = w56._writer_slot(tokens, prev_ids, old_ids) if teacher is None else teacher
            memory, beta = self.attention.prefixes(key, value, score, slots)
            read = self.attention.read(query, _previous(memory))
            hidden = hidden + self.attention.out(read)
        else:
            memory = mx.zeros((*tokens.shape, 0), dtype=hidden.dtype)
            beta = mx.zeros(tokens.shape, dtype=hidden.dtype)
            read = memory
        hidden = self.norm(hidden)
        if diagnostics:
            return hidden, {'memory': memory, 'beta': beta, 'read': read}
        if regularized:
            return hidden, beta
        return (hidden, projections) if teacher is not None else hidden

    def initial_state(self):
        state = super().initial_state()
        return state[0].astype(self.embedding.weight.dtype), *state[1:]

    def step(self, token, state, *, diagnostics=False):
        previous, states, attention = state
        lexical = self.embedding(token)
        enc = lexical + w56.PREVIOUS_WEIGHT * previous
        hidden, updated = lexical, []
        for index, (block, prior) in enumerate(zip(self.blocks, states, strict=True)):
            hidden, next_state = block.step(hidden, hidden if index else enc, prior)
            updated.append(next_state)
        if self._arm in DELTA_ARMS:
            attention, beta, read = self.attention.step(hidden, attention)
            memory = attention[0]
            hidden = hidden + self.attention.out(read)
        elif self.attention is not None:
            attention, beta, read = self.attention.step(lexical, previous, attention, token)
            memory = attention[1]
            hidden = hidden + self.attention.out(read)
        else:
            memory = read = mx.zeros((0,), dtype=hidden.dtype)
            beta = mx.array(0.0, dtype=hidden.dtype)
        result = self.decode(self.norm(hidden)), (lexical, updated, attention)
        return (*result, {'memory': memory, 'beta': beta, 'read': read}) if diagnostics else result


def training_loss(model, recall, targets, prose, choices, teacher=None):
    if model._arm != PRIMARY:
        return w56.training_loss(model, recall, targets, prose, choices, teacher)
    recall_features, recall_beta = model.features(recall, regularized=True)
    prose_features, prose_beta = model.features(prose[:, :-1], regularized=True)
    query_loss = nn.losses.cross_entropy(model.decode(recall_features[:, -1])[:, choices],
                                        targets, reduction='mean')
    prose_loss = nn.losses.cross_entropy(model.decode(prose_features), prose[:, 1:], reduction='mean',
                                        label_smoothing=w56.PROSE_SMOOTHING)
    sparsity = (mx.mean(recall_beta[:, 1:]) + mx.mean(prose_beta[:, 1:])) / 2
    decay = mx.square(model.attention.gamma() - GAMMA_INIT)
    return (w56.QUERY_WEIGHT * query_loss + w56.PROSE_WEIGHT * prose_loss
            + SPARSITY_WEIGHT * sparsity + DECAY_WEIGHT * decay)
