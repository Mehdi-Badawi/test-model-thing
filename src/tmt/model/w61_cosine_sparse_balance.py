"""Wave 61 cosine read addressing, sparse admission gate and unsupervised slot load balance."""

import math

import mlx.core as mx
import mlx.nn as nn

from tmt.model import w56_bpe_reshead_zero_pos_cue_symmetry as w56
from tmt.model.w48_zero_role_cue import _affine_scan, _unit
from tmt.util.validation import require

PURE, REF, COSINE, SPARSE, PRIMARY, ORACLE = ARMS = (
    'pure_gdn_untied',
    'reshead_soft_kv_s16_w60_ref',
    'reshead_soft_kv_s16_cosine_read',
    'reshead_soft_kv_s16_sparse_balance',
    'reshead_soft_kv_s16_cosine_sparse_balance',
    'sup_inplace_s16_reshead',
)
SOFT_ARMS = ARMS[1:-1]
COSINE_ARMS = (COSINE, PRIMARY)
BALANCE_ARMS = (SPARSE, PRIMARY)
DIM, VOCAB = w56.DIM, w56.VOCAB
SLOT_VALUE_DIM = 6
LAMBDA_MEM = 1.0
READ_TEMPERATURE = 4.0
REFERENCE_GATE_OFFSET = w56.ORTHO_GATE_OFFSET
# Factor B constants, hardcoded from development calibration before the freeze.
B_GATE = -3.0
LAMBDA_BAL = 1.0


def _previous(x):
    return mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)


def arm_config(arm, factor_b=None):
    """Effective objective and addressing constants of one arm, with optional calibration override."""
    require(arm in ARMS, f'unknown Wave 61 arm {arm!r}')
    gate, balance = (B_GATE, LAMBDA_BAL) if factor_b is None else factor_b
    soft = arm in SOFT_ARMS
    return {'cosine': arm in COSINE_ARMS,
            'gate_offset': float(gate) if arm in BALANCE_ARMS else REFERENCE_GATE_OFFSET,
            'lambda_bal': float(balance) if arm in BALANCE_ARMS else 0.0,
            'lambda_mem': LAMBDA_MEM if soft else 0.0}


class SlotAttention(w56.Attention):
    """Wave 56 slot equations with six value channels, a lexical prefix query and two optional factors."""

    def __init__(self, oracle, *, cosine=False, gate_offset=REFERENCE_GATE_OFFSET):
        super().__init__(w56.ORACLE if oracle else w56.BASELINE)
        self.v = nn.Linear(DIM, SLOT_VALUE_DIM, bias=False)
        self.out = nn.Linear(SLOT_VALUE_DIM, DIM, bias=False)
        self._cosine = cosine
        self._gate_offset = gate_offset
        if cosine:
            # A deterministic scalar leaves the shared random stream and every other tensor unchanged.
            self.log_inverse_temperature = mx.array(math.log(math.expm1(READ_TEMPERATURE)))

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + w56.DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0]
        key = w56.SOFT_CURRENT_KEY_WEIGHT * self.k(h) + self.k_prev(prior)
        query = self.q(self.norm(x + w56.PREVIOUS_WEIGHT * previous))
        if self._cosine:
            key, query = _unit(key), _unit(query)
        return query, key, self.v(h), score

    def offer(self, k, v, score):
        gate = mx.sigmoid(score + self._gate_offset)[..., None]
        content = mx.concatenate([k, v, mx.ones_like(gate)], axis=-1)
        return gate, content

    def routing(self, k):
        """Soft slot distribution of one write, from the fixed Hadamard anchors."""
        temperature = nn.softplus(self.log_temperature) + 1e-6
        return mx.softmax(temperature * (_unit(k) @ self._anchors.T), axis=-1)

    def soft_offer(self, k, v, score):
        gate, content = self.offer(k, v, score)
        return (gate * self.routing(k))[..., None], content[..., None, :]

    def read(self, q, bank):
        mass = bank[..., -1:]
        keys, values = mx.split(bank[..., :-1] / (mass + 1e-6), [w56.KEY_DIM], axis=-1)
        if self._cosine:
            keys = _unit(keys)
        keys = mx.concatenate([keys, mx.zeros_like(keys[..., :1, :])], axis=-2)
        values = mx.concatenate([values, mx.zeros_like(values[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        scale = (nn.softplus(self.log_inverse_temperature) + 1e-6 if self._oracle or self._cosine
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
        return written, mx.sigmoid(score + self._gate_offset)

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
        return updated, mx.sigmoid(score + self._gate_offset), read


class TokenModel(w56.TokenModel):
    """Reuse the Wave 56 backbone and tied residual vocabulary projection.

    The four Soft-KV arms construct modules from the same random stream. Factor A adds one deterministic
    scalar, and Factor B changes only a constant gate offset and the training objective.
    """

    def __init__(self, arm, *, factor_b=None):
        require(arm in ARMS, f'unknown Wave 61 arm {arm!r}')
        super().__init__(w56.PURE_UNTIED if arm == PURE else w56.BASELINE)
        config = arm_config(arm, factor_b)
        if arm != PURE:
            self.attention = SlotAttention(arm == ORACLE, cosine=config['cosine'],
                                           gate_offset=config['gate_offset'])
        self._arm = arm

    def memory_logits(self, memory_hidden):
        """Vocabulary logits from the associative read alone, with no hidden-state residual path."""
        return self.decode(memory_hidden)

    def features(self, tokens, *, teacher=None, diagnostics=False, bottleneck=False):
        lexical = self.embedding(tokens)
        previous = _previous(lexical)
        enc = lexical + w56.PREVIOUS_WEIGHT * previous
        hidden = lexical
        for index, block in enumerate(self.blocks):
            hidden = block.sequence(hidden, hidden if index else enc)
        projections = None
        if self.attention is not None:
            projections = self.attention.project(lexical, previous, _previous(previous))
            query, key, value, score = projections
            slots = None
            if self._arm == ORACLE:
                prev_ids = mx.concatenate([mx.full_like(tokens[:, :1], -1), tokens[:, :-1]], axis=1)
                old_ids = mx.concatenate([mx.full_like(prev_ids[:, :1], -1), prev_ids[:, :-1]], axis=1)
                slots = w56._writer_slot(tokens, prev_ids, old_ids) if teacher is None else teacher
            memory, beta = self.attention.prefixes(key, value, score, slots)
            read = self.attention.read(query, _previous(memory))
            written = self.attention.out(read)
            hidden = hidden + written
            # The bottleneck reads only the strictly causal associative output, normalized as the main path is.
            memory_hidden = self.norm(written) if (diagnostics or bottleneck) else None
        else:
            memory = mx.zeros((*tokens.shape, 0), dtype=hidden.dtype)
            beta = mx.zeros(tokens.shape, dtype=hidden.dtype)
            read = memory_hidden = memory
        hidden = self.norm(hidden)
        if diagnostics:
            return hidden, {'memory': memory, 'beta': beta, 'read': read, 'memory_hidden': memory_hidden}
        if bottleneck:
            return hidden, memory_hidden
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
        if self.attention is not None:
            attention, beta, read = self.attention.step(lexical, previous, attention, token)
            memory = attention[1]
            written = self.attention.out(read)
            hidden = hidden + written
            memory_hidden = self.norm(written) if diagnostics else None
        else:
            memory = read = memory_hidden = mx.zeros((0,), dtype=hidden.dtype)
            beta = mx.array(0.0, dtype=hidden.dtype)
        result = self.decode(self.norm(hidden)), (lexical, updated, attention)
        if diagnostics:
            return (*result, {'memory': memory, 'beta': beta, 'read': read, 'memory_hidden': memory_hidden})
        return result


def slot_balance(model, tokens):
    """Switch-style load of gate-weighted slot routing, zero for a uniform load and rising with collisions."""
    attention = model.attention
    lexical = model.embedding(tokens)
    previous = _previous(lexical)
    _, key, _, score = attention.project(lexical, previous, _previous(previous))
    gate = mx.sigmoid(score + attention._gate_offset)
    load = mx.sum(gate[..., None] * attention.routing(key), axis=(0, 1)) / (mx.sum(gate) + 1e-6)
    return w56.SLOTS * mx.sum(mx.square(load)) - 1.0


def training_loss(model, recall, targets, prose, choices, teacher=None, *, memory_weight=LAMBDA_MEM,
                  balance_weight=None):
    """Add the memory-only answer loss and, on the balance arms, the recall-only slot load balance."""
    arm = model._arm
    if arm not in SOFT_ARMS:
        return w56.training_loss(model, recall, targets, prose, choices, teacher)
    if balance_weight is None:
        balance_weight = LAMBDA_BAL if arm in BALANCE_ARMS else 0.0
    require(balance_weight == 0.0 or arm in BALANCE_ARMS, 'only the balance arms may carry a balance weight')

    recall_hidden, recall_memory = model.features(recall, bottleneck=True)
    answer_logits = model.decode(recall_hidden[:, -1])[:, choices]
    memory_logits = model.memory_logits(recall_memory[:, -1])[:, choices]
    answer = nn.losses.cross_entropy(answer_logits, targets, reduction='mean')
    memory_answer = nn.losses.cross_entropy(memory_logits, targets, reduction='mean')
    prose_hidden = model.features(prose[:, :-1])
    prose_loss = nn.losses.cross_entropy(model.decode(prose_hidden), prose[:, 1:], reduction='mean',
                                         label_smoothing=w56.PROSE_SMOOTHING)
    loss = w56.QUERY_WEIGHT * answer + w56.PROSE_WEIGHT * prose_loss
    loss = loss + memory_weight * (w56.QUERY_WEIGHT * memory_answer)
    if balance_weight:
        loss = loss + balance_weight * slot_balance(model, recall)
    return loss
