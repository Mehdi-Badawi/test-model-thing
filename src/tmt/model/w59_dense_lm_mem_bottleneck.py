"""Wave 59's tied ResHead, capped Soft-KV and label-free dense or memory-bottleneck objectives."""

import math

import mlx.core as mx
import mlx.nn as nn

from tmt.model import w56_bpe_reshead_zero_pos_cue_symmetry as w56
from tmt.model.w48_zero_role_cue import _affine_scan, _unit
from tmt.util.validation import require

PURE, SPARSE, DENSE, MEM, PRIMARY, ORACLE = ARMS = (
    'pure_gdn_untied',
    'reshead_soft_kv_s16_sparse',
    'reshead_soft_kv_s16_dense_lm',
    'reshead_soft_kv_s16_mem_bottleneck',
    'reshead_soft_kv_s16_dense_mem_bottleneck',
    'sup_inplace_s16_reshead',
)
SOFT_ARMS = (SPARSE, DENSE, MEM, PRIMARY)
DENSE_ARMS = (DENSE, PRIMARY)
MEM_ARMS = (MEM, PRIMARY)
DIM, VOCAB = w56.DIM, w56.VOCAB
SLOT_VALUE_DIM = 6
# Scalar objective weights, fixed by development calibration before the freeze.
LAMBDA_DENSE, LAMBDA_MEM = 0.25, 1.0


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


class TokenModel(w56.TokenModel):
    """Reuse the Wave 56 backbone and tied residual vocabulary projection.

    The four Soft-KV arms construct byte-identical modules from the same random stream.
    They differ only in the training objective chosen by ``training_loss``.
    """

    def __init__(self, arm):
        require(arm in ARMS, f'unknown Wave 59 arm {arm!r}')
        super().__init__(w56.PURE_UNTIED if arm == PURE else w56.BASELINE)
        if arm != PURE:
            self.attention = SlotAttention(arm == ORACLE)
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
            memory_hidden = self.norm(written)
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
            memory_hidden = self.norm(written)
        else:
            memory = read = memory_hidden = mx.zeros((0,), dtype=hidden.dtype)
            beta = mx.array(0.0, dtype=hidden.dtype)
        result = self.decode(self.norm(hidden)), (lexical, updated, attention)
        if diagnostics:
            return (*result, {'memory': memory, 'beta': beta, 'read': read, 'memory_hidden': memory_hidden})
        return result


def dense_next_token_loss(logits, tokens):
    """Uniform causal next-token cross-entropy over positions 0..T-2.

    The weight of every position is identical. Nothing here inspects a token's value or role.
    """
    return nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction='mean')


def training_loss(model, recall, targets, prose, choices, teacher=None, weights=None):
    """Answer and prose cross-entropy plus the arm's label-free dense and memory-only terms."""
    arm = model._arm
    if arm not in (DENSE, MEM, PRIMARY):
        return w56.training_loss(model, recall, targets, prose, choices, teacher)
    dense, memory = (LAMBDA_DENSE, LAMBDA_MEM) if weights is None else weights
    recall_hidden, recall_memory = model.features(recall, bottleneck=True)
    prose_hidden, prose_memory = model.features(prose[:, :-1], bottleneck=True)
    recall_logits = model.decode(recall_hidden)
    loss = w56.QUERY_WEIGHT * nn.losses.cross_entropy(recall_logits[:, -1][:, choices], targets, reduction='mean')
    loss += w56.PROSE_WEIGHT * nn.losses.cross_entropy(
        model.decode(prose_hidden), prose[:, 1:], reduction='mean', label_smoothing=w56.PROSE_SMOOTHING,
    )
    if arm in DENSE_ARMS:
        loss += dense * dense_next_token_loss(recall_logits, recall)
    if arm in MEM_ARMS:
        terminal = nn.losses.cross_entropy(model.memory_logits(recall_memory[:, -1])[:, choices], targets,
                                           reduction='mean')
        prose_loss = nn.losses.cross_entropy(model.memory_logits(prose_memory), prose[:, 1:], reduction='mean',
                                             label_smoothing=w56.PROSE_SMOOTHING)
        loss += memory * (w56.QUERY_WEIGHT * terminal + w56.PROSE_WEIGHT * prose_loss)
    return loss
