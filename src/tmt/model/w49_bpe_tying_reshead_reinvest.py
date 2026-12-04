"""Wave 49 BPE token models: residual-adapter tied head and stabilised reinvestment with label-free soft KV."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn_untied', 'gdn_soft_kv_untied', 'gdn_soft_kv_tied_full',
    'gdn_soft_kv_tied_decoupled', 'gdn_soft_kv_tied_reshead', 'gdn_soft_kv_tied_reinvested_stab',
)
PURE_UNTIED, SOFT_UNTIED, SOFT_FULL, SOFT_DECOUPLED, SOFT_RESHEAD, SOFT_STAB = ARMS
BANK_ARMS = ARMS[1:]
MATCHED_ARMS = ARMS[:5]
STOP = 256
MERGES = 768
VOCAB = 257 + MERGES
DIM = 14
SLOTS = 8
KEY_DIM = 10
SPREAD = 128
# The pure arm uses two GDN blocks. The four matched soft arms use one block plus the soft bank.
# The stabilised arm spends the saved head parameters on a deeper stack with wider feed-forwards.
# Each plan is (depth, delta-memory rank, feed-forward hidden width or None for dim x dim).
BLOCK_PLAN = {
    PURE_UNTIED: (2, 7, None), SOFT_UNTIED: (1, 5, None), SOFT_FULL: (1, 5, None),
    SOFT_DECOUPLED: (1, 5, None), SOFT_RESHEAD: (1, 5, None), SOFT_STAB: (3, 7, 154),
}
HEADS = dict(zip(ARMS, ('untied', 'untied', 'full', 'decoupled', 'reshead', 'reshead'), strict=True))
STABILISED = frozenset({SOFT_STAB})
MAX_PARAM_SPREAD = 0.02
HEAD_ALPHA = 0.25
HEAD_RANK = 4
HEAD_INIT = 0.05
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

    def mlp(self, pred):
        return self.silu(self.ffn(self.ffn_norm(pred)))

    def residual_scale(self):
        return 1.0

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
        scale = self.residual_scale()
        pred = x + scale * self.out_proj((states @ q[..., None])[..., 0])
        return pred + scale * self.mlp(pred)

    def step(self, x, enc, state):
        # Keep stream state external to the trainable module.
        hidden = self.norm(enc)
        q, k, v = (project(hidden) for project in (self.q_proj, self.k_proj, self.v_proj))
        q = q / mx.sqrt(mx.maximum(mx.sum(q * q), 1e-12))
        k = k / mx.sqrt(mx.maximum(mx.sum(k * k), 1e-12))
        beta = mx.sigmoid(self.beta_proj(hidden))
        decayed = mx.sigmoid(self.decay_logit) * state
        state = decayed + (beta * (v - decayed @ k))[:, None] * k[None, :]
        scale = self.residual_scale()
        pred = x + scale * self.out_proj(state @ q)
        return pred + scale * self.mlp(pred), state


class WideGDN(GDN):
    """GDN block whose residual feed-forward expands to a wider hidden layer."""

    def __init__(self, config, aux, hidden):
        super().__init__(config, aux)
        self.ffn = nn.Linear(DIM, hidden)
        self.ffn_out = nn.Linear(hidden, DIM, bias=False)

    def mlp(self, pred):
        return self.ffn_out(self.silu(self.ffn(self.ffn_norm(pred))))


class StableGDN(WideGDN):
    """Stabilised wide block: RMSNorm, zero-initialised branch outputs and 1/sqrt(depth) residual scaling.

    Both residual branches (delta-memory read and feed-forward) start as exact identities, so a freshly built
    deep stack passes the embedding straight to the soft bank and the head. Each branch's contribution is
    scaled by 1/sqrt(depth), which keeps the summed residual variance independent of depth.
    """

    def __init__(self, config, aux, hidden, depth):
        super().__init__(config, aux, hidden)
        self._scale = 1.0 / math.sqrt(depth)
        self.norm = nn.RMSNorm(DIM)
        self.ffn_norm = nn.RMSNorm(DIM)
        self.out_proj.weight = mx.zeros_like(self.out_proj.weight)
        self.ffn_out.weight = mx.zeros_like(self.ffn_out.weight)

    def residual_scale(self):
        return self._scale


def _softmax_read(q, k, v, bias):
    scores = (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :] / math.sqrt(KEY_DIM)
    return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]


def _unit(x):
    return x / mx.sqrt(mx.maximum(mx.sum(mx.square(x), axis=-1, keepdims=True), 1e-12))


def _hadamard_anchors():
    # Embed the rows of Sylvester H8 in the 10-dimensional key space.
    signs = [[(-1.0) ** ((row & col).bit_count()) for col in range(SLOTS)] for row in range(SLOTS)]
    return mx.pad(mx.array(signs) / math.sqrt(SLOTS), [(0, 0), (0, KEY_DIM - SLOTS)])


class Attention(nn.Module):
    """Label-free soft eight-slot KV with fixed orthogonal write anchors and a learned temperature."""

    def __init__(self):
        super().__init__()
        self._anchors = _hadamard_anchors()
        self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        self.sal_cur = nn.Linear(DIM, 1, bias=False)
        self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0]
        key = SOFT_CURRENT_KEY_WEIGHT * self.k(h)
        return self.q(h), key + self.k_prev(prior), self.v(h), score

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

    def sequence(self, q, k, v, score):
        rate, content = self.soft_offer(k, v, score)
        written = _affine_scan(1 - rate, rate * content)
        prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
        return self.out(self.soft_read(q, prior))

    def initial_state(self):
        return mx.zeros((DIM,)), mx.zeros((SLOTS, 2 * KEY_DIM + 1))

    def step(self, x, previous, state):
        older, bank = state
        q, k, v, score = self.project(x, previous, older)
        rate, content = self.soft_offer(k, v, score)
        return self.out(self.soft_read(q, bank)), (previous, (1 - rate) * bank + rate * content)


class TokenModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 49 arm {arm!r}')
        self._head_mode = HEADS[arm]
        self.embedding = nn.Embedding(VOCAB, DIM)
        self.embedding.weight = self.embedding.weight * EMBEDDING_SCALE
        depth, rank, hidden = BLOCK_PLAN[arm]
        config = {'dim': DIM, 'spread': SPREAD, 'heads': 1, 'rank': rank}
        if arm in STABILISED:
            self.blocks = [StableGDN(config, {}, hidden, depth) for _ in range(depth)]
        else:
            self.blocks = [GDN(config, {}) if hidden is None else WideGDN(config, {}, hidden)
                           for _ in range(depth)]
        # A trainable output bias in the first GDN block closes the matched-backbone budget gap.
        if hidden is None:
            self.blocks[0].ffn.bias = mx.zeros((DIM,))
        self.attention = Attention() if arm in BANK_ARMS else None
        self.norm = nn.LayerNorm(DIM)
        if self._head_mode == 'untied':
            self.head = nn.Linear(DIM, VOCAB)
            # The untied head starts as a copy of the embedding and then trains separately. This gives the
            # untied arms the same copy-aligned readout that tied heads have by construction.
            self.head.weight = mx.array(self.embedding.weight)
        elif self._head_mode == 'decoupled':
            self.bias = mx.zeros((VOCAB,))
            self.proj_a = mx.random.normal(shape=(DIM, HEAD_RANK), scale=1.0 / math.sqrt(DIM))
            self.proj_b = mx.random.normal(shape=(HEAD_RANK, DIM), scale=HEAD_INIT / math.sqrt(HEAD_RANK))
        elif self._head_mode == 'reshead':
            # Tied embedding plus a zero-initialised low-rank residual adapter: V = 0, so at step 0 the
            # head equals the plain tied head up to RMS rescaling of an already normalised vector.
            self.bias = mx.zeros((VOCAB,))
            self.gain = mx.ones((DIM,))
            self.res_u = mx.random.normal(shape=(DIM, RESHEAD_RANK), scale=1.0 / math.sqrt(DIM))
            self.res_v = mx.zeros((RESHEAD_RANK, DIM))

    def decode(self, hidden):
        if self._head_mode == 'untied':
            return self.head(hidden)
        if self._head_mode == 'full':
            return self.embedding.as_linear(hidden)
        if self._head_mode == 'reshead':
            # Full tying (no gradient scaling): h_out = rms_norm(h) * g + (h @ U) @ V.
            adapted = rms_norm(hidden) * self.gain + mx.matmul(mx.matmul(hidden, self.res_u), self.res_v)
            return self.embedding.as_linear(adapted) + self.bias
        weight = self.embedding.weight
        # The forward value is the embedding. The head's backward into it is scaled by alpha.
        weight = HEAD_ALPHA * weight + (1.0 - HEAD_ALPHA) * mx.stop_gradient(weight)
        hidden = hidden + mx.matmul(mx.matmul(hidden, self.proj_a), self.proj_b)
        return mx.matmul(hidden, weight.T) + self.bias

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
    head = {
        'untied': VOCAB * DIM + VOCAB, 'full': 0, 'decoupled': VOCAB + 2 * DIM * HEAD_RANK,
        'reshead': VOCAB + DIM + 2 * DIM * RESHEAD_RANK,
    }[HEADS[arm]]
    return VOCAB * DIM + 2 * DIM + head


def spread(counts):
    return (max(counts) - min(counts)) / min(counts)


def gates_from_counts(totals, backbones):
    """Registered budgets: matched backbones (arms 1-5), plus three total-parameter pairings within 2.00%."""
    require(len(totals) == len(backbones) == len(ARMS), 'six parameter counts are required')
    require(min(totals) > 0 and min(backbones) > 0, 'parameter counts must be positive')
    index = {arm: position for position, arm in enumerate(ARMS)}
    gates = {
        'matched_backbone_spread': spread(backbones[:5]),
        'untied_vs_stab_total_spread': spread([totals[index[SOFT_UNTIED]], totals[index[SOFT_STAB]]]),
        'untied_vs_pure_total_spread': spread([totals[index[SOFT_UNTIED]], totals[index[PURE_UNTIED]]]),
        'decoupled_vs_reshead_total_spread': spread([totals[index[SOFT_DECOUPLED]], totals[index[SOFT_RESHEAD]]]),
        'full_vs_reshead_backbone_spread': spread([backbones[index[SOFT_FULL]], backbones[index[SOFT_RESHEAD]]]),
        'full_vs_decoupled_total_spread': spread([totals[index[SOFT_FULL]], totals[index[SOFT_DECOUPLED]]]),
        'head_params_saved_reshead': non_backbone_count(SOFT_UNTIED) - non_backbone_count(SOFT_RESHEAD),
        'head_params_saved_decoupled': non_backbone_count(SOFT_UNTIED) - non_backbone_count(SOFT_DECOUPLED),
        'head_params_saved_full': non_backbone_count(SOFT_UNTIED) - non_backbone_count(SOFT_FULL),
    }
    require(gates['matched_backbone_spread'] <= MAX_PARAM_SPREAD, 'matched backbone spread exceeds 2.00%')
    require(gates['untied_vs_stab_total_spread'] <= MAX_PARAM_SPREAD,
            'untied versus stabilised total spread exceeds 2.00%')
    require(gates['untied_vs_pure_total_spread'] <= MAX_PARAM_SPREAD,
            'untied versus pure total spread exceeds 2.00%')
    require(gates['decoupled_vs_reshead_total_spread'] <= MAX_PARAM_SPREAD,
            'decoupled versus reshead total spread exceeds 2.00%')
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
