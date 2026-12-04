"""Wave 47 byte models for capacity-limited recall and prose modeling."""

import ctypes
from functools import lru_cache
import math
import operator
from pathlib import Path
import subprocess
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.blocks import TMT0Block
from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import require


ARMS = (
    'pure_gdn', 'tmt0_global_attn', 'gdn_soft_kv_e2e_ortho',
    'gdn_soft_kv_e2e_ortho_erase', 'gdn_soft_kv_e2e_keymatch', 'gdn_salience_kv_sup_inplace',
)
DIM = 24
VOCAB = 257
SLOTS = 8
SUPERVISED = ARMS[-1:]
BANK_ARMS = ARMS[2:]
ORTHO_ARM, ERASE_ARM, KEYMATCH_ARM = ARMS[2:5]
SOFT_ARMS = (ORTHO_ARM, ERASE_ARM, KEYMATCH_ARM)
INPLACE_ARM = SUPERVISED[0]
MATCH_COSINE = 0.80
ORTHO_TEMPERATURE = 4.0
ORTHO_GATE_OFFSET = -1.2
ERASE_OFFSET = -4.0
MATCH_SLOPE = 20.0
MATCH_CENTER = 0.82
FREE_MASS_PENALTY = 4.0
DELIMITER_WEIGHT = 0.5
SOFT_CURRENT_KEY_WEIGHT = 0.25
RECENCY = 0.004
KEY_DIM = 10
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


def _softmax_read(q, k, v, bias, scale=None):
    scores = (q[..., None, :] @ mx.swapaxes(k, -1, -2))[..., 0, :] / math.sqrt(KEY_DIM)
    if scale is not None:
        scores = scale * scores
    return (mx.softmax(scores + bias, axis=-1)[..., None, :] @ v)[..., 0, :]


def _empty_bank(batch):
    return (mx.zeros((batch, SLOTS, KEY_DIM)), mx.zeros((batch, SLOTS, KEY_DIM)),
            mx.full((batch, SLOTS), -mx.inf), mx.zeros((batch, SLOTS), dtype=mx.int32))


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


def _hadamard_anchors():
    # Embed the rows of Sylvester H8 in the 10-dimensional key space.
    signs = [[(-1.0) ** ((row & col).bit_count()) for col in range(SLOTS)] for row in range(SLOTS)]
    return mx.pad(mx.array(signs) / math.sqrt(SLOTS), [(0, 0), (0, KEY_DIM - SLOTS)])


def _write_terms(content, route, gate, erase):
    rate = (route * gate[..., None])[..., None]
    keep = 1 - rate
    if erase is not None:
        keep = keep * (1 - (route * erase[..., None])[..., None])
    return keep, rate * content[..., None, :]


def _keymatch_step(bank, unit_key, content, logits, gate, erase):
    mass = bank[..., -1]
    cosine = mx.sum(unit_key[..., None, :] * _unit(bank[..., :KEY_DIM]), axis=-1)
    live = mass * mx.exp(MATCH_SLOPE * (cosine - MATCH_CENTER))
    free = mx.softmax(logits - FREE_MASS_PENALTY * mass, axis=-1)
    route = (free + live) / (1 + mx.sum(live, axis=-1, keepdims=True))
    keep, add = _write_terms(content, route, gate, erase)
    return keep * bank + add


# Live-key routing depends on the preceding state, so an affine prefix scan
# would change the recurrence. The two erase arms share a CPU update and reverse
# pass. Projection, reading, and the rest of training use MLX differentiation.
_KEYMATCH_CPU = r"""
extern float expf(float);
extern float sqrtf(float);
typedef __SIZE_TYPE__ size_t;

#define WIDTH (2 * KEY_DIM + 1)

typedef struct {
    float free[SLOTS], live[SLOTS], exp_match[SLOTS], cosine[SLOTS];
    float inv_norm[SLOTS], norm2[SLOTS], route[SLOTS], denominator;
} Routing;

static Routing routing(const float *state, const float *key, const float *logits, int matching) {
    Routing r;
    float maximum = -__builtin_inff();
    for (int slot = 0; slot < SLOTS; ++slot) {
        const float *p = state + slot * WIDTH;
        float dot = 0, norm2 = 0;
        for (int i = 0; matching && i < KEY_DIM; ++i) {
            dot += p[i] * key[i];
            norm2 += p[i] * p[i];
        }
        r.norm2[slot] = norm2;
        r.inv_norm[slot] = 1 / sqrtf(norm2 > 1e-12f ? norm2 : 1e-12f);
        r.cosine[slot] = dot * r.inv_norm[slot];
        r.exp_match[slot] = matching ? expf(MATCH_SLOPE * (r.cosine[slot] - MATCH_CENTER)) : 0;
        r.live[slot] = p[WIDTH - 1] * r.exp_match[slot];
        r.free[slot] = logits[slot] - matching * FREE_MASS_PENALTY * p[WIDTH - 1];
        maximum = maximum > r.free[slot] ? maximum : r.free[slot];
    }
    float free_sum = 0, live_sum = 0;
    for (int slot = 0; slot < SLOTS; ++slot) {
        r.free[slot] = expf(r.free[slot] - maximum);
        free_sum += r.free[slot];
        live_sum += r.live[slot];
    }
    r.denominator = 1 + live_sum;
    for (int slot = 0; slot < SLOTS; ++slot) {
        r.free[slot] /= free_sum;
        r.route[slot] = (r.free[slot] + r.live[slot]) / r.denominator;
    }
    return r;
}

void scan_step(int matching, const float *prior, const float *key, const float *content,
               const float *logits, float gate, float erase, float *next) {
    Routing r = routing(prior, key, logits, matching);
    for (int s = 0; s < SLOTS; ++s) {
        float rate = gate * r.route[s];
        float keep = (1 - rate) * (1 - erase * r.route[s]);
        for (int i = 0; i < WIDTH; ++i) {
            int j = s * WIDTH + i;
            next[j] = keep * prior[j] + rate * content[i];
        }
    }
}

void scan(size_t batch, size_t length, int matching, const float *key, const float *content,
          const float *logits, const float *gate, const float *erase, float *states) {
    const float empty[SLOTS * WIDTH] = {0};
    for (size_t b = 0; b < batch; ++b) {
        const float *prior = empty;
        for (size_t t = b * length; t < (b + 1) * length; ++t) {
            float *next = states + t * SLOTS * WIDTH;
            scan_step(matching, prior, key + t * KEY_DIM, content + t * WIDTH,
                      logits + t * SLOTS, gate[t], erase[t], next);
            prior = next;
        }
    }
}

void scan_vjp(size_t batch, size_t length, int matching, const float *key, const float *content,
              const float *logits, const float *gate, const float *erase,
              const float *states, const float *cotangent,
              float *d_key, float *d_content, float *d_logits, float *d_gate, float *d_erase) {
    const float empty[SLOTS * WIDTH] = {0};
    for (size_t b = 0; b < batch; ++b) {
        float carry[SLOTS * WIDTH] = {0};
        for (size_t j = length; j > 0; --j) {
            size_t t = b * length + j - 1;
            const float *prior = j == 1 ? empty : states + (t - 1) * SLOTS * WIDTH;
            const float *incoming = key + t * KEY_DIM;
            Routing r = routing(prior, incoming, logits + t * SLOTS, matching);
            float d_route[SLOTS], route_dot = 0, free_dot = 0;
            for (int s = 0; s < SLOTS; ++s) {
                float rate = gate[t] * r.route[s];
                float forget_keep = 1 - erase[t] * r.route[s];
                float keep = (1 - rate) * forget_keep;
                float d_rate = 0, d_forget = 0;
                for (int i = 0; i < WIDTH; ++i) {
                    int index = s * WIDTH + i;
                    float grad = carry[index] + cotangent[t * SLOTS * WIDTH + index];
                    d_content[t * WIDTH + i] += grad * rate;
                    d_rate += grad * (content[t * WIDTH + i] - forget_keep * prior[index]);
                    d_forget -= grad * (1 - rate) * prior[index];
                    carry[index] = grad * keep;
                }
                d_gate[t] += d_rate * r.route[s];
                d_erase[t] += d_forget * r.route[s];
                d_route[s] = d_rate * gate[t] + d_forget * erase[t];
                route_dot += r.route[s] * d_route[s];
                free_dot += r.free[s] * d_route[s];
            }
            for (int s = 0; s < SLOTS; ++s) {
                float d_free = r.free[s] * (d_route[s] - free_dot) / r.denominator;
                d_logits[t * SLOTS + s] = d_free;
                if (!matching) continue;
                float d_live = (d_route[s] - route_dot) / r.denominator;
                float d_cosine = MATCH_SLOPE * r.live[s] * d_live;
                carry[s * WIDTH + WIDTH - 1] += d_live * r.exp_match[s] - FREE_MASS_PENALTY * d_free;
                for (int i = 0; i < KEY_DIM; ++i) {
                    int index = s * WIDTH + i;
                    float unit = prior[index] * r.inv_norm[s];
                    float correction = r.norm2[s] > 1e-12f ? r.cosine[s] * unit : 0;
                    d_key[t * KEY_DIM + i] += d_cosine * unit;
                    carry[index] += d_cosine * r.inv_norm[s] * (incoming[i] - correction);
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=1)
def _keymatch_cpu():
    with tempfile.TemporaryDirectory(prefix='tmt-w47-cpu-') as directory:
        library = Path(directory) / 'keymatch.so'
        defines = {
            'SLOTS': SLOTS, 'KEY_DIM': KEY_DIM, 'FREE_MASS_PENALTY': f'{FREE_MASS_PENALTY}f',
            'MATCH_SLOPE': f'{MATCH_SLOPE}f', 'MATCH_CENTER': f'{MATCH_CENTER}f',
        }
        result = subprocess.run(
            ['gcc', '-std=c99', '-O3', '-ffp-contract=off', '-shared', '-fPIC', '-nostdlib',
             *(f'-D{name}={value}' for name, value in defines.items()),
             '-x', 'c', '-', '-o', str(library), '-l:libm.so.6'],
            input=_KEYMATCH_CPU, text=True, capture_output=True,
        )
        require(result.returncode == 0, f'Wave 47 CPU scan compilation failed: {result.stderr.strip()}')
        native = ctypes.CDLL(library)
    pointer = ctypes.POINTER(ctypes.c_float)
    for function, count in ((native.scan, 6), (native.scan_vjp, 12)):
        function.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, *([pointer] * count)]
        function.restype = None
    native.scan_step.argtypes = [ctypes.c_int, *([pointer] * 4), ctypes.c_float, ctypes.c_float, pointer]
    native.scan_step.restype = None
    return native


def _float_buffer(array):
    require(array.dtype == mx.float32, 'Wave 47 CPU scan requires float32 arrays')
    return (ctypes.c_float * array.size).from_buffer_copy(memoryview(mx.contiguous(array)))


def _float_array(buffer, shape):
    return mx.array(memoryview(buffer)).reshape(shape)


def _compiled_step(matching, bank, key, content, logits, gate, erase):
    state = (ctypes.c_float * bank.size)()
    _keymatch_cpu().scan_step(matching, *map(_float_buffer, (bank, key, content, logits)),
                              gate.item(), erase.item(), state)
    return _float_array(state, bank.shape)


def _compiled_scan(matching):
    @mx.custom_function
    def scan(key, content, logits, gate, erase):
        batch, length = gate.shape
        shape = (batch, length, SLOTS, 2 * KEY_DIM + 1)
        states = (ctypes.c_float * math.prod(shape))()
        _keymatch_cpu().scan(batch, length, matching,
                            *map(_float_buffer, (key, content, logits, gate, erase)), states)
        return _float_array(states, shape)

    @scan.vjp
    def reverse(primals, cotangent, states):
        batch, length = primals[3].shape
        grads = [(ctypes.c_float * array.size)() for array in primals]
        _keymatch_cpu().scan_vjp(
            batch, length, matching, *map(_float_buffer, (*primals, states, cotangent)), *grads,
        )
        return tuple(_float_array(grad, array.shape) for grad, array in zip(grads, primals, strict=True))

    return scan


_erase_scan = _compiled_scan(False)
_keymatch_scan = _compiled_scan(True)


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self._global = arm == 'tmt0_global_attn'
        self._bank = arm in BANK_ARMS
        self._soft = arm in SOFT_ARMS
        self._keymatch = arm == KEYMATCH_ARM
        self._erase = arm in (ERASE_ARM, KEYMATCH_ARM)
        if self._soft:
            self._anchors = _hadamard_anchors()
            self.log_temperature = mx.array(math.log(math.expm1(ORTHO_TEMPERATURE)))
        if self._erase:
            self.erase_offset = mx.array(ERASE_OFFSET)
        if self._global:
            self.read_scale = mx.array(1.0)
            self.score_scale = mx.array(1.0)
        self.norm = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k = nn.Linear(DIM, KEY_DIM, bias=False)
        self.k_prev = nn.Linear(DIM, KEY_DIM, bias=False)
        self.v = nn.Linear(DIM, KEY_DIM, bias=False)
        self.out = nn.Linear(KEY_DIM, DIM, bias=False)
        if self._bank:
            self.sal_cur = nn.Linear(DIM, 1, bias=False)
            self.sal_prev = nn.Linear(DIM, 1, bias=False)

    def project(self, x, previous, older):
        h = self.norm(x)
        prior = self.norm(older + DELIMITER_WEIGHT * previous)
        score = (self.sal_cur(h) + self.sal_prev(self.norm(previous)))[..., 0] if self._bank else None
        current_key = self.k(h)
        key = SOFT_CURRENT_KEY_WEIGHT * current_key if self._soft else current_key
        return self.q(h), key + self.k_prev(prior), self.v(h), score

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
            scores = self.score_scale * (q @ mx.swapaxes(k, -1, -2) / math.sqrt(KEY_DIM))
            mask = positions[:, None] >= positions[None, :]
            scores = scores + RECENCY * (positions[None, :] - positions[:, None])
            return self.read_scale * self.out(mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1) @ v)
        if self._soft:
            if self._erase:
                scan = _keymatch_scan if self._keymatch else _erase_scan
                written = scan(*self.erase_offer(k, v, score))
            else:
                rate, content = self.orthogonal_offer(k, v, score)
                written = _affine_scan(1 - rate, rate * content)
            prior = mx.concatenate([mx.zeros_like(written[:, :1]), written[:, :-1]], axis=1)
            return self.out(self.soft_read(q, prior))
        bank = _inplace_sequence(k, v, score)
        return self.out(self.bank_read(q, bank, positions[:, None]))

    def orthogonal_offer(self, k, v, score):
        # Keep the frozen Wave 46 control's operation order through the scan.
        temperature = nn.softplus(self.log_temperature) + 1e-6
        distribution = mx.softmax(temperature * (_unit(k) @ self._anchors.T), axis=-1)
        rates = mx.sigmoid(score + ORTHO_GATE_OFFSET)[..., None] * distribution
        content = mx.concatenate([k, v, mx.ones_like(score[..., None])], axis=-1)
        return rates[..., None], content[..., None, :]

    def erase_offer(self, k, v, score):
        unit_key = _unit(k)
        temperature = nn.softplus(self.log_temperature) + 1e-6
        logits = temperature * (unit_key @ self._anchors.T)
        gate = mx.sigmoid(score + ORTHO_GATE_OFFSET)
        erase = mx.sigmoid(score + ORTHO_GATE_OFFSET + self.erase_offset)
        content = mx.concatenate([k, v, mx.ones_like(score[..., None])], axis=-1)
        return unit_key, content, logits, gate, erase

    def soft_read(self, q, bank):
        mass = bank[..., -1:]
        k, v = mx.split(bank[..., :-1] / (mass + 1e-6), 2, axis=-1)
        k = mx.concatenate([k, mx.zeros_like(k[..., :1, :])], axis=-2)
        v = mx.concatenate([v, mx.zeros_like(v[..., :1, :])], axis=-2)
        bias = mx.concatenate([mx.log(mass[..., 0] + 1e-6), mx.zeros_like(mass[..., 0, :])], axis=-1)
        return _softmax_read(q, k, v, bias)

    def initial_state(self):
        if self._soft:
            return mx.zeros((DIM,)), mx.zeros((SLOTS, 2 * KEY_DIM + 1))
        cache = (mx.zeros((0, KEY_DIM)), mx.zeros((0, KEY_DIM)))
        pending = mx.zeros((0,)) if self._bank else None
        bank = tuple(part[0] for part in _empty_bank(1)) if self._bank else None
        if bank is not None:
            bank = (*bank[:3], mx.full_like(bank[3], -1))
        return mx.zeros((DIM,)), cache, pending, bank, mx.array(0, dtype=mx.int32)

    def step(self, x, previous, state):
        if self._soft:
            older, bank = state
            q, k, v, score = self.project(x, previous, older)
            if self._erase:
                updated = _compiled_step(self._keymatch, bank, *self.erase_offer(k, v, score))
            else:
                rate, content = self.orthogonal_offer(k, v, score)
                updated = (1 - rate) * bank + rate * content
            return self.out(self.soft_read(q, bank)), (previous, updated)
        older, (keys, values), pending, bank, position = state
        q, k, v, score = self.project(x, previous, older)
        if self._global:
            keys = mx.concatenate([keys, k[None, :]], axis=0)
            values = mx.concatenate([values, v[None, :]], axis=0)
            bias = RECENCY * (mx.arange(keys.shape[0]) - keys.shape[0] + 1)
            read = self.read_scale * _softmax_read(q, keys, values, bias, self.score_scale)
        else:
            if pending.size:
                offered_keys = mx.concatenate([bank[0], keys], axis=0)
                offered_scores = mx.concatenate([bank[2], pending])
                offered_positions = mx.concatenate([bank[3], (position - 1)[None]])
                indices = mx.array(_inplace_admit(
                    list(range(SLOTS)), SLOTS, _unit(offered_keys).tolist(),
                    _ranks(offered_scores).tolist(), offered_positions.tolist(),
                ))
                bank = (offered_keys[indices], mx.concatenate([bank[1], values])[indices],
                        offered_scores[indices], offered_positions[indices])
            # The slot indices stay stable. Read in chronological order to match the batch reduction.
            order = mx.argsort(bank[3])
            visible = tuple(part[order] for part in bank)
            read = self.bank_read(q, visible, position)
            keys, values, pending = k[None, :], v[None, :], score[None]
        return self.out(read), (previous, (keys, values), pending, bank, position + 1)


class ByteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, f'unknown Wave 47 arm {arm!r}')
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
    require(spread < MAX_PARAM_SPREAD, 'parameter spread exceeds 2.00%')
    return spread


def training_loss(model, recall, targets, prose, choices, supports=None, address_targets=None, latest=None):
    """Shared recall and prose CE with address and salience teachers for in-place KV."""
    teachers = (supports, address_targets, latest)
    if model._supervised:
        require(all(teacher is not None for teacher in teachers), 'supervised loss requires all teachers')
    else:
        require(all(teacher is None for teacher in teachers), 'label-free arm received a teacher')
    if model._supervised:
        logits, recall_projections = model(recall, projections=True)
    else:
        logits = model(recall)
    recall_logits = logits[:, -1, choices]
    prose_logits = model(prose[:, :-1])
    loss = QUERY_WEIGHT * nn.losses.cross_entropy(recall_logits, targets, reduction='mean')
    loss = loss + PROSE_WEIGHT * nn.losses.cross_entropy(
        prose_logits, prose[:, 1:], reduction='mean',
    )
    if model._supervised:
        q, k, _, salience = recall_projections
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
