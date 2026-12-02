from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree

_ALPHA_EPS = 1e-6
_PHASE_SCALE = 1.0

DEFAULT_HALFLIFE_MAX = 96.0
DEFAULT_THETA_MAX = math.pi / 2.0

def halflives_logspace(longest: float, count: int) -> mx.array:
    """Log-spaced half-lives (in tokens) spanning exactly `[1, longest]` (`I#10` parameterization)."""

    longest = float(longest)
    validation.require(math.isfinite(longest) and longest > 1.0, 'complex_rot half-life maximum must be finite and > 1')
    validation.positive(count, 'count')
    if count == 1: return mx.array([math.sqrt(longest)], dtype = mx.float32)
    return mx.exp(mx.linspace(0.0, math.log(longest), count))

def halflives_from_logit(decay_logit: mx.array) -> list[float]:
    """Half-lives `H = -ln 2 / ln sigmoid(logit)` in tokens, in channel order."""

    rho = mx.sigmoid(decay_logit).reshape((-1,))
    mx.eval(rho)
    return [-math.log(2.0) / math.log(min(max(float(v), 1e-7), 1.0 - 1e-7)) for v in rho.tolist()]

def _input_gain(rho: mx.array, normalized: bool) -> mx.array:
    """`I#10` stationary-variance gain `sqrt(1 - rho^2)`, or unit gain (TMT0-style integration) when disabled."""

    if not normalized: return mx.ones_like(rho)
    return mx.sqrt(mx.maximum(1.0 - rho * rho, _ALPHA_EPS))

def _float_option(config: Config, name: str, default: float) -> float:
    if name not in config: return default

    value = config[name]
    validation.require(isinstance(value, (int, float)) and not isinstance(value, bool), f'config key \'{name}\' must be a number')
    validation.finite(float(value), name)
    return float(value)

class ComplexRotBlock(Block):
    """Multi-timescale input-dependent 2D rotational (complex-pair) linear recurrence.

    Channels are grouped into `dim // 2` complex pairs `z`, each decaying with its own log-spaced
    half-life in `[1, rot_halflife_max]` tokens and rotating by an input-dependent phase:

        z_t = rho * exp(i * theta_t) * z_{t-1} + alpha * (g_t * u_t)

    with `theta_t = theta_base + tanh(w_theta * mean(u_t) + b_theta)`, `alpha = sqrt(1 - rho^2)` and
    a per-channel sigmoid input gate `g_t`. Only the encoder embedding of token `t` reaches the state
    at step `t`, so the block is strictly causal. Training uses vectorized BPTT (`forward_batched_logits`);
    the online `train_step` path receives single-step autodiff gradients like `CausalSWABlock`.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        validation.positive(dim, 'dim')
        validation.require(dim % 2 == 0, f'ComplexRotBlock requires even dim, got {dim}')
        pairs = dim // 2

        longest = _float_option(config, 'rot_halflife_max', DEFAULT_HALFLIFE_MAX)
        theta_max = _float_option(config, 'rot_theta_max', DEFAULT_THETA_MAX)
        validation.require(0.1 <= theta_max <= math.pi, 'rot_theta_max must lie in [0.1, pi]')

        input_norm = config.get('rot_input_norm', True)
        validation.instance(input_norm, bool, 'rot_input_norm')

        self.pairs = pairs
        self.halflife_max = longest
        self.input_norm = input_norm

        # state (frozen runtime field)
        self.states = mx.zeros((pairs, 2), dtype = mx.float32)
        self.freezeall()

        # trainable recurrence parameters
        from tmt.model.modern_blocks import _retention_logit  # lazy: modern_blocks and blocks import each other

        self.decay_logit = _retention_logit(halflives_logspace(longest, pairs))
        self.theta_base = mx.linspace(0.1, theta_max, pairs) if pairs > 1 else mx.array([0.4], dtype = mx.float32)
        self.w_g = mx.zeros((dim,), dtype = mx.float32)
        self.b_g = mx.zeros((dim,), dtype = mx.float32)
        self.w_theta = mx.zeros((pairs,), dtype = mx.float32)
        self.b_theta = mx.zeros((pairs,), dtype = mx.float32)

        # readout (matched to TMT0Block)
        self.norm = nn.LayerNorm(dim)
        self.weights = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ()

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states.reshape((-1,))

    def validate_runtime(self, fields: Fields) -> None:
        from tmt.model.modern_blocks import _validate_runtime

        _validate_runtime(self, fields, 'complex_rot')

    def halflives(self) -> list[float]: return halflives_from_logit(self.decay_logit)

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        u = inputs['enc'].reshape((self.pairs, 2))

        rho = mx.sigmoid(self.decay_logit)
        alpha = _input_gain(rho, self.input_norm)

        g = mx.sigmoid(self.w_g.reshape((self.pairs, 2)) * u + self.b_g.reshape((self.pairs, 2)))
        v = g * u

        mean = 0.5 * (u[:, 0] + u[:, 1])
        theta = self.theta_base + _PHASE_SCALE * mx.tanh(self.w_theta * mean + self.b_theta)
        c, s = mx.cos(theta), mx.sin(theta)

        prev = self.states
        rotated = mx.stack([c * prev[:, 0] - s * prev[:, 1], s * prev[:, 0] + c * prev[:, 1]], axis = -1)

        state = rho[:, None] * rotated + alpha[:, None] * v + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state.reshape((-1,)))))

        return pred, {'states': state}, {'rho': rho, 'theta': theta}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

def batched_forward(block: ComplexRotBlock, x: mx.array, enc: mx.array) -> mx.array:
    """Vectorized causal forward over `(B, T, dim)`; exactly equal to unrolling `ComplexRotBlock.__call__`.

    With `Phi_t = sum_{k <= t} theta_k` the recurrence solves in closed form to
    `z_t = exp(i Phi_t) * sum_{j <= t} rho^(t-j) exp(-i Phi_j) alpha v_j`, so one causal
    decay-kernel matmul replaces the sequential scan (all phase factors are unit modulus).
    """

    bsz, seq_len, dim = int(enc.shape[0]), int(enc.shape[1]), int(enc.shape[2])
    pairs = block.pairs

    u = enc.reshape((bsz, seq_len, pairs, 2))
    rho = mx.sigmoid(block.decay_logit)
    alpha = _input_gain(rho, block.input_norm)

    g = mx.sigmoid(block.w_g.reshape((pairs, 2)) * u + block.b_g.reshape((pairs, 2)))
    a = alpha[None, None, :, None] * (g * u)

    mean = 0.5 * (u[..., 0] + u[..., 1])
    theta = block.theta_base + _PHASE_SCALE * mx.tanh(block.w_theta * mean + block.b_theta)
    phi = mx.cumsum(theta, axis = 1)
    c, s = mx.cos(phi), mx.sin(phi)

    w0 = a[..., 0] * c + a[..., 1] * s
    w1 = a[..., 1] * c - a[..., 0] * s

    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    log_rho = mx.log(mx.maximum(rho, 1e-12))
    kernel = mx.where(
        (dist >= 0)[None, :, :],
        mx.exp(mx.maximum(dist, 0).astype(enc.dtype)[None, :, :] * log_rho[:, None, None]),
        mx.array(0.0, dtype = enc.dtype),
    )  # (pairs, T, T)

    def smooth(w: mx.array) -> mx.array:
        # (pairs, T, T) @ (pairs, T, B) -> (pairs, T, B) -> (B, T, pairs)
        return mx.transpose(mx.matmul(kernel, mx.transpose(w, (2, 1, 0))), (2, 1, 0))

    s0, s1 = smooth(w0), smooth(w1)
    z0 = s0 * c - s1 * s
    z1 = s0 * s + s1 * c
    states = mx.stack([z0, z1], axis = -1).reshape((bsz, seq_len, dim))
    return x + block.silu(block.weights(block.norm(states)))

def estimate_block_params(config: Config) -> int:
    """Trainable parameters: readout `dim^2 + 2 dim` (weights + LayerNorm) and recurrence `4 dim` (`2 pairs` x 4 + gates)."""

    dim = int(config['dim'])
    return dim * dim + 2 * dim + 2 * dim + 2 * dim

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['complex_rot'] = ComplexRotBlock

_register()
