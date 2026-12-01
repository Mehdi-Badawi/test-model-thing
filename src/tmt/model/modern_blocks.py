from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.block_base import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree, Window, ffn_width

# levels are ordered fast -> slow (increasing half-life)
LEVELS = ('fast', 'medium', 'slow')

def _option(config: Config, name: str, default: int) -> int:
    if name not in config: return default

    width = config[name]
    validation.instance(width, int, name)
    validation.positive(width, name)
    return width

def _halflives(spread: float, count: int) -> mx.array:
    spread = float(spread)
    short, long = (1.0, spread) if spread >= 1.0 else (spread, 1.0)
    if count == 1: return mx.array([math.sqrt(short * long)])
    return mx.exp(mx.linspace(math.log(short), math.log(long), count))

# float32 sigmoid(±12) still has a nonzero slope. Larger logits round to 0 or 1.
_LOGIT_LIMIT = 12.0

def _scalar_retention_logit(half: float) -> float:
    half = float(half)
    if not math.isfinite(half) or half <= 0.0: return 0.0

    inv = math.log(2.0) / half
    if inv < 1e-4:
        # 1 - exp(-inv) ≈ inv - inv^2/2 + inv^3/6, stable when retention ≈ 1.
        one_minus = inv * (1.0 - inv * (0.5 - inv / 6.0))
        logit = -inv - math.log(max(one_minus, 1e-30))
    else:
        retention = math.exp(-inv)
        logit = math.log(retention) - math.log1p(-retention)

    return max(-_LOGIT_LIMIT, min(_LOGIT_LIMIT, logit))

def _retention_logit(halflife: mx.array) -> mx.array:
    values = [_scalar_retention_logit(value) for value in halflife.reshape((-1,)).tolist()]
    return mx.array(values, dtype = mx.float32).reshape(halflife.shape)

def _unit(x: mx.array) -> mx.array:
    # Clamp the square before sqrt. sqrt(0) has a non-finite backward.
    square = mx.sum(x * x, axis = -1, keepdims = True)
    return x / mx.sqrt(mx.maximum(square, 1e-12))

def _sigmoid_slope(decay: mx.array) -> mx.array:
    return decay * (1.0 - decay)

def _validate_runtime(block: Block, fields: Fields, label: str) -> None:
    block.validate_snapshot(fields)
    finite = mx.stack([mx.all(mx.isfinite(value)) for value in fields.values()])
    validation.require(bool(mx.all(finite).item()), f'{label} runtime fields must be finite')

def gated_delta(
    memory: mx.array, decay: mx.array, beta: mx.array, key: mx.array, value: mx.array
) -> tuple[mx.array, mx.array]:
    """One gated delta step. `key` is normalized by the caller.

    M_t = decay * M_{t-1} @ (I - beta k k^T) + beta v k^T
    """

    scale = beta[..., None, None]
    outer = key[..., :, None] * key[..., None, :]
    erase = mx.eye(key.shape[-1]) - scale * outer
    write = scale * (value[..., :, None] * key[..., None, :])
    updated = decay[..., None, None] * mx.matmul(memory, erase) + write
    return updated, erase

def continuum_targets(features: mx.array, states: mx.array) -> mx.array:
    """Fast/medium targets are the residual left by slower memories.

    Slower states are stopped so a fast write cannot train them away.
    """

    medium, slow = states[..., 1, :], states[..., 2, :]
    return mx.stack([
        features - mx.stop_gradient(slow + medium),
        features - mx.stop_gradient(slow),
        features,
    ], axis = -2)

def continuum_update(
    states: mx.array, decay: mx.array, beta: mx.array, values: mx.array
) -> tuple[mx.array, mx.array]:
    """s_t = decay * s_{t-1} + (1 - decay) * beta * values."""

    write = beta[..., None] * values
    updated = decay[..., None] * states + (1.0 - decay[..., None]) * write
    return updated, write

class _DecayTraceBlock(Block):
    supports_windows = True
    _state: str
    _trace_axes: tuple[int, ...]

    @property
    def batchfields(self) -> FieldNames: return self.fields()

    def _setup_ffn(self, dim: int) -> None:
        width = ffn_width(self.config)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, width, bias = False)
        self.silu = nn.SiLU()
        if width != dim: self.ffn_out = nn.Linear(width, dim, bias = False)

    def _predict(self, x: mx.array, readout: mx.array) -> mx.array:
        pred = x + readout
        hidden = self.silu(self.ffn(self.ffn_norm(pred)))
        return pred + (self.ffn_out(hidden) if 'ffn_out' in self else hidden)

    def forward_window(self, inputs: Fields, probe: mx.array, window: Window) -> FwdOutput:
        batch = self.batch_size
        projected = self._project(inputs['enc'])
        decay = mx.sigmoid(self.decay_logit)
        state = window.start(getattr(self, self._state) + probe, batch)
        trace = window.start(self.decaytrace, batch)
        history = []
        for pos in range(window.valid.shape[1]):
            valid = window.valid[:, pos]
            step = tuple(value[:, pos] for value in projected)
            updated, aux = self._advance(state, decay, *step)
            new_trace = self._trace(state, trace, decay, aux)
            trace = window.select(valid, new_trace, trace)
            state = window.select(valid, updated, state)
            history.append(state)

        readouts = self._read(mx.stack(history, axis = 1), projected)
        last = readouts[mx.arange(window.lengths.size), mx.maximum(window.lengths - 1, 0)]
        last = window.select(window.lengths > 0, last, window.start(self.readout, batch))
        states = {self._state: window.finish(state, batch), 'readout': window.finish(last, batch)}
        return self._predict(inputs['x'], readouts), states, {'decaytrace': window.finish(trace, batch)}

    def window_grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array, window: Window) -> BwdOutput:
        # Autodiff handles the interior. The probe measures the gradient of the
        # initial state, whose dependence on the decay logit is in the trace.
        initial = window.start(self.decaytrace, self.batch_size)
        grads['decay_logit'] += mx.sum(probegrad.reshape(initial.shape) * initial, axis = (0, *self._trace_axes))
        return grads, output[2], {}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        aux = output[2]
        trace = self._trace(getattr(self, self._state), self.decaytrace, aux['decay'], aux)
        grads['decay_logit'] = mx.sum(probegrad * trace, axis = self._trace_axes)
        return grads, {'decaytrace': trace}, {}


class GatedDeltaNetBlock(_DecayTraceBlock):
    """Low-rank gated delta memory plus a residual FFN.

    One head of width `rank` (default 4, or 1 when dim < 8) keeps the block
    near tmt0's parameter count. State is the fixed matrix M, not a cache.
    """

    _state = 'memory'
    _trace_axes = (-2, -1)

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        heads = _option(config, 'heads', 1)
        rank = _option(config, 'rank', 1 if dim < 8 else 4)
        inner = heads * rank
        self._heads, self._rank = heads, rank

        self.decay_logit = _retention_logit(_halflives(float(config['spread']), heads))
        self.memory = mx.zeros((heads, rank, rank))
        self.readout = mx.zeros((dim,))
        self.decaytrace = mx.zeros((heads, rank, rank))
        self.freezeall()

        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, inner, bias = False)
        self.k_proj = nn.Linear(dim, inner, bias = False)
        self.v_proj = nn.Linear(dim, inner, bias = False)
        self.beta_proj = nn.Linear(dim, heads)
        self.out_proj = nn.Linear(inner, dim, bias = False)

        self._setup_ffn(dim)

    @property
    def statefields(self) -> FieldNames: return ('memory', 'readout')

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', )

    def probe(self) -> mx.array: return mx.zeros_like(self.memory)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def validate_runtime(self, fields: Fields) -> None:
        _validate_runtime(self, fields, 'gdn')

    def _project(self, enc: mx.array) -> tuple[mx.array, ...]:
        hidden = self.norm(enc)
        shape = (*enc.shape[:-1], self._heads, self._rank)
        query = _unit(self.q_proj(hidden).reshape(shape))
        key = _unit(self.k_proj(hidden).reshape(shape))
        value = self.v_proj(hidden).reshape(shape)
        return query, key, value, mx.sigmoid(self.beta_proj(hidden))

    def _advance(self, previous, decay, query, key, value, beta):
        memory, erase = gated_delta(previous, decay, beta, key, value)
        return memory, {'decay': decay, 'beta': beta, 'erase': erase, 'key': key, 'value': value}

    def _read(self, memory, projected):
        query = projected[0]
        read = mx.matmul(memory, query[..., None]).reshape((*query.shape[:-2], -1))
        return self.out_proj(read)

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        projected = self._project(inputs['enc'])
        memory, aux = self._advance(self.memory, mx.sigmoid(self.decay_logit), *projected)
        memory = memory + probe
        readout = self._read(memory, projected)
        return self._predict(inputs['x'], readout), {'memory': memory, 'readout': readout}, aux

    def _trace(self, memory, previous, decay, aux):
        # Carry the logit-space eligibility through the erase transform.
        decay, erase, memory, previous = map(mx.stop_gradient, (decay, aux['erase'], memory, previous))
        instant = mx.matmul(memory, erase)
        return (_sigmoid_slope(decay)[..., None, None] * instant
                + decay[..., None, None] * mx.matmul(previous, erase))

class ContinuumMemoryBlock(_DecayTraceBlock):
    """Three FFN memories (fast, medium, slow) on log-spaced half-lives.

    Each path is an EMA of the features slower paths do not already store,
    then a low-rank FFN. Slow retention stays near 1, so a new token cannot
    replace the features already in the slow state. A shared residual FFN
    mixes the sum of the three reads back into the residual stream.
    """

    _state = 'states'
    _trace_axes = (-1,)

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        rank = _option(config, 'rank', 1 if dim < 8 else 4)

        self.decay_logit = _retention_logit(_halflives(float(config['spread']), len(LEVELS)))
        self.states = mx.zeros((len(LEVELS), dim))
        self.readout = mx.zeros((dim,))
        self.decaytrace = mx.zeros((len(LEVELS), dim))
        self.freezeall()

        self.norm = nn.LayerNorm(dim)
        self.beta_proj = nn.Linear(dim, len(LEVELS))
        for name in LEVELS:
            setattr(self, f'up_{name}', nn.Linear(dim, rank, bias = False))
            setattr(self, f'down_{name}', nn.Linear(rank, dim, bias = False))

        self._setup_ffn(dim)

    @property
    def statefields(self) -> FieldNames: return ('states', 'readout')

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', )

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def validate_runtime(self, fields: Fields) -> None:
        _validate_runtime(self, fields, 'cms')

    def _project(self, enc: mx.array) -> tuple[mx.array, ...]:
        features = self.norm(enc)
        return features, mx.sigmoid(self.beta_proj(features))

    def _advance(self, previous, decay, features, beta):
        states, write = continuum_update(previous, decay, beta, continuum_targets(features, previous))
        return states, {'decay': decay, 'u': write}

    def _read(self, states, projected):
        readout = mx.zeros_like(projected[0])
        for index, name in enumerate(LEVELS):
            lifted = self.silu(getattr(self, f'up_{name}')(states[..., index, :]))
            readout = readout + getattr(self, f'down_{name}')(lifted)
        return readout

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        projected = self._project(inputs['enc'])
        states, aux = self._advance(self.states, mx.sigmoid(self.decay_logit), *projected)
        states = states + probe
        readout = self._read(states, projected)
        return self._predict(inputs['x'], readout), {'states': states, 'readout': readout}, aux

    def _trace(self, states, previous, decay, aux):
        decay, write, states, previous = map(mx.stop_gradient, (decay, aux['u'], states, previous))
        return (states - write) * _sigmoid_slope(decay)[..., None] + decay[..., None] * previous
