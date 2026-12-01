from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree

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

def _retention_logit(halflife: mx.array) -> mx.array:
    retention = mx.exp(-math.log(2.0) / halflife)
    return mx.log(retention) - mx.log1p(-retention)

def _unit(x: mx.array) -> mx.array:
    norm = mx.sqrt(mx.sum(x * x, axis = -1, keepdims = True))
    return x / mx.maximum(norm, 1e-6)

def gated_delta(
    memory: mx.array, decay: mx.array, beta: mx.array, key: mx.array, value: mx.array
) -> tuple[mx.array, mx.array]:
    """One gated delta step. `key` is normalized by the caller.

    M_t = decay * M_{t-1} @ (I - beta k k^T) + beta v k^T
    """

    scale = beta[:, None, None]
    outer = key[:, :, None] * key[:, None, :]
    erase = mx.eye(key.shape[-1]) - scale * outer
    write = scale * (value[:, :, None] * key[:, None, :])
    updated = decay[:, None, None] * mx.matmul(memory, erase) + write
    return updated, erase

def continuum_targets(features: mx.array, states: mx.array) -> mx.array:
    """Fast/medium targets are the residual left by slower memories.

    Slower states are stopped so a fast write cannot train them away.
    """

    slow, medium = states[2], states[1]
    return mx.stack([
        features - mx.stop_gradient(slow + medium),
        features - mx.stop_gradient(slow),
        features,
    ])

def continuum_update(
    states: mx.array, decay: mx.array, beta: mx.array, values: mx.array
) -> tuple[mx.array, mx.array]:
    """s_t = decay * s_{t-1} + (1 - decay) * beta * values."""

    write = beta[:, None] * values
    updated = decay[:, None] * states + (1.0 - decay[:, None]) * write
    return updated, write

class GatedDeltaNetBlock(Block):
    """Low-rank gated delta memory plus a residual FFN.

    One head of width `rank` (default 4, or 1 when dim < 8) keeps the block
    near tmt0's parameter count. State is the fixed matrix M, not a cache.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        heads = _option(config, 'heads', 1)
        rank = _option(config, 'rank', 1 if dim < 8 else 4)
        inner = heads * rank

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

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> FieldNames: return ('memory', 'readout')

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', )

    def probe(self) -> mx.array: return mx.zeros_like(self.memory)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        heads, rank, _ = self.memory.shape
        hidden = self.norm(inputs['enc'])

        query = _unit(self.q_proj(hidden).reshape((heads, rank)))
        key = _unit(self.k_proj(hidden).reshape((heads, rank)))
        value = self.v_proj(hidden).reshape((heads, rank))
        beta = mx.sigmoid(self.beta_proj(hidden))
        decay = mx.sigmoid(self.decay_logit)

        memory, erase = gated_delta(self.memory, decay, beta, key, value)
        memory = memory + probe

        read = mx.matmul(memory, query[:, :, None]).reshape((heads * rank,))
        readout = self.out_proj(read)
        pred = inputs['x'] + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        return pred, {'memory': memory, 'readout': readout}, {
            'decay': decay, 'beta': beta, 'erase': erase, 'key': key, 'value': value,
        }

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        decay = mx.stop_gradient(output[2]['decay'])
        erase = mx.stop_gradient(output[2]['erase'])
        memory = mx.stop_gradient(self.memory)
        previous = mx.stop_gradient(self.decaytrace)

        # dM/d(decay) carried across steps: M_prev @ E + decay * (trace @ E)
        instant = mx.matmul(memory, erase)
        decaytrace = instant + decay[:, None, None] * mx.matmul(previous, erase)

        local = mx.sum(probegrad * decaytrace, axis = (-2, -1))
        grads['decay_logit'] = local * decay * (1.0 - decay)
        return grads, {'decaytrace': decaytrace}, {}

class ContinuumMemoryBlock(Block):
    """Three FFN memories (fast, medium, slow) on log-spaced half-lives.

    Each path is an EMA of the features slower paths do not already store,
    then a low-rank FFN. Slow retention stays near 1, so a new token cannot
    replace the features already in the slow state. A shared residual FFN
    mixes the sum of the three reads back into the residual stream.
    """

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

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> FieldNames: return ('states', 'readout')

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', )

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        features = self.norm(inputs['enc'])
        decay = mx.sigmoid(self.decay_logit)
        beta = mx.sigmoid(self.beta_proj(features))
        values = continuum_targets(features, self.states)
        states, write = continuum_update(self.states, decay, beta, values)
        states = states + probe

        readout = mx.zeros_like(inputs['x'])
        for index, name in enumerate(LEVELS):
            lifted = self.silu(getattr(self, f'up_{name}')(states[index]))
            readout = readout + getattr(self, f'down_{name}')(lifted)

        pred = inputs['x'] + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))
        return pred, {'states': states, 'readout': readout}, {'decay': decay, 'u': write}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        decay = mx.stop_gradient(output[2]['decay'])
        write = mx.stop_gradient(output[2]['u'])
        states = mx.stop_gradient(self.states)
        previous = mx.stop_gradient(self.decaytrace)

        # d(s)/d(decay) = (s_prev - u) + decay * d(s_prev)/d(decay)
        decaytrace = (states - write) + decay[:, None] * previous
        local = mx.sum(probegrad * decaytrace, axis = -1)
        grads['decay_logit'] = local * decay * (1.0 - decay)
        return grads, {'decaytrace': decaytrace}, {}
