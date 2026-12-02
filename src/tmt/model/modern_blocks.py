from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree
from tmt.model.kg_ppr import optional_delta, value_bias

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

def _mix(config: Config) -> float:
    if 'mix' not in config: return 1.0

    mix = config['mix']
    validation.require(
        type(mix) in (int, float) and math.isfinite(mix) and 0.0 < mix <= 1.0,
        'mix must be a number in (0, 1]'
    )
    return float(mix)

def _unit(x: mx.array) -> mx.array:
    # Clamp the square before sqrt. sqrt(0) has a non-finite backward.
    square = mx.sum(x * x, axis = -1, keepdims = True)
    return x / mx.sqrt(mx.maximum(square, 1e-12))

def _sigmoid_slope(decay: mx.array) -> mx.array:
    return decay * (1.0 - decay)

def _validate_runtime(block: Block, fields: Fields, label: str) -> None:
    block.validate(block.fields(), fields)
    for name, value in fields.items():
        validation.require(
            bool(mx.all(mx.isfinite(value)).item()),
            f'{label} field {name} must be finite'
        )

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

    `mix` (default 1.0) scales the local recurrent read before it joins the
    residual stream. It does not change the stored memory.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        heads = _option(config, 'heads', 1)
        rank = _option(config, 'rank', 1 if dim < 8 else 4)
        inner = heads * rank

        self._mix = _mix(config)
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

    def validate_runtime(self, fields: Fields) -> None:
        _validate_runtime(self, fields, 'gdn')

    def local(
        self, hidden: mx.array, probe: mx.array, delta: mx.array | None = None
    ) -> tuple[mx.array, mx.array, Fields]:
        """One local gated-delta step. Returns the unmixed read, the new M and aux fields.

        `delta` is an optional KG-PPR hidden residual that also biases the written value.
        """

        heads, rank, _ = self.memory.shape

        query = _unit(self.q_proj(hidden).reshape((heads, rank)))
        key = _unit(self.k_proj(hidden).reshape((heads, rank)))
        value = self.v_proj(hidden).reshape((heads, rank))
        beta = mx.sigmoid(self.beta_proj(hidden))
        decay = mx.sigmoid(self.decay_logit)
        # GDN writes `value` with no LayerNorm. A raw KG vector lands at its own RMS;
        # the gated path is LayerNorm-scaled and zero-initialized, so a closed gate adds 0.
        if delta is not None: value = value + value_bias(delta, heads, rank)

        memory, erase = gated_delta(self.memory, decay, beta, key, value)
        memory = memory + probe

        read = mx.matmul(memory, query[:, :, None]).reshape((heads * rank,))
        return self.out_proj(read), memory, {
            'decay': decay, 'beta': beta, 'erase': erase, 'key': key, 'value': value,
        }

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        hidden = self.norm(inputs['enc'])
        delta = optional_delta(inputs, hidden)
        readout, memory, aux = self.local(hidden, probe, delta)
        readout = self._mix * readout

        pred = inputs['x'] + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))
        if delta is not None: pred = pred + delta

        return pred, {'memory': memory, 'readout': readout}, {**aux, 'local_read': readout}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        decay = mx.stop_gradient(output[2]['decay'])
        erase = mx.stop_gradient(output[2]['erase'])
        memory = mx.stop_gradient(self.memory)
        previous = mx.stop_gradient(self.decaytrace)
        slope = mx.stop_gradient(_sigmoid_slope(decay))

        # Logit-space eligibility. Fold this step's σ' into the instant term;
        # carrying a decay-space trace and scaling by the latest σ' is wrong
        # once the logit has moved.
        instant = mx.matmul(memory, erase)
        decaytrace = slope[:, None, None] * instant + decay[:, None, None] * mx.matmul(previous, erase)
        grads['decay_logit'] = mx.sum(probegrad * decaytrace, axis = (-2, -1))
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

    def validate_runtime(self, fields: Fields) -> None:
        _validate_runtime(self, fields, 'cms')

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
        slope = mx.stop_gradient(_sigmoid_slope(decay))

        # s_t = ρ s + (1-ρ) u, so ∂s/∂z = σ'(z) (s - u) + ρ ∂s_prev/∂z.
        decaytrace = (states - write) * slope[:, None] + decay[:, None] * previous
        grads['decay_logit'] = mx.sum(probegrad * decaytrace, axis = -1)
        return grads, {'decaytrace': decaytrace}, {}

def _frobenius_cap(matrix: mx.array, limit: float) -> mx.array:
    # A Frobenius cap also bounds the spectral norm, without an SVD per token.
    return matrix * mx.rsqrt(mx.maximum(1.0, mx.sum(matrix * matrix) / (limit * limit)))

def smt_step(
    memory: mx.array, momentum: mx.array, key: mx.array, query: mx.array, value: mx.array,
    gates: mx.array, scale: mx.array, limit: float
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """One self-modifying Titans step on the fast-weight matrix M.

    The memory predicts the value for `key` from itself. That error is the
    surprise: it sets the write step (eta), through the learned `scale`, so the
    memory chooses how hard to modify itself from its own prediction. Momentum
    S carries the surprise forward, as in Titans.

    S_t = theta * S_{t-1} + eta * (v - M k) k^T
    M_t = keep * M_{t-1} + S_t
    """

    error = value - mx.matmul(memory, key)
    surprise = mx.sqrt(mx.sum(error * error) + 1e-6)

    eta = mx.sigmoid(gates[0] + scale * surprise)
    theta = 0.9 * mx.sigmoid(gates[1])
    keep = 1.0 - 0.01 * mx.sigmoid(gates[2])

    momentum = _frobenius_cap(theta * momentum + eta * (error[:, None] * key[None, :]), limit)
    updated = _frobenius_cap(keep * memory + momentum, limit)
    return updated, momentum, mx.matmul(updated, query), surprise

class GDNSMTBlock(GatedDeltaNetBlock):
    """Gated DeltaNet local recurrence plus a global self-modifying Titans memory.

    Both reads join the residual stream: `mix * local + global`. M and S are
    the global state. Config: `smt_rank` (default 8) is the width of M.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        rank = _option(config, 'smt_rank', 8)

        self._smt_limit = 2.0 * math.sqrt(rank)
        self.titans_M = mx.zeros((rank, rank))
        self.titans_S = mx.zeros((rank, rank))
        self.freezeall()

        self.smt_k = nn.Linear(dim, rank, bias = False)
        self.smt_q = nn.Linear(dim, rank, bias = False)
        self.smt_v = nn.Linear(dim, rank, bias = False)
        self.smt_gate = nn.Linear(dim, 3)
        self.smt_gate.bias = mx.array([1.0, -1.0, -3.0])
        self.smt_out = nn.Linear(rank, dim, bias = False)
        self.smt_scale = mx.array(1.0)

    @property
    def statefields(self) -> FieldNames: return ('memory', 'readout', 'titans_M', 'titans_S')

    def validate_runtime(self, fields: Fields) -> None:
        super().validate_runtime(fields)
        for name in ('titans_M', 'titans_S'):
            norm = float(mx.sqrt(mx.sum(fields[name] * fields[name])).item())
            validation.require(norm <= self._smt_limit * 1.00001, f'gdn_smt {name} exceeds its norm bound')

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        hidden = self.norm(inputs['enc'])
        local, memory, aux = self.local(hidden, probe)
        local = self._mix * local

        titans_M, titans_S, read, surprise = smt_step(
            self.titans_M, self.titans_S,
            _unit(self.smt_k(hidden)), _unit(self.smt_q(hidden)), self.smt_v(hidden),
            self.smt_gate(hidden), self.smt_scale, self._smt_limit
        )
        remote = self.smt_out(read)

        pred = inputs['x'] + local + remote
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        aux = {**aux, 'local_read': local, 'global_read': remote, 'surprise': surprise}
        return pred, {
            'memory': memory, 'readout': local + remote, 'titans_M': titans_M, 'titans_S': titans_S
        }, aux

class GDNCMSBlock(GatedDeltaNetBlock):
    """Gated DeltaNet local recurrence plus a continuum-memory FFN (the control).

    The CMS read stores feature EMAs, not key-value bindings, so it is the
    control for the Titans memory. Config: `cms_rank` (default 4).
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        rank = _option(config, 'cms_rank', 4)

        self.cms_decay_logit = _retention_logit(_halflives(float(config['spread']), len(LEVELS)))
        self.cms_states = mx.zeros((len(LEVELS), dim))
        self.freezeall()

        self.cms_beta = nn.Linear(dim, len(LEVELS))
        for name in LEVELS:
            setattr(self, f'cms_up_{name}', nn.Linear(dim, rank, bias = False))
            setattr(self, f'cms_down_{name}', nn.Linear(rank, dim, bias = False))

    @property
    def statefields(self) -> FieldNames: return ('memory', 'readout', 'cms_states')

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        hidden = self.norm(inputs['enc'])
        local, memory, aux = self.local(hidden, probe)
        local = self._mix * local

        decay = mx.sigmoid(self.cms_decay_logit)
        beta = mx.sigmoid(self.cms_beta(hidden))
        states, _ = continuum_update(self.cms_states, decay, beta, continuum_targets(hidden, self.cms_states))

        remote = mx.zeros_like(inputs['x'])
        for index, name in enumerate(LEVELS):
            lifted = self.silu(getattr(self, f'cms_up_{name}')(states[index]))
            remote = remote + getattr(self, f'cms_down_{name}')(lifted)

        pred = inputs['x'] + local + remote
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        aux = {**aux, 'local_read': local, 'global_read': remote}
        return pred, {'memory': memory, 'readout': local + remote, 'cms_states': states}, aux

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['gdn'] = GatedDeltaNetBlock
    BLOCKS['cms'] = ContinuumMemoryBlock
    BLOCKS['gdn_smt'] = GDNSMTBlock
    BLOCKS['gdn_cms'] = GDNCMSBlock

_register()
