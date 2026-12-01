from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from typing import Any

import tmt.util.validation as validation

# types

type GradValue = mx.array | dict[str, GradValue] | list[GradValue]
type GradTree = dict[str, GradValue]

type FieldNames = tuple[str, ...]
type Fields = dict[str, mx.array | None]

type FwdOutput = tuple[mx.array, Fields, Fields]
type BwdOutput = tuple[GradTree, Fields, Fields]

type ConfigValue = int | float | bool | tuple[ConfigValue, ...]
type Config = dict[str, ConfigValue]

type BlockSchema = dict[str, tuple[tuple[int | None, ...], mx.Dtype]]

# base classes

class Block(nn.Module):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__()
        self.config = config
        self.aux = aux
        self.schema = None

    # implementable

    @staticmethod
    def validate_config(config: Config) -> None: return None

    @property
    def statefields(self) -> FieldNames: return ()

    @property
    def tracefields(self) -> FieldNames: return ()

    @property
    def dynamicfields(self) -> FieldNames: return ()

    def probe(self) -> mx.array: return mx.array(0.0)

    def features(self, x: mx.array) -> mx.array: return x

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput: return inputs['x'], {}, {}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

    def validate_runtime(self, fields: Fields) -> None: return None

    # field handling

    def fields(self) -> FieldNames: return self.statefields + self.tracefields

    def freezeall(self) -> None:
        self.freeze(keys = list(self.fields()), recurse = False)

    def reset(self) -> None:
        if self.schema is None: self.create_schema()

        for field in self.fields():
            shape, dtype = self.schema[field]
            if field in self.dynamicfields: setattr(self, field, mx.zeros((0, *shape[1:]), dtype = dtype))
            else: setattr(self, field, mx.zeros_like(getattr(self, field)))

    def snapshot(self) -> Fields:
        saved: Fields = {field: mx.array(getattr(self, field)) for field in self.fields()}
        mx.eval(*saved.values())

        return saved

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        
        for field, data in fields.items(): setattr(self, field, data)
        self.evaluate()

    def commit(self, states: Fields, traces: Fields) -> None:
        self.validate(self.statefields, states)
        self.validate(self.tracefields, traces, strict = False)

        for field, data in {**states, **traces}.items(): setattr(self, field, mx.stop_gradient(data))

    def evaluate(self) -> None:
        mx.eval(*(getattr(self, field) for field in self.fields()))

    # validation

    def create_schema(self) -> BlockSchema:
        validation.instance(self.statefields, tuple, 'block state fields')
        validation.instance(self.tracefields, tuple, 'block trace fields')

        for name in self.fields():
            validation.instance(name, str, 'block field name')
            validation.require(not name.startswith('_'), f'block field \'{name!r}\' should be public')

        validation.require(len(set(self.fields())) == len(self.fields()), 'duplicate block fields should not exist')

        validation.instance(self.dynamicfields, tuple, 'block dynamic fields')
        validation.require(set(self.dynamicfields) <= set(self.tracefields), 'dynamic fields must be trace fields')

        self.schema = {}
        trainable = dict(util.tree_flatten(self.trainable_parameters()))

        for name in self.fields():
            value = getattr(self, name, None)

            validation.instance(value, mx.array, f'block field \'{name!r}\'')
            validation.require(name not in trainable, f'block field \'{name!r}\' must be frozen')

            shape = value.shape
            if name in self.dynamicfields:
                validation.require(len(shape) >= 1, f'dynamic block field \'{name!r}\' needs at least one axis')
                shape = (None, *shape[1:])
            self.schema[name] = (shape, value.dtype)

        return self.schema

    def validate(self, names: FieldNames, fields: Fields, strict: bool = True):
        if not strict and not fields: return

        validation.require(set(names) == set(fields), f'block field names do not match block fields. names: {set(names)}, fields: {set(fields)}')
        if self.schema is None: self.create_schema()

        for name, value in fields.items():
            shape, dtype = self.schema[name]
            validation.array_shape(value, shape, dtype, f'block field: {name}')

    def validate_output(self, x: mx.array, enc: mx.array, states: Fields):
        validation.array_match(x, enc, 'model block output x')
        self.validate(self.statefields, states)

class Loss:
    nll: str | None = None  # name of the metric that holds next-token cross-entropy in nats, or None

    def __init__(self, config: Config, aux: Config) -> None:
        self.config = config
        self.aux = aux

    def loss(self, fields: Fields, metrics: Fields) -> mx.array: return mx.array(0.0)

# implementations

class TMT0Block(Block):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        # decay
        halflives = mx.exp(mx.linspace(0.0, math.log(float(config['spread'])), config['dim']))
        retention = mx.exp(-math.log(2.0) / halflives)
        self.decay = mx.log(retention) - mx.log1p(-retention)

        # states and traces
        self.states = mx.zeros((config['dim'],))
        self.decaytrace = mx.zeros((config['dim'],))
        self.embedids = mx.zeros((0,), dtype = mx.int32)
        self.embedrows = mx.zeros((0, config['dim']))

        self._slots: dict[int, int] = {}
        self._pending: int | None = None

        self.freezeall()

        # modules
        self.norm = nn.LayerNorm(config['dim'])
        self.weights = nn.Linear(config['dim'], config['dim'], bias = False)
        self.silu = nn.SiLU()
    
    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', 'embedids', 'embedrows')

    @property
    def dynamicfields(self) -> FieldNames: return ('embedids', 'embedrows')

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        return self.transition(inputs['x'], self.states, inputs['enc'], probe)

    def transition(self, x: mx.array, state: mx.array, enc: mx.array, probe: mx.array | float = 0.0) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * state) + enc + probe
        pred = x + self.silu(self.weights(self.norm(state)))

        return pred, {'states': state}, {'decay': decay}

    def sequence(
        self, x: mx.array, state: mx.array, enc: mx.array, *, detach: bool = False,
    ) -> tuple[mx.array, Fields]:
        """Preserve causal decay and project the resulting states in one batch."""
        if enc.shape[-2] == 0:
            return x, {'states': state}
        decay = mx.sigmoid(self.decay)
        states = []
        for index in range(enc.shape[-2]):
            state = decay * state + enc[..., index, :]
            states.append(state)
            if detach:
                state = mx.stop_gradient(state)
        reads = self.silu(self.weights(self.norm(mx.stack(states, axis = -2))))
        return x + reads, {'states': state}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        token = int(output[0].item())   # output[0] is the input token array built from a Python int: no GPU wait
        decay = output[2]['decay']

        decayed = self.embedrows * decay
        enc_rows = probegrad * decayed

        slot = self._slots.get(token)
        if slot is None:
            ids = mx.concatenate([self.embedids, mx.array([token], dtype = mx.int32)])
            rows = mx.concatenate([decayed, mx.ones((1, decayed.shape[1]), dtype = decayed.dtype)])
        else:
            ids = self.embedids
            rows = decayed.at[slot].add(1.0)

        decaytrace = (decay * self.decaytrace) + (decay * (1.0 - decay) * self.states)
        grads['decay'] = probegrad * decaytrace

        self._pending = token
        return (
            grads,
            {'decaytrace': decaytrace, 'embedids': ids, 'embedrows': rows},
            {'encoder_ids': self.embedids, 'encoder_rows': enc_rows}
        )

    def commit(self, states: Fields, traces: Fields) -> None:
        super().commit(states, traces)

        if traces:
            token, self._pending = self._pending, None
            if token is not None and token not in self._slots: self._slots[token] = len(self._slots)

            validation.require(
                len(self._slots) == self.embedids.shape[0] == self.embedrows.shape[0],
                'tmt0 embedding trace rows and token slots are out of sync'
            )

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None

    def validate_runtime(self, fields: Fields) -> None:
        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(ids.shape[0] == rows.shape[0], 'tmt0 embedding trace ids and rows differ in length')

        values = ids.tolist()
        validation.require(len(set(values)) == len(values), 'tmt0 embedding trace ids are not unique')
        validation.require(all(0 <= value < self.aux['vocab'] for value in values), 'tmt0 embedding trace id outside vocabulary')

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)

        super().restore(fields)

        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None

    def dense_embedtrace(self) -> mx.array:
        return mx.zeros((self.aux['vocab'], self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

def _titans_read(memory: mx.array, key: mx.array) -> mx.array:
    return (memory @ key[..., None]).squeeze(axis = -1)


def _titans_bound(matrix: mx.array, limit: float) -> mx.array:
    # A Frobenius cap also bounds the spectral norm, without an SVD per token.
    norm_sq = mx.sum(mx.square(matrix), axis = (-2, -1), keepdims = True)
    return matrix * mx.rsqrt(mx.maximum(1.0, norm_sq / (limit ** 2)))


def _titans_advance(state, projected, threshold_sq, learned_gate, memory_bound):
    memory, momentum, prevkey = state
    key, value, query, gates = projected
    alpha, eta, theta = mx.split(gates[..., None], 3, axis = -2)

    # Observe v_t after k_(t-1), then read with the current query.
    residual = _titans_read(memory, prevkey) - value
    gradient = residual[..., :, None] * prevkey[..., None, :]
    # The squared Frobenius norm of an outer product factors into two
    # vector norms. Avoid a second dense pass over the write matrix.
    surprise_sq = (
        mx.sum(mx.square(residual), axis = -1, keepdims = True)
        * mx.sum(mx.square(prevkey), axis = -1, keepdims = True)
    )[..., None]
    if not threshold_sq:
        gate = mx.ones_like(surprise_sq)
    elif learned_gate:
        log_threshold, sharpness = learned_gate
        gate = mx.sigmoid(sharpness * (mx.log(surprise_sq + 1e-12) - 2 * log_threshold))
    else:
        gate = surprise_sq / (surprise_sq + threshold_sq)

    alpha = 1e-6 + 0.002 * alpha * gate
    momentum = _titans_bound(gate * (0.5 * theta * momentum - 0.5 * eta * gradient), 1.0)
    memory = _titans_bound((1.0 - alpha) * memory + momentum, memory_bound)
    return _titans_read(memory, query), (memory, momentum, key), (gate, surprise_sq)


_titans_advance_compiled = mx.compile(_titans_advance)
TITANS_CHUNK_BUCKETS = (8, 16, 32, 64)


def _titans_bucket(state, projected, threshold_sq, learned_gate, memory_bound, detach):
    reads = []
    for step in zip(*(mx.split(part, part.shape[0], axis = 0) for part in projected), strict = True):
        step = tuple(part.squeeze(axis = 0) for part in step)
        read, state, _ = _titans_advance(state, step, threshold_sq, learned_gate, memory_bound)
        if detach:
            state = tuple(mx.stop_gradient(value) for value in state)
        reads.append(read)
    return mx.stack(reads, axis = -2), state


# MLX keys this process-local function by stream, input shapes, dtypes and
# options. Model weights and recurrent state always arrive as live inputs.
_titans_bucket_compiled = mx.compile(_titans_bucket)


class TitansBlock(Block):
    """A causal fast-weight matrix trained online on consecutive key-value pairs."""

    @staticmethod
    def validate_config(config: Config) -> None:
        learned = config.get('titans_learned_memory', False)
        validation.require(type(learned) is bool, 'titans_learned_memory must be a bool')
        working = config.get('titans_working_memory', False)
        validation.require(type(working) is bool, 'titans_working_memory must be a bool')
        threshold = config.get('titans_surprise_threshold', 0.05)
        validation.require(
            type(threshold) in (int, float) and 0.0 <= threshold <= 1.0,
            'titans_surprise_threshold must be a number in [0, 1]'
        )
        validation.require(not learned or threshold > 0, 'learned Titans memory requires a positive initial threshold')

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.validate_config(config)
        dim = config['dim']
        threshold = config.get('titans_surprise_threshold', 0.05)
        self._threshold_sq = max(threshold ** 2, 1e-12) if threshold else 0.0
        self._memory_bound = math.sqrt(dim)
        self.M = mx.zeros((dim, dim), dtype = mx.float32)
        self.S = mx.zeros_like(self.M)
        self.prevkey = mx.zeros((dim,), dtype = mx.float32)
        self.freezeall()

        self.key = nn.Linear(dim, dim, bias = False)
        self.gates = nn.Linear(dim, 3)
        self._learned_memory = config.get('titans_learned_memory', False)
        if self._learned_memory:
            self.query = nn.Linear(dim, dim, bias = False)
            self.query.weight = mx.array(self.key.weight)
            self.value = nn.Linear(dim, dim, bias = False)
            self.value.weight = mx.eye(dim)
            self.log_threshold = mx.array(math.log(threshold))
            self.log_sharpness = mx.array(math.log(2.0))

    @property
    def statefields(self) -> FieldNames: return ('M', 'S', 'prevkey')

    def validate_runtime(self, fields: Fields) -> None:
        for name, bound in (('M', self._memory_bound), ('S', 1.0), ('prevkey', 1.0)):
            axes = -1 if name == 'prevkey' else (-2, -1)
            norm_sq = mx.sum(mx.square(fields[name]), axis = axes)
            validation.require(
                mx.all(norm_sq <= (bound * 1.00001) ** 2).item(),
                f'titans {name} is non-finite or exceeds its norm bound'
            )

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)
        super().restore(fields)

    @staticmethod
    def _unit(vector: mx.array) -> mx.array:
        return vector * mx.rsqrt(mx.sum(mx.square(vector), axis = -1, keepdims = True) + 1e-6)

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        x, state, _ = self.transition(inputs['x'], {'M': self.M, 'S': self.S, 'prevkey': self.prevkey})
        return x, state, {}

    def _project(self, x: mx.array):
        x32 = x.astype(mx.float32)
        key = self._unit(self.key(x32))
        value = self._unit(x32)
        query = key
        if self._learned_memory:
            query = self._unit(self.query(x32))
            value = self.value(value)
            # Preserve small projected values while bounding large writes.
            value = value * mx.rsqrt(mx.maximum(1.0, mx.sum(mx.square(value), axis = -1, keepdims = True)))
        return key, value, query, mx.sigmoid(self.gates(x32))

    def _gate_options(self, ungated: bool):
        threshold_sq = 0.0 if ungated else self._threshold_sq
        learned_gate = ()
        if threshold_sq and self._learned_memory:
            learned_gate = mx.clip(self.log_threshold, -12.0, 0.0), mx.exp(mx.clip(self.log_sharpness, -2.0, 2.0))
        return threshold_sq, learned_gate, self._memory_bound

    def transition(self, x: mx.array, state: Fields, *, ungated: bool = False) -> FwdOutput:
        """Advance one token with explicit state and optional leading batch axes."""
        recurrent = tuple(state[name] for name in self.statefields)
        read, recurrent, (gate, surprise_sq) = _titans_advance_compiled(
            recurrent, self._project(x), *self._gate_options(ungated),
        )
        return x + read.astype(x.dtype), dict(zip(self.statefields, recurrent)), {
            'gate': gate.squeeze(axis = (-1, -2)), 'surprise_sq': surprise_sq.squeeze(axis = (-1, -2)),
        }

    def sequence(
        self, x: mx.array, state: Fields, *, detach: bool = False, ungated: bool = False,
    ) -> tuple[mx.array, Fields]:
        """Advance a sequence with one recurrent state per leading batch element."""
        if x.shape[-2] == 0:
            return x, state
        projected = self._project(x)
        options = self._gate_options(ungated)
        recurrent = tuple(state[name] for name in self.statefields)
        reads = []
        start, length = 0, x.shape[-2]
        while start < length:
            remaining = length - start
            size = next((size for size in reversed(TITANS_CHUNK_BUCKETS) if size <= remaining), remaining)
            stop = start + size
            # A time-major contiguous layout makes each recurrent step's
            # batch contiguous. Short tails use the same recurrence eagerly.
            chunk = tuple(mx.contiguous(mx.moveaxis(part[..., start:stop, :], -2, 0)) for part in projected)
            advance = _titans_bucket_compiled if size in TITANS_CHUNK_BUCKETS else _titans_bucket
            read, recurrent = advance(recurrent, chunk, *options, detach)
            reads.append(read)
            start = stop
        return x + mx.concatenate(reads, axis = -2).astype(x.dtype), dict(zip(self.statefields, recurrent))

class CEOnlyLoss(Loss):
    nll = 'ce'

    def __init__(self, config: Config, aux: Config): super().__init__(config, aux)

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        output, target = fields['output'], fields['target']

        if target is not None: metrics['ce'] = -output[target] + mx.logsumexp(output)
        else: metrics['ce'] = mx.array(0.0)

        return metrics['ce']

class TMT0Loss(Loss):
    nll = 'crossentropy'

    def __init__(self, config: Config, aux: Config): super().__init__(config, aux)

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb = fields['x'], fields['output'], fields['target'], fields['target_emb']

        loss = metrics['variance'] = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x) + 1e-4))
        
        metrics['latentpred'] = mx.mean(mx.square(x - target_emb))
        metrics['crossentropy'] = -output[target] + mx.logsumexp(output)

        loss = loss + metrics['latentpred']
        loss = loss - output[target] + mx.logsumexp(output) # keep this order - reyvvon

        return loss

# register

BLOCKS: dict[str, Any] = {
    'tmt0': TMT0Block,
    'titans': TitansBlock
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}
