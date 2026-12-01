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

class _DiagonalTraceBlock(Block):
    _block_name: str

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

    def _embedding_grads(
        self, token: int, retention: mx.array, enc_derivative: mx.array, probegrad: mx.array
    ) -> tuple[Fields, Fields]:
        # Updating the sparse rows and emitting their gradients costs O(U * d)
        # per step, where U is the number of unique tokens seen in the sequence.
        decayed = self.embedrows * retention
        # Autodiff already includes the current token's contribution.
        enc_rows = probegrad * decayed

        slot = self._slots.get(token)
        if slot is None:
            ids = mx.concatenate([self.embedids, mx.array([token], dtype = mx.int32)])
            rows = mx.concatenate([decayed, enc_derivative[None, :]])
        else:
            ids = self.embedids
            rows = decayed.at[slot].add(enc_derivative)

        self._pending = token
        return (
            {'embedids': ids, 'embedrows': rows},
            {'encoder_ids': self.embedids, 'encoder_rows': enc_rows}
        )

    def commit(self, states: Fields, traces: Fields) -> None:
        super().commit(states, traces)

        if traces:
            token, self._pending = self._pending, None
            if token is not None and token not in self._slots: self._slots[token] = len(self._slots)

            validation.require(
                len(self._slots) == self.embedids.shape[0] == self.embedrows.shape[0],
                f'{self._block_name} embedding trace rows and token slots are out of sync'
            )

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None

    def validate_runtime(self, fields: Fields) -> None:
        finite = {name: mx.isfinite(value).all() for name, value in fields.items()}
        mx.eval(*finite.values())
        for name, valid in finite.items():
            validation.require(valid.item(), f'{self._block_name} runtime field {name!r} must be finite')

        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(
            ids.shape[0] == rows.shape[0], f'{self._block_name} embedding trace ids and rows differ in length'
        )

        values = ids.tolist()
        validation.require(len(set(values)) == len(values), f'{self._block_name} embedding trace ids are not unique')
        validation.require(
            all(0 <= value < self.aux['vocab'] for value in values),
            f'{self._block_name} embedding trace id outside vocabulary'
        )

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)

        super().restore(fields)

        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None

class TMT0Block(_DiagonalTraceBlock):
    _block_name = 'tmt0'

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.freezeall()

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * self.states) + inputs['enc'] + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state)))

        return pred, {'states': state}, {'decay': decay}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        token = int(output[0].item())
        decay = output[2]['decay']
        traces, encoder = self._embedding_grads(token, decay, mx.ones_like(decay), probegrad)

        decaytrace = (decay * self.decaytrace) + (decay * (1.0 - decay) * self.states)
        grads['decay'] = probegrad * decaytrace
        traces['decaytrace'] = decaytrace

        return grads, traces, encoder

    def dense_embedtrace(self) -> mx.array:
        return mx.zeros((self.aux['vocab'], self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

class TMT1Block(_DiagonalTraceBlock):
    _block_name = 'tmt1'

    # Each gate parameter has one eligibility value per state coordinate.
    _gate_params = ('decay', 'retention_weight', 'write_bias', 'write_weight')
    _gate_traces = ('decaytrace', 'retention_weight_trace', 'write_bias_trace', 'write_weight_trace')

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.retention_weight = mx.full((config['dim'],), 0.5)
        self.write_bias = mx.zeros_like(self.decay)
        self.write_weight = mx.full((config['dim'],), 0.5)
        for field in self._gate_traces[1:]:
            setattr(self, field, mx.zeros_like(self.decaytrace))
        self.freezeall()

    @property
    def tracefields(self) -> FieldNames: return self._gate_traces + self.dynamicfields

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        # Gating on the shared encoder input keeps the recurrence diagonal even in a stack.
        enc = inputs['enc']
        retention = mx.sigmoid(self.decay + self.retention_weight * enc)
        write = mx.sigmoid(self.write_bias + self.write_weight * enc)
        state = retention * self.states + write * enc + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state)))

        return pred, {'states': state}, {'enc': enc, 'retention': retention, 'write': write}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        token = int(output[0].item())
        enc, retention, write = (output[2][name] for name in ('enc', 'retention', 'write'))
        retention_derivative = retention * (1.0 - retention) * self.states
        write_derivative = write * (1.0 - write) * enc
        enc_derivative = write + retention_derivative * self.retention_weight + write_derivative * self.write_weight
        traces, encoder = self._embedding_grads(token, retention, enc_derivative, probegrad)

        local_derivatives = (retention_derivative, retention_derivative * enc, write_derivative, write_derivative * enc)
        for param, field, local in zip(self._gate_params, self._gate_traces, local_derivatives):
            carried = retention * getattr(self, field)
            grads[param] = grads[param] + probegrad * carried
            traces[field] = carried + local

        return grads, traces, encoder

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
    'tmt1': TMT1Block
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}
