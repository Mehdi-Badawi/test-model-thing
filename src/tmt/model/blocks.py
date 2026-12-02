from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import tmt.util.validation as validation
from tmt.model.kg_ppr import optional_delta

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

window_sizes = validation.window_sizes

def sum_sparse_rows(ids: Sequence[int], rows: mx.array) -> tuple[mx.array, mx.array]:
    """Group duplicate ids before scattering, in a fixed order on CPU and CUDA."""
    groups: dict[int, list[int]] = {}
    for index, key in enumerate(ids):
        groups.setdefault(key, []).append(index)
    if len(groups) == len(ids): return mx.array(ids, dtype = mx.int32), rows

    # Bucket by power-of-two length so the padded index table stays O(len(ids)).
    buckets: dict[int, list[tuple[int, list[int]]]] = {}
    for key, indices in groups.items():
        width = 1 << (len(indices) - 1).bit_length()
        buckets.setdefault(width, []).append((key, indices))

    padded = mx.concatenate([rows, mx.zeros((1, rows.shape[1]), dtype = rows.dtype)])
    unique, sums = [], []
    for width, group in buckets.items():
        indices = mx.array([slots + [len(ids)] * (width - len(slots)) for _, slots in group])
        unique.extend(key for key, _ in group)
        sums.append(mx.sum(padded[indices], axis = 1))
    return mx.array(unique, dtype = mx.int32), mx.concatenate(sums)

@dataclass(frozen = True)
class Window:
    # Host tokens omit right padding. Arrays share the (batch, time) layout of inputs.
    tokens: Sequence[Sequence[int]]
    reset: Sequence[bool]
    keep: mx.array  # (B, 1), false on lanes starting a new sequence
    lengths: mx.array  # (B,)
    valid: mx.array  # (B, T)

# base classes

class Block(nn.Module):
    supports_windows = False

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__()
        self.config = config
        self.aux = aux
        self.schema = None
        self._batch_size = 1

    # implementable

    @property
    def statefields(self) -> FieldNames: return ()

    @property
    def tracefields(self) -> FieldNames: return ()

    @property
    def dynamicfields(self) -> FieldNames: return ()

    @property
    def batchfields(self) -> FieldNames:
        """Fixed runtime fields with an extra leading lane axis when B > 1."""
        return ()

    @property
    def batch_size(self) -> int: return self._batch_size

    def probe(self) -> mx.array: return mx.array(0.0)

    def features(self, x: mx.array) -> mx.array: return x

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput: return inputs['x'], {}, {}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

    def validate_runtime(self, fields: Fields) -> None: return None

    def forward_window(self, inputs: Fields, probe: mx.array, window: Window) -> FwdOutput:
        """Consume (B, T, dim) features and return matching features and final states.

        Honor reset lanes and right padding. The probe has the scalar shape for B=1
        and a leading lane axis for B>1, just like the corresponding runtime state.
        """
        raise NotImplementedError

    def window_grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array, window: Window) -> BwdOutput:
        """Return adjusted gradients, final traces, and encoder corrections.

        Sparse encoder corrections must have one row per unique token id.
        """
        return grads, {}, {}

    # field handling

    def fields(self) -> FieldNames: return self.statefields + self.tracefields

    def freezeall(self) -> None:
        self.freeze(keys = list(self.fields()), recurse = False)

    def reset(self) -> None:
        if self.schema is None: self.create_schema()

        for field in self.fields():
            shape, dtype = self.field_spec(field, self._batch_size)
            setattr(self, field, mx.zeros(tuple(0 if size is None else size for size in shape), dtype = dtype))

    def reset_batch(self, batch_size: int) -> None:
        window_sizes({'batch_size': batch_size})
        validation.require(batch_size == 1 or self.supports_windows, 'block does not support batched windows')
        if self.schema is None: self.create_schema()
        self._batch_size = batch_size
        self.reset()

    def snapshot(self) -> Fields:
        saved: Fields = {field: mx.array(getattr(self, field)) for field in self.fields()}
        mx.eval(*saved.values())

        return saved

    def restore(self, fields: Fields) -> None:
        self._batch_size = self.validate_snapshot(fields)
        self.validate_runtime(fields)

        for field, data in fields.items(): setattr(self, field, data)
        self.evaluate()

    def checkpoint_fields(self) -> Fields:
        """Project runtime fields onto the legacy single-lane checkpoint layout."""
        return {
            name: getattr(self, name)[0] if self._batch_size > 1 and name in self.batchfields else getattr(self, name)
            for name in self.fields()
        }

    def commit(self, states: Fields, traces: Fields) -> None:
        self.validate(self.statefields, states)
        self.validate(self.tracefields, traces, strict = False)

        for field, data in {**states, **traces}.items(): setattr(self, field, mx.stop_gradient(data))

    def evaluate(self) -> None:
        mx.eval(*(getattr(self, field) for field in self.fields()))

    # validation

    def create_schema(self) -> BlockSchema:
        # Always keep the scalar schema. Batched field shapes derive from it.
        if self._batch_size > 1: return self.schema

        validation.instance(self.statefields, tuple, 'block state fields')
        validation.instance(self.tracefields, tuple, 'block trace fields')

        for name in self.fields():
            validation.instance(name, str, 'block field name')
            validation.require(not name.startswith('_'), f'block field \'{name!r}\' should be public')

        validation.require(len(set(self.fields())) == len(self.fields()), 'duplicate block fields should not exist')

        validation.instance(self.dynamicfields, tuple, 'block dynamic fields')
        validation.require(set(self.dynamicfields) <= set(self.tracefields), 'dynamic fields must be trace fields')
        validation.require(set(self.batchfields) <= set(self.fields()) - set(self.dynamicfields),
                           'batch fields must be fixed runtime fields')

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

    def field_spec(self, name: str, batch_size: int) -> tuple[tuple[int | None, ...], mx.Dtype]:
        shape, dtype = self.schema[name]
        if batch_size > 1 and name in self.batchfields: shape = (batch_size, *shape)
        return shape, dtype

    def validate_snapshot(self, fields: Fields) -> int:
        if self.schema is None: self.create_schema()
        batch_size = 1
        if self.batchfields:
            name = self.batchfields[0]
            value = fields.get(name)
            if isinstance(value, mx.array) and value.ndim == len(self.schema[name][0]) + 1:
                batch_size = value.shape[0]
                validation.require(batch_size > 1 and self.supports_windows, 'invalid snapshot batch dimension')
        self.validate(self.fields(), fields, batch_size = batch_size)
        return batch_size

    def validate(self, names: FieldNames, fields: Fields, strict: bool = True, *, batch_size: int | None = None):
        if not strict and not fields: return

        validation.require(set(names) == set(fields), f'block field names do not match block fields. names: {set(names)}, fields: {set(fields)}')
        if self.schema is None: self.create_schema()

        for name, value in fields.items():
            shape, dtype = self.field_spec(name, self._batch_size if batch_size is None else batch_size)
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

    def token_losses(self, fields: Fields, metrics: Fields) -> mx.array:
        """Return per-token losses and metric arrays of shape (B, T)."""
        raise NotImplementedError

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

        self._slots: dict[int | tuple[int, int], int] = {}
        self._pending: int | None = None
        self._pending_slots: dict[int | tuple[int, int], int] | None = None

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

    @property
    def batchfields(self) -> FieldNames: return ('states', 'decaytrace')

    def field_spec(self, name: str, batch_size: int) -> tuple[tuple[int | None, ...], mx.Dtype]:
        if name == 'embedids' and batch_size > 1: return (None, 2), mx.int32
        return super().field_spec(name, batch_size)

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
            if self._pending_slots is not None:
                self._slots, self._pending_slots = self._pending_slots, None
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
        self._pending_slots = None

    def validate_runtime(self, fields: Fields) -> None:
        batch_size = self.validate_snapshot(fields)
        finite = {name: mx.isfinite(value).all() for name, value in fields.items()}
        mx.eval(*finite.values())
        for name, valid in finite.items():
            validation.require(valid.item(), f'{self._block_name} runtime field {name!r} must be finite')

        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(
            ids.shape[0] == rows.shape[0], f'{self._block_name} embedding trace ids and rows differ in length'
        )

        values = ids.tolist()
        if batch_size > 1:
            values = [tuple(pair) for pair in values]
            validation.require(
                all(0 <= lane < batch_size for lane, _ in values), f'{self._block_name} embedding trace lane outside batch'
            )
        validation.require(len(set(values)) == len(values), f'{self._block_name} embedding trace ids are not unique')
        tokens = (token for _, token in values) if batch_size > 1 else values
        validation.require(
            all(0 <= token < self.aux['vocab'] for token in tokens),
            f'{self._block_name} embedding trace id outside vocabulary'
        )

    def restore(self, fields: Fields) -> None:
        super().restore(fields)

        values = self.embedids.tolist()
        if self._batch_size > 1: values = [tuple(pair) for pair in values]
        self._slots = {value: index for index, value in enumerate(values)}
        self._pending = None
        self._pending_slots = None

    def checkpoint_fields(self) -> Fields:
        fields = super().checkpoint_fields()
        if self._batch_size > 1:
            indices = mx.array([index for (lane, _), index in self._slots.items() if lane == 0], dtype = mx.int32)
            fields['embedids'] = self.embedids[indices, 1]
            fields['embedrows'] = self.embedrows[indices]
        return fields

class TMT0Block(_DiagonalTraceBlock):
    _block_name = 'tmt0'
    supports_windows = True

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.freezeall()

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * self.states) + inputs['enc'] + probe
        # TMT0 already LayerNorms this state, so an unnormalized add cannot blow up the FFN.
        delta = optional_delta(inputs, state)
        if delta is not None: state = state + delta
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

    def forward_window(self, inputs: Fields, probe: mx.array, window: Window) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = mx.where(window.keep, self.states + probe, 0.0)
        history = [state]
        for position in range(window.valid.shape[1]):
            state = decay * state + inputs['enc'][:, position]
            history.append(state)

        previous = mx.stack(history[:-1], axis = 1)
        prediction = inputs['x'] + self.silu(self.weights(self.norm(mx.stack(history[1:], axis = 1))))
        final = mx.take_along_axis(mx.stack(history, axis = 1), window.lengths[:, None, None], axis = 1)[:, 0]
        if self._batch_size == 1: final = final[0]
        return prediction, {'states': final}, {'decay': decay, 'previous': previous}

    def window_grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array, window: Window) -> BwdOutput:
        # Autodiff handles the window's recurrence. The boundary probe supplies
        # d(loss)/d(initial state), so only pre-window eligibility needs adding.
        decay, previous = output[2]['decay'], output[2]['previous']
        lengths = window.lengths
        positions = mx.arange(window.valid.shape[1])
        powers = mx.power(decay, mx.arange(positions.size + 1)[:, None])
        distance = lengths[:, None] - 1 - positions
        weights = mx.where(window.valid[..., None], powers[mx.maximum(distance, 0)], 0.0)
        initial = mx.where(window.keep, self.decaytrace, 0.0)
        decaytrace = powers[lengths] * initial + decay * (1.0 - decay) * mx.sum(weights * previous, axis = 1)
        grads['decay'] += mx.sum(probegrad.reshape(initial.shape) * initial, axis = 0)

        # Store only observed (lane, token) pairs. Keys are built from host tokens
        # so neither lookup nor per-token recurrence needs a device readback.
        batched = self._batch_size > 1
        slots = {}
        old_indices, old_lanes, old_tokens = [], [], []
        for key, index in self._slots.items():
            lane, token = key if batched else (0, key)
            if window.reset[lane]: continue
            slots[key] = len(slots)
            old_indices.append(index)
            old_lanes.append(lane)
            old_tokens.append(token)

        lanes = mx.array(old_lanes, dtype = mx.int32)
        old_rows = self.embedrows[mx.array(old_indices, dtype = mx.int32)] if old_indices else self.embedrows[:0]
        encoder_rows = old_rows * probegrad.reshape(initial.shape)[lanes] if old_lanes else old_rows
        old_count = len(slots)
        rows = old_rows * powers[lengths[lanes]] if old_lanes else old_rows

        destinations, distances = [], []
        for lane, tokens in enumerate(window.tokens):
            for position, token in enumerate(tokens):
                key = (lane, token) if batched else token
                destinations.append(slots.setdefault(key, len(slots)))
                distances.append(len(tokens) - 1 - position)

        rows = mx.concatenate([rows, mx.zeros((len(slots) - old_count, decay.size), dtype = rows.dtype)])
        destination_ids, additions = sum_sparse_rows(destinations, powers[mx.array(distances, dtype = mx.int32)])
        rows = rows.at[destination_ids].add(additions)
        ids = mx.array(list(slots), dtype = mx.int32)
        if batched: ids = ids.reshape(-1, 2)
        else: decaytrace = decaytrace[0]

        self._pending_slots = slots
        encoder_ids, encoder_rows = sum_sparse_rows(old_tokens, encoder_rows)
        return (
            grads, {'decaytrace': decaytrace, 'embedids': ids, 'embedrows': rows},
            {'encoder_ids': encoder_ids, 'encoder_rows': encoder_rows}
        )

    def dense_embedtrace(self) -> mx.array:
        if self._batch_size > 1:
            shape = (self._batch_size, self.aux['vocab'], self.embedrows.shape[1])
            return mx.zeros(shape).at[self.embedids[:, 0], self.embedids[:, 1]].add(self.embedrows)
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

    def token_losses(self, fields: Fields, metrics: Fields) -> mx.array:
        output, target = fields['output'], fields['target']
        logits = mx.take_along_axis(output, target[..., None], axis = -1)[..., 0]
        metrics['ce'] = mx.logsumexp(output, axis = -1) - logits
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

    def token_losses(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb = fields['x'], fields['output'], fields['target'], fields['target_emb']
        metrics['variance'] = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x, axis = -1) + 1e-4))
        metrics['latentpred'] = mx.mean(mx.square(x - target_emb), axis = -1)
        logits = mx.take_along_axis(output, target[..., None], axis = -1)[..., 0]
        normalizer = mx.logsumexp(output, axis = -1)
        metrics['crossentropy'] = -logits + normalizer
        return metrics['variance'] + metrics['latentpred'] - logits + normalizer

# register

BLOCKS: dict[str, Any] = {
    'tmt0': TMT0Block,
    'tmt1': TMT1Block
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}

# modern_blocks imports this module. If that import is still in progress the
# classes do not exist yet; modern_blocks registers them as it finishes.
import sys as _sys

_loading = _sys.modules.get('tmt.model.modern_blocks')
if _loading is None or hasattr(_loading, 'GatedDeltaNetBlock'):
    from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock

    BLOCKS['gdn'] = GatedDeltaNetBlock
    BLOCKS['cms'] = ContinuumMemoryBlock

_loading_hybrid = _sys.modules.get('tmt.model.hybrid')
if _loading_hybrid is None or hasattr(_loading_hybrid, 'CausalSWABlock'):
    from tmt.model.hybrid import CausalSWABlock

    BLOCKS['swa'] = CausalSWABlock

_loading_complex = _sys.modules.get('tmt.model.complex_rot')
if _loading_complex is None or hasattr(_loading_complex, 'ComplexRotBlock'):
    from tmt.model.complex_rot import ComplexRotBlock

    BLOCKS['complex_rot'] = ComplexRotBlock
