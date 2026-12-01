from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

from collections.abc import Sequence
from dataclasses import dataclass

import tmt.util.validation as validation

# types

type GradValue = mx.array | dict[str, GradValue] | list[GradValue]
type GradTree = dict[str, GradValue]

type FieldNames = tuple[str, ...]
type Fields = dict[str, mx.array | None]

type FwdOutput = tuple[mx.array, Fields, Fields]
type BwdOutput = tuple[GradTree, Fields, Fields]

type ConfigValue = int | float | bool | tuple[ConfigValue, ...] | dict[str, ConfigValue]
type Config = dict[str, ConfigValue]

type BlockSchema = dict[str, tuple[tuple[int | None, ...], mx.Dtype]]

def window_sizes(config: Config) -> tuple[int, int]:
    sizes = config.get('batch_size', 1), config.get('seq_len', 1)
    for name, size in zip(('batch_size', 'seq_len'), sizes):
        validation.require(type(size) is int and size >= 1, f'{name} must be a positive integer')
    if 'tbptt_window' in config:
        horizon = config['tbptt_window']
        validation.require(config.get('block') == 'tmt0' and type(horizon) is int and horizon == sizes[1],
                           'tbptt_window requires tmt0 and must equal seq_len')
    return sizes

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

    def select(self, condition: mx.array, value: mx.array, otherwise: mx.array | float = 0.0) -> mx.array:
        mask = condition.reshape((*condition.shape, *((1,) * (value.ndim - condition.ndim))))
        return mx.where(mask, value, otherwise)

    def start(self, state: mx.array, batch_size: int) -> mx.array:
        if batch_size == 1: state = state[None]
        return self.select(self.keep[:, 0], state)

    def finish(self, state: mx.array, batch_size: int) -> mx.array:
        return state[0] if batch_size == 1 else state

def ffn_width(config: Config) -> int:
    width = config.get('ffn_dim', config['dim'])
    validation.require(type(width) is int and width > 0, 'ffn_dim must be a positive integer')
    return width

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

    @staticmethod
    def validate_config(config: Config) -> None: ffn_width(config)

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

    def regularizer(self, auxiliary: Fields) -> mx.array | None: return None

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
        batch_size = self.validate_snapshot(fields)
        self.validate_runtime(fields)
        self._batch_size = batch_size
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
