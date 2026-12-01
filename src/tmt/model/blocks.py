from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

import math
from typing import Any

import tmt.util.validation as validation

from tmt.model.block_base import (
    Block, BlockSchema, BwdOutput, Config, ConfigValue, FieldNames, Fields,
    FwdOutput, GradTree, GradValue, Window, ffn_width, sum_sparse_rows, window_sizes,
)
from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock
from tmt.model.moe_trace import RoutedTraceBlock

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
    supports_windows = True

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
        dim, width = config['dim'], ffn_width(config)
        self.weights = nn.Linear(dim, width, bias = False)
        if width != dim: self.ffn_out = nn.Linear(width, dim, bias = False)
        self.silu = nn.SiLU()
    
    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', 'embedids', 'embedrows')

    @property
    def dynamicfields(self) -> FieldNames: return ('embedids', 'embedrows')

    @property
    def batchfields(self) -> FieldNames: return self.statefields + self.tracefields[:-len(self.dynamicfields)]

    def field_spec(self, name: str, batch_size: int) -> tuple[tuple[int | None, ...], mx.Dtype]:
        if name == 'embedids' and batch_size > 1: return (None, 2), mx.int32
        return super().field_spec(name, batch_size)

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states

    def _embedding_grads(
        self, token: int, retention: mx.array, enc_derivative: mx.array, probegrad: mx.array
    ) -> tuple[Fields, Fields]:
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

    def _read(self, state: mx.array) -> mx.array:
        features = self.silu(self.weights(self.norm(state)))
        return self.ffn_out(features) if 'ffn_out' in self else features

    def _window_prediction(self, x: mx.array, history: mx.array, window: Window) -> tuple[mx.array, Fields]:
        prediction = x + self._read(history[:, 1:])
        final = mx.take_along_axis(history, window.lengths[:, None, None], axis = 1)[:, 0]
        return prediction, {'states': final if self._batch_size > 1 else final[0]}

    def _window_embedding_grads(
        self, probegrad: mx.array, carry: mx.array, contributions: mx.array, window: Window,
    ) -> tuple[Fields, Fields]:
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
        encoder_rows = old_rows * probegrad.reshape(carry.shape)[lanes] if old_lanes else old_rows
        old_count = len(slots)
        rows = old_rows * carry[lanes] if old_lanes else old_rows

        destinations, token_lanes, positions = [], [], []
        for lane, tokens in enumerate(window.tokens):
            for position, token in enumerate(tokens):
                key = (lane, token) if batched else token
                destinations.append(slots.setdefault(key, len(slots)))
                token_lanes.append(lane)
                positions.append(position)

        rows = mx.concatenate([rows, mx.zeros((len(slots) - old_count, rows.shape[1]), dtype = rows.dtype)])
        destination_ids, additions = sum_sparse_rows(destinations, contributions[mx.array(token_lanes), mx.array(positions)])
        rows = rows.at[destination_ids].add(additions)
        ids = mx.array(list(slots), dtype = mx.int32)
        if batched: ids = ids.reshape(-1, 2)

        self._pending_slots = slots
        encoder_ids, encoder_rows = sum_sparse_rows(old_tokens, encoder_rows)
        return (
            {'embedids': ids, 'embedrows': rows},
            {'encoder_ids': encoder_ids, 'encoder_rows': encoder_rows}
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
                'embedding trace rows and token slots are out of sync'
            )

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None
        self._pending_slots = None

    def validate_runtime(self, fields: Fields) -> None:
        batch_size = self.validate_snapshot(fields)
        validation.require(
            bool(mx.all(mx.stack([mx.all(mx.isfinite(fields[name])) for name in self.fields()
                                  if name != 'embedids'])).item()),
            'diagonal trace runtime fields must be finite'
        )
        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(ids.shape[0] == rows.shape[0], 'embedding trace ids and rows differ in length')

        values = ids.tolist()
        if batch_size > 1:
            values = [tuple(pair) for pair in values]
            validation.require(all(0 <= lane < batch_size for lane, _ in values), 'embedding trace lane outside batch')
        validation.require(len(set(values)) == len(values), 'embedding trace ids are not unique')
        tokens = (token for _, token in values) if batch_size > 1 else values
        validation.require(all(0 <= token < self.aux['vocab'] for token in tokens), 'embedding trace id outside vocabulary')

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

    def dense_embedtrace(self) -> mx.array:
        if self._batch_size > 1:
            shape = (self._batch_size, self.aux['vocab'], self.embedrows.shape[1])
            return mx.zeros(shape).at[self.embedids[:, 0], self.embedids[:, 1]].add(self.embedrows)
        return mx.zeros((self.aux['vocab'], self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

class TMT0Block(_DiagonalTraceBlock):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.freezeall()

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * self.states) + inputs['enc'] + probe
        pred = inputs['x'] + self._read(state)
        return pred, {'states': state}, {'decay': decay}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        if 'tbptt_window' in self.config:
            return grads, {}, {}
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

        history = mx.stack(history, axis = 1)
        prediction, final = self._window_prediction(inputs['x'], history, window)
        return prediction, final, {'decay': decay, 'previous': history[:, :-1]}

    def window_grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array, window: Window) -> BwdOutput:
        if 'tbptt_window' in self.config:
            return grads, {}, {}
        # Autodiff handles the recurrence inside the window. The probe supplies
        # d(loss)/d(initial state) for the carried eligibility.
        decay, previous = output[2]['decay'], output[2]['previous']
        lengths = window.lengths
        positions = mx.arange(window.valid.shape[1])
        powers = mx.power(decay, mx.arange(positions.size + 1)[:, None])
        distance = lengths[:, None] - 1 - positions
        weights = mx.where(window.valid[..., None], powers[mx.maximum(distance, 0)], 0.0)
        initial = mx.where(window.keep, self.decaytrace, 0.0)
        carry = powers[lengths]
        decaytrace = carry * initial + decay * (1.0 - decay) * mx.sum(weights * previous, axis = 1)
        grads['decay'] += mx.sum(probegrad.reshape(initial.shape) * initial, axis = 0)
        traces, encoder = self._window_embedding_grads(probegrad, carry, weights, window)
        traces['decaytrace'] = decaytrace if self._batch_size > 1 else decaytrace[0]
        return grads, traces, encoder

class TMT1Block(_DiagonalTraceBlock):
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

    def _gates(self, enc: mx.array) -> tuple[mx.array, mx.array]:
        return mx.sigmoid(self.decay + self.retention_weight * enc), mx.sigmoid(self.write_bias + self.write_weight * enc)

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        # Gating on the shared encoder input keeps the recurrence diagonal even in a stack.
        enc = inputs['enc']
        retention, write = self._gates(enc)
        state = retention * self.states + write * enc + probe
        pred = inputs['x'] + self._read(state)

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

    def forward_window(self, inputs: Fields, probe: mx.array, window: Window) -> FwdOutput:
        enc = inputs['enc']
        retention, write = self._gates(enc)
        state = mx.where(window.keep, self.states + probe, 0.0)
        history = [state]
        for position in range(window.valid.shape[1]):
            state = retention[:, position] * state + write[:, position] * enc[:, position]
            history.append(state)

        history = mx.stack(history, axis = 1)
        prediction, final = self._window_prediction(inputs['x'], history, window)
        return prediction, final, {'enc': enc, 'retention': retention, 'write': write, 'previous': history[:, :-1]}

    def window_grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array, window: Window) -> BwdOutput:
        enc, retention, write, previous = (output[2][name] for name in ('enc', 'retention', 'write', 'previous'))
        valid = window.valid[..., None]
        # Each local trace is retained through the later valid inputs in its lane.
        carry = mx.ones_like(retention[:, 0])
        suffixes = []
        for position in reversed(range(window.valid.shape[1])):
            suffixes.append(carry)
            carry = carry * mx.where(valid[:, position], retention[:, position], 1.0)
        weights = mx.where(valid, mx.stack(suffixes[::-1], axis = 1), 0.0)

        retention_derivative = retention * (1.0 - retention) * previous
        write_derivative = write * (1.0 - write) * enc
        enc_derivative = write + retention_derivative * self.retention_weight + write_derivative * self.write_weight
        traces, encoder = self._window_embedding_grads(probegrad, carry, weights * enc_derivative, window)

        local_derivatives = (retention_derivative, retention_derivative * enc, write_derivative, write_derivative * enc)
        for param, field, local in zip(self._gate_params, self._gate_traces, local_derivatives):
            initial = mx.where(window.keep, getattr(self, field), 0.0)
            grads[param] += mx.sum(probegrad.reshape(initial.shape) * initial, axis = 0)
            final = carry * initial + mx.sum(weights * local, axis = 1)
            traces[field] = final if self._batch_size > 1 else final[0]
        return grads, traces, encoder

class TitansBlock(Block):
    """A causal fast-weight matrix trained online on consecutive key-value pairs."""

    supports_windows = True

    @staticmethod
    def validate_config(config: Config) -> None:
        Block.validate_config(config)
        threshold = config.get('titans_surprise_threshold', 0.05)
        validation.require(
            type(threshold) in (int, float) and 0.0 <= threshold <= 1.0,
            'titans_surprise_threshold must be a number in [0, 1]'
        )
        validation.require(type(config.get('titans_reset_memory', False)) is bool,
                           'titans_reset_memory must be a boolean')

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.validate_config(config)
        dim = config['dim']
        threshold = config.get('titans_surprise_threshold', 0.05)
        self._threshold_sq = max(threshold ** 2, 1e-12) if threshold else 0.0
        self._memory_bound = math.sqrt(dim)
        self._reset_memory = config.get('titans_reset_memory', False)
        self.M = mx.zeros((dim, dim), dtype = mx.float32)
        self.S = mx.zeros_like(self.M)
        self.prevkey = mx.zeros((dim,), dtype = mx.float32)
        self.freezeall()

        self.key = nn.Linear(dim, dim, bias = False)
        self.gates = nn.Linear(dim, 3)
        if 'ffn_dim' in config:
            width = ffn_width(config)
            self.ffn_norm = nn.LayerNorm(dim)
            self.ffn = nn.Linear(dim, width, bias = False)
            self.ffn_out = nn.Linear(width, dim, bias = False)

    @property
    def statefields(self) -> FieldNames: return ('M', 'S', 'prevkey')

    @property
    def batchfields(self) -> FieldNames: return self.statefields

    def validate_runtime(self, fields: Fields) -> None:
        batch = self.validate_snapshot(fields)
        for name, bound in (('M', self._memory_bound), ('S', 1.0), ('prevkey', 1.0)):
            values = fields[name].reshape((batch, -1))
            valid = mx.all(mx.sum(mx.square(values), axis = -1) <= (bound * 1.00001) ** 2)
            validation.require(valid.item(), f'titans {name} is non-finite or exceeds its norm bound')

    @staticmethod
    def _unit(vector: mx.array) -> mx.array:
        return vector * mx.rsqrt(mx.sum(mx.square(vector), axis = -1, keepdims = True) + 1e-6)

    @staticmethod
    def _bound(matrix: mx.array, limit: float) -> mx.array:
        # A Frobenius cap also bounds the spectral norm, without an SVD per token.
        norm_sq = mx.sum(mx.square(matrix), axis = (-2, -1), keepdims = True)
        return matrix * mx.rsqrt(mx.maximum(1.0, norm_sq / (limit ** 2)))

    @staticmethod
    def _matvec(matrix: mx.array, vector: mx.array) -> mx.array:
        return mx.matmul(matrix, vector[..., None]).squeeze(-1)

    def _advance(self, memory, momentum, prevkey, key, value, gates):
        if self._reset_memory:
            return mx.zeros_like(memory), mx.zeros_like(momentum), mx.zeros_like(prevkey)

        # Observe v_t after k_(t-1). Use the current key for the read and
        # save it for the next token.
        residual = self._matvec(memory, prevkey) - value
        gradient = residual[..., :, None] * prevkey[..., None, :]
        gate = 1.0
        if self._threshold_sq:
            surprise_sq = mx.sum(mx.square(gradient), axis = (-2, -1), keepdims = True)
            gate = surprise_sq / (surprise_sq + self._threshold_sq)

        alpha, eta, theta = (value[..., None] for value in mx.split(gates, 3, axis = -1))
        alpha = 1e-6 + 0.002 * alpha * gate
        momentum = self._bound(gate * (0.5 * theta * momentum - 0.5 * eta * gradient), 1.0)
        memory = self._bound((1.0 - alpha) * memory + momentum, self._memory_bound)
        return memory, momentum, key

    def _project(self, x: mx.array) -> tuple[mx.array, ...]:
        x32 = x.astype(mx.float32)
        return self._unit(self.key(x32)), self._unit(x32), mx.sigmoid(self.gates(x32))

    def _predict(self, x: mx.array, read: mx.array) -> mx.array:
        pred = x + read.astype(x.dtype)
        if 'ffn' in self: pred = pred + self.ffn_out(nn.silu(self.ffn(self.ffn_norm(pred))))
        return pred

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        x = inputs['x']
        projected = self._project(x)
        states = self._advance(self.M, self.S, self.prevkey, *projected)
        return self._predict(x, self._matvec(states[0], projected[0])), dict(zip(self.statefields, states)), {}

    def forward_window(self, inputs: Fields, probe: mx.array, window: Window) -> FwdOutput:
        x = inputs['x']
        batch = self.batch_size
        states = tuple(window.start(getattr(self, name), batch) for name in self.statefields)
        if self._reset_memory:
            states = {name: window.finish(mx.zeros_like(value), batch)
                      for name, value in zip(self.statefields, states)}
            return self._predict(x, mx.zeros_like(x)), states, {}

        keys, values, gates = self._project(x)
        reads = []
        for pos in range(window.valid.shape[1]):
            key = keys[:, pos]
            updated = self._advance(*states, key, values[:, pos], gates[:, pos])
            reads.append(self._matvec(updated[0], key))
            # Keep Titans' original per-token fast-weight gradient truncation.
            states = tuple(mx.stop_gradient(window.select(window.valid[:, pos], new, old))
                           for new, old in zip(updated, states))
        final = {name: window.finish(state, batch) for name, state in zip(self.statefields, states)}
        return self._predict(x, mx.stack(reads, axis = 1)), final, {}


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
    'tmt1': TMT1Block,
    'gdn': GatedDeltaNetBlock,
    'cms': ContinuumMemoryBlock,
    'moe_trace': RoutedTraceBlock,
    'moe_trace_cms': RoutedTraceBlock,
    'titans': TitansBlock,
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}
