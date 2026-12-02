"""Vectorized sparse recurrent experts for experiments.

State is explicit: callers own reset and gradient truncation at window boundaries.
An expert that is not selected retains its previous state unchanged.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from tmt.model.modern_blocks import continuum_targets, continuum_update
from tmt.model.block_base import Block
import tmt.util.validation as validation


@mx.compile
def _expert_matmul(inputs, weights, indices, lanes):
    return mx.gather_mm(inputs, weights, lhs_indices=lanes, rhs_indices=indices)


class MoETraceBlock(nn.Module):
    """Top-k recurrent experts with per-lane state and a balancing objective.

    This experimental primitive does not implement the Model Block eligibility
    trace contract; its gradients flow through the supplied sequence only.
    """

    def __init__(self, dim: int, *, experts: int = 8, top_k: int = 2,
                 kind: str = 'tmt0', rank: int = 4, temperature: float = 1.0,
                 cms_ffn: bool = False):
        super().__init__()
        if dim < 1 or experts < 1 or not 1 <= top_k <= experts or rank < 1:
            raise ValueError('invalid dimension, expert count, top_k or rank')
        if kind not in ('tmt0', 'gdn') or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('invalid expert kind or temperature')
        self.dim, self.experts, self.top_k, self.rank = dim, experts, top_k, rank
        self.kind, self.temperature = kind, temperature
        self.cms_ffn = cms_ffn
        self.router = nn.Linear(dim, experts, bias=False)
        self.decay = mx.zeros((experts,))
        scale = 1.0 / math.sqrt(dim)
        if kind == 'tmt0':
            self.write = mx.random.normal((experts, dim, dim)) * scale
            self.read = mx.random.normal((experts, dim, dim)) * scale
        else:
            self.key = mx.random.normal((experts, dim, rank)) * scale
            self.value = mx.random.normal((experts, dim, rank)) * scale
            self.query = mx.random.normal((experts, dim, rank)) * scale
            self.read = mx.random.normal((experts, rank, dim)) / math.sqrt(rank)
            self.beta = mx.zeros((experts,))
        if cms_ffn:
            self.cms_norm = nn.LayerNorm(dim)
            self.cms_beta = nn.Linear(dim, 3)
            self.cms_decay = mx.array([0.0, 1.0, 2.0])
            self.cms_up = mx.random.normal((3, dim, rank)) * scale
            self.cms_down = mx.random.normal((3, rank, dim)) / math.sqrt(rank)

    def initial_state(self, batch: int) -> mx.array | tuple[mx.array, mx.array]:
        shape = (batch, self.experts, self.dim) if self.kind == 'tmt0' else (batch, self.experts, self.rank, self.rank)
        experts = mx.zeros(shape)
        return (experts, mx.zeros((batch, 3, self.dim))) if self.cms_ffn else experts

    def step(self, x: mx.array, state: mx.array, valid: mx.array | None = None):
        """Apply selected experts to (batch, dim); return output, state and stats."""
        if self.cms_ffn:
            state, cms_state = state
        probabilities = mx.softmax(self.router(x) / self.temperature, axis=-1)
        ids = mx.stop_gradient(mx.argpartition(-probabilities, kth=self.top_k - 1, axis=-1)[:, :self.top_k])
        selected = mx.take_along_axis(probabilities, ids, axis=-1)
        weights = selected / mx.sum(selected, axis=-1, keepdims=True)
        lanes = mx.broadcast_to(mx.arange(x.shape[0])[:, None], ids.shape)
        old = state[lanes, ids]
        retention = mx.sigmoid(self.decay[ids])
        if self.kind == 'tmt0':
            write = _expert_matmul(x[:, None, :], self.write, ids, lanes)[:, :, 0, :]
            updated = retention[..., None] * old + write
            result = _expert_matmul(updated.reshape(-1, 1, self.dim), self.read, ids,
                                    mx.arange(ids.size).reshape(ids.shape))[:, :, 0, :]
        else:
            def project(weight):
                return _expert_matmul(x[:, None, :], weight, ids, lanes)[:, :, 0, :]
            key, value, query = project(self.key), project(self.value), project(self.query)
            key = key / mx.sqrt(mx.maximum(mx.sum(key * key, axis=-1, keepdims=True), 1e-12))
            query = query / mx.sqrt(mx.maximum(mx.sum(query * query, axis=-1, keepdims=True), 1e-12))
            beta = mx.sigmoid(self.beta[ids])[..., None, None]
            erase = mx.eye(self.rank) - beta * key[..., :, None] * key[..., None, :]
            updated = retention[..., None, None] * mx.matmul(old, erase) + beta * value[..., :, None] * key[..., None, :]
            read = mx.matmul(updated, query[..., None])[..., 0]
            result = _expert_matmul(read.reshape(-1, 1, self.rank), self.read, ids,
                                    mx.arange(ids.size).reshape(ids.shape))[:, :, 0, :]
        state = state.at[lanes, ids].add(updated - old)
        output = x + mx.sum(weights[..., None] * result, axis=1)
        if self.cms_ffn:
            features = self.cms_norm(output)
            cms_state, _ = continuum_update(cms_state, mx.sigmoid(self.cms_decay),
                                            mx.sigmoid(self.cms_beta(features)),
                                            continuum_targets(features, cms_state))
            hidden = mx.matmul(cms_state[..., None, :], self.cms_up[None, ...])
            hidden = nn.silu(hidden)
            output = output + mx.sum(mx.matmul(hidden, self.cms_down[None, ...])[..., 0, :], axis=1)
            state = (state, cms_state)
        assignment = mx.sum((ids[..., None] == mx.arange(self.experts)).astype(mx.float32), axis=1) / self.top_k
        # The discrete assignment is a fixed target for the differentiable router.
        mask = mx.ones((x.shape[0], 1)) if valid is None else valid[:, None].astype(mx.float32)
        denominator = mx.maximum(mx.sum(mask), 1.0)
        load = mx.sum(assignment * mask, axis=0) / denominator
        importance = mx.sum(probabilities * mask, axis=0) / denominator
        auxiliary = self.experts * mx.sum(importance * mx.stop_gradient(load))
        return output, state, auxiliary, load


class RoutedTraceBlock(Block):
    """Stateful model adapter; gradients are truncated at window boundaries."""

    supports_windows = True

    def __init__(self, config, aux):
        super().__init__(config, aux)
        self.core = MoETraceBlock(int(config['dim']), kind=config.get('expert_kind', 'tmt0'),
                                  temperature=float(config.get('router_temperature', 1.0)),
                                  cms_ffn=config['block'] == 'moe_trace_cms')
        initial = self.core.initial_state(1)
        if self.core.cms_ffn:
            expert, cms = initial
            self.cms_states = cms[0]
        else:
            expert = initial
        self.states = expert[0]
        self.freezeall()

    @staticmethod
    def validate_config(config):
        value = config.get('router_temperature', 1.0)
        coeff = config.get('router_aux', 0.01)
        validation.require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0,
                           'router_temperature must be finite and positive')
        validation.require(isinstance(coeff, (int, float)) and math.isfinite(coeff) and coeff >= 0,
                           'router_aux must be finite and nonnegative')
        validation.require(config.get('expert_kind', 'tmt0') in ('tmt0', 'gdn'), 'invalid expert kind')

    @property
    def statefields(self):
        return ('states', 'cms_states') if self.core.cms_ffn else ('states',)

    @property
    def batchfields(self): return self.statefields

    def validate_runtime(self, fields):
        self.validate_snapshot(fields)
        validation.require(all(bool(mx.all(mx.isfinite(value)).item()) for value in fields.values()),
                           'moe runtime fields must be finite')

    def regularizer(self, auxiliary):
        return float(self.config.get('router_aux', 0.01)) * auxiliary['router_loss']

    def __call__(self, inputs, probe):
        state = self.states[None]
        if self.core.cms_ffn: state = (state, self.cms_states[None])
        output, state, loss, load = self.core.step(inputs['x'][None], state)
        if self.core.cms_ffn:
            expert, cms = state
            fields = {'states': expert[0], 'cms_states': cms[0]}
        else:
            fields = {'states': state[0]}
        return output[0], fields, {'router_loss': loss, 'routing_load': load}

    def forward_window(self, inputs, probe, window):
        state = window.start(self.states, self.batch_size)
        if self.core.cms_ffn:
            state = (state, window.start(self.cms_states, self.batch_size))
        outputs, losses, loads = [], [], []
        for pos in range(window.valid.shape[1]):
            valid = window.valid[:, pos]
            output, updated, loss, load = self.core.step(inputs['x'][:, pos], state, valid)
            if self.core.cms_ffn:
                state = tuple(window.select(valid, new, old) for new, old in zip(updated, state))
            else:
                state = window.select(valid, updated, state)
            outputs.append(output)
            losses.append(mx.broadcast_to(loss, valid.shape))
            loads.append(load)
        if self.core.cms_ffn:
            expert, cms = state
            fields = {'states': window.finish(expert, self.batch_size), 'cms_states': window.finish(cms, self.batch_size)}
        else:
            fields = {'states': window.finish(state, self.batch_size)}
        return mx.stack(outputs, axis=1), fields, {'router_loss': mx.stack(losses, axis=1),
                                                   'routing_load': mx.stack(loads)}
