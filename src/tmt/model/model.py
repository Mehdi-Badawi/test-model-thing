from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers
import tmt.util.validation as validation
from tmt.model import TIED_HEAD_MODES
from tmt.model.salience_kv import SalienceKVSWABlock

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tmt.ops.protocol import BackendOps

type ModelInputs = tuple[int, int, bool]

@dataclass
class WindowMetrics:
    components: dict[str, float] = field(default_factory = dict)
    nll_sum: float = 0.0

class Encoder(nn.Module):
    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        super().__init__()
        self.embed = nn.Embedding(aux['vocab'], config['dim'])

    def __call__(self, x: mx.array) -> mx.array: return self.embed(x)

class Decoder(nn.Module):
    def __init__(self, config: blocks.Config, aux: blocks.Config, tied_embed: nn.Embedding | None = None) -> None:
        super().__init__()
        dim = int(config['dim'])
        vocab = int(aux['vocab'])
        if tied_embed is not None:
            # Store in a tuple so MLX Module parameter traversal does not double-count or double-update embed.weight.
            self._tied = (tied_embed,)
            mode = str(config.get('tied_head_mode', 'plain'))
            self.tied_mode: str | None = mode
            if mode == 'plain':
                self.decode = self._tied_decode
            elif mode == 'rmsnorm_scale':
                init_scale = float(config.get('tied_head_init_scale', 1.0))
                self.norm = nn.RMSNorm(dim)
                if init_scale != 1.0:
                    self.norm.weight = mx.full((dim,), init_scale)
                self.bias = mx.zeros((vocab,))
                self.decode = self._tied_rmsnorm_decode
            elif mode == 'lowrank_proj':
                rank = int(config.get('tied_head_rank', 4))
                init_scale = float(config.get('tied_head_init_scale', 0.05))
                self._init_residual_factors(dim, rank, init_scale)
                self.bias = mx.zeros((vocab,))
                self.decode = self._tied_lowrank_decode
            elif mode == 'grad_decoupled':
                # Python float, not an array: alpha scales the LM-head backward into the shared
                # embedding and must not become its own parameter.
                self.grad_alpha = float(config['tied_head_alpha'])
                rank = int(config.get('tied_head_rank', 0))
                self.adapter_rank = rank
                if rank > 0:
                    init_scale = float(config.get('tied_head_init_scale', 0.05))
                    self._init_residual_factors(dim, rank, init_scale)
                self.bias = mx.zeros((vocab,))
                self.decode = self._tied_grad_decoupled_decode
            elif mode == 'partial_vocab':
                # Prefix rows [0, K) are a dedicated output matrix. Tail rows [K, V) stay shared
                # with the embedding. Optional alpha scales only the tail's LM-head backward.
                k = int(config['untied_vocab_prefix'])
                validation.require(
                    1 <= k < vocab,
                    f'untied_vocab_prefix ({k}) must satisfy 1 <= K < vocab ({vocab})',
                )
                self.untied_k = k
                self.grad_alpha = float(config['tied_head_alpha']) if 'tied_head_alpha' in config else 1.0
                rank = int(config.get('tied_head_rank', 0))
                self.adapter_rank = rank
                if rank > 0:
                    init_scale = float(config.get('tied_head_init_scale', 0.05))
                    self._init_residual_factors(dim, rank, init_scale)
                cloned = mx.stop_gradient(tied_embed.weight[:k])
                mx.eval(cloned)
                self.untied_prefix = cloned + mx.zeros(cloned.shape, dtype = cloned.dtype)
                self.decode = self._tied_partial_vocab_decode
            else:
                raise validation.ValidationError(f'unknown tied_head_mode {mode!r}')
        else:
            self._tied = None
            self.tied_mode = None
            self.decode = nn.Linear(dim, vocab)

    def _init_residual_factors(self, dim: int, rank: int, init_scale: float) -> None:
        self.proj_a = mx.random.normal(shape = (dim, rank), scale = 1.0 / math.sqrt(float(dim)))
        self.proj_b = (
            mx.zeros((rank, dim))
            if init_scale == 0.0
            else mx.random.normal(shape = (rank, dim), scale = init_scale / math.sqrt(float(rank)))
        )

    def _tied_decode(self, x: mx.array) -> mx.array:
        assert self._tied is not None
        return self._tied[0].as_linear(x)

    def _tied_rmsnorm_decode(self, x: mx.array) -> mx.array:
        assert self._tied is not None
        return self._tied[0].as_linear(self.norm(x)) + self.bias

    def _residual_hidden(self, x: mx.array) -> mx.array:
        return x + mx.matmul(mx.matmul(x, self.proj_a), self.proj_b)

    def _tied_lowrank_decode(self, x: mx.array) -> mx.array:
        assert self._tied is not None
        return self._tied[0].as_linear(self._residual_hidden(x)) + self.bias

    def lm_head_inputs(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array | None]:
        if self._tied is None:
            return x, self.decode.weight, self.decode.bias

        weight = self._tied[0].weight
        if self.tied_mode == 'rmsnorm_scale':
            return self.norm(x), weight, self.bias
        if self.tied_mode == 'lowrank_proj':
            return self._residual_hidden(x), weight, self.bias
        if self.tied_mode in ('grad_decoupled', 'partial_vocab'):
            hidden = self._residual_hidden(x) if self.adapter_rank > 0 else x
            if self.tied_mode == 'grad_decoupled':
                return hidden, self._grad_decoupled_weight(), self.bias
            tail = self._scale_tail_backward(weight[self.untied_k:])
            return hidden, mx.concatenate([self.untied_prefix, tail], axis = 0), None
        return x, weight, None

    def _grad_decoupled_weight(self) -> mx.array:
        assert self._tied is not None
        weight = self._tied[0].weight
        alpha = float(self.grad_alpha)
        # Forward value is exactly `weight` for every alpha. Backward into the shared
        # embedding from the LM head is scaled by alpha; (1 - alpha) is detached.
        if alpha == 1.0:
            return weight
        if alpha == 0.0:
            return mx.stop_gradient(weight)
        return alpha * weight + (1.0 - alpha) * mx.stop_gradient(weight)

    def _tied_grad_decoupled_decode(self, x: mx.array) -> mx.array:
        hidden = self._residual_hidden(x) if int(self.adapter_rank) > 0 else x
        return mx.matmul(hidden, self._grad_decoupled_weight().T) + self.bias

    def _scale_tail_backward(self, tail: mx.array) -> mx.array:
        alpha = float(self.grad_alpha)
        # Forward value is exactly `tail` for every alpha. Backward into the shared
        # tail rows is scaled by alpha; (1 - alpha) is detached.
        if alpha == 1.0:
            return tail
        if alpha == 0.0:
            return mx.stop_gradient(tail)
        return alpha * tail + (1.0 - alpha) * mx.stop_gradient(tail)

    def _tied_partial_vocab_decode(self, x: mx.array) -> mx.array:
        assert self._tied is not None
        hidden = self._residual_hidden(x) if int(self.adapter_rank) > 0 else x
        k = int(self.untied_k)
        tail = self._scale_tail_backward(self._tied[0].weight[k:])
        prefix_logits = mx.matmul(hidden, self.untied_prefix.T)
        tail_logits = mx.matmul(hidden, tail.T)
        return mx.concatenate([prefix_logits, tail_logits], axis = -1)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.decode(x)
        return logits, mx.softmax(logits, axis = -1)[..., 256:257]

class Optimizer:
    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        self.config = config
        self.aux = aux

        self.opt = opt.AdamW(learning_rate = self.lr)
        self.compiled = None

    def lr(self, step: mx.array) -> mx.array:
        progress = mx.clip(
            (step.astype(mx.float32) + 1.0 - float(self.config['lr'][0]))
            / float(self.config['lr'][1] - self.config['lr'][0]),
            0.0, 1.0
        )
        return self.config['lr'][2] * (1.0 - 0.9 * progress)

    def apply(self, model: Model, grads: blocks.GradTree) -> None:
        if self.compiled is None:
            self.opt.update(model, grads)
            self.evaluate(model)
            self.compile_update()

        else:
            model.update(self.compiled(model.trainable_parameters(), grads))
            self.evaluate(model)

    def compile_update(self) -> None:
        def update(params, gradients):
            return self.opt.apply_gradients(gradients, params)

        self.compiled = mx.compile(update, inputs = [self.opt.state], outputs = [self.opt.state])

    def evaluate(self, model: Model) -> None: mx.eval(model.parameters(), self.opt.state)

class Model(nn.Module):
    def __init__(
        self,
        config: blocks.Config,
        merges: tokenizers.Merges | None = None,
        tie_weights: bool = False,
        tied_head_mode: str | None = None,
        *,
        ops_backend: str | BackendOps | None = None,
    ) -> None:
        super().__init__()

        validation.instance(tie_weights, bool, 'tie_weights')
        if 'tie_weights' in config:
            validation.instance(config['tie_weights'], bool, "config key 'tie_weights'")
            validation.require(
                not (tie_weights and not config['tie_weights']),
                'tie_weights=True conflicts with config[\'tie_weights\']=False'
            )

        self.tie_weights = bool(tie_weights or config.get('tie_weights', False))

        if tied_head_mode is not None:
            validation.instance(tied_head_mode, str, 'tied_head_mode')
            validation.require(
                tied_head_mode in TIED_HEAD_MODES,
                f'unknown tied_head_mode {tied_head_mode!r}, expected one of {TIED_HEAD_MODES}'
            )
        if 'tied_head_mode' in config:
            validation.instance(config['tied_head_mode'], str, "config key 'tied_head_mode'")
            validation.require(
                config['tied_head_mode'] in TIED_HEAD_MODES,
                f"unknown config key 'tied_head_mode' {config['tied_head_mode']!r}, expected one of {TIED_HEAD_MODES}"
            )
        if tied_head_mode is not None and 'tied_head_mode' in config:
            validation.require(
                tied_head_mode == config['tied_head_mode'],
                f"tied_head_mode={tied_head_mode!r} conflicts with config['tied_head_mode']={config['tied_head_mode']!r}"
            )

        explicit_mode = tied_head_mode if tied_head_mode is not None else config.get('tied_head_mode')
        if explicit_mode is not None:
            validation.require(self.tie_weights, 'tied_head_mode requires tie_weights=True')
        self.tied_head_mode: str | None = (
            str(explicit_mode) if explicit_mode is not None else ('plain' if self.tie_weights else None)
        )
        if 'tied_head_rank' in config:
            rank = config['tied_head_rank']
            validation.instance(rank, int, "config key 'tied_head_rank'")
            validation.require(not isinstance(rank, bool), "config key 'tied_head_rank' cannot be boolean")
            validation.positive(rank, "config key 'tied_head_rank'")
            validation.require(
                rank <= int(config['dim']),
                f"tied_head_rank ({rank}) must be <= dim ({config['dim']})"
            )

        if 'tied_head_init_scale' in config:
            init_scale = config['tied_head_init_scale']
            validation.require(not isinstance(init_scale, bool), "config key 'tied_head_init_scale' cannot be boolean")
            validation.finite(init_scale, "config key 'tied_head_init_scale'")
            validation.positive(
                init_scale,
                "config key 'tied_head_init_scale'",
                strict = (self.tied_head_mode == 'rmsnorm_scale'),
            )

        if 'tied_head_alpha' in config:
            alpha = config['tied_head_alpha']
            validation.require(not isinstance(alpha, bool), "config key 'tied_head_alpha' cannot be boolean")
            validation.finite(alpha, "config key 'tied_head_alpha'")
            validation.require(
                0.0 <= float(alpha) <= 1.0,
                f"tied_head_alpha ({alpha}) must be in [0, 1]"
            )
        if self.tied_head_mode == 'grad_decoupled':
            validation.require(
                'tied_head_alpha' in config,
                "tied_head_mode 'grad_decoupled' requires config key 'tied_head_alpha'"
            )

        if 'untied_vocab_prefix' in config:
            prefix_k = config['untied_vocab_prefix']
            validation.instance(prefix_k, int, "config key 'untied_vocab_prefix'")
            validation.require(not isinstance(prefix_k, bool), "config key 'untied_vocab_prefix' cannot be boolean")
            validation.positive(prefix_k, "config key 'untied_vocab_prefix'")
            validation.require(
                self.tied_head_mode == 'partial_vocab',
                "config key 'untied_vocab_prefix' requires tied_head_mode='partial_vocab'",
            )
        if self.tied_head_mode == 'partial_vocab':
            validation.require(
                'untied_vocab_prefix' in config,
                "tied_head_mode 'partial_vocab' requires config key 'untied_vocab_prefix'",
            )

        self.tokenizer = tokenizers.Tokenizer() if merges is None else tokenizers.BPE(merges)
        if (self.tie_weights and 'tie_weights' not in config) or (
            explicit_mode is not None and 'tied_head_mode' not in config
        ):
            resolved = dict(config)
            if self.tie_weights and 'tie_weights' not in resolved:
                resolved['tie_weights'] = True
            if explicit_mode is not None and 'tied_head_mode' not in resolved:
                resolved['tied_head_mode'] = str(explicit_mode)
            self.config = resolved
        else:
            self.config = config

        blocks.window_sizes(self.config)

        self.aux: blocks.Config = {'vocab': self.tokenizer.size}

        validation.key_exists(self.config['block'], blocks.BLOCKS)
        validation.key_exists(self.config['loss'], blocks.LOSSES)

        if 'block_stack' in self.config:
            raw_stack = self.config['block_stack']
            validation.instance(raw_stack, tuple, 'config key \'block_stack\'')
            validation.require(
                len(raw_stack) == self.config['layers'],
                f'block_stack length ({len(raw_stack)}) must match layers ({self.config["layers"]})'
            )
            for name in raw_stack: validation.key_exists(name, blocks.BLOCKS)
            stack = raw_stack
        else:
            stack = tuple(self.config['block'] for _ in range(self.config['layers']))

        self.encoder = Encoder(self.config, self.aux)
        self.decoder = Decoder(
            self.config,
            self.aux,
            tied_embed = self.encoder.embed if self.tie_weights else None,
        )

        self.optimizer = Optimizer(self.config, self.aux)

        self.blocks: list[blocks.Block] = [blocks.BLOCKS[name](self.config, self.aux) for name in stack]
        self.ops_backend = ops_backend if ops_backend is not None else self.config.get('ops_backend')
        self.loss: blocks.Loss = blocks.LOSSES[self.config['loss']](self.config, self.aux)

        for block in self.blocks:
            validation.instance(block, blocks.Block, 'block')
            block.create_schema()

        validation.instance(self.loss, blocks.Loss, 'loss')

        mx.eval(self.parameters())

    # utility

    @property
    def ops_backend(self) -> str | BackendOps | None:
        return self._ops_backend

    @ops_backend.setter
    def ops_backend(self, backend: str | BackendOps | None) -> None:
        self._ops_backend = backend
        for block in self.blocks:
            if isinstance(block, SalienceKVSWABlock):
                block._ops_backend = backend

    def count(self) -> int:
        return sum(value.size for _, value in util.tree_flatten(self.trainable_parameters()))

    def param_breakdown(self) -> dict[str, int]:
        total = self.count()
        embed = int(self.encoder.embed.weight.size)
        head = sum(
            value.size for _, value in util.tree_flatten(self.decoder.trainable_parameters())
        )
        enc_dec = embed + head
        return {
            'total': total,
            'embed': embed,
            'head': head,
            'enc_dec': enc_dec,
            'trunk': total - enc_dec,
        }

    def evaluate(self) -> None:
        for block in self.blocks: block.evaluate()

    @property
    def batch_size(self) -> int: return blocks.window_sizes(self.config)[0]

    @property
    def seq_len(self) -> int: return blocks.window_sizes(self.config)[1]

    def reset(self, *, batch_size: int = 1) -> None:
        for block in self.blocks: block.reset_batch(batch_size)
        self.evaluate()

    def snapshot(self) -> list[blocks.Fields]:
        return [block.snapshot() for block in self.blocks]

    def restore(self, snapshot: list[blocks.Fields]):
        validation.iterable_length(snapshot, self.blocks, 'model snapshot')

        lane_counts = set()
        for block, fields in zip(self.blocks, snapshot):
            batch_size = block.validate_snapshot(fields)
            if block.batchfields: lane_counts.add(batch_size)
            block.validate_runtime(fields)
        validation.require(len(lane_counts) <= 1, 'model snapshot has inconsistent batch dimensions')
        for block, fields in zip(self.blocks, snapshot): block.restore(fields)

    # train and inference

    def sample(self, output: mx.array, key: mx.array | None = None) -> mx.array:
        probs = mx.softmax(output)
        entropy = -mx.sum(probs * mx.log(probs + 1e-8)) / mx.log(mx.array(float(self.aux['vocab'])))

        temp = mx.maximum(0.1, self.config['temp'] * (1.0 - self.config['temp'] * entropy)).item()
        return mx.random.categorical(output / temp, key = key)

    def step(
        self, byte: mx.array, probes: list[mx.array] = [], frozen: bool = False, *,
        extra: dict | None = None,
    ) -> tuple[blocks.FwdOutput, tuple[mx.array, mx.array]]:
        validation.require(all(block.batch_size == 1 for block in self.blocks), 'reset to one lane before a scalar step')
        x = enc = self.encoder(byte)
        states, auxiliary = [], []

        if not probes: probes = [block.probe() for block in self.blocks]
        for i, block in enumerate(self.blocks):
            fields = {'enc': enc, 'x': x}
            if extra: fields.update(extra)
            if frozen and isinstance(block, SalienceKVSWABlock) and block.fixed_backend is not None:
                x, state, aux = block.commit_frozen_step(fields, probes[i])
            else:
                x, state, aux = block(fields, probes[i])
                block.validate_output(x, enc, state)
                if frozen: block.commit(state, {})

            states.append(state)
            auxiliary.append(aux)

        if self.ops_backend is None:
            return (x, states, auxiliary), self.decoder(x)

        from tmt.ops.registry import dispatch_batched_lm_head

        hidden, weight, bias = self.decoder.lm_head_inputs(x)
        logits = dispatch_batched_lm_head(self.ops_backend, hidden, weight, bias = bias)
        return (x, states, auxiliary), (logits, mx.softmax(logits, axis = -1)[..., 256:257])

    def forward_batched(self, token_ids: mx.array, *, ops_backend: str | BackendOps | None = None) -> mx.array:
        from tmt.ops.forward import forward_batched_logits_ops

        selected = ops_backend if ops_backend is not None else self.ops_backend
        return forward_batched_logits_ops(self, token_ids, ops_backend = selected)

    def merge_gradients(self, grads: blocks.GradTree, index: int, adjusted: blocks.GradTree, aux: blocks.Fields, templates) -> None:
        validation.arrays_match(dict(util.tree_flatten(adjusted)), templates, 'adjusted gradient')
        grads['blocks'][index] = adjusted

        if aux.get('encoder') is not None:
            validation.array_match(aux['encoder'], grads['encoder']['embed']['weight'], 'encoder gradient')
            grads['encoder']['embed']['weight'] += aux['encoder']

        ids, rows = aux.get('encoder_ids'), aux.get('encoder_rows')
        if ids is not None or rows is not None:
            weight = grads['encoder']['embed']['weight']
            validation.array(ids)
            validation.array(rows)
            validation.require(ids.ndim == 1 and ids.dtype == mx.int32, 'sparse encoder gradient ids should be a 1D int32 array')
            validation.array_shape(rows, (ids.shape[0], weight.shape[1]), weight.dtype, 'sparse encoder gradient rows')
            grads['encoder']['embed']['weight'] = weight.at[ids].add(rows)

    def train_step(
        self, inputs: ModelInputs, metrics: dict[str, float] | None = None, *,
        extra: dict | None = None, gate: mx.array | None = None,
    ) -> tuple[mx.array, ...]:
        current, target, _ = inputs

        byte = mx.array(current)
        params = self.trainable_parameters()
        # Keep this off the parameter dict. Module.__setattr__ would treat an array as a weight.
        object.__setattr__(self, 'kg_gate_grad', None)

        def loss_from(stepped):
            (x, states, auxiliary), (output, stop) = stepped
            terms = {}
            tgt = mx.array(target)

            loss = self.loss.loss({
                'x': x, 'output': output,
                'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
            }, terms)

            return loss, (states, auxiliary, output, stop, terms)

        probes = [block.probe() for block in self.blocks]

        if extra is None and gate is None:
            def fwd(params, probes: list[mx.array]):
                self.update(params)
                return loss_from(self.step(byte, probes))

            (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads) = (
                mx.value_and_grad(fwd, argnums = (0, 1))(params, probes)
            )
        elif gate is None:
            def fwd(params, probes: list[mx.array]):
                self.update(params)
                return loss_from(self.step(byte, probes, extra = extra))

            (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads) = (
                mx.value_and_grad(fwd, argnums = (0, 1))(params, probes)
            )
        else:
            def fwd(params, probes: list[mx.array], gate_tensor: mx.array):
                self.update(params)
                payload = {} if extra is None else dict(extra)
                payload['kg_gate'] = gate_tensor
                return loss_from(self.step(byte, probes, extra = payload))

            (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads, gate_grad) = (
                mx.value_and_grad(fwd, argnums = (0, 1, 2))(params, probes, gate)
            )
            object.__setattr__(self, 'kg_gate_grad', gate_grad)

        self.update(params)

        for i, block in enumerate(self.blocks):
            grad = grads['blocks'][i]
            templates = dict(util.tree_flatten(grad))

            adjusted, traces, aux = block.grads((byte, states[i], auxiliary[i]), grad, probegrads[i])
            self.merge_gradients(grads, i, adjusted, aux, templates)
            block.commit(states[i], traces)

        self.evaluate()

        mx.eval(loss, *terms.values())
        if metrics is not None: metrics.update({name: float(value.item()) for name, value in terms.items()})

        self.optimizer.apply(self, grads)
        return loss, (output, stop)

    def train_window(
        self, current: Sequence[Sequence[int]], target: Sequence[Sequence[int]],
        metrics: WindowMetrics | None = None, *, reset: Sequence[bool] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """Train on B lanes with up to seq_len tokens each, right-padding short lanes.

        Return a mean over real tokens and arrays shaped (B, T, vocab) and (B, T, 1),
        where T is the longest lane in this window. A true reset starts a fresh lane.
        """
        batch_size, seq_len = blocks.window_sizes(self.config)
        validation.require(len(current) == len(target) == batch_size, 'window must have batch_size lanes')
        lengths = [len(lane) for lane in current]
        width = max(lengths)
        validation.require(0 < width <= seq_len, 'window length must be between 1 and seq_len')
        validation.require(lengths == [len(lane) for lane in target], 'window input and target lengths differ')
        vocab = self.aux['vocab']
        validation.require(all(type(token) is int and 0 <= token < vocab
                               for batch in (current, target) for lane in batch for token in lane),
                           'window token outside vocabulary')
        if reset is None: reset = (False,) * batch_size
        validation.require(len(reset) == batch_size and all(type(flag) is bool for flag in reset),
                           'window reset must have one boolean per lane')

        if batch_size == seq_len == 1:
            if reset[0] or any(block.batch_size > 1 for block in self.blocks): self.reset()
            end = target[0][0] == 256
            loss, (output, stop) = self.train_step(
                (current[0][0], target[0][0], end), None if metrics is None else metrics.components
            )
            if metrics is not None: metrics.nll_sum = 0.0 if end else metrics.components.get(self.loss.nll, 0.0)
            return loss, (output[None, None], stop[None, None])

        validation.require(all(block.supports_windows for block in self.blocks), 'block does not support batched windows')
        validation.require(type(self.loss).token_losses is not blocks.Loss.token_losses, 'loss does not support batched windows')
        for block in self.blocks:
            if block.batch_size != batch_size: block.reset_batch(batch_size)

        def padded(tokens: Sequence[Sequence[int]]) -> mx.array:
            return mx.array([list(lane) + [0] * (width - len(lane)) for lane in tokens])

        source, dest = padded(current), padded(target)
        encoded = self.encoder(source)
        target_emb = mx.stop_gradient(self.encoder(dest))
        counts = mx.array(lengths)
        window = blocks.Window(current, reset, ~mx.array(reset)[:, None], counts, mx.arange(width) < counts[:, None])
        count = sum(lengths)
        params = self.trainable_parameters()

        def fwd(params, probes, enc):
            self.update(params)
            x = enc
            states, auxiliary = [], []
            for block, probe in zip(self.blocks, probes):
                x, state, aux = block.forward_window({'enc': enc, 'x': x}, probe, window)
                block.validate_output(x, enc, state)
                states.append(state)
                auxiliary.append(aux)

            output, stop = self.decoder(x)
            terms = {}
            losses = self.loss.token_losses({
                'x': x, 'output': output,
                'target': dest, 'target_emb': target_emb
            }, terms)
            loss = mx.sum(mx.where(window.valid, losses, 0.0)) / count
            return loss, (states, auxiliary, output, stop, terms)

        probes = [block.probe() for block in self.blocks]
        try:
            (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads, encgrad) = mx.value_and_grad(
                fwd, argnums = (0, 1, 2)
            )(params, probes, encoded)
        finally:
            self.update(params)

        # Reduce repeated embedding lookups before the scatter. The default
        # gather VJP would use unordered floating-point atomics on CUDA.
        token_ids = [token for lane in current for token in lane]
        positions = mx.array([lane * width + pos for lane, length in enumerate(lengths) for pos in range(length)])
        ids, rows = blocks.sum_sparse_rows(token_ids, encgrad.flatten(0, 1)[positions])
        weight = grads['encoder']['embed']['weight']
        grads['encoder']['embed']['weight'] = weight.at[ids].add(rows)

        for index, block in enumerate(self.blocks):
            grad = grads['blocks'][index]
            templates = dict(util.tree_flatten(grad))
            adjusted, traces, aux = block.window_grads((source, states[index], auxiliary[index]), grad, probegrads[index], window)
            self.merge_gradients(grads, index, adjusted, aux, templates)
            block.commit(states[index], traces)

        summaries = None
        if metrics is not None:
            summaries = [mx.sum(mx.where(window.valid, term, 0.0)) / count for term in terms.values()]
            nll = terms.get(self.loss.nll)
            nll_sum = mx.sum(mx.where(window.valid & (dest != 256), nll, 0.0)) if nll is not None else mx.array(0.0)
            summaries = mx.stack([*summaries, nll_sum])
        mx.async_eval(loss, output, stop, [] if summaries is None else [summaries])
        self.optimizer.apply(self, grads)
        if metrics is not None:
            values = summaries.tolist()
            metrics.components.update(zip(terms, values[:-1]))
            metrics.nll_sum = values[-1]
        return loss, (output, stop)

    def __call__(self, inputs: ModelInputs, frozen: bool) -> tuple[mx.array, ...]:
        if frozen:
            _, (output, stop) = self.step(mx.array(inputs[0]), frozen = True)
            self.evaluate()
        else: _, (output, stop) = self.train_step(inputs)

        return self.sample(output).item(), stop.item()
