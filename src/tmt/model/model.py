from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers
import tmt.util.validation as validation

from typing import Any

type ModelInputs = tuple[int, int, bool]

TIED_HEAD_MODES: tuple[str, ...] = (
    'plain', 'rmsnorm_scale', 'lowrank_proj', 'grad_decoupled', 'partial_vocab',
)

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
        return logits, mx.softmax(logits)[256:257]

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

            def update(params, gradients):
                return self.opt.apply_gradients(gradients, params)

            self.compiled = mx.compile(update, inputs = [self.opt.state], outputs = [self.opt.state])

        else:
            model.update(self.compiled(model.trainable_parameters(), grads))
            self.evaluate(model)

    def evaluate(self, model: Model) -> None: mx.eval(model.parameters(), self.opt.state)

class Model(nn.Module):
    def __init__(
        self,
        config: blocks.Config,
        merges: tokenizers.Merges | None = None,
        tie_weights: bool = False,
        tied_head_mode: str | None = None,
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
        self.loss: blocks.Loss = blocks.LOSSES[self.config['loss']](self.config, self.aux)

        for block in self.blocks:
            validation.instance(block, blocks.Block, 'block')
            block.create_schema()

        validation.instance(self.loss, blocks.Loss, 'loss')

        mx.eval(self.parameters())

    # utility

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

    def reset(self) -> None:
        for block in self.blocks: block.reset()
        self.evaluate()

    def snapshot(self) -> list[blocks.Fields]:
        return [block.snapshot() for block in self.blocks]

    def restore(self, snapshot: list[blocks.Fields]):
        validation.iterable_length(snapshot, self.blocks, 'model snapshot')

        for block, fields in zip(self.blocks, snapshot):
            block.validate(block.fields(), fields)
            block.validate_runtime(fields)
        for block, fields in zip(self.blocks, snapshot): block.restore(fields)

    # train and inference

    def sample(self, output: mx.array, key: mx.array | None = None) -> mx.array:
        probs = mx.softmax(output)
        entropy = -mx.sum(probs * mx.log(probs + 1e-8)) / mx.log(mx.array(float(self.aux['vocab'])))

        temp = mx.maximum(0.1, self.config['temp'] * (1.0 - self.config['temp'] * entropy)).item()
        return mx.random.categorical(output / temp, key = key)

    def step(self, byte: mx.array, probes: list[mx.array] = [], frozen: bool = False) -> tuple[blocks.FwdOutput, tuple[mx.array, mx.array]]:
        x = enc = self.encoder(byte)
        states, auxiliary = [], []

        if not probes: probes = [block.probe() for block in self.blocks]
        for i, block in enumerate(self.blocks):
            (x, state, aux) = block({'enc': enc, 'x': x}, probes[i])
            block.validate_output(x, enc, state)

            if frozen: block.commit(state, {})

            states.append(state)
            auxiliary.append(aux)

        return (x, states, auxiliary), self.decoder(x)

    def train_step(self, inputs: ModelInputs, metrics: dict[str, float] | None = None) -> tuple[mx.array, ...]:
        current, target, _ = inputs

        byte = mx.array(current)
        params = self.trainable_parameters()

        def fwd(params, probes: list[mx.array]):
            self.update(params)
            (x, states, auxiliary), (output, stop) = self.step(byte, probes)

            terms = {}
            tgt = mx.array(target)

            loss = self.loss.loss({
                'x': x, 'output': output,
                'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
            }, terms)

            return loss, (states, auxiliary, output, stop, terms)

        (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads) = (
            mx.value_and_grad(fwd, argnums = (0, 1))(
                params, [block.probe() for block in self.blocks]
            )
        )

        self.update(params)

        for i, block in enumerate(self.blocks):
            grad = grads['blocks'][i]
            templates = dict(util.tree_flatten(grad))

            adjusted, traces, aux = block.grads((byte, states[i], auxiliary[i]), grad, probegrads[i])
            validation.arrays_match(dict(util.tree_flatten(adjusted)), templates, 'adjusted gradient')

            grads['blocks'][i] = adjusted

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

            block.commit(states[i], traces)

        self.evaluate()

        mx.eval(loss, *terms.values())
        if metrics is not None: metrics.update({name: float(value.item()) for name, value in terms.items()})

        self.optimizer.apply(self, grads)
        return loss, (output, stop)

    def __call__(self, inputs: ModelInputs, frozen: bool) -> tuple[mx.array, ...]:
        if frozen:
            _, (output, stop) = self.step(mx.array(inputs[0]), frozen = True)
            self.evaluate()
        else: _, (output, stop) = self.train_step(inputs)

        return self.sample(output).item(), stop.item()
