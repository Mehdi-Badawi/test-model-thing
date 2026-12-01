from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers
from tmt.runtime.consolidation import Consolidation, ConsolidationConfig
import tmt.util.validation as validation

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math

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
    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        super().__init__()
        self.decode = nn.Linear(config['dim'], aux['vocab'])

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
    def __init__(self, config: blocks.Config, merges: tokenizers.Merges | None = None) -> None:
        super().__init__()

        self.tokenizer = tokenizers.Tokenizer() if merges is None else tokenizers.BPE(merges)
        self.config = config
        blocks.window_sizes(config)

        self.aux: blocks.Config = {'vocab': self.tokenizer.size}

        validation.key_exists(config['block'], blocks.BLOCKS)
        validation.key_exists(config['loss'], blocks.LOSSES)

        self.encoder = Encoder(config, self.aux)
        self.decoder = Decoder(config, self.aux)

        self.optimizer = Optimizer(config, self.aux)

        self.blocks: list[blocks.Block] = [blocks.BLOCKS[config['block']](config, self.aux) for _ in range(config['layers'])]
        self.loss: blocks.Loss = blocks.LOSSES[config['loss']](config, self.aux)

        for block in self.blocks:
            validation.instance(block, blocks.Block, 'block')
            block.create_schema()

        validation.instance(self.loss, blocks.Loss, 'loss')

        memory = ConsolidationConfig.from_model_config(config)
        self._consolidation = None if memory is None else Consolidation(memory, self.aux['vocab'], config['dim'])
        mx.eval(self.parameters())

    @property
    def consolidation(self) -> Consolidation | None: return self._consolidation

    # utility

    def count(self) -> int:
        return sum(value.size for _, value in util.tree_flatten(self.trainable_parameters()))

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
        self, byte: mx.array, probes: list[mx.array] = [], frozen: bool = False, *, fast: bool = True
    ) -> tuple[blocks.FwdOutput, tuple[mx.array, mx.array]]:
        validation.require(all(block.batch_size == 1 for block in self.blocks), 'reset to one lane before a scalar step')
        x = enc = self.encoder(byte)
        states, auxiliary = [], []

        if not probes: probes = [block.probe() for block in self.blocks]
        for i, block in enumerate(self.blocks):
            (x, state, aux) = block({'enc': enc, 'x': x}, probes[i])
            block.validate_output(x, enc, state)

            if frozen: block.commit(state, {})

            states.append(state)
            auxiliary.append(aux)

        logits, stop = self.decoder(x)
        if fast and self.consolidation is not None:
            logits = self.consolidation.predict(x, logits)
            stop = mx.softmax(logits)[256:257]
        return (x, states, auxiliary), (logits, stop)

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
        logit_loss: Callable[[mx.array], dict[str, mx.array]] | None = None,
        check_finite: bool = False,
    ) -> tuple[mx.array, ...]:
        current, target, _ = inputs

        byte = mx.array(current)
        params = self.trainable_parameters()

        def fwd(params, probes: list[mx.array]):
            self.update(params)
            (x, states, auxiliary), (output, stop) = self.step(byte, probes, fast = False)

            terms = {}
            tgt = mx.array(target)

            loss = self.loss.loss({
                'x': x, 'output': output,
                'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
            }, terms)

            for block, aux in zip(self.blocks, auxiliary):
                regularizer = block.regularizer(aux)
                if regularizer is not None: loss = loss + regularizer

            if logit_loss is not None:
                extra = logit_loss(output)
                loss = loss + sum(extra.values())
                terms.update(extra)
            return loss, (states, auxiliary, output, stop, terms)

        (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads) = (
            mx.value_and_grad(fwd, argnums = (0, 1))(
                params, [block.probe() for block in self.blocks]
            )
        )

        self.update(params)
        if check_finite and not math.isfinite(loss.item()):
            raise RuntimeError('non-finite training loss')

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

    def _forward_window(self, enc: mx.array, probes: list[mx.array], window: blocks.Window):
        x = enc
        states, auxiliary = [], []
        for block, probe in zip(self.blocks, probes):
            x, state, aux = block.forward_window({'enc': enc, 'x': x}, probe, window)
            block.validate_output(x, enc, state)
            states.append(state)
            auxiliary.append(aux)
        return x, states, auxiliary

    def rollout_window(
        self, current: Sequence[Sequence[int]], *, reset: bool = False, fast: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Roll out independent, right-padded lanes and return (features, logits).

        Frozen rollout commits recurrent state without advancing training traces.
        By default it continues the current lanes, resetting if the batch size changes.
        """
        batch, width = len(current), max(map(len, current), default = 0)
        validation.require(width > 0, 'inference window must contain at least one token')
        validation.require(all(type(token) is int and 0 <= token < self.aux['vocab']
                               for lane in current for token in lane), 'inference window token outside vocabulary')
        validation.require(all(block.supports_windows for block in self.blocks), 'block does not support batched windows')
        if reset or any(block.batch_size != batch for block in self.blocks): self.reset(batch_size = batch)
        tokens = mx.array([list(lane) + [0] * (width - len(lane)) for lane in current])
        lengths = mx.array([len(lane) for lane in current])
        window = blocks.Window(current, (False,) * batch, mx.ones((batch, 1), dtype = mx.bool_),
                               lengths, mx.arange(width) < lengths[:, None])
        x, states, _ = self._forward_window(self.encoder(tokens), [block.probe() for block in self.blocks], window)
        logits, _ = self.decoder(x)
        if fast and self.consolidation is not None: logits = self.consolidation.predict(x, logits)
        for block, state in zip(self.blocks, states): block.commit(state, {})
        mx.eval(x, logits)
        self.evaluate()
        return x, logits

    def train_window(
        self, current: Sequence[Sequence[int]], target: Sequence[Sequence[int]],
        metrics: WindowMetrics | None = None, *, reset: Sequence[bool] | None = None,
        logit_loss: Callable[[mx.array], dict[str, mx.array]] | None = None,
        check_finite: bool = False,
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
                (current[0][0], target[0][0], end), None if metrics is None else metrics.components,
                logit_loss = None if logit_loss is None else lambda output: {
                    name: term.reshape(()) for name, term in logit_loss(output[None, None]).items()
                }, check_finite = check_finite,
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
            x, states, auxiliary = self._forward_window(enc, probes, window)
            output, stop = self.decoder(x)
            terms = {}
            losses = self.loss.token_losses({
                'x': x, 'output': output,
                'target': dest, 'target_emb': target_emb
            }, terms)
            for block, aux in zip(self.blocks, auxiliary):
                regularizer = block.regularizer(aux)
                if regularizer is not None: losses = losses + regularizer
            if logit_loss is not None:
                extra = logit_loss(output)
                for term in extra.values():
                    validation.require(term.shape == dest.shape, 'window logit loss must have shape (B, T)')
                losses = losses + sum(extra.values())
                terms.update(extra)
            loss = mx.sum(mx.where(window.valid, losses, 0.0)) / count
            return loss, (states, auxiliary, output, stop, terms)

        probes = [block.probe() for block in self.blocks]
        try:
            (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads, encgrad) = mx.value_and_grad(
                fwd, argnums = (0, 1, 2)
            )(params, probes, encoded)
        finally:
            self.update(params)

        if check_finite and not math.isfinite(loss.item()):
            raise RuntimeError('non-finite training loss')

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
