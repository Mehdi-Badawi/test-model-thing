"""Functional episode rollouts over the regular TMT0 and Titans transitions."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from tmt.model.blocks import Fields, TitansBlock, TMT0Block
from tmt.model.model import Model
from tmt.util.validation import require


@dataclass(frozen = True)
class EpisodeBatch:
    context: mx.array  # (batch, support and distractor tokens)
    query: mx.array  # (batch, wrapper and entity tokens)
    targets: mx.array  # (batch,), value token IDs


def initial_state(model: Model, batch_size: int) -> list[Fields]:
    return [
        {
            name: mx.broadcast_to(mx.zeros_like(getattr(block, name)), (batch_size, *getattr(block, name).shape))
            for name in block.statefields
        }
        for block in model.blocks
    ]


def rollout(
    model: Model, tokens: mx.array, state: list[Fields], *,
    detach: bool = False, ungated: bool = False, fast: bool = True,
    trace: list[list[Fields]] | None = None,
) -> tuple[mx.array, list[Fields]]:
    encoded = model.encoder(tokens)
    if trace is None and fast and tokens.shape[1] and model.config['block'] == 'titans':
        outputs = encoded
        next_state = []
        for block, fields in zip(model.blocks, state, strict = True):
            if isinstance(block, TitansBlock):
                outputs, fields = block.sequence(outputs, fields, detach = detach, ungated = ungated)
            else:
                # TMT0 reads the original embeddings alongside the Titans residual stream.
                working = fields['states']
                reads = []
                for index in range(tokens.shape[1]):
                    read, fields, _ = block.transition(outputs[:, index], working, encoded[:, index])
                    working = mx.stop_gradient(fields['states']) if detach else fields['states']
                    reads.append(read)
                outputs, fields = mx.stack(reads, axis = 1), {'states': working}
            next_state.append(fields)
        return outputs, next_state

    outputs = []
    for index in range(tokens.shape[1]):
        x = enc = encoded[:, index]
        next_state = []
        diagnostics = []
        for block, fields in zip(model.blocks, state, strict = True):
            if isinstance(block, TitansBlock):
                if fast:
                    x, fields, aux = block.transition(x, fields, ungated = ungated)
                    diagnostics.append(aux)
            elif isinstance(block, TMT0Block):
                x, fields, _ = block.transition(x, fields['states'], enc)
            else:
                raise ValueError('episode rollout requires Titans or TMT0 blocks')
            next_state.append(fields)
        state = tree_map(mx.stop_gradient, next_state) if detach else next_state
        outputs.append(x)
        if trace is not None:
            trace.append(diagnostics)
    return (mx.stack(outputs, axis = 1) if outputs else encoded), state


def episode_loss(
    model: Model, batch: EpisodeBatch, *, meta: bool,
) -> tuple[mx.array, list[Fields]]:
    tokens = mx.concatenate([batch.context, batch.query], axis = 1)
    # TMT0's standard eligibility traces differentiate its recurrent decay and
    # encoder through time. Full unrolling gives that gradient at fixed weights.
    detach = not meta and model.config['block'] == 'titans'
    outputs, state = rollout(model, tokens, initial_state(model, tokens.shape[0]), detach = detach)
    if meta:
        logits = model.decoder.decode(outputs[:, -1])
        targets = batch.targets
    else:
        logits = model.decoder.decode(outputs)
        targets = mx.concatenate([tokens[:, 1:], batch.targets[:, None]], axis = 1)
    return nn.losses.cross_entropy(logits, targets, reduction = 'mean'), state


def episode_value_and_grad(model: Model, batch: EpisodeBatch, *, meta: bool = True):
    """Differentiate a single outer objective with local, uncommitted fast state."""
    require(not meta or model.config['block'] == 'titans', 'meta training requires a Titans model')
    params = model.trainable_parameters()

    def loss(parameters):
        model.update(parameters)
        return episode_loss(model, batch, meta = meta)

    try:
        return mx.value_and_grad(loss)(params)
    finally:
        model.update(params)


def validate_state(model: Model, state: list[Fields]) -> None:
    for block, fields in zip(model.blocks, state, strict = True):
        if isinstance(block, TitansBlock):
            block.validate_runtime(fields)
        else:
            require(mx.all(mx.isfinite(fields['states'])).item(), 'non-finite recurrent episode state')


def train_episode_batch(
    model: Model, batch: EpisodeBatch, *, meta: bool = True, clip_norm: float | None = None,
    metrics: dict[str, float] | None = None,
) -> float:
    (loss, state), grads = episode_value_and_grad(model, batch, meta = meta)
    checks = [mx.all(mx.isfinite(grad)) for _, grad in tree_flatten(grads)]
    require(mx.all(mx.stack([mx.isfinite(loss), *checks])).item(), 'non-finite episode loss or gradient')
    validate_state(model, state)
    if clip_norm is not None or metrics is not None:
        if clip_norm is not None:
            require(0 < clip_norm < float('inf'), 'clip norm must be finite and positive')
        squared_norms = [mx.sum(mx.square(grad)) for _, grad in tree_flatten(grads)]
        norm = mx.sqrt(mx.sum(mx.stack(squared_norms))).item()
        require(norm < float('inf'), 'non-finite episode gradient norm')
        if metrics is not None:
            metrics['grad_norm'] = norm
        if clip_norm is not None and norm > clip_norm:
            grads = tree_map(lambda grad: grad * (clip_norm / norm), grads)
    model.optimizer.apply(model, grads)
    return loss.item()


def query_arms(
    model: Model, query: mx.array, state: list[Fields], *, ungated: bool = False, live_only: bool = False,
) -> Fields:
    """Score independent queries with frozen slow parameters and no target inputs."""
    validate_state(model, state)
    states = {'live': state}
    if model.config['block'] == 'titans' and not live_only:
        states['reset_M'] = reset_memory(state)

    logits = {}
    for arm, incoming in states.items():
        outputs, after = rollout(model, query, incoming, ungated = ungated)
        validate_state(model, after)
        logits[arm] = model.decoder.decode(outputs[:, -1])

    if 'reset_M' in logits:
        if model.config.get('titans_working_memory', False):
            outputs, after = rollout(model, query, initial_state(model, query.shape[0]), fast = False)
            validate_state(model, after)
            features = outputs[:, -1]
        else:
            # With every Titans block bypassed, only the final encoding is needed.
            features = model.encoder(query[:, -1])
        logits['slow_only'] = model.decoder.decode(features)
    return logits


def reset_memory(state: list[Fields]) -> list[Fields]:
    """Zero only incoming Titans M, preserving momentum and working state."""
    return [{**fields, 'M': mx.zeros_like(fields['M'])} if 'M' in fields else fields for fields in state]
