"""Frozen Titans Wake and slow-only Sleep on explicit, independent sequences."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from tmt.model.blocks import TitansBlock
from tmt.model.model import Model
from tmt.runtime import episodic
from tmt.util.validation import require


@dataclass(frozen = True)
class ReplayBatch:
    query: mx.array
    targets: mx.array  # Integer labels (CE) or frozen logits (teacher / anchor KL).


def _tokens(model: Model, tokens: mx.array) -> None:
    require(tokens.ndim == 2 and min(tokens.shape) > 0, 'expected a nonempty batch of token sequences')
    require(tokens.dtype == mx.int32, 'expected int32 token sequences')
    require(mx.all((tokens >= 0) & (tokens < model.aux['vocab'])).item(), 'token outside vocabulary')


def _finite(values, message: str) -> None:
    checks = [mx.all(mx.isfinite(value)) for value in values]
    require(mx.all(mx.stack(checks)).item(), message)


def wake(model: Model, context: mx.array, query: mx.array) -> dict[str, mx.array]:
    """Return frozen Wake predictions and an intervention zeroing only incoming M."""
    require(model.config['block'] == 'titans', 'Wake requires a Titans model')
    _tokens(model, context)
    _tokens(model, query)
    require(context.shape[0] == query.shape[0], 'Wake context and query batch sizes differ')
    _, state = episodic.rollout(model, context, episodic.initial_state(model, context.shape[0]))
    scores = episodic.query_arms(model, query, state)
    _finite(scores.values(), 'non-finite Wake logits')
    return {name: mx.stop_gradient(logits) for name, logits in scores.items()}


def wake_live(model: Model, context: mx.array, query: mx.array, context_rows: mx.array) -> mx.array:
    """Score queries from shared, immutable context states, one state per context row."""
    require(model.config['block'] == 'titans', 'Wake requires a Titans model')
    _tokens(model, context)
    _tokens(model, query)
    require(
        context_rows.shape == (query.shape[0],) and context_rows.dtype == mx.int32
        and mx.all((context_rows >= 0) & (context_rows < context.shape[0])).item(),
        'expected a valid context row per Wake query',
    )
    _, state = episodic.rollout(model, context, episodic.initial_state(model, context.shape[0]))
    episodic.validate_state(model, state)
    incoming = tree_map(lambda field: field[context_rows], state)
    outputs, after = episodic.rollout(model, query, incoming)
    episodic.validate_state(model, after)
    logits = model.decoder.decode(outputs[:, -1])
    _finite((logits,), 'non-finite Wake logits')
    return mx.stop_gradient(logits)


def _slow_logits(model: Model, query: mx.array) -> mx.array:
    outputs, _ = episodic.rollout(
        model, query, episodic.initial_state(model, query.shape[0]), fast = False,
    )
    return model.decoder.decode(outputs[:, -1])


def morning(model: Model, query: mx.array) -> mx.array:
    """Score without support, starting from fresh working state with M disabled."""
    require(model.config['block'] == 'titans', 'morning recall requires a Titans model')
    _tokens(model, query)
    logits = _slow_logits(model, query)
    _finite((logits,), 'non-finite morning logits')
    return mx.stop_gradient(logits)


def _kl(student: mx.array, frozen: mx.array) -> mx.array:
    teacher = mx.stop_gradient(frozen.astype(mx.float32))
    log_teacher = teacher - mx.logsumexp(teacher, axis = -1, keepdims = True)
    student = student.astype(mx.float32)
    log_student = student - mx.logsumexp(student, axis = -1, keepdims = True)
    return mx.sum(mx.exp(log_teacher) * (log_teacher - log_student))


def _update_slow(model: Model, params, grads, token_ids: mx.array | None) -> None:
    optimizer = model.optimizer
    opt = optimizer.opt
    opt.init(params)
    optimizer.compiled = None
    if token_ids is None:
        # AdamW can move weights with zero gradient. Exclude the bypassed
        # Titans parameters entirely so that Sleep preserves the Wake rule.
        grads['blocks'] = [
            {} if isinstance(block, TitansBlock) else grad
            for block, grad in zip(model.blocks, grads['blocks'], strict = True)
        ]
        model.update(opt.apply_gradients(grads, params))
        return

    # Apply AdamW to the encoder, then keep only selected parameter and moment rows.
    gradient = grads['encoder']['embed']['weight']
    active = mx.zeros(gradient.shape[0], dtype = mx.int32).at[token_ids].add(1)[:, None] != 0
    masked = mx.where(active, gradient, 0)
    encoder_gradient = {'encoder': {'embed': {'weight': masked}}}
    state = opt.state['encoder']['embed']['weight']
    moments = state.copy()
    updated = opt.apply_gradients(encoder_gradient, params)['encoder']['embed']['weight']
    weight = params['encoder']['embed']['weight']
    model.encoder.embed.weight = mx.where(active, updated, weight)
    for name, original in moments.items():
        state[name] = mx.where(active, state[name], original)


def sleep_step(model: Model, *replay: ReplayBatch, trainable_tokens: tuple[int, ...] | None = None) -> float:
    """Take one slow-only update on fixed replay, with equal weight per example.

    Hold replay fixed across a resume. The model checkpoint stores slow weights
    and optimizer step/moments. A failed update restores both. Restricting
    updates to token rows preserves predictions for queries without those IDs.
    """
    require(model.config['block'] == 'titans', 'Sleep requires a Titans model')
    require(len(replay) > 0, 'Sleep requires replay')
    token_ids = None
    if trainable_tokens is not None:
        require(
            trainable_tokens
            and all(type(token) is int and 0 <= token < model.aux['vocab'] for token in trainable_tokens)
            and len(set(trainable_tokens)) == len(trainable_tokens),
            'trainable tokens must be unique vocabulary IDs',
        )
        token_ids = mx.array(trainable_tokens)
    for batch in replay:
        _tokens(model, batch.query)
        count, vocab = batch.query.shape[0], model.aux['vocab']
        if batch.targets.ndim == 1:
            require(batch.targets.shape == (count,) and batch.targets.dtype == mx.int32, 'invalid replay labels')
            require(mx.all((batch.targets >= 0) & (batch.targets < vocab)).item(), 'replay label outside vocabulary')
        else:
            require(
                batch.targets.shape == (count, vocab) and mx.issubdtype(batch.targets.dtype, mx.floating),
                'invalid replay logits',
            )
            _finite((batch.targets,), 'non-finite replay logits')

    params = model.trainable_parameters()
    count = sum(batch.query.shape[0] for batch in replay)

    def objective(parameters):
        model.update(parameters)
        total = mx.array(0.0)
        for batch in replay:
            logits = _slow_logits(model, batch.query)
            if batch.targets.ndim == 1:
                total = total + nn.losses.cross_entropy(logits, batch.targets, reduction = 'sum')
            else:
                total = total + _kl(logits, batch.targets)
        return total / count

    try:
        loss, grads = mx.value_and_grad(objective)(params)
    finally:
        model.update(params)
    _finite((loss, *(value for _, value in tree_flatten(grads))), 'non-finite Sleep loss or gradient')

    optimizer = model.optimizer
    saved_optimizer = tree_map(lambda value: value, optimizer.opt.state)
    try:
        _update_slow(model, params, grads, token_ids)
        state = (model.trainable_parameters(), optimizer.opt.state)
        _finite((value for _, value in tree_flatten(state)), 'non-finite Sleep parameters or optimizer state')
    except BaseException:
        model.update(params)
        optimizer.opt.state = saved_optimizer
        optimizer.compiled = None
        raise
    return loss.item()
