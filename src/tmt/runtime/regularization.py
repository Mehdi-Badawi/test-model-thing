"""Slow-weight anchors for continual learning."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.utils as util

import tmt.util.validation as validation

if TYPE_CHECKING:
    from tmt.model.blocks import GradTree
    from tmt.model.model import Model


type Example = tuple[tuple[int, ...], int]


class EWC:
    """Diagonal empirical Fisher and the weights at which it was estimated."""

    def __init__(self, reference: GradTree, fisher: GradTree, strength: float, *, decoupled: bool) -> None:
        validation.finite(strength, 'EWC strength')
        validation.positive(strength, 'EWC strength', strict = False)
        reference_flat = dict(util.tree_flatten(reference))
        fisher_flat = dict(util.tree_flatten(fisher))
        validation.arrays_match(fisher_flat, reference_flat, 'EWC Fisher and reference')
        validation.arrays_finite(reference_flat.values(), 'EWC reference')
        validation.arrays_finite(fisher_flat.values(), 'EWC Fisher')
        validation.require(all(mx.all(value >= 0).item() for value in fisher_flat.values()), 'EWC Fisher must be nonnegative')
        self._reference = util.tree_map(mx.array, reference)
        self._fisher = util.tree_map(mx.array, fisher)
        self.strength = strength
        self.decoupled = decoupled

    @classmethod
    def estimate(cls, model: Model, examples: Iterable[Example], strength: float, *, decoupled: bool) -> EWC:
        """Average squared per-example CE gradients with the training prefix detached."""
        reference = model.trainable_parameters()
        fisher = util.tree_map(mx.zeros_like, reference)
        snapshot = model.snapshot()
        count = 0

        def nll(params, current, target):
            model.update(params)
            _, (scores, _) = model.step(mx.array(current), fast = False)
            return mx.logsumexp(scores) - scores[target]

        value_and_grad = mx.value_and_grad(nll)
        try:
            for context, target in examples:
                model.replay_prefix(context[:-1])
                loss, grads = value_and_grad(reference, context[-1], target)
                model.update(reference)
                fisher = util.tree_map(lambda total, grad: total + mx.square(grad), fisher, grads)
                validation.arrays_finite([loss, *(v for _, v in util.tree_flatten(fisher))], 'EWC Fisher estimate')
                count += 1
        finally:
            model.update(reference)
            model.restore(snapshot)
        validation.require(count > 0, 'EWC estimation requires prior examples')
        return cls(reference, util.tree_map(lambda total: total / count, fisher), strength, decoupled = decoupled)

    @property
    def nbytes(self) -> int:
        return sum(value.nbytes for _, value in util.tree_flatten((self._reference, self._fisher)))

    def _validate(self, params: GradTree) -> None:
        validation.arrays_match(dict(util.tree_flatten(params)), dict(util.tree_flatten(self._reference)), 'EWC weights')

    def coupled_gradients(self, grads: GradTree, params: GradTree) -> GradTree:
        self._validate(params)
        return util.tree_map(
            lambda grad, param, ref, f: grad + self.strength * f * (param - ref),
            grads, params, self._reference, self._fisher,
        )

    def pull(self, params: GradTree, lr: mx.array) -> GradTree:
        """Apply the post-optimizer pull and cap each coordinate at the reference."""
        self._validate(params)
        validation.require(lr.ndim == 0, 'EWC learning rate must be scalar')
        validation.arrays_finite((lr,), 'EWC learning rate')
        validation.require(lr.item() >= 0, 'EWC learning rate must be nonnegative')
        scales = util.tree_map(lambda f: lr * self.strength * f, self._fisher)
        validation.arrays_finite((v for _, v in util.tree_flatten(scales)), 'EWC pull coefficients')

        def pull_coordinate(param, ref, scale):
            weight = mx.minimum(scale, 1.0)
            # Interpolation avoids overflow in the difference and lands exactly on a clipped reference.
            return (param * (1.0 - weight) + ref * weight).astype(param.dtype)

        updated = util.tree_map(
            pull_coordinate, params, self._reference, scales,
        )
        validation.arrays_finite((v for _, v in util.tree_flatten(updated)), 'EWC updated weights')
        return updated


def log_probs(logits: mx.array) -> mx.array:
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits)


def kl_divergence(student: mx.array, teacher: mx.array) -> mx.array:
    return mx.sum(mx.exp(teacher) * (teacher - student))


def mean_teacher_kl(student: mx.array, teachers: tuple[mx.array, ...]) -> mx.array:
    primary, *others = teachers
    loss = kl_divergence(student, primary)
    if not others:
        return loss
    return (loss + sum(kl_divergence(student, teacher) for teacher in others)) / len(teachers)


class FrozenTeacher:
    """Owns pre-adaptation weights and evaluates isolated contexts."""

    def __init__(self, model: Model) -> None:
        from tmt.model.model import Model
        from tmt.runtime.checkpoint import preserve_seed

        config = {key: value for key, value in model.config.items() if key != 'consolidation'}
        with preserve_seed():
            teacher = Model(config, model.tokenizer.mergelist())
        # Select only slow weights. Runtime fields can contain traces of prior tokens.
        source = dict(util.tree_flatten(model.parameters()))
        weights = [(key, mx.array(source[key])) for key, _ in util.tree_flatten(teacher.trainable_parameters())]
        validation.arrays_finite((value for _, value in weights), 'anchor weights')
        teacher.update(util.tree_unflatten(weights))
        teacher.freeze()
        self._model = teacher
        self.nbytes = sum(value.nbytes for _, value in weights)

    def logits(self, context: tuple[int, ...]) -> mx.array:
        logits = self._model.context_logits(context)
        validation.arrays_finite((logits,), 'anchor logits')
        return logits
