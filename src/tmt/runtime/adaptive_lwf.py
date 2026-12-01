"""Conflict-aware distillation on the current next-token stream."""

from bisect import bisect_left, bisect_right

import mlx.core as mx

from tmt.runtime import lwf_sleep_benchmark as replay
from tmt.runtime.regularization import kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import learn
from tmt.util.validation import require


RULES = ('overlap', 'kl-balance', 'cosine', 'projection', 'target-ratio', 'gradient-budget', 'rank-projection')


def conflict_kl(logits: mx.array, teacher: mx.array, target: int, rule: str, *,
                agreement_rank: float = 0.0) -> mx.array:
    """Return one detached mask or a projected logit-gradient surrogate."""
    student = log_probs(logits)
    teacher = log_probs(teacher)
    forward = kl_divergence(student, teacher)
    p, q = mx.exp(student), mx.exp(teacher)
    kl_grad = p - q
    if rule == 'overlap':
        weight = 1.0 - 0.5 * mx.sum(mx.abs(kl_grad))
    elif rule == 'kl-balance':
        reverse = kl_divergence(teacher, student)
        total = forward + reverse
        # Equal positive divergences retain the original unit weight.
        weight = 2.0 * mx.maximum(reverse, 0.0) / mx.where(total > 0, total, 1.0)
    else:
        require(0 <= target < logits.shape[-1], 'target outside logit row')
        ce_grad = p.at[target].add(-1.0)
        if rule == 'target-ratio':
            opposing = mx.maximum(kl_grad[target], 0.0)
            magnitude = -ce_grad[target]
            total = magnitude + opposing
            weight = mx.where(total > 0, magnitude / mx.where(total > 0, total, 1.0), 1.0)
        else:
            dot = mx.sum(ce_grad * kl_grad)
            if rule in ('projection', 'rank-projection'):
                norm = mx.sum(mx.square(ce_grad))
                coeff = -mx.minimum(dot, 0.0) / mx.where(norm > 0, norm, 1.0)
                if rule == 'rank-projection':
                    coeff = coeff * (1.0 - agreement_rank)
                correction = mx.stop_gradient(coeff) * -student[target]
                return forward + (correction - mx.stop_gradient(correction))
            if rule == 'gradient-budget':
                norm = mx.sum(mx.square(ce_grad))
                total = norm - mx.minimum(dot, 0.0)
                # The squared ratio bounds opposing pressure to 1/4 of CE along g.
                weight = mx.where(total > 0, mx.square(norm / mx.where(total > 0, total, 1.0)), 1.0)
            else:
                require(rule == 'cosine', 'unknown adaptive rule')
                norm = mx.sqrt(mx.sum(mx.square(ce_grad)) * mx.sum(mx.square(kl_grad)))
                weight = 1.0 + mx.minimum(dot, 0.0) / mx.where(norm > 0, norm, 1.0)
    return mx.stop_gradient(mx.clip(weight, 0.0, 1.0)) * forward


class Arm(replay.Arm):
    def __init__(self, base, seed: int, balance: replay.Balance, rule: str) -> None:
        require(rule in RULES, 'unknown adaptive rule')
        super().__init__(base, replay.ROLLING, seed, balance)
        self.rule = rule
        self.agreements: list[float] = []

    def train_night(self, origin, arrivals, night, *, retain):
        try:
            return super().train_night(origin, arrivals, night, retain = retain)
        finally:
            self.agreements.clear()

    def _learn_anchored(self, context, target, teachers) -> None:
        (teacher,) = teachers
        anchor = teacher.logits(context)
        rank = 0.0
        if self.rule == 'rank-projection':
            require(0 <= target < anchor.shape[-1], 'target outside logit row')
            agreement = log_probs(anchor)[target].item()
            left = bisect_left(self.agreements, agreement)
            right = bisect_right(self.agreements, agreement)
            self.agreements.insert(right, agreement)
            rank = (left + right + 1) / (2 * len(self.agreements))
        learn(self.model, context, target, logit_loss = lambda logits: {
            'anchor_kl': conflict_kl(logits, anchor, target, self.rule, agreement_rank = rank),
        })
