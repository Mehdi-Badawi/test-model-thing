"""Offline scoped-overlap comparison. Run as a module to emit one JSON object per seed."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.optimizers as opt
import mlx.utils as util

from tmt.model.model import Model
from tmt.runtime import checkpoint
from tmt.runtime.consolidation import EpisodicMemory, replay_schedule
from tmt.runtime.regularization import EWC, Example, FrozenTeacher, kl_divergence, log_probs
from tmt.util.validation import require


SEEDS = (11, 22, 33, 44, 55)
BUDGET = 64
STRENGTHS = (0, 1, 10, 100, 1000, 10000, 50000)
HEAD_TO_HEAD_STRENGTH = 50000
WRAPPER = ord('[')
EWC_ARMS = ('Coupled AdamW-EWC', 'Decoupled EWC', 'SGD-EWC')
REPLAY_ARMS = ('CE Replay (100%)', 'Sleep Uniform KL (100%)', 'FormatControl')
BUFFER_FREE_SLEEP = 'Buffer-Free LwF-Sleep'


def clauses(subjects: bytes) -> list[tuple[int, int]]:
    return [(key, ord('0') + i % 2) for i, key in enumerate(subjects)]


def stream(facts: list[tuple[int, int]], epochs: int, seed: int, scope: bytes = b'') -> list[Example]:
    return scoped_stream([(scope, key, answer) for key, answer in facts], epochs, seed)


def scoped_stream(facts: list[tuple[bytes, int, int]], epochs: int, seed: int) -> list[Example]:
    rng = random.Random(seed)
    examples = []
    for epoch in range(epochs):
        delimiter = b':='[epoch % 2]
        batch = []
        for scope, key, answer in facts:
            prompt = (*scope, delimiter, key)
            batch.extend([(prompt, answer), ((*prompt, answer), ord('.'))])
        rng.shuffle(batch)
        examples.extend(batch)
    require(all(WRAPPER not in (*context, target) for context, target in examples), 'training contains the held-out wrapper')
    return examples


def fact_margins(model: Model, key: int, answer: int, scope: bytes) -> tuple[float, ...]:
    margins = []
    for delimiter in b':=':
        scores = model.context_logits((WRAPPER, *scope, delimiter, key))
        margins.append(scores[answer].item() - scores[ord('0') + ord('1') - answer].item())
    return tuple(margins)


def fact_accuracy(model: Model, facts: list[tuple[int, int]], scope: bytes = b'') -> float:
    return sum(margin > 0 for key, answer in facts for margin in fact_margins(model, key, answer, scope)) / (2 * len(facts))


def format_probability(model: Model, facts: list[tuple[int, int]], scope: bytes = b'') -> float:
    return sum(
        mx.softmax(model.context_logits((*scope, ord(':'), key, answer)))[ord('.')].item() for key, answer in facts
    ) / len(facts)


def learn(model: Model, context: tuple[int, ...], target: int, **options) -> None:
    model.replay_prefix(context[:-1])
    model.train_step((context[-1], target, target == 256), **options)


def remember(model: Model, examples: Iterable[Example], *, reservoir: EpisodicMemory | None = None) -> None:
    for context, target in examples:
        model.consolidation.wake_step(model, (context[-1], target, target == 256), context[:-1], reservoir = reservoir)


def copy_slow_model(base: Model, config: dict, *, sgd: bool = False) -> Model:
    with checkpoint.preserve_seed():
        model = Model(config)
    model.update(util.tree_map(mx.array, base.trainable_parameters()))
    if sgd:
        model.optimizer.opt = opt.SGD(learning_rate = model.optimizer.lr)
        model.optimizer.opt.state['step'] = mx.array(base.optimizer.opt.step)
    else:
        model.optimizer.opt.state = util.tree_map(mx.array, base.optimizer.opt.state)
    mx.eval(model.parameters(), model.optimizer.opt.state)
    return model


@dataclass(frozen = True)
class Result:
    arm: str
    strength: int | None
    prior_recall: float
    new_recall: float
    format_confidence: float
    prior_buffer_bytes: int
    anchor_bytes: int
    slow_updates: int
    wall_seconds: float


def run_arm(
    base: Model, arm: str, strength: int | None, seed: int,
    prior: list[tuple[int, int]], novel: list[tuple[int, int]],
) -> Result:
    config = dict(base.config)
    if arm in (*REPLAY_ARMS, BUFFER_FREE_SLEEP):
        config['consolidation'] = {
            'capacity': BUDGET, 'context_length': 4, 'sleep_steps': BUDGET, 'seed': seed,
            'fast_lr': 4.0, 'teacher_weight': 0.5, 'anchor_weight': 1.0 if arm == BUFFER_FREE_SLEEP else 0.25,
        }
    model = copy_slow_model(base, config, sgd = arm == 'SGD-EWC')
    initial_step = base.optimizer.opt.step

    arrivals = stream(novel, 4, seed, b'B')
    require(len(arrivals) == BUDGET, 'unexpected wake stream length')
    started = time.perf_counter()
    memory = model.consolidation
    prior_bytes = anchor_bytes = 0
    if arm in REPLAY_ARMS:
        remember(model, stream(prior, 4, seed, b'A'))
        # Count the entire prior payload at the boundary, before reservoir eviction.
        prior_bytes = sum(
            value.nbytes for name, value in memory.checkpoint_tensors().items()
            if name in ('tokens', 'arrival', 'teacher')
        )
        memory.clear_fast()
        control = memory.format_control() if arm == 'FormatControl' else None
        remember(model, arrivals)
        if arm == 'CE Replay (100%)':
            for episode in replay_schedule(memory.memory.episodes, BUDGET, seed):
                learn(model, episode.context, episode.target)
        else:
            require(memory.sleep(model, control = control).steps == BUDGET, 'unexpected replay budget')
    elif arm == BUFFER_FREE_SLEEP:
        anchor = memory.begin_buffer_free_wake(model)
        anchor_bytes = anchor.nbytes
        remember(model, arrivals)
        require(memory.memory.seen == len(arrivals), 'buffer-free wake stored extra episodes')
        require(memory.sleep(model, anchor = anchor).steps == BUDGET, 'unexpected sleep budget')
    else:
        require(memory is None, 'buffer-free online arm has an episode buffer')
        if arm in EWC_ARMS:
            ewc = EWC.estimate(model, stream(prior, 4, seed, b'A'), strength, decoupled = arm == 'Decoupled EWC')
            anchor_bytes = ewc.nbytes
            for context, target in arrivals:
                learn(model, context, target, ewc = ewc)
        elif arm == 'LwF':
            teacher = FrozenTeacher(model)
            anchor_bytes = teacher.nbytes
            for context, target in arrivals:
                anchor = log_probs(teacher.logits(context))
                learn(model, context, target, logit_loss = lambda logits: {'anchor_kl': kl_divergence(log_probs(logits), anchor)})
        else:
            require(arm == 'Online', 'unknown comparison arm')
            for context, target in arrivals:
                learn(model, context, target)

    updates = model.optimizer.opt.step.item() - initial_step.item()
    require(updates == BUDGET, f'{arm} took {updates} slow updates, expected {BUDGET}')
    elapsed = time.perf_counter() - started
    return Result(
        arm, strength, fact_accuracy(model, prior, b'A'), fact_accuracy(model, novel, b'B'),
        (format_probability(model, prior, b'A') + format_probability(model, novel, b'B')) / 2,
        prior_bytes, anchor_bytes, updates, elapsed,
    )


def scoped_pair() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    prior, novel = clauses(b'abcdefgh'), clauses(b'ijklmnop')
    novel[:4] = [(key, ord('0') + ord('1') - answer) for key, answer in prior[:4]]
    return prior, novel


def pretrain(prior: list[tuple[int, int]], seed: int) -> Model:
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        base = Model({**checkpoint.DEFAULT_CONFIG, 'dim': 12, 'layers': 1, 'spread': 8,
                      'loss': 'ceonly', 'lr': (1000, 2000, 0.02)})
    for context, target in stream(prior, 10, seed, b'A'):
        learn(base, context, target)
    return base


def compare(seed: int) -> dict:
    prior, novel = scoped_pair()
    base = pretrain(prior, seed)
    results = [
        run_arm(base, arm, None, seed, prior, novel)
        for arm in ('Online', *REPLAY_ARMS, 'LwF', BUFFER_FREE_SLEEP)
    ]
    results.extend(run_arm(base, arm, strength, seed, prior, novel) for arm in EWC_ARMS for strength in STRENGTHS)
    return {'seed': seed, 'initial_prior_recall': fact_accuracy(base, prior, b'A'),
            'head_to_head_strength': HEAD_TO_HEAD_STRENGTH, 'results': [asdict(result) for result in results]}


if __name__ == '__main__':
    for seed in SEEDS:
        print(json.dumps(compare(seed), allow_nan = False), flush = True)
