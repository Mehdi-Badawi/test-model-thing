"""A paired, synthetic benchmark for three-tier Titans consolidation."""

from dataclasses import dataclass
import random
from statistics import mean, stdev

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.runtime import checkpoint, consolidation
from tmt.runtime.titans_episodic_benchmark import CHATTER, SEEDS, SPLITS, VALUES, WRAPPERS
from tmt.runtime.titans_pretraining import VARIANTS, pretrain, recall_diagnostics
from tmt.util.validation import require, seed as validate_seed


TRAIN_WRAPPERS = tuple(
    (first, WRAPPERS[(index + offset) % len(WRAPPERS)])
    for index, first in enumerate(WRAPPERS)
    for offset in SPLITS['train'][1]
)
# These IDs are absent from pretraining and sleep inputs and labels.
MORNING_WRAPPERS = tuple(zip(range(40, 44), range(44, 48), strict = True))
FACTS_PER_NIGHT = 16
PRESENTATIONS = 8
DISTRACTORS = 32
SLEEP_LR = 0.012
DEFAULT_PRETRAIN_STEPS = 192
DEFAULT_PRETRAIN_BATCH = 48
DEFAULT_EVAL_COUNT = 1024
DEFAULT_SLEEP_STEPS = 64
TRAIN_ARMS = ('online', 'ce_replay', 'sleep_kl', 'sleep_kl_anchor', 'format_control', 'sleep_kl_scoped')
ARMS = ('wake_reset', 'wake_live', *TRAIN_ARMS)


@dataclass(frozen = True)
class Session:
    groups: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def facts(self) -> tuple[tuple[int, int], ...]:
        return tuple(fact for group in self.groups for fact in group)


def session(rng: random.Random, entities: range) -> Session:
    keys = rng.sample(entities, FACTS_PER_NIGHT)
    return Session(tuple(
        tuple(zip(keys[start : start + len(VALUES)], rng.sample(VALUES, len(VALUES)), strict = True))
        for start in range(0, len(keys), len(VALUES))
    ))


def training_wrappers(seed: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    rng = random.Random(seed)
    wrappers = list(TRAIN_WRAPPERS)
    rng.shuffle(wrappers)
    return tuple(
        tuple(wrappers[(presentation * FACTS_PER_NIGHT + row) % len(wrappers)] for row in range(FACTS_PER_NIGHT))
        for presentation in range(PRESENTATIONS)
    )


def presentations(
    records: Session, wrappers: tuple[tuple[int, int], ...], *, noise_seed: int | None = None,
) -> tuple[consolidation.ReplayBatch, mx.array | None]:
    """One row per fact per wrapper block, with one independent context per group."""
    facts = records.facts
    require(len(wrappers) % len(facts) == 0, 'wrappers must cover whole sessions')
    rows = [(*wrapper, key) for wrapper, (key, _) in zip(
        wrappers, facts * (len(wrappers) // len(facts)), strict = True,
    )]
    labels = [value for _, value in facts] * (len(wrappers) // len(facts))
    replay = consolidation.ReplayBatch(mx.array(rows), mx.array(labels))
    if noise_seed is None:
        return replay, None

    rng = random.Random(noise_seed)
    contexts = []
    for _ in range(len(wrappers) // len(facts)):
        for group in records.groups:
            context = []
            for key, value in rng.sample(group, len(group)):
                context.extend((rng.randrange(8, 12), key, value))
            context.extend(rng.choices(CHATTER, k = DISTRACTORS))
            contexts.extend([context] * len(group))
    return replay, mx.array(contexts)


def _wake_cache(
    model: Model, records: Session, wrappers, noise_seed: int, *, batch_presentations: int = 1,
):
    require(type(batch_presentations) is int and batch_presentations > 0, 'invalid wake batch size')
    cached = []
    for start in range(0, len(wrappers), batch_presentations):
        batches = [presentations(records, pairs, noise_seed = noise_seed + start + index)
                   for index, pairs in enumerate(wrappers[start : start + batch_presentations])]
        query = mx.concatenate([replay.query for replay, _ in batches])
        context = mx.concatenate([context for _, context in batches])
        teachers = consolidation.wake(model, context, query, live_only = True)['live']
        mx.eval(teachers)
        cached.extend(consolidation.ReplayBatch(replay.query, teacher) for (replay, _), teacher in zip(
            batches, mx.split(teachers, len(batches)), strict = True,
        ))
    return tuple(cached)


def _new_model(source: Model, steps: int) -> Model:
    settings = {**source.config, 'titans_working_memory': True, 'lr': (0, steps, SLEEP_LR)}
    with checkpoint.preserve_seed():
        checkpoint.seed(0)
        model = Model(settings)
    params = source.trainable_parameters()
    if len(source.blocks) < len(model.blocks):
        params['blocks'].append(model.blocks[-1].trainable_parameters())
    model.update(params)
    return model


def _metrics(logits: mx.array, labels: mx.array) -> dict[str, float]:
    choices = mx.array(VALUES)
    correct = labels - VALUES[0]
    scores = logits[:, choices]
    return {
        'accuracy': 100 * mx.mean(mx.argmax(scores, axis = -1) == correct).item(),
        'nll': nn.losses.cross_entropy(scores, correct, reduction = 'mean').item(),
    }


def replay_schedule(steps: int):
    for step in range(steps):
        yield step % PRESENTATIONS, (step + PRESENTATIONS // 2) % PRESENTATIONS


def _fit(
    model: Model, steps: int, primary: tuple, secondary: tuple, *,
    trainable_tokens: tuple[int, ...] | None = None,
) -> int:
    for first, second in replay_schedule(steps):
        consolidation.sleep_step(model, primary[first], secondary[second], trainable_tokens = trainable_tokens)
    updates = model.optimizer.opt.step.item()
    require(updates == steps, 'slow update budget mismatch')
    return updates


def trial(source: Model, seed: int, steps: int) -> dict:
    rng = random.Random(seed + 90_000)
    prior = session(rng, SPLITS['development'][0])
    novel = session(rng, SPLITS['test'][0])
    prior_ids = {key for key, _ in prior.facts}
    novel_ids = {key for key, _ in novel.facts}
    require(
        len(prior_ids) == len(novel_ids) == FACTS_PER_NIGHT
        and prior_ids.isdisjoint(novel_ids)
        and (prior_ids | novel_ids).isdisjoint(SPLITS['train'][0]),
        'prior and novel sessions must have disjoint entity IDs outside pretraining',
    )
    wrappers = training_wrappers(seed + 100_000)
    eval_wrappers = tuple(pair for pair in MORNING_WRAPPERS for _ in range(FACTS_PER_NIGHT))
    old_probe, _ = presentations(prior, eval_wrappers)
    new_probe, context = presentations(novel, eval_wrappers, noise_seed = seed + 110_000)

    initial = _new_model(source, steps)
    prior_teacher = _wake_cache(initial, prior, wrappers, seed + 120_000)
    _fit(initial, steps, prior_teacher, prior_teacher)

    prior_logits = consolidation.morning(initial, old_probe.query)
    before_prior = _metrics(prior_logits, old_probe.targets)
    before_new = _metrics(consolidation.morning(initial, new_probe.query), new_probe.targets)
    frozen = initial.trainable_parameters()
    wake = consolidation.wake(initial, context, new_probe.query)
    wake_teacher = _wake_cache(initial, novel, wrappers, seed + 130_000)
    require(all(mx.array_equal(current, original).item() for (_, current), (_, original) in zip(
        tree_flatten(initial.trainable_parameters()), tree_flatten(frozen), strict = True,
    )), 'Wake changed slow parameters')

    old_labels = tuple(presentations(prior, pairs)[0] for pairs in wrappers)
    new_labels = tuple(presentations(novel, pairs)[0] for pairs in wrappers)
    anchors = tuple(consolidation.ReplayBatch(
        batch.query, consolidation.morning(initial, batch.query),
    ) for batch in old_labels)

    rows = {
        'wake_reset': {'new': _metrics(wake['reset_M'], new_probe.targets), 'prior': before_prior, 'updates': 0},
        'wake_live': {'new': _metrics(wake['live'], new_probe.targets), 'prior': before_prior, 'updates': 0},
    }

    # Online applies hard labels at each presentation, with no target cache or prior.
    # The eventual sleep arms use the same fact presentations and wrapper order.
    online = _new_model(initial, steps)
    for first, second in replay_schedule(steps):
        first_arrival, _ = presentations(novel, wrappers[first])
        second_arrival, _ = presentations(novel, wrappers[second])
        consolidation.sleep_step(online, first_arrival, second_arrival)
    rows['online'] = {
        'new': _metrics(consolidation.morning(online, new_probe.query), new_probe.targets),
        'prior': _metrics(consolidation.morning(online, old_probe.query), old_probe.targets),
        'updates': online.optimizer.opt.step.item(),
    }
    require(rows['online']['updates'] == steps, 'online slow update budget mismatch')

    for arm, primary, secondary in (
        ('ce_replay', new_labels, old_labels),
        ('sleep_kl', wake_teacher, wake_teacher),
        ('sleep_kl_anchor', wake_teacher, anchors),
        ('format_control', old_labels, old_labels),
        ('sleep_kl_scoped', wake_teacher, wake_teacher),
    ):
        model = _new_model(initial, steps)
        scope = tuple(key for key, _ in novel.facts) if arm == 'sleep_kl_scoped' else None
        updates = _fit(model, steps, primary, secondary, trainable_tokens = scope)
        retained = consolidation.morning(model, old_probe.query)
        if scope is not None:
            require(mx.array_equal(retained, prior_logits).item(), 'scoped Sleep changed prior logits')
        rows[arm] = {
            'new': _metrics(consolidation.morning(model, new_probe.query), new_probe.targets),
            'prior': _metrics(retained, old_probe.targets),
            'updates': updates,
        }

    for row in rows.values():
        row['prior_change_pp'] = row['prior']['accuracy'] - before_prior['accuracy']
        row['prior_change_nll'] = row['prior']['nll'] - before_prior['nll']
    return {'prior_before': before_prior, 'new_before': before_new, 'arms': rows}


def summary(values):
    return {'mean': mean(values), 'sd': stdev(values) if len(values) > 1 else None}


def run(
    seeds = SEEDS, *, pretrain_steps: int = DEFAULT_PRETRAIN_STEPS, batch_size: int = DEFAULT_PRETRAIN_BATCH,
    eval_count: int = DEFAULT_EVAL_COUNT, sleep_steps: int = DEFAULT_SLEEP_STEPS,
    diagnose: bool = False, progress = None,
) -> dict:
    for name, value in (
        ('pretrain steps', pretrain_steps), ('batch size', batch_size),
        ('evaluation count', eval_count), ('sleep steps', sleep_steps),
    ):
        require(type(value) is int and value > 0, f'{name} must be a positive integer')
    require(bool(seeds) and len(set(seeds)) == len(seeds), 'seeds must be nonempty and unique')
    results = {}
    for seed in seeds:
        validate_seed(seed)
        source, baseline = pretrain(seed, 'baseline', pretrain_steps, batch_size)
        results[seed] = trial(source, seed, sleep_steps)
        if progress:
            progress(f'seed {seed} consolidation complete')
        if diagnose:
            diagnostics = {'baseline': {**baseline, **recall_diagnostics(source, seed, eval_count)}}
            for variant in VARIANTS[1:]:
                model, stats = pretrain(seed, variant, pretrain_steps, batch_size)
                diagnostics[variant] = {**stats, **recall_diagnostics(model, seed, eval_count)}
                if progress:
                    progress(f'seed {seed} {variant} pretraining complete')
            results[seed]['pretraining'] = diagnostics

    def aggregates(rows):
        return {key: summary([row[key] for row in rows]) for key in rows[0]}

    summary_arms = {}
    for arm in ARMS:
        rows = [result['arms'][arm] for result in results.values()]
        summary_arms[arm] = aggregates([{
            'new_accuracy': row['new']['accuracy'], 'prior_accuracy': row['prior']['accuracy'],
            'new_nll': row['new']['nll'], 'prior_change_pp': row['prior_change_pp'],
            'prior_change_nll': row['prior_change_nll'],
        } for row in rows])
    paired = [
        result['arms']['wake_live']['new']['accuracy'] - result['arms']['wake_reset']['new']['accuracy']
        for result in results.values()
    ]
    report = {
        'settings': {
            'seeds': list(seeds), 'pretrain_steps': pretrain_steps, 'batch_size': batch_size,
            'eval_count': eval_count, 'sleep_steps': sleep_steps, 'sleep_rows_per_step': 2 * FACTS_PER_NIGHT,
            'distractors': DISTRACTORS, 'facts_per_session': FACTS_PER_NIGHT,
            'morning_wrappers': MORNING_WRAPPERS, 'presentation_count': PRESENTATIONS,
        },
        'seeds': results, 'arms': summary_arms, 'wake_live_minus_reset_pp': summary(paired),
    }
    if diagnose:
        report['pretraining'] = {
            variant: aggregates([result['pretraining'][variant] for result in results.values()])
            for variant in VARIANTS
        }
    return report
