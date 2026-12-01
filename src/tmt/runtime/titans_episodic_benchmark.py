"""Train and evaluate synthetic four-choice episodic recall on MLX CPU."""

import argparse
from dataclasses import dataclass
import random
from statistics import mean, stdev
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.runtime import checkpoint, episodic


SEEDS = (11, 22, 33)
SPANS = (0, 8, 32)
VALUES = (220, 221, 222, 223)
CHATTER = tuple(range(16, 24))
CHATTER_SPAN = 8
CHATTER_WARMUP = 3 * CHATTER_SPAN
WRAPPERS = tuple(range(32, 40))
SPLITS = {
    'train': (range(64, 144), (1, 2, 3, 4)),
    'development': (range(144, 176), (5,)),
    'test': (range(176, 216), (6, 7)),
}
ARMS = (
    'tmt0/live', 'standard/live', 'standard/reset_M', 'standard/slow_only',
    'meta/live', 'meta/reset_M', 'meta/slow_only',
)


@dataclass(frozen = True)
class Episode:
    context: tuple[int, ...]
    query: tuple[int, ...]
    target: int


def episodes(seed: int, split: str, count: int, span: int, *, interleave: bool = False, warmup: bool = False):
    entities, offsets = SPLITS[split]
    rng = random.Random(seed)
    noise = random.Random(seed + 1)
    for _ in range(count):
        keys = rng.sample(entities, len(VALUES))
        values = rng.sample(VALUES, len(VALUES))
        support = rng.choices(range(8, 12), k = len(VALUES))
        query_index = rng.randrange(len(keys))
        wrapper = rng.randrange(len(WRAPPERS))
        second = (wrapper + rng.choice(offsets)) % len(WRAPPERS)
        phase = noise.randrange(len(CHATTER))
        motif = CHATTER[phase:] + CHATTER[:phase]
        # Repeating a short, episode-local pattern makes the chatter predictable
        # to the fast learner before it starts competing with the fact writes.
        refrain = (motif[0], motif[4]) * (CHATTER_SPAN // 2)
        use_random_noise = split != 'train' or noise.random() < 0.5
        random_tokens = noise.choices(CHATTER, k = max(SPANS))
        distractors = random_tokens[:span] if use_random_noise else (motif * 4)[:span]
        context = list(refrain * (CHATTER_WARMUP // CHATTER_SPAN) if warmup else ())
        for marker, entity, value in zip(support, keys, values, strict = True):
            context.extend((marker, entity, value))
            if interleave:
                context.extend(refrain)
        yield Episode(
            (*context, *distractors), (WRAPPERS[wrapper], WRAPPERS[second], keys[query_index]), values[query_index],
        )


def batch(records: list[Episode]) -> episodic.EpisodeBatch:
    return episodic.EpisodeBatch(
        mx.array([record.context for record in records]),
        mx.array([record.query for record in records]),
        mx.array([record.target for record in records]),
    )


def accuracies(logits: dict[str, mx.array], targets: mx.array) -> dict[str, float]:
    choices = mx.array(VALUES)
    return {arm: 100 * mx.mean(choices[mx.argmax(scores[:, choices], axis = -1)] == targets).item()
            for arm, scores in logits.items()}


def score(model: Model, data: episodic.EpisodeBatch):
    _, state = episodic.rollout(model, data.context, episodic.initial_state(model, data.targets.size))
    return accuracies(episodic.query_arms(model, data.query, state), data.targets)


def chatter_scores(model: Model, seed: int, split: str, count: int):
    repeats = CHATTER_SPAN
    clean = batch(list(episodes(seed, split, count, 0, warmup = True)))
    interleaved = batch(list(episodes(seed, split, count, 0, warmup = True, interleave = True)))
    initial = episodic.initial_state(model, count)
    support_steps = [CHATTER_WARMUP + index * (3 + repeats) + 2 for index in range(len(VALUES))]
    chatter_steps = [step + offset for step in support_steps for offset in range(1, repeats + 1)]
    choices = mx.array(VALUES)
    correct = interleaved.targets - VALUES[0]

    def metrics(data, ungated, trace = None):
        _, state = episodic.rollout(model, data.context, initial, ungated = ungated, trace = trace)
        logits = episodic.query_arms(model, data.query, state, ungated = ungated)['live'][:, choices]
        margin = logits[mx.arange(count), correct] - mx.max(
            mx.where(mx.arange(len(VALUES)) == correct[:, None], -float('inf'), logits), axis = -1,
        )
        return 100 * mx.mean(mx.argmax(logits, axis = -1) == correct).item(), mx.mean(margin).item()

    results = {}
    for label, ungated in (('learned gate', False), ('threshold=0.0', True)):
        trace = []
        clean_acc, clean_margin = metrics(clean, ungated)
        acc, margin = metrics(interleaved, ungated, trace)
        results[label] = {
            'clean acc %': clean_acc, 'chatter acc %': acc, 'retention Δ pp': acc - clean_acc,
            'clean margin': clean_margin, 'chatter margin': margin, 'margin Δ': margin - clean_margin,
        }
        for name, steps in (('fact', support_steps), ('chatter', chatter_steps)):
            results[label][f'{name} surprise'] = mx.mean(mx.sqrt(mx.stack([trace[i][0]['surprise_sq'] for i in steps]))).item()
            results[label][f'{name} gate'] = mx.mean(mx.stack([trace[i][0]['gate'] for i in steps])).item()
    return results


def run(seed: int, split: str, steps: int, batch_size: int, eval_count: int):
    config = {**checkpoint.DEFAULT_CONFIG, 'dim': 32, 'layers': 1, 'loss': 'ceonly', 'lr': (0, steps, 0.003)}
    models = {}
    for label in ('tmt0', 'standard', 'meta'):
        checkpoint.seed(seed)
        settings = {**config, 'block': 'tmt0' if label == 'tmt0' else 'titans'}
        if label != 'tmt0':
            settings.update(titans_learned_memory = True, titans_surprise_threshold = 0.65)
        checkpoint.validate_config(settings)
        models[label] = Model(settings)

    training = []
    for step in range(steps):
        position = step % 4
        chatter = position == 3
        span = 0 if chatter else SPANS[position]
        training.append(batch(list(episodes(
            seed * 1000 + step, 'train', batch_size, span, interleave = chatter, warmup = chatter,
        ))))
    for label, model in models.items():
        start = perf_counter()
        for data in training:
            loss = episodic.train_episode_batch(model, data, meta = label == 'meta')
        print(f'seed {seed} {label}: {model.count():,} parameters, {perf_counter() - start:.1f}s, last loss {loss:.3f}',
              flush = True)

    frozen = {
        label: {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
        for label, model in models.items()
    }
    tests = {}
    for span in SPANS:
        data = batch(list(episodes(seed + 70_000, split, eval_count, span)))
        tests[span] = {f'{label}/{arm}': acc for label, model in models.items() for arm, acc in score(model, data).items()}
    chatter = chatter_scores(models['meta'], seed + 80_000, split, eval_count)
    for label, model in models.items():
        for name, value in tree_flatten(model.trainable_parameters()):
            if not mx.array_equal(value, frozen[label][name]).item():
                raise RuntimeError(f'{label} slow parameter changed during evaluation: {name}')
    return tests, chatter


def summarize(values, digits: int = 2) -> str:
    values = list(values)
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{mean(values):.{digits}f} ± {stdev(values):.{digits}f}'


def table(headers, rows):
    print('| ' + ' | '.join(headers) + ' |')
    print('| ' + ' | '.join('---' for _ in headers) + ' |')
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--split', choices = ('development', 'test'), default = 'test')
    parser.add_argument('--steps', type = int, default = 192)
    parser.add_argument('--batch-size', type = int, default = 48)
    parser.add_argument('--eval-count', type = int, default = 1024)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_count) < 1:
        parser.error('steps, batch-size and eval-count must be positive')

    mx.set_default_device(mx.cpu)
    seeds = SEEDS if args.split == 'test' else (7,)
    print(f'{args.split} split, seeds {seeds}, {args.steps} batches of {args.batch_size}, '
          f'{args.eval_count} eval episodes per seed/span, four-choice chance 25%', flush = True)
    results = [run(seed, args.split, args.steps, args.batch_size, args.eval_count) for seed in seeds]
    trials, chatters = zip(*results, strict = True)
    for seed, trial, chatter in zip(seeds, trials, chatters, strict = True):
        print(f'seed {seed} recall: {trial}')
        print(f'seed {seed} chatter: {chatter}')

    print('\nHeld-out accuracy (%) and paired differences (pp), mean ± sample SD')
    rows = [[arm, *(summarize(trial[span][arm] for trial in trials) for span in SPANS)] for arm in ARMS]
    for label in ('standard', 'meta'):
        rows.append([f'{label} live − reset_M (pp)', *(
            summarize(trial[span][f'{label}/live'] - trial[span][f'{label}/reset_M'] for trial in trials)
            for span in SPANS
        )])
    table(('arm', '0 tokens', '8 tokens (1x)', '32 tokens (4x)'), rows)

    print('\nInterleaved chatter, mean ± sample SD')
    table(('metric', 'learned gate', 'threshold=0.0', 'paired difference'), [
        [key, *(summarize((result[arm][key] for result in chatters), digits = 3)
                for arm in ('learned gate', 'threshold=0.0')),
         summarize((result['learned gate'][key] - result['threshold=0.0'][key] for result in chatters), digits = 3)]
        for key in chatters[0]['learned gate']
    ])


if __name__ == '__main__':
    main()
