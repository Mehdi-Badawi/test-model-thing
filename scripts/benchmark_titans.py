"""Compare synthetic byte associations with a held-out query wrapper.

Shift trains both slow weights and recurrent state. Its live accuracy cannot
attribute learning to either component on its own. The reset-M probe removes
the stored matrix before each query, holding the incoming S, prevkey, slow
weights, and query tokens fixed. The query may still write to M. The slow-only
probe holds the entire fast read at zero, including query-local writes.
"""

import json
import random
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime import checkpoint


SEEDS = (11, 22, 33)
VALUES = (220, 221, 222, 223)
PROBE = 132
BASE_PASSES = 64
SHIFT_PASSES = 32

type Facts = dict[int, int]
type Record = tuple[int, int, int]


def facts(seed: int) -> tuple[Facts, Facts, Facts, Facts]:
    rng = random.Random(seed)
    keys = rng.sample(range(140, 152), 12)
    unchanged = dict(zip(keys[:4], rng.sample(VALUES, 4)))
    old = dict(zip(keys[4:8], rng.sample(VALUES, 4)))
    new = dict(zip(keys[8:], rng.sample(VALUES, 4)))
    rotation = rng.randrange(1, len(VALUES))
    changed = {key: VALUES[(VALUES.index(value) + rotation) % len(VALUES)] for key, value in old.items()}
    return unchanged, old, new, changed


def schedule(seed: int, mappings: Facts, formats: tuple[int, int], passes: int) -> list[Record]:
    rng = random.Random(seed)
    return [
        (rng.choice(formats), key, mappings[key])
        for _ in range(passes)
        for key in rng.sample(list(mappings), len(mappings))
    ]


def train(model: Model, records: list[Record]) -> dict[str, float]:
    # Train one next-token objective per stream token, including the next format byte.
    tokens = [token for record in records for token in record]
    start = perf_counter()
    for current, target in zip(tokens, tokens[1:] + [256]):
        model.train_step((current, target, target == 256))
    elapsed = perf_counter() - start
    return {'updates': len(tokens), 'wall_s': elapsed, 'tokens_per_s': len(tokens) / elapsed}


def probe_arms(model: Model, keys: Facts) -> dict[str, dict[int, list[float]]]:
    saved = model.snapshot()
    states = {'live': saved}
    if model.config['block'] == 'titans':
        states['reset_M'] = [{**fields, 'M': mx.zeros_like(fields['M'])} for fields in saved]
    choices = mx.array(VALUES)
    scores = {arm: {} for arm in states}
    try:
        for arm, snapshot in states.items():
            for key in keys:
                model.restore(snapshot)
                model.step(mx.array(PROBE), frozen = True)
                _, (logits, _) = model.step(mx.array(key))
                scores[arm][key] = logits[choices].tolist()

        if 'reset_M' in states:
            # With every Titans memory read held at zero, its residual stack is
            # exactly the encoder output. The query wrapper has no fast path.
            scores['slow_only'] = {
                key: model.decoder(model.encoder(mx.array(key)))[0][choices].tolist()
                for key in keys
            }
    finally:
        model.restore(saved)
    return scores


def accuracy(scores: dict[int, list[float]], expected: Facts) -> float:
    return 100 * mean(
        VALUES[max(range(len(VALUES)), key = scores[key].__getitem__)] == value
        for key, value in expected.items()
    )


def accuracy_arms(model: Model, mapping: Facts) -> dict[str, float]:
    return {arm: accuracy(scores, mapping) for arm, scores in probe_arms(model, mapping).items()}


def episodic_recall(model: Model, seed: int) -> dict:
    """Present unseen associations with frozen slow weights, then query with no labels."""
    rng = random.Random(seed)
    saved = model.snapshot()
    before, after = [], []
    try:
        for _ in range(16):
            model.reset()
            mapping = dict(zip(rng.sample(range(160, 192), 4), rng.sample(VALUES, 4)))
            before.append(accuracy_arms(model, mapping))
            records = schedule(rng.randrange(2 ** 32), mapping, (128, 129), 2)
            for record in records:
                for token in record:
                    model.step(mx.array(token), frozen = True)
            after.append(accuracy_arms(model, mapping))
    finally:
        model.restore(saved)
    arms = {}
    for arm in before[0]:
        baseline = mean(row[arm] for row in before)
        supported = mean(row[arm] for row in after)
        arms[arm] = {'before_pct': baseline, 'after_pct': supported, 'gain_pp': supported - baseline}
    if 'reset_M' in arms:
        arms['live_minus_reset_M_pp'] = mean(row['live'] - row['reset_M'] for row in after)
    return arms


def margin(scores: dict[int, list[float]], key: int, new: Facts, old: Facts) -> float:
    return scores[key][VALUES.index(new[key])] - scores[key][VALUES.index(old[key])]


def shift_metrics(before, after, cohorts: dict[str, Facts], old: Facts, eligible: list[int]) -> dict:
    before_pct = {name: accuracy(before, truth) for name, truth in cohorts.items()}
    after_pct = {name: accuracy(after, truth) for name, truth in cohorts.items()}
    reversals = sum(margin(after, key, cohorts['changed'], old) > 0 for key in eligible)
    return {
        'before_pct': before_pct, 'after_pct': after_pct,
        'new_gain_pp': after_pct['new'] - before_pct['new'],
        'changed_gain_pp': after_pct['changed'] - before_pct['changed'],
        'unchanged_forgetting_pp': before_pct['unchanged'] - after_pct['unchanged'],
        'obsolete_reversed': reversals, 'obsolete_eligible': len(eligible),
        'obsolete_reversal_pct': 100 * reversals / len(eligible) if eligible else None,
    }


def differences(left: dict, right: dict, keys: tuple[str, ...]) -> dict:
    return {
        key: left[key] - right[key] if left[key] is not None and right[key] is not None else None
        for key in keys
    }


def run(block: str, seed: int) -> dict:
    config = {
        **checkpoint.DEFAULT_CONFIG, 'dim': 32, 'layers': 1, 'block': block,
        'loss': 'ceonly', 'lr': (0, 3 * 8 * (BASE_PASSES + SHIFT_PASSES), 0.003),
    }
    checkpoint.validate_config(config)
    checkpoint.seed(seed)
    model = Model(config)
    unchanged, old, new, changed = facts(seed)
    base = schedule(seed + 1, unchanged | old, (128, 129), BASE_PASSES)
    shift = schedule(seed + 2, new | changed, (130, 131), SHIFT_PASSES)
    # Preserve format, value, order, and update count. Substitute keys from the base
    # mapping so every control record expresses a fact that was already observed.
    unchanged_keys = {value: key for key, value in unchanged.items()}
    old_keys = {value: key for key, value in old.items()}
    control = [(fmt, (unchanged_keys if key in new else old_keys)[value], value) for fmt, key, value in shift]

    warmup = train(model, base)
    recall = episodic_recall(model, seed + 3)
    probes = unchanged | new | changed
    cohorts = {'new': new, 'changed': changed, 'unchanged': unchanged}
    before = probe_arms(model, probes)
    eligible = [key for key in changed if margin(before['live'], key, changed, old) < 0]
    training = {}
    evaluation = {arm: {} for arm in before}
    with TemporaryDirectory(prefix = 'tmt-titans-') as directory:
        path = Path(directory) / 'warm.safetensors'
        checkpoint.save(path, model, config, model.tokenizer.mergelist())
        for phase, records in (('Shift', shift), ('FormatControl', control)):
            worker, _ = checkpoint.load(path)
            training[phase] = train(worker, records)
            for arm, after in probe_arms(worker, probes).items():
                evaluation[arm][phase] = shift_metrics(before[arm], after, cohorts, old, eligible)

    for phases in evaluation.values():
        phases['FormatControl_delta'] = differences(phases['Shift'], phases['FormatControl'], (
            'new_gain_pp', 'changed_gain_pp', 'unchanged_forgetting_pp', 'obsolete_reversed', 'obsolete_reversal_pct',
        ))
    result = {
        'seed': seed, 'parameters': model.count(), 'warmup': warmup, 'recall': recall,
        'training': training, 'evaluation': evaluation,
    }
    if 'reset_M' in evaluation:
        result['live_minus_reset_M_pp'] = {
            phase: {
                stage: differences(evaluation['live'][phase][stage], evaluation['reset_M'][phase][stage], (
                    'new', 'changed', 'unchanged',
                ))
                for stage in ('before_pct', 'after_pct')
            }
            for phase in training
        }
    return result


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for key, value in rows[0].items():
        if key == 'seed': continue
        values = [row[key] for row in rows if row[key] is not None]
        if isinstance(value, dict):
            summary[key] = summarize(values)
        else:
            summary[key] = {
                'mean': mean(values) if values else None,
                'sd': stdev(values) if len(values) > 1 else None,
                'n': len(values),
            }
    return summary


def main() -> None:
    mx.set_default_device(mx.cpu)
    runs = {block: [run(block, seed) for seed in SEEDS] for block in ('tmt0', 'titans')}
    overhead = []
    for tmt0, titans in zip(runs['tmt0'], runs['titans'], strict = True):
        tmt0_timing = {'warmup': tmt0['warmup'], **tmt0['training']}
        titans_timing = {'warmup': titans['warmup'], **titans['training']}
        paired = {}
        for phase, baseline in tmt0_timing.items():
            candidate = titans_timing[phase]
            paired[phase] = {
                'wall_s_delta': candidate['wall_s'] - baseline['wall_s'],
                'wall_s_delta_pct': 100 * (candidate['wall_s'] / baseline['wall_s'] - 1),
                'tokens_per_s_delta_pct': 100 * (candidate['tokens_per_s'] / baseline['tokens_per_s'] - 1),
            }
        overhead.append(paired)
    report = {
        'protocol': {
            'seeds': SEEDS,
            'loss': 'ceonly (both blocks)',
            'four_choice_chance_pct': 100 / len(VALUES),
            'query_format': 'Held-out wrapper byte. Shift probes test memorization of exposed facts.',
            'live': 'Shift/FormatControl update slow weights and runtime state. Episodic support updates runtime only.',
            'reset_M': 'Only the incoming stored M is zeroed before each query. S, prevkey, and slow weights are shared.',
            'slow_only': 'Titans memory reads are held at zero through every layer, including query-local writes.',
            'forgetting': 'Raw unchanged before minus after. A 100% baseline leaves no room to improve.',
            'FormatControl': 'Same schedule, wrapper and value bytes. Replays unchanged and original facts.',
            'reversal': 'Fraction of facts that favored the obsolete value in the live pre-shift probe and favor the replacement after.',
            'timing': 'Training only, including optimizer startup. All eval variants reuse the same trained model.',
        },
        'runs': runs,
        'summary': {block: summarize(rows) for block, rows in runs.items()},
        'titans_training_overhead_vs_tmt0': summarize(overhead),
    }
    print(json.dumps(report, indent = 2))


if __name__ == '__main__':
    main()
