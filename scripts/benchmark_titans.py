"""Run a seed-paired CPU comparison on synthetic byte associations."""

import json
import random
from itertools import product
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
THRESHOLDS = (0.0, 0.02, 0.05)
ERASE_BETAS = (0.0, 1.0)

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


def probe(model: Model, keys: Facts) -> dict[int, list[float]]:
    saved = model.snapshot()
    scores = {}
    for key in keys:
        model.restore(saved)
        model.step(mx.array(PROBE), frozen = True)
        _, (logits, _) = model.step(mx.array(key))
        scores[key] = logits[mx.array(VALUES)].tolist()
    model.restore(saved)
    return scores


def accuracy(scores: dict[int, list[float]], expected: Facts) -> float:
    return 100 * mean(
        VALUES[max(range(len(VALUES)), key = scores[key].__getitem__)] == value
        for key, value in expected.items()
    )


def episodic_recall(model: Model, seed: int) -> dict[str, float]:
    """Present unseen associations with frozen slow weights, then query with no labels."""
    rng = random.Random(seed)
    saved = model.snapshot()
    before, after = [], []
    for _ in range(16):
        model.reset()
        mapping = dict(zip(rng.sample(range(160, 192), 4), rng.sample(VALUES, 4)))
        before.append(accuracy(probe(model, mapping), mapping))
        records = schedule(rng.randrange(2 ** 32), mapping, (128, 129), 2)
        for record in records:
            for token in record:
                model.step(mx.array(token), frozen = True)
        after.append(accuracy(probe(model, mapping), mapping))
    model.restore(saved)
    return {'before_pct': mean(before), 'after_pct': mean(after), 'gain_pp': mean(after) - mean(before)}


def margin(scores: dict[int, list[float]], key: int, new: Facts, old: Facts) -> float:
    return scores[key][VALUES.index(new[key])] - scores[key][VALUES.index(old[key])]


def run(block: str, seed: int, **block_options: float) -> dict:
    config = {
        **checkpoint.DEFAULT_CONFIG, 'dim': 32, 'layers': 1, 'block': block,
        'loss': 'ceonly', 'lr': (0, 3 * 8 * (BASE_PASSES + SHIFT_PASSES), 0.003),
        **block_options,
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
    before = probe(model, probes)
    eligible = [key for key in changed if margin(before, key, changed, old) < 0]
    arms = {}
    with TemporaryDirectory(prefix = 'tmt-titans-') as directory:
        path = Path(directory) / 'warm.safetensors'
        checkpoint.save(path, model, config, model.tokenizer.mergelist())
        for name, records in (('Shift', shift), ('FormatControl', control)):
            worker, _ = checkpoint.load(path)
            timing = train(worker, records)
            after = probe(worker, probes)
            reversals = sum(margin(after, key, changed, old) > 0 for key in eligible)
            arms[name] = {
                **timing,
                'new_after_pct': accuracy(after, new),
                'changed_after_pct': accuracy(after, changed),
                'unchanged_after_pct': accuracy(after, unchanged),
                'new_gain_pp': accuracy(after, new) - accuracy(before, new),
                'changed_gain_pp': accuracy(after, changed) - accuracy(before, changed),
                'unchanged_forgetting_pp': accuracy(before, unchanged) - accuracy(after, unchanged),
                'obsolete_reversed': reversals,
                'obsolete_eligible': len(eligible),
                'obsolete_reversal_pct': 100 * reversals / len(eligible) if eligible else None,
            }
    delta = {
        key: arms['Shift'][key] - arms['FormatControl'][key]
        for key in ('new_gain_pp', 'changed_gain_pp', 'unchanged_forgetting_pp', 'obsolete_reversed')
    }
    return {
        'seed': seed, 'parameters': model.count(), 'warmup': warmup, 'recall': recall,
        'before_pct': {name: accuracy(before, truth) for name, truth in (
            ('new', new), ('changed', changed), ('unchanged', unchanged),
        )},
        **arms, 'FormatControl_delta': delta,
    }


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
    conditions = {'tmt0': {'block': 'tmt0'}}
    for threshold, beta in product(THRESHOLDS, ERASE_BETAS):
        name = f'titans_threshold_{threshold:.2f}_erase_{"on" if beta else "off"}'
        conditions[name] = {
            'block': 'titans', 'titans_surprise_threshold': threshold, 'titans_erase_beta': beta,
        }
    runs = {name: [run(seed = seed, **config) for seed in SEEDS] for name, config in conditions.items()}
    print(json.dumps({
        'conditions': conditions, 'runs': runs,
        'summary': {name: summarize(rows) for name, rows in runs.items()},
    }, indent = 2))


if __name__ == '__main__':
    main()
