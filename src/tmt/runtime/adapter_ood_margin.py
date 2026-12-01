"""Wave 22 CPU calibration of contextual cosine routing on trained byte entities."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import cycle, islice, product
import json
import math
from multiprocessing import get_context
from pathlib import Path
import random
import re
import string
import subprocess
from time import perf_counter
from typing import NamedTuple

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime import checkpoint, metal_matrix, metal_ood, metal_router, scaled_archs

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (755, 766, 777, 788, 799, 810)
PRIOR_SEED_MAX = 599
DIMS = (256, 512)
WARMUP = 48
ADAPTER_UPDATES = 4
SLOTS = 4
KEY_WIDTH = 7
SAVE = b'Save -> '
READ = b'Read -> '
JITTER = b'Please look up the code for '
NEAR = ('char_first', 'char_last', 'subword_prefix', 'subword_suffix')
NEGATIVES = ('trained_ood', 'background', 'untrained_bytes', *NEAR)
COSINE_FLOOR = .99
TARGET_TPR = .99
MARGIN_WEIGHTS = (.25, .5, .75, 1.)


class Entity(NamedTuple):
    key: bytes
    code: bytes

    def row(self, prefix):
        return prefix + self.key + self.code


class Scores(NamedTuple):
    cosine: float
    background_cosine: float
    background_margin: float
    prototype: int
    slot: int


class Rule(NamedTuple):
    margin_weight: float
    threshold: float

    def score(self, probe):
        return probe['cosine'] - self.margin_weight * probe['background_cosine']

    def accepts(self, probe):
        return self.score(probe) >= self.threshold and (
            self.margin_weight > 0. or probe['background_margin'] > 0.)


RAW = Rule(0., COSINE_FLOOR)
# Selected from the complete development matrix on seeds 11, 22 and 33.
# SHA-256 of that matrix: aae949e7a307b3527265652f5bfcc26813ce64d9804aebdb67749a41dedc8498
CALIBRATION = {
    256: Rule(1., -0.007993519306182861),
    512: Rule(.5, 0.4451846182346344),
}


def validate_seeds(phase, seeds):
    if phase == 'heldout':
        if any(seed <= PRIOR_SEED_MAX for seed in seeds):
            raise ValueError('held-out seeds must exceed 599')
        expected = HELDOUT_SEEDS
    elif phase == 'dev':
        expected = DEV_SEEDS
    else:
        raise ValueError('unknown evaluation phase')
    if tuple(seeds) != expected:
        raise ValueError(f'{phase} requires exactly the declared seeds in order')


def verify_freeze(freeze):
    """Verify the checkout with Windows Git, including when called from WSL."""
    if not isinstance(freeze, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze):
        raise ValueError('freeze must be a full lowercase 40-character commit SHA')
    script = """
$ErrorActionPreference = 'Stop'
$prefix = git rev-parse --show-prefix
if ($LASTEXITCODE -ne 0 -or $prefix) { exit 1 }
git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { exit 1 }
git status --porcelain=v1 --untracked-files=all
exit $LASTEXITCODE
"""
    command = b64encode(script.encode('utf-16-le')).decode('ascii')
    try:
        output = subprocess.check_output(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', command],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError('could not verify the repository root with Windows Git') from error
    if output.splitlines() != [freeze]:
        raise RuntimeError('held-out evaluation requires HEAD == --freeze and a clean working tree')


def entities(seed):
    rng = random.Random(f'wave22:{seed}')
    chunks = [bytes(triple) for triple in product(string.ascii_uppercase.encode(), repeat=3)]
    rng.shuffle(chunks)

    def group(count):
        codes = list(b'1234' * (count // 4))
        rng.shuffle(codes)
        return [Entity(chunks.pop() + b'-' + chunks.pop(), bytes([code])) for code in codes]

    enrolled = group(32)
    background = group(16)
    trained_ood = group(16)

    def replacement(original):
        # Use the same alphabet as enrollment and require three character edits.
        index = next(i for i, chunk in enumerate(chunks)
                     if all(a != b for a, b in zip(chunk, original, strict=True)))
        return chunks.pop(index)

    near = {name: [] for name in NEAR}
    for key, code in enrolled:
        first, last = key.split(b'-')
        for name, variant in zip(NEAR, (
            key[:1].lower() + key[1:],
            key[:-1] + key[-1:].lower(),
            replacement(first) + b'-' + last,
            first + b'-' + replacement(last),
        ), strict=True):
            near[name].append(Entity(variant, code))
    controls = [
        Entity(bytes(rng.sample(range(128, 256), 3)) + b'-' +
               bytes(rng.sample(range(128, 256), 3)), entity.code)
        for entity in trained_ood
    ]
    return {
        'enrolled': enrolled, 'background': background, 'trained_ood': trained_ood,
        'untrained_bytes': controls, **near,
    }


class ContextRouter(metal_ood.OODRouter):
    """Contrast the full key span with neutral bytes in the original context."""

    def embed(self, rows):
        positions = [len(row) - 2 for row in rows]
        if any(pos < KEY_WIDTH for pos in positions):
            raise ValueError('row must include a prefix, seven-byte key and one-byte answer')
        neutral = [row[:-KEY_WIDTH - 1] + b'?' * KEY_WIDTH + row[-1:] for row in rows]
        features, _ = self.model.rollout_window(rows, reset=True, fast=False)
        background, _ = self.model.rollout_window(neutral, reset=True, fast=False)
        lane = mx.arange(len(rows))
        vectors = features[lane, positions] - background[lane, positions]
        return vectors / mx.maximum(mx.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    def scores(self, rows):
        vectors = self.embed(rows)
        similarities = mx.clip(vectors @ self.prototypes.T, -1., 1.)
        cosine = mx.max(similarities, axis=1)
        background = mx.max(mx.clip(vectors @ self.negatives.T, -1., 1.), axis=1)
        prototypes = mx.argmax(similarities, axis=1)
        return [Scores(*values) for values in zip(
            cosine.tolist(), background.tolist(), (cosine - background).tolist(),
            prototypes.tolist(), self.assignments[prototypes].tolist(), strict=True,
        )]


def probe_rows(groups, router):
    expected = router.assignments.tolist()
    regimes = [('enrolled_exact', 'enrolled', SAVE), ('enrolled', 'enrolled', READ),
               ('enrolled_jitter', 'enrolled', JITTER)]
    regimes.extend((name + suffix, name, prefix)
                   for name in NEGATIVES for suffix, prefix in (('', READ), ('_jitter', JITTER)))
    probes = []
    for regime, group, prefix in regimes:
        rows = [entity.row(prefix) for entity in groups[group]]
        for i, (row, scores) in enumerate(zip(rows, router.scores(rows), strict=True)):
            enrolled = group == 'enrolled'
            probes.append({
                'regime': regime, 'row_hex': row.hex(), **scores._asdict(),
                'margin_to_0.99': scores.cosine - COSINE_FLOOR,
                'expected_prototype': i if enrolled else None,
                'expected_slot': expected[i] if enrolled else None,
            })
    return probes


def quantiles(values):
    values = sorted(values)

    def at(q):
        index = q * (len(values) - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (index - lo) * (values[hi] - values[lo])

    return {name: at(q) for name, q in (
        ('min', 0.), ('p05', .05), ('median', .5), ('p95', .95), ('p99', .99), ('max', 1.),
    )}


def threshold_at_tpr(positive):
    return sorted(positive, reverse=True)[math.ceil(TARGET_TPR * len(positive)) - 1]


def ranking_metrics(positive, negative):
    """Grouped score thresholds, trapezoidal ROC and stepwise average precision."""
    positives, negatives = Counter(positive), Counter(negative)
    p, n = len(positive), len(negative)
    tp = fp = concordant = 0
    ap = 0.
    for score in sorted(positives.keys() | negatives.keys(), reverse=True):
        dp, dn = positives[score], negatives[score]
        tp += dp
        concordant += dn * (tp - .5 * dp)
        fp += dn
        ap += (dp / p) * tp / (tp + fp)
    threshold = threshold_at_tpr(positive)
    return {
        'auroc': concordant / (p * n), 'auprc_average_precision': ap,
        'fpr_at_99_tpr': sum(score >= threshold for score in negative) / n,
        'threshold_at_99_tpr': threshold,
        'achieved_tpr': sum(score >= threshold for score in positive) / p,
        'positives': p, 'negatives': n,
    }


def select_probes(probes, comparison):
    if comparison == 'enrolled_contextual':
        return [p for p in probes if p['regime'] in ('enrolled', 'enrolled_jitter')]
    if comparison == 'near_collision':
        return [p for p in probes if p['regime'].removesuffix('_jitter') in NEAR]
    if comparison == 'all_ood':
        return [p for p in probes if p['expected_slot'] is None]
    return [p for p in probes if p['regime'] == comparison]


def operating_point(probes, rule):
    active = [p for p in probes if rule.accepts(p)]
    return {
        'total': len(probes), 'active': len(active),
        'correct_slot': sum(p['slot'] == p['expected_slot'] for p in active),
        'correct_prototype': sum(p['prototype'] == p['expected_prototype'] for p in active),
        'cosine_floor_crossings': sum(p['cosine'] >= COSINE_FLOOR for p in probes),
    }


def summarize(probes, calibrated):
    positive = select_probes(probes, 'enrolled_contextual')
    near_regimes = (*NEAR, *(name + '_jitter' for name in NEAR))
    negative_regimes = (*NEGATIVES, *(name + '_jitter' for name in NEGATIVES))
    regimes = ('enrolled_exact', 'enrolled', 'enrolled_jitter', 'enrolled_contextual',
               *negative_regimes, 'near_collision', 'all_ood')
    result = {}
    for name in regimes:
        rows = select_probes(probes, name)
        report = {
            measure: quantiles([p[measure] for p in rows])
            for measure in ('cosine', 'background_cosine', 'background_margin', 'margin_to_0.99')
        }
        report['calibrated_score'] = quantiles([calibrated.score(p) for p in rows])
        for label, rule in (('raw', RAW), ('calibrated', calibrated)):
            report[label] = operating_point(rows, rule)
            if name in negative_regimes or name in ('near_collision', 'all_ood'):
                # Compare like templates for each subgroup. Pooled rows include both contexts.
                matched = (select_probes(probes, 'enrolled_jitter' if name.endswith('_jitter') else 'enrolled')
                           if name in negative_regimes else positive)
                report[label]['ranking'] = ranking_metrics(
                    [rule.score(p) for p in matched], [rule.score(p) for p in rows],
                )
        result[name] = report
    # Explicit coverage of all near-collision templates in the pooled comparison.
    assert result['near_collision']['raw']['total'] == sum(
        result[name]['raw']['total'] for name in near_regimes)
    return result


def calibrate(dev_runs):
    """Require the full dev split and tune only against contextual dev probes."""
    if [(r['dim'], r['seed']) for r in dev_runs] != [
        (dim, seed) for dim in DIMS for seed in DEV_SEEDS
    ]:
        raise ValueError('calibration requires the complete ordered development matrix')
    selected, sweep = {}, {}
    for dim in DIMS:
        probes = [p for run in dev_runs if run['dim'] == dim for p in run['probes']]
        positive = select_probes(probes, 'enrolled_contextual')
        near = select_probes(probes, 'near_collision')
        all_ood = select_probes(probes, 'all_ood')
        candidates = []
        for weight in MARGIN_WEIGHTS:
            score = Rule(weight, 0.).score
            candidates.append(Rule(weight, threshold_at_tpr([score(p) for p in positive])))

        def results(rule):
            return {
                'rule': rule._asdict(), 'enrolled': operating_point(positive, rule),
                'near_collision': operating_point(near, rule), 'all_ood': operating_point(all_ood, rule),
            }

        lookup = {rule: results(rule) for rule in candidates}
        selected[dim] = min(candidates, key=lambda rule: (
            lookup[rule]['near_collision']['active'], -lookup[rule]['enrolled']['correct_slot'],
            lookup[rule]['all_ood']['active'], rule.margin_weight,
        ))
        sweep[dim] = [results(RAW), *lookup.values()]
    return selected, sweep


def train_base(model, groups, seed):
    trained = [entity for name, group in groups.items() if name != 'untrained_bytes' for entity in group]
    keys = {entity.key for entity in trained}
    if len(keys) != len(trained):
        raise RuntimeError('trained entity pools overlap')
    rows = [entity.row(prefix) for prefix in (SAVE, READ) for entity in trained]
    random.Random(f'wave22:warmup:{seed}').shuffle(rows)
    schedule = tuple(scaled_archs.batches(rows, stop=True))
    consumed = list(islice(cycle(schedule), WARMUP))
    exposures = Counter(bytes(row[-KEY_WIDTH - 1:-1]) for batch, _ in consumed for row in batch)
    control_bytes = {byte for entity in groups['untrained_bytes'] for byte in entity.key if byte >= 128}
    if exposures.keys() != keys or any(
        control_bytes.intersection(row) for batch in consumed for lane in batch for row in lane
    ):
        raise RuntimeError('warmup did not train the declared entity pools in isolation')
    before = model.encoder.embed.weight
    mx.eval(before)
    training = scaled_archs.train(model, schedule, WARMUP)
    after = model.encoder.embed.weight
    control = mx.array(sorted(control_bytes))
    decay = mx.sum(before[control] * after[control]) / mx.sum(before[control] ** 2)
    deltas = mx.max(mx.abs(after - decay * before), axis=1).tolist()
    updates = {
        key.hex(): {'presentations': exposures[key],
                    'min_byte_update_beyond_decay': min(deltas[b] for b in key if b != ord('-'))}
        for key in sorted(keys)
    }
    if any(record['min_byte_update_beyond_decay'] <= 1e-7 for record in updates.values()):
        raise RuntimeError('at least one entity byte had no detectable update beyond decay')
    return {'updates': training.updates, 'optimized_tokens': training.optimized_tokens,
            'entities': updates, 'untrained_control_bytes': sorted(control_bytes),
            'max_control_update_beyond_decay': max(deltas[b] for b in control_bytes)}


def train_adapter(model, router, groups, seed):
    adapter = metal_router.SlotAdapter(model, SLOTS, seed)
    rows = [entity.row(SAVE) for entity in groups['enrolled']]
    schedule = tuple(scaled_archs.batches(rows, stop=True))
    start = adapter._optimizer.state['step'].item()
    for step in range(ADAPTER_UPDATES):
        batch = step % len(schedule)
        current, target = schedule[batch]
        offset = batch * scaled_archs.BATCH
        slots = router.assignments[offset:offset + scaled_archs.BATCH]
        gates = (slots[:, None] == mx.arange(SLOTS)).astype(mx.float32)
        adapter.train_window(model, current, target, gates)
    if adapter._optimizer.state['step'].item() - start != ADAPTER_UPDATES:
        raise RuntimeError('adapter update budget mismatch')
    return adapter


def check_isolation(model, reference, adapter, probes, rules):
    rows = [bytes.fromhex(p['row_hex']) for p in probes]
    detached = metal_ood.assert_detached(model, reference, rows)
    audit = {name: {'checked_unactivated': 0, 'unactivated_max_abs_logit_difference': 0.}
             for name in rules}
    forced_active_change = 0.
    for offset in range(0, len(rows), scaled_archs.BATCH):
        current = rows[offset:offset + scaled_archs.BATCH]
        batch = probes[offset:offset + scaled_archs.BATCH]
        features, logits = model.rollout_window(current, reset=True, fast=False)
        if offset == 0:
            # Enrollment is first. A live adapter must be capable of changing logits.
            gates = mx.array([p['slot'] for p in batch])[:, None] == mx.arange(SLOTS)
            forced_active_change = mx.max(mx.abs(adapter(features, logits, gates) - logits)).item()
        for name, rule in rules.items():
            active = [rule.accepts(p) for p in batch]
            slots = mx.array([p['slot'] if on else -1 for p, on in zip(batch, active, strict=True)])
            gates = slots[:, None] == mx.arange(SLOTS)
            residual = adapter(features, logits, gates) - logits
            inactive = mx.where(gates.any(axis=1)[:, None, None], 0., residual)
            diff = mx.max(mx.abs(inactive)).item()
            if diff != 0.:
                raise RuntimeError('unactivated live adapter changed logits')
            audit[name]['checked_unactivated'] += active.count(False)
    if not math.isfinite(forced_active_change) or forced_active_change <= 0.:
        raise RuntimeError('active adapter failed to change logits')
    return {'checked_detached': len(rows), 'detach_max_abs_logit_difference': detached,
            'forced_active_max_abs_logit_difference': forced_active_change, 'live': audit}


def _run(dim, seed, calibrated=None):
    started = perf_counter()
    checkpoint.seed(seed)
    groups = entities(seed)
    model = Model(metal_matrix.config('tmt0', dim))
    warmup = train_base(model, groups, seed)
    reference = Model(model.config)
    reference.update(model.trainable_parameters())
    mx.eval(reference.parameters())
    router = ContextRouter(
        model, SLOTS, [e.row(SAVE) for e in groups['enrolled']],
        [e.row(SAVE) for e in groups['background']], threshold=COSINE_FLOOR,
    )
    probes = probe_rows(groups, router)
    adapter = train_adapter(model, router, groups, seed)
    rules = {'raw': RAW} if calibrated is None else {'raw': RAW, 'calibrated': calibrated}
    report = {
        'dim': dim, 'seed': seed, 'warmup': warmup, 'adapter_updates': ADAPTER_UPDATES,
        'probes': probes, 'isolation': check_isolation(model, reference, adapter, probes, rules),
        'wall_seconds': perf_counter() - started,
    }
    if calibrated is not None:
        report['regimes'] = summarize(probes, calibrated)
    return report


def _evaluate_job(job):
    phase, dim, seed, calibrated = job
    with checkpoint.preserve_seed(), mx.stream(mx.cpu):
        result = _run(dim, seed, calibrated)
    print(f'{phase} dim={dim} seed={seed} {result["wall_seconds"]:.2f}s', flush=True)
    return result


def evaluate(phase, seeds, freeze=None, *, workers=1):
    validate_seeds(phase, seeds)
    if workers < 1:
        raise ValueError('worker count must be positive')
    if phase == 'heldout':
        if CALIBRATION.keys() != set(DIMS):
            raise RuntimeError('the development calibration has not been frozen')
        verify_freeze(freeze)
    elif freeze is not None:
        raise ValueError('development cannot specify a freeze')
    try:
        jobs = [
            (phase, dim, seed, CALIBRATION[dim] if phase == 'heldout' else None)
            for dim in DIMS for seed in seeds
        ]
        if workers == 1:
            runs = list(map(_evaluate_job, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
                runs = list(pool.map(_evaluate_job, jobs))
        if phase == 'dev':
            rules, sweep = calibrate(runs)
            for run in runs:
                run['regimes'] = summarize(run['probes'], rules[run['dim']])
        else:
            rules, sweep = CALIBRATION, None
    finally:
        if phase == 'heldout':
            verify_freeze(freeze)
    return {
        'phase': phase, 'freeze_commit': freeze, 'device': str(mx.cpu), 'mlx_version': mx.__version__,
        'seeds': seeds, 'workers': workers, 'calibration': rules, 'dev_sweep': sweep, 'runs': runs,
        'pooled': {
            dim: summarize([p for run in runs if run['dim'] == dim for p in run['probes']], rules[dim])
            for dim in DIMS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'heldout'))
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--freeze')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    output = args.output.resolve()
    if not output.is_relative_to(root / 'runs'):
        parser.error('output must be under the repository runs/ directory')
    if output.exists():
        parser.error('output already exists')
    result = evaluate(args.phase, args.seeds, args.freeze, workers=args.workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')


if __name__ == '__main__':
    main()
