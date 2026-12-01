"""Development diagnostics for token-level MaxSim routing of BPE prose."""
from __future__ import annotations

from itertools import cycle, islice
import random
import statistics
import math

import mlx.core as mx

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint, metal_matrix as matrix
from tmt.runtime.metal_maxsim import MaxSimRouter

DEV_SEEDS = (11, 22)
HELDOUT_SEEDS = (407, 418, 429)
SEEDS = DEV_SEEDS + HELDOUT_SEEDS
PREFIXES = ('amber', 'river', 'harbor', 'willow', 'maple', 'cedar', 'silver', 'golden',
            'meadow', 'forest', 'garden', 'winter', 'summer', 'autumn', 'morning', 'evening',
            'ocean', 'stone', 'cloud', 'rain', 'sunny', 'quiet', 'bright', 'north',
            'south', 'green', 'blue', 'clear', 'soft', 'little', 'gentle', 'wild')
SUFFIXES = ('brook', 'field', 'wood', 'stone', 'water', 'shore', 'valley', 'hill',
            'light', 'flower', 'leaf', 'bird', 'star', 'cloud', 'wind', 'rain',
            'path', 'gate', 'lake', 'view', 'tree', 'grass', 'spring', 'bridge',
            'house', 'market', 'harbor', 'garden', 'river', 'meadow', 'forest', 'willow')


def merges():
    """Build a small BPE vocabulary of recurring natural word pieces."""
    rules, ranks = [], {}
    for word in PREFIXES + SUFFIXES:
        data = word.encode()
        left = data[0]
        for right in data[1:]:
            pair = (left, right)
            if pair not in ranks:
                ranks[pair] = 257 + len(rules)
                rules.append(pair)
            left = ranks[pair]
    return rules


def pools():
    names = [a + b for a in PREFIXES for b in SUFFIXES]
    random.Random(210021).shuffle(names)
    return {seed: {'enrolled': tuple(names[i * 64:i * 64 + 32]),
                   'trained_ood': tuple(names[i * 64 + 32:i * 64 + 48]),
                   'untrained_ood': tuple(names[i * 64 + 48:i * 64 + 64])}
            for i, seed in enumerate(SEEDS)}


def prose(name, kind, variant):
    templates = {
        'Save': ('Save the note about {} in the record.',
                 'For the record, save {} beside the note.',
                 'Please save a short note for {} today.'),
        'Read': ('Read the note about {} from the record.',
                 'In the record, read {} and the note.',
                 'Please read a short note for {} today.'),
        'Paraphrase': ('What does the record say concerning {}?',
                       'Tell me about {} using the stored note.',
                       'The note for {}: what is written there?'),
    }
    return templates[kind][variant % len(templates[kind])].format(name).encode()


def prepare(dim, seed, warmup=32):
    if seed not in SEEDS or warmup < 4:
        raise ValueError('invalid seed or warmup budget')
    tokenizer = BPE(merges())
    trained = pools()[seed]['trained_ood']
    warm = [tokenizer.encode(prose(name, kind, i))
            for kind in ('Save', 'Read') for i, name in enumerate(trained)]
    # Generic warmup documents cover all template variants; some word pieces
    # also occur in entity names. The bank contains no entity annotations.
    generic = [tokenizer.encode(prose(('river', 'garden', 'the quiet garden', 'the river')[i % 4],
                                      ('Save', 'Read', 'Paraphrase')[(i // 3) % 3], i % 3)
                                + b' Value ' + str(i % 4 + 1).encode() + b'.')
               for i in range(32)]
    background = generic
    warm += generic
    warm_names = list(trained) * 2 + [None] * len(generic)
    if max(map(len, warm)) > 64:
        raise RuntimeError('warmup row exceeds the training window')
    config = {**matrix.config('tmt0', dim), 'seq_len': 64}
    checkpoint.seed(seed)
    model = Model(config, merges())
    before = model.encoder.embed.weight
    mx.eval(before)
    batches = [(warm[i:i + 16], [row[1:] + [256] for row in warm[i:i + 16]], warm_names[i:i + 16])
               for i in range(0, len(warm), 16)]
    counts = dict.fromkeys(trained, 0)
    for current, targets, labels in islice(cycle(batches), warmup):
        for name in labels:
            if name is not None:
                counts[name] += 1
        model.train_window(current, targets, reset=(True,) * len(current), check_finite=True)
    if any(count == 0 for count in counts.values()):
        raise RuntimeError('warmup did not present every trained OOD name')
    after = model.encoder.embed.weight
    mx.eval(after)
    seen = {token for row in warm for token in row}
    controls = [i for i in range(tokenizer.size) if i not in seen and i != 256]
    control = controls[0]
    decay = mx.sum(before[control] * after[control]) / mx.sum(before[control] * before[control])
    movements = {}
    for name in trained:
        ids = tokenizer.encode(name.encode())
        movements[name] = max(mx.max(mx.abs(after[ids] - before[ids] * decay), axis=1).tolist())
    if any(value < 1e-7 for value in movements.values()):
        raise RuntimeError('a trained OOD name has no measured token movement beyond decay')
    return tokenizer, model, background, {'counts': counts, 'movements': movements}


def diagnose(dim, seed, *, warmup=32, suppressions=(.90, .95, .98), thresholds=(.4, .5, .6, .7, .8)):
    tokenizer, model, background, audit = prepare(dim, seed, warmup)
    names = pools()[seed]
    encode = lambda data: tokenizer.encode(data)
    enrollment = [encode(prose(name, 'Save', i)) for i, name in enumerate(names['enrolled'])]
    queries = {kind: [encode(prose(name, kind, i + (1 if kind != 'Save' else 0)))
                      for i, name in enumerate(names['enrolled'])]
               for kind in ('Save', 'Read', 'Paraphrase')}
    queries.update({kind: [encode(prose(name, 'Paraphrase', i + 1)) for i, name in enumerate(names[kind])]
                    for kind in ('trained_ood', 'untrained_ood')})
    curve = []
    for suppression in suppressions:
        try:
            router = MaxSimRouter(model, 4, enrollment, background, top_tokens=4,
                                  suppression=suppression, background_weight=.25,
                                  representation='embedding_contrast')
        except ValueError as error:
            curve.append({'suppression': suppression, 'error': str(error)})
            continue
        scores = {kind: router.scores(rows) for kind, rows in queries.items()}
        distributions = {}
        for kind, values in scores.items():
            if kind in ('Save', 'Read', 'Paraphrase'):
                cosines = sorted(value for item, slot in zip(values, router.assignments, strict=True)
                                 if (value := item['slot_cosines'][slot]) is not None)
                distributions[kind] = {'min_in_slot_cosine': min(cosines, default=None),
                                       'median_in_slot_cosine': statistics.median(cosines) if cosines else None,
                                       'missing': len(values) - len(cosines)}
            else:
                cosines = sorted(max(value for value in item['slot_cosines'] if value is not None)
                                 for item in values if any(value is not None for value in item['slot_cosines']))
                position = .95 * (len(cosines) - 1)
                lo, hi = math.floor(position), math.ceil(position)
                p95 = (cosines[lo] + (cosines[hi] - cosines[lo]) * (position - lo)) if cosines else None
                distributions[kind] = {'max_cosine': max(cosines, default=None),
                                       'p95_cosine': p95, 'missing': len(values) - len(cosines)}
        for threshold in thresholds:
            metrics = {}
            for kind, values in scores.items():
                active = [item['score'] >= threshold for item in values]
                metrics[kind] = {'total': len(values), 'active': sum(active)}
                if kind in ('Save', 'Read', 'Paraphrase'):
                    metrics[kind]['correct_slot'] = sum(on and item['slot'] == slot for on, item, slot in
                                                        zip(active, values, router.assignments, strict=True))
            curve.append({'suppression': suppression, 'threshold': threshold, 'metrics': metrics, 'cosine_distributions': distributions})
    return {'dim': dim, 'seed': seed, 'device': str(mx.default_device()),
            'warmup_min_embedding_movement': min(audit['movements'].values()),
            'warmup_min_presentations': min(audit['counts'].values()), 'curve': curve}
