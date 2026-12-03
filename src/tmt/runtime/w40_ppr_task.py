"""Synthetic episodes, prose pools, and arm-specific training for Wave 40."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import math
from random import Random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tmt.model.w40_ppr_gate import (
    ALPHA, ARMS, CHUNK, DIM, ENTROPY_SCALE, GATE_SCALE, PARAM_COUNTS, PEAK_CENTER, RANK, RECENCY_DIVISOR, SCORE_SCALE,
    WIDTHS, RecallModel, parameter_count, validate_parameter_match,
)
from tmt.util.validation import ValidationError

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (8913001, 8913012, 8913023, 8913034, 8913045, 8913056, 8913067, 8913078)
LAGS = (48, 80, 128)
CELLS = tuple(product((1, 2), (False, True), LAGS))
PROBES = 16
BATCH = 12
UPDATES = 96
LEARNING_RATE = 0.003
LAMBDA_L1 = 1.0
LAMBDA_STAB = 0.05
PRIOR_LOGIT = -4.0
GATE_MICRO = 1_000_000
MARGIN = 0.10
WORKERS = 4

TRAIN_PROSE = (
    b'The porter stacked the crates and tied the canvas over them.',
    b'After breakfast, the sailors mended a torn gray sail.',
    b'A quiet lane ran from the mill to the wooden footbridge.',
    b'By noon the gardener cut the hedge and rinsed the shears.',
    b'He weighed the flour once, then poured it into the tin.',
    b'The night clerk slid the ledger under the brass lamp.',
)
OOD_PROSE = (
    b'A comet sheds dust that sunlight pushes into a faint tail.',
    b'Deep ocean trenches stay cold under several miles of water.',
    b'The seismograph traced a sharp wave from a distant fault.',
    b'A coral colony grows slowly by depositing calcium minerals.',
    b'In the tundra, lichen covers rocks through the short summer.',
    b'An altimeter reports height from changes in air pressure.',
    b'Beyond the dune, quartz grains bounce along the dry ground.',
    b'Solar flares disturb radio signals on the sunlit hemisphere.',
)
OOD_BYTES = sum(map(len, OOD_PROSE))
FILLER = b'     abcdefghijklmnopqrstuvwxyz0123456789:=-.,;'
CALIBRATED = 'gdn_ppr_prose_cal'
RECIPES = {
    'gdn_base': 'kg_ce+prose_nll',
    'gdn_ppr_unreg': 'kg_ce+prose_nll',
    'gdn_ppr_prose_cal': 'kg_ce+prose_nll+l1_openness+prior_logit',
    'gdn_ppr_entropy_gated': 'kg_ce+prose_nll',
}


def hyper_snapshot():
    return {
        'dim': DIM,
        'rank': RANK,
        'widths': list(WIDTHS),
        'alpha': ALPHA,
        'score_scale': SCORE_SCALE,
        'recency_divisor': RECENCY_DIVISOR,
        'chunk': CHUNK,
        'updates': UPDATES,
        'batch': BATCH,
        'lr': LEARNING_RATE,
        'lambda_l1': LAMBDA_L1,
        'lambda_stab': LAMBDA_STAB,
        'prior_logit': PRIOR_LOGIT,
        'gate_scale': GATE_SCALE,
        'peak_center': PEAK_CENTER,
        'entropy_scale': ENTROPY_SCALE,
        'gate_micro': GATE_MICRO,
        'margin': MARGIN,
        'workers': WORKERS,
        'lags': list(LAGS),
        'probes': PROBES,
        'recipes': dict(RECIPES),
    }


@dataclass(frozen=True)
class Probe:
    prefix: bytes
    choices: tuple[int, ...]
    answer: int
    latest_edge: int


def prose_pools_are_disjoint():
    if len(set(TRAIN_PROSE)) != len(TRAIN_PROSE) or len(set(OOD_PROSE)) != len(OOD_PROSE):
        return False
    if not set(TRAIN_PROSE).isdisjoint(OOD_PROSE):
        return False
    return all(train not in ood and ood not in train for train in TRAIN_PROSE for ood in OOD_PROSE)


def distractors(rng, length, sources, bridges, targets, relations):
    output = bytearray()
    while len(output) < length:
        if rng.random() < 0.33:
            output.extend((rng.choice(sources + bridges), rng.choice(relations), rng.choice(bridges + targets)))
        else:
            output.extend(rng.choices(FILLER, k=rng.randrange(1, 8)))
    return output[:length]


def make_probe(rng, hop, revised, lag, choice_index, jitter=0):
    sources = rng.sample(range(128, 144), 8)
    bridges = rng.sample(range(144, 160), 8)
    targets = rng.sample(range(160, 176), 4)
    relations = rng.sample(range(176, 184), 2)
    first, second = relations
    fresh = rng.sample(targets, 4)
    answer = targets[choice_index]
    path = fresh.index(answer)
    keys = sources if hop == 1 else bridges
    relation = first if hop == 1 else second
    old = fresh[1:] + fresh[:1] if revised else fresh
    edges = list(zip(keys[:4], [relation] * 4, old, strict=True))
    if hop == 2:
        edges.extend(zip(sources[:4], [first] * 4, bridges[:4], strict=True))
    rng.shuffle(edges)
    if revised:
        updates = list(zip(keys[:4], [relation] * 4, fresh, strict=True))
        rng.shuffle(updates)
        edges.extend(updates)
    latest = (keys[path], relation, answer)
    chain = {(sources[path], first, bridges[path]), latest} if hop == 2 else {latest}
    graph = bytearray()
    edge_end = 0
    for edge in edges:
        graph.extend(rng.choices(FILLER, k=rng.randrange(3)))
        graph.extend(edge)
        if edge in chain:
            edge_end = len(graph) - 1
    anchor = 59 + jitter
    left = anchor - edge_end
    tail = anchor + 1 + lag - 3 - left - len(graph)
    decoy_args = (sources[4:], bridges[4:], targets, relations)
    prefix = distractors(rng, left, *decoy_args) + graph + distractors(rng, tail, *decoy_args)
    prefix.extend((sources[path], first, second if hop == 2 else 184))
    return Probe(bytes(prefix), tuple(targets), answer, left + edge_end)


def cell_probes(seed):
    rng = Random(f'w40/eval/{seed}')
    return {cell: tuple(make_probe(rng, *cell, i % 4, 11 * (i // 8)) for i in range(PROBES)) for cell in CELLS}


def probe_arrays(probes):
    return (
        mx.array([list(item.prefix) for item in probes]),
        mx.array([item.choices for item in probes]),
        mx.array([item.answer for item in probes]),
    )


def scores(model, probes):
    tokens, choices, answers = probe_arrays(probes)
    logits, openness, _ = model(tokens, final_only=True, return_gate=True)
    picked = mx.argmax(mx.take_along_axis(logits[:, 0], choices, axis=1), axis=-1)
    decoded = mx.take_along_axis(choices, picked[:, None], axis=1)[:, 0]
    correct = int(mx.sum(decoded == answers).item())
    return correct, float(mx.sum(openness).item()), int(openness.size)


def accuracy(model, cells):
    results = []
    gate_sum = 0.0
    gate_n = 0
    for (hop, revised, lag), probes in cells.items():
        grouped = defaultdict(list)
        for probe in probes:
            grouped[len(probe.prefix)].append(probe)
        correct = 0
        for group in grouped.values():
            got, opened, count = scores(model, group)
            correct += got
            gate_sum += opened
            gate_n += count
        results.append(dict(hop=hop, revised=revised, lag=lag, correct=correct, n=len(probes), accuracy=correct / len(probes)))
    return results, gate_sum, gate_n


def prose_batch(frames):
    tokens = mx.array([list(b'\n' + line[:-1]) for line in frames])
    targets = mx.array([list(line) for line in frames])
    return tokens, targets


def prose_loss(model, frames):
    tokens, targets = prose_batch(frames)
    logits, openness, logit = model(tokens, final_only=False, return_gate=True)
    nll = nn.losses.cross_entropy(logits, targets, reduction='sum')
    return nll, openness, logit


def prose_bpb(model):
    grouped = defaultdict(list)
    for line in OOD_PROSE:
        grouped[len(line)].append(line)
    nll = 0.0
    gate_sum = 0.0
    gate_n = 0
    for frames in grouped.values():
        loss, openness, _ = prose_loss(model, frames)
        nll += float(loss.item())
        gate_sum += float(mx.sum(openness).item())
        gate_n += int(openness.size)
    return dict(nll=nll, bytes=OOD_BYTES, bpb=nll / (OOD_BYTES * math.log(2)), gate_sum=gate_sum, gate_n=gate_n)


def models(seed):
    result = []
    for arm in ARMS:
        mx.random.seed(seed)
        result.append(RecallModel(arm))
    counts = validate_parameter_match([parameter_count(model) for model in result])
    if counts != PARAM_COUNTS:
        raise ValidationError(f'trainable parameter counts {counts} differ from the registered arms {PARAM_COUNTS}')
    return result, counts


def _micro(total):
    return int(math.floor(float(total) * GATE_MICRO + 0.5))


def train(model, seed, updates=UPDATES):
    rng = Random(f'w40/train/{seed}')
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    calibrated = model.arm == CALIBRATED

    def loss(net, tokens, answers, prose):
        kg = nn.losses.cross_entropy(net(tokens, final_only=True)[:, 0], answers, reduction='mean')
        nll, openness, logit = prose_loss(net, [prose])
        objective = kg + nll / len(prose)
        if calibrated:
            objective = objective + LAMBDA_L1 * mx.mean(openness) + LAMBDA_STAB * mx.mean(mx.abs(logit - PRIOR_LOGIT))
        return objective

    step = nn.value_and_grad(model, loss)
    value = mx.array(0.0)
    for i in range(updates):
        lag = LAGS[i % len(LAGS)]
        jitter = rng.randrange(12)
        examples = [make_probe(rng, 1 + j % 2, bool(j // 2 % 2), lag, rng.randrange(4), jitter) for j in range(BATCH)]
        tokens, _, answers = probe_arrays(examples)
        prose = TRAIN_PROSE[rng.randrange(len(TRAIN_PROSE))]
        value, grads = step(model, tokens, answers, prose)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, value)
        if not bool(mx.isfinite(value).item()):
            raise ValidationError('non-finite training loss')
    return float(value.item())


def untrained_ppr_accuracy(model, cells):
    rows, _, _ = accuracy(model, cells)
    return sum(row['correct'] for row in rows) / sum(row['n'] for row in rows)
