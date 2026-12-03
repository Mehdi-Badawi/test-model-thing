"""Synthetic byte episodes and training shared by all four Wave 38b arms."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from random import Random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.w38b_kg_ppr import ARMS, PARAM_COUNTS, RecallModel, parameter_count, validate_parameter_match
from tmt.util.validation import ValidationError

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)
LAGS = (48, 80, 128)
CELLS = tuple(product((1, 2), (False, True), LAGS))
PROBES = 16
BATCH = 12
UPDATES = 96
LEARNING_RATE = 0.003

TRAIN_PROSE = (
    b'The shopkeeper counted the coins and wrapped the loaf in paper.',
    b'Before supper, the children carried a bench out into the yard.',
    b'A narrow street led past the bakery to a small stone square.',
    b'At dusk the baker swept the floor and closed the wooden door.',
    b'She counted the apples twice, then packed them into a basket.',
    b'The new clerk placed the receipt beside the brown paper bag.',
)
OOD_PROSE = (
    b'An octopus can change its skin texture as it moves over rock.',
    b'Cold currents carry nutrients to the surface along the coast.',
    b'The antenna recorded a faint pulse from beyond the horizon.',
    b'A glacier leaves behind ridges of gravel as the ice retreats.',
    b'In the estuary, salt water mixes with runoff from the river.',
    b'A magnetometer measures variations in the surrounding field.',
    b'Beneath the reef, small fish hide in crevices during daylight.',
    b'Wind erosion gradually exposes the layers of ancient sediment.',
)
OOD_BYTES = sum(map(len, OOD_PROSE))
FILLER = b'     abcdefghijklmnopqrstuvwxyz0123456789:=-.,;'


@dataclass(frozen=True)
class Probe:
    prefix: bytes
    choices: tuple[int, ...]
    answer: int
    latest_edge: int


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
    for edge in edges:
        graph.extend(rng.choices(FILLER, k=rng.randrange(3)))
        graph.extend(edge)
        if edge in chain:
            edge_end = len(graph) - 1
    # Prefix length is common within each lag. Decoys share the byte format and
    # answer vocabulary but cannot overwrite any queried source or bridge.
    anchor = 59 + jitter
    left = anchor - edge_end
    tail = anchor + 1 + lag - 3 - left - len(graph)
    decoy_args = (sources[4:], bridges[4:], targets, relations)
    prefix = distractors(rng, left, *decoy_args) + graph + distractors(rng, tail, *decoy_args)
    prefix.extend((sources[path], first, second if hop == 2 else 184))
    return Probe(bytes(prefix), tuple(targets), answer, left + edge_end)


def cell_probes(seed):
    rng = Random(f'w38b/eval/{seed}')
    return {cell: tuple(make_probe(rng, *cell, i % 4, 11 * (i // 8)) for i in range(PROBES)) for cell in CELLS}


def probe_arrays(probes):
    return (
        mx.array([list(item.prefix) for item in probes]),
        mx.array([item.choices for item in probes]),
        mx.array([item.answer for item in probes]),
    )


def scores(model, probes):
    tokens, choices, answers = probe_arrays(probes)
    logits = model(tokens, final_only=True)[:, 0]
    picked = mx.argmax(mx.take_along_axis(logits, choices, axis=1), axis=-1)
    decoded = mx.take_along_axis(choices, picked[:, None], axis=1)[:, 0]
    return int(mx.sum(decoded == answers).item())


def accuracy(model, cells):
    results = []
    for (hop, revised, lag), probes in cells.items():
        grouped = defaultdict(list)
        for probe in probes:
            grouped[len(probe.prefix)].append(probe)
        correct = sum(scores(model, group) for group in grouped.values())
        results.append(dict(hop=hop, revised=revised, lag=lag, correct=correct, n=len(probes), accuracy=correct / len(probes)))
    return results


def prose_loss(model, frames):
    tokens = mx.array([list(b'\n' + line[:-1]) for line in frames])
    targets = mx.array([list(line) for line in frames])
    return nn.losses.cross_entropy(model(tokens, final_only=False), targets, reduction='sum')


def prose_bpb(model):
    import math

    grouped = defaultdict(list)
    for line in OOD_PROSE:
        grouped[len(line)].append(line)
    nll = sum(float(prose_loss(model, frames).item()) for frames in grouped.values())
    return dict(nll=nll, bytes=OOD_BYTES, bpb=nll / (OOD_BYTES * math.log(2)))


def models(seed):
    result = []
    for arm in ARMS:
        mx.random.seed(seed)
        result.append(RecallModel(arm))
    counts = validate_parameter_match([parameter_count(model) for model in result])
    if counts != PARAM_COUNTS:
        raise ValidationError('trainable parameter counts differ from the registered arms')
    return result, counts


def train(model, seed, updates=UPDATES):
    rng = Random(f'w38b/train/{seed}')
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)

    def loss(net, tokens, answers, prose):
        kg = nn.losses.cross_entropy(net(tokens, final_only=True)[:, 0], answers, reduction='mean')
        return kg + prose_loss(net, [prose]) / len(prose)

    step = nn.value_and_grad(model, loss)
    for i in range(updates):
        lag = LAGS[i % len(LAGS)]
        jitter = rng.randrange(12)
        examples = [make_probe(rng, 1 + j % 2, bool(j // 2 % 2), lag, rng.randrange(4), jitter) for j in range(BATCH)]
        tokens, _, answers = probe_arrays(examples)
        value, grads = step(model, tokens, answers, TRAIN_PROSE[rng.randrange(len(TRAIN_PROSE))])
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, value)
        if not bool(mx.isfinite(value).item()):
            raise ValidationError('non-finite training loss')
    return float(value.item())


def routing_probe(model, seed):
    """Differentiate the gated KV branch alone, isolating it from direct reinjection."""
    probes = cell_probes(seed)[2, True, 80][:4]
    tokens, _, answers = probe_arrays(probes)

    def kv_only(net):
        spans, hidden = net.encode(tokens)
        _, kv = net.retrieval(spans, hidden, True)
        return nn.losses.cross_entropy(net.decoder(kv[:, 0]), answers, reduction='mean')

    _, gradients = nn.value_and_grad(model, kv_only)(model)
    selected = ('ppr.source.weight', 'ppr.destination.weight', 'ppr.relation.weight',
                'ppr.value.weight', 'ppr.gate.weight', 'ppr.depth.weight',
                'kv.q_proj.weight', 'kv.k_proj.weight', 'kv.v_proj.weight', 'kv.sal_cur.weight', 'kv.mem_bias')
    flat = dict(tree_flatten(gradients))
    return {name: float(mx.linalg.norm(flat[name]).item()) for name in selected}
