from __future__ import annotations

from itertools import product
import math
import random

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import pytest

from tmt.model.blocks import BLOCKS, TMT1Block
from tmt.runtime.benchmark import CoLAHead, bpb_score, cola_rollout
from tmt.runtime.checkpoint import load, save
from tmt.util.validation import ValidationError


GATES = ('decay', 'retention_weight', 'write_bias', 'write_weight')
TRACES = ('decaytrace', 'retention_weight_trace', 'write_bias_trace', 'write_weight_trace')


def unrolled_logits(params, tokens):
    embedding = params['encoder']['embed']['weight']
    layers = params['blocks']
    states = [mx.zeros_like(layer['decay']) for layer in layers]
    decoder = params['decoder']['decode']

    # Keep every recurrent state in the graph through the final prediction.
    for token in tokens:
        x = enc = embedding[token]
        for index, layer in enumerate(layers):
            retention = mx.sigmoid(layer['decay'] + layer['retention_weight'] * enc)
            write = mx.sigmoid(layer['write_bias'] + layer['write_weight'] * enc)
            state = states[index] = retention * states[index] + write * enc
            norm = layer['norm']
            normalized = mx.fast.layer_norm(state, norm['weight'], norm['bias'], 1e-5)
            x = x + nn.silu(layer['weights']['weight'] @ normalized)

    return decoder['weight'] @ x + decoder['bias']


def unrolled_loss(params, tokens):
    logits = unrolled_logits(params, tokens[:-1])
    return mx.logsumexp(logits) - logits[tokens[-1]]


def numerical_loss(params, tokens):
    # Accumulate the scalar loss in Python double precision. Subtracting two
    # float32 losses at nearby parameter values loses precision.
    logits = unrolled_logits(params, tokens[:-1]).tolist()
    pivot = max(logits)
    log_partition = math.log(math.fsum(math.exp(logit - pivot) for logit in logits))
    return log_partition + (pivot - logits[tokens[-1]])


def test_gated_trace_matches_unrolled_bptt_and_finite_differences(monkeypatch, model_init):
    model = model_init({'block': 'tmt1', 'layers': 2, 'loss': 'ceonly'})
    params = model.trainable_parameters()
    captured = {}

    def capture(_, grads):
        captured.clear()
        captured.update(tree_flatten(grads))

    # Keep parameters fixed across timesteps so the online gradient and BPTT
    # differentiate the same loss with respect to the same parameter values.
    monkeypatch.setattr(model.optimizer, 'apply', capture)
    tokens = (65, 66, 65, 67, 68)
    bptt_error = 0.0
    for end in range(1, len(tokens)):
        loss, _ = model.train_step((tokens[end - 1], tokens[end], end == len(tokens) - 1))
        reference_loss, reference_tree = mx.value_and_grad(unrolled_loss)(params, tokens[:end + 1])
        assert loss.item() == pytest.approx(reference_loss.item(), abs = 2e-6)
        reference = dict(tree_flatten(reference_tree))
        assert captured.keys() == reference.keys()
        for name, actual in captured.items():
            assert mx.all(mx.isfinite(actual)).item(), name
            expected = reference[name]
            bptt_error = max(bptt_error, mx.max(mx.abs(actual - expected)).item())
            assert mx.allclose(actual, expected, rtol = 2e-5, atol = 2e-6).item(), name

    flat = dict(tree_flatten(params))
    gate_names = [f'blocks.{layer}.{gate}' for layer, gate in product(range(2), GATES)]
    embedding_name = 'encoder.embed.weight'
    # 65 and 66 exercise historical contributions, 67 is current, and 68
    # appears only as a target. Earlier prefixes also cover repeated token 65.
    assert mx.any(captured[embedding_name][65] != 0).item()
    assert mx.all(captured[embedding_name][68] == 0).item()
    for name in gate_names:
        assert mx.any(captured[name] != 0).item(), name

    dim = model.config['dim']
    selected = {name: [(index,) for index in range(dim)] for name in gate_names}
    selected[embedding_name] = list(product(sorted(set(tokens)), range(dim)))
    epsilon = 0.002
    finite_difference_error = bptt_finite_difference_error = 0.0
    for name, indices in selected.items():
        for index in indices:
            plus = {**flat, name: flat[name].at[index].add(epsilon)}
            minus = {**flat, name: flat[name].at[index].add(-epsilon)}
            high = numerical_loss(tree_unflatten(plus.items()), tokens)
            low = numerical_loss(tree_unflatten(minus.items()), tokens)
            numerical = (high - low) / (2.0 * epsilon)
            finite_difference_error = max(finite_difference_error, abs(captured[name][index].item() - numerical))
            bptt_finite_difference_error = max(bptt_finite_difference_error, abs(reference[name][index].item() - numerical))

    print(f'online vs BPTT max absolute gradient error: {bptt_error:.8g}')
    print(f'online vs central finite difference max absolute gradient error: {finite_difference_error:.8g}')
    print(f'BPTT vs central finite difference max absolute gradient error: {bptt_finite_difference_error:.8g}')
    assert finite_difference_error < 5e-5
    assert bptt_finite_difference_error < 5e-5


def test_gated_trace_schema_and_runtime(model_init, model_snapshot):
    model = model_init({'block': 'tmt1', 'loss': 'ceonly'})
    block = model.blocks[0]
    dim = model.config['dim']
    assert BLOCKS['tmt1'] is TMT1Block
    assert isinstance(block, TMT1Block)
    assert block.statefields == ('states',)
    assert block.tracefields == (*TRACES, 'embedids', 'embedrows')
    assert block.dynamicfields == ('embedids', 'embedrows')
    assert block.schema == {
        **{field: ((dim,), mx.float32) for field in ('states', *TRACES)},
        'embedids': ((None,), mx.int32),
        'embedrows': ((None, dim), mx.float32),
    }
    trainable = block.trainable_parameters()
    assert all(field not in trainable for field in block.fields())
    assert all(gate in trainable for gate in GATES)

    for token in (65, 66, 65):
        model.train_step((token, 67, False))
    assert block.embedids.tolist() == [65, 66]
    assert block.embedrows.shape == (2, dim)
    assert mx.all(mx.isfinite(block.embedrows)).item()

    saved = model.snapshot()
    before = model_snapshot(model)
    model.step(mx.array(90), frozen = True)
    assert not mx.array_equal(block.states, saved[0]['states']).item()
    for field in block.tracefields:
        assert mx.array_equal(getattr(block, field), saved[0][field]).item()

    model.reset()
    assert block.embedids.shape == (0,)
    assert block.embedrows.shape == (0, dim)
    for field in block.fields():
        assert mx.all(getattr(block, field) == 0).item(), field
    model.restore(saved)
    assert model_snapshot(model) == before

    for ids, message in [
        ([65, 65], 'not unique'),
        ([65], 'differ in length'),
        ([65, model.aux['vocab']], 'outside vocabulary'),
    ]:
        with pytest.raises(ValidationError, match = message):
            model.restore([{**saved[0], 'embedids': mx.array(ids, dtype = mx.int32)}])
        assert model_snapshot(model) == before


def test_gated_trace_checkpoint_eval_and_determinism(tmp_path, model_init, model_snapshot):
    overrides = {'block': 'tmt1', 'layers': 2}
    model = model_init(overrides, model_seed = 22)
    replica = model_init(overrides, model_seed = 22)
    for current, target in [(65, 66), (66, 65), (65, 67)]:
        for instance in (model, replica):
            instance.train_step((current, target, False))
    before = model_snapshot(model)
    assert model_snapshot(replica) == before

    score = bpb_score(model, [b'ABAC'], windows = (1, 2))
    assert score['full']['targets'] == 3
    assert math.isfinite(score['full']['bpb'])
    assert model_snapshot(model) == before

    path = tmp_path / 'gated.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    loaded, config = load(path)
    assert config == model.config
    assert model_snapshot(loaded) == before
    saved = loaded.snapshot()
    features = cola_rollout(loaded, b'ABAC')
    assert features.shape == (config['dim'],)
    assert CoLAHead(config)(features).shape == (2,)
    loaded.restore(saved)

    for current in (65, 67):
        for instance in (model, loaded):
            instance.train_step((current, 68, False))
        assert model_snapshot(loaded) == model_snapshot(model)


@pytest.mark.parametrize('block', ['tmt0', 'tmt1'])
@pytest.mark.parametrize('nonfinite', [math.nan, math.inf, -math.inf], ids = ['nan', 'inf', 'neg-inf'])
def test_nonfinite_trace_runtime_rejected(block, nonfinite, tmp_path, model_init, model_snapshot):
    model = model_init({'block': block, 'loss': 'ceonly'})
    model.train_step((65, 66, False))
    saved, = model.snapshot()
    before = model_snapshot(model)

    path = tmp_path / 'runtime.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    tensors, metadata = mx.load(path, return_metadata = True)

    for field, value in saved.items():
        if field == 'embedids':
            continue  # IDs are int32 and validated separately.
        corrupt = value.at[(0,) * value.ndim].add(nonfinite)
        message = f'{block} runtime field {field!r} must be finite'
        with pytest.raises(ValidationError, match = message):
            model.restore([{**saved, field: corrupt}])
        assert model_snapshot(model) == before

        mx.save_safetensors(path, {**tensors, f'm.blocks.0.{field}': corrupt}, metadata = metadata)
        with pytest.raises(ValidationError, match = message):
            load(path)


RECALL_DISTANCES = (2, 12)


def recall_data():
    # Balanced, disjoint train/test episodes shared by both models and all seeds.
    # Read the cue, ignore the distractors, then predict the cue from the query.
    rng = random.Random(6502)
    train = []
    held_out = {distance: [] for distance in RECALL_DISTANCES}
    for distance, cue in product(RECALL_DISTANCES, b'ABCD'):
        episodes = []
        seen = set()
        while len(episodes) < 12:
            distractors = bytes(rng.choices(b'jklmnopq', k = distance))
            if distractors in seen:
                continue
            seen.add(distractors)
            episodes.append(bytes([cue]) + distractors + b'?' + bytes([cue]))
        train.extend(episodes[:8])
        held_out[distance].extend(episodes[8:])
    rng.shuffle(train)
    return train, held_out


def recall_accuracy(model, episodes):
    hits = 0
    for episode in episodes:
        model.reset()
        for token in episode[:-1]:
            _, (logits, _) = model.step(mx.array(token), frozen = True)
        hits += int(mx.argmax(logits).item() == episode[-1])
    return hits / len(episodes)


@pytest.mark.parametrize('seed', [11, 22, 33])
def test_gated_trace_three_seed_smoke_comparison(seed, model_init):
    train, held_out = recall_data()
    documents = [episode for episodes in held_out.values() for episode in episodes]
    for block in ('tmt0', 'tmt1'):
        model = model_init({
            'block': block, 'loss': 'ceonly', 'dim': 32, 'layers': 2,
            'spread': 32, 'lr': (1, 1000, 0.006),
        }, model_seed = seed)
        for episode in train:
            model.reset()
            for index, (current, target) in enumerate(zip(episode, episode[1:])):
                loss, _ = model.train_step((current, target, index == len(episode) - 2))
                assert mx.isfinite(loss).item()

        bpb = bpb_score(model, documents)['full']['bpb']
        short, medium = (recall_accuracy(model, held_out[distance]) for distance in RECALL_DISTANCES)
        assert math.isfinite(bpb) and bpb > 0.0
        assert 0.0 <= short <= 1.0 and 0.0 <= medium <= 1.0
        print(f'seed={seed} block={block} recall@2={short:.4f} recall@12={medium:.4f} bpb={bpb:.6f}')
