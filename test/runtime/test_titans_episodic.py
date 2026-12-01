from pathlib import Path
from runpy import run_path
import tomllib

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
import pytest

from tmt.runtime import checkpoint, episodic
from tmt.util.validation import ValidationError


LEARNED = {'block': 'titans', 'titans_learned_memory': True, 'titans_surprise_threshold': 0.65, 'loss': 'ceonly'}


@pytest.fixture(scope = 'module')
def benchmark():
    return run_path(str(Path(__file__).resolve().parents[2] / 'scripts' / 'benchmark_titans_episodic.py'))


@pytest.mark.parametrize('settings', [{'block': 'tmt0'}, {'block': 'titans'}, LEARNED])
def test_batched_rollout_matches_frozen_model_step(settings, model_init, model_snapshot):
    model = model_init({**settings, 'layers': 2})
    tokens = mx.array([[10, 64, 221, 16, 32, 38, 64], [11, 65, 222, 18, 36, 39, 65]])
    initial = model_snapshot(model)
    output, states = episodic.rollout(model, tokens, episodic.initial_state(model, tokens.shape[0]))
    assert model_snapshot(model) == initial
    for index, row in enumerate(tokens.tolist()):
        model.reset()
        expected = [model.step(mx.array(token), frozen = True)[0][0] for token in row]
        assert mx.allclose(output[index], mx.stack(expected), atol = 1e-6).item()
        for block, state in zip(model.blocks, states, strict = True):
            for name in block.statefields:
                assert mx.allclose(state[name][index], getattr(block, name), atol = 1e-6).item(), name


def test_meta_gradient_reaches_support_write_and_learned_gate(model_init, model_snapshot):
    model = model_init(LEARNED)
    batch = episodic.EpisodeBatch(mx.array([[8, 64, 221, 17, 18]]), mx.array([[32, 38, 64]]), mx.array([221]))
    original = model_snapshot(model)
    (loss, state), grads = episodic.episode_value_and_grad(model, batch)
    assert mx.isfinite(loss).item()
    episodic.validate_state(model, state)
    assert model_snapshot(model) == original
    for name, grad in tree_flatten(grads):
        assert mx.all(mx.isfinite(grad)).item(), name
        assert mx.any(grad != 0).item(), name
    support_value = grads['encoder']['embed']['weight'][221]
    assert mx.linalg.norm(support_value).item() > 1e-5

    def detached_query_only(weights):
        model.encoder.embed.weight = weights
        _, context = episodic.rollout(model, batch.context, episodic.initial_state(model, 1))
        output, _ = episodic.rollout(model, batch.query, tree_map(mx.stop_gradient, context))
        logits = model.decoder.decode(output[:, -1])
        return (mx.logsumexp(logits[0]) - logits[0, 221])

    weights = model.encoder.embed.weight
    detached = mx.grad(detached_query_only)(weights)
    model.encoder.embed.weight = weights
    assert mx.array_equal(detached[221], mx.zeros_like(support_value)).item()

    block = model.blocks[0]
    for name in ('log_threshold', 'log_sharpness'):
        value = getattr(block, name)
        epsilon = 0.01
        setattr(block, name, value + epsilon)
        plus = episodic.episode_loss(model, batch, meta = True)[0].item()
        setattr(block, name, value - epsilon)
        minus = episodic.episode_loss(model, batch, meta = True)[0].item()
        setattr(block, name, value)
        derivative = grads['blocks'][0][name].item()
        assert abs(derivative) > 1e-5
        assert derivative == pytest.approx((plus - minus) / (2 * epsilon), rel = 0.04, abs = 4e-5)
    assert model_snapshot(model) == original


def test_meta_rejects_nonfinite_step_without_touching_optimizer(model_init, monkeypatch, forbid_call):
    model = model_init(LEARNED)
    model.blocks[0].log_threshold = mx.array(float('nan'))
    batch = episodic.EpisodeBatch(mx.array([[8, 64, 221]]), mx.array([[32, 38, 64]]), mx.array([221]))
    monkeypatch.setattr(model.optimizer, 'apply', forbid_call)
    with pytest.raises(ValidationError, match = 'non-finite episode loss or gradient'):
        episodic.train_episode_batch(model, batch)
    assert mx.array_equal(model.blocks[0].M, mx.zeros_like(model.blocks[0].M)).item()


def test_reset_m_changes_only_the_incoming_matrix(model_init, benchmark, monkeypatch):
    model = model_init(LEARNED)
    batch = benchmark['batch'](list(benchmark['episodes'](7, 'development', 4, 8)))
    _, state = episodic.rollout(model, batch.context, episodic.initial_state(model, 4))
    incoming = []
    rollout = episodic.rollout

    def record(model, query, state, **kwargs):
        incoming.append(state)
        return rollout(model, query, state, **kwargs)

    monkeypatch.setattr(episodic, 'rollout', record)
    assert set(episodic.query_arms(model, batch.query, state)) == {'live', 'reset_M', 'slow_only'}
    live, reset = incoming
    assert [name for name in live[0] if not mx.array_equal(live[0][name], reset[0][name]).item()] == ['M']
    assert mx.array_equal(reset[0]['M'], mx.zeros_like(live[0]['M'])).item()


def test_unseen_episodes_depend_on_meta_trained_m(model_init, model_snapshot, benchmark, monkeypatch, forbid_call):
    model = model_init({**LEARNED, 'dim': 32, 'lr': (0, 120, 0.003)}, model_seed = 7)
    generate, batch = benchmark['episodes'], benchmark['batch']
    for step in range(120):
        span = benchmark['SPANS'][step % 3]
        data = batch(list(generate(7000 + step, 'train', 32, span)))
        episodic.train_episode_batch(model, data)

    before = model_snapshot(model)
    monkeypatch.setattr(model, 'update', forbid_call)
    monkeypatch.setattr(model, 'train_step', forbid_call)
    monkeypatch.setattr(model.optimizer, 'apply', forbid_call)
    monkeypatch.setattr(mx, 'value_and_grad', forbid_call)
    for span in benchmark['SPANS']:
        data = batch(list(generate(70_007, 'development', 256, span)))
        result = benchmark['score'](model, data)
        assert result['live'] >= 35
        assert result['live'] - result['reset_M'] >= 8
        assert result['live'] - result['slow_only'] >= 8
    assert model_snapshot(model) == before


def test_episode_splits_tokens_and_pairing(benchmark):
    split_rows = {
        split: list(benchmark['episodes'](42, split, 512, 0))
        for split in benchmark['SPLITS']
    }
    for index, rows in enumerate(split_rows.values()):
        entities = {entity for row in rows for entity in row.context[1::3]}
        wrappers = {row.query[:2] for row in rows}
        for other in list(split_rows.values())[index + 1:]:
            assert entities.isdisjoint({entity for row in other for entity in row.context[1::3]})
            assert wrappers.isdisjoint({row.query[:2] for row in other})
        for row in rows:
            facts = dict(zip(row.context[1::3], row.context[2::3], strict = True))
            assert set(facts.values()) == set(benchmark['VALUES'])
            assert row.target == facts[row.query[-1]]
            assert set(row.query).isdisjoint(benchmark['VALUES'])
            assert all(type(token) is int and 0 <= token <= 255 for token in (*row.context, *row.query, row.target))
    for span in (8, 32):
        distracted = benchmark['episodes'](42, 'test', 512, span)
        for clean, noisy in zip(split_rows['test'], distracted, strict = True):
            assert noisy.context[:-span] == clean.context
            assert (noisy.query, noisy.target) == (clean.query, clean.target)
            assert set(noisy.context[-span:]) <= set(benchmark['CHATTER'])


def test_chatter_compares_paired_frozen_wakes(model_init, model_snapshot, benchmark):
    model = model_init(LEARNED)
    before = model_snapshot(model)
    seed, count = 7, 8
    clean = benchmark['episodes'](seed, 'development', count, 0, warmup = True)
    interleaved = benchmark['episodes'](seed, 'development', count, 0, warmup = True, interleave = True)
    warmup = benchmark['CHATTER_WARMUP']
    span = benchmark['CHATTER_SPAN']
    for quiet, noisy in zip(clean, interleaved, strict = True):
        assert (quiet.query, quiet.target) == (noisy.query, noisy.target)
        assert quiet.context[:warmup] == noisy.context[:warmup]
        for index in range(len(benchmark['VALUES'])):
            start = warmup + index * (3 + span)
            assert noisy.context[start : start + 3] == quiet.context[warmup + index * 3 : warmup + (index + 1) * 3]
            assert noisy.context[start + 3 : start + 3 + span] == quiet.context[:span]
    results = benchmark['chatter_scores'](model, seed, 'development', count)
    assert results['threshold=0.0']['fact gate'] == results['threshold=0.0']['chatter gate'] == 1.0
    assert 0 < results['learned gate']['chatter gate'] < 1
    assert model_snapshot(model) == before


def test_synthetic_benchmark_is_part_of_mit_package():
    root = Path(__file__).resolve().parents[2]
    assert tomllib.loads((root / 'pyproject.toml').read_text(encoding = 'utf-8'))['project']['license'] == 'MIT'
    assert (root / 'LICENSE.md').is_file()


@pytest.mark.parametrize('field', ['M', 'S', 'prevkey'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), 100.0], ids = ['nan', 'inf', 'overbound'])
def test_learned_titans_validates_runtime_on_save_load_and_restore(
    field, invalid, model_init, model_snapshot, tmp_path,
):
    model = model_init({**LEARNED, 'layers': 2})
    model.step(mx.array(64), frozen = True)
    model.step(mx.array(221), frozen = True)
    path = tmp_path / 'learned.safetensors'
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    saved = model_snapshot(model)
    restored, config = checkpoint.load(path)
    assert config == model.config
    assert model_snapshot(restored) == saved

    snapshot = model.snapshot()
    snapshot[0]['prevkey'] = mx.zeros_like(snapshot[0]['prevkey'])
    snapshot[1][field] = mx.full(snapshot[1][field].shape, invalid)
    err = f'titans {field} is non-finite or exceeds its norm bound'
    with pytest.raises(ValidationError, match = err):
        model.restore(snapshot)
    assert model_snapshot(model) == saved
    with pytest.raises(ValidationError, match = err):
        model.blocks[1].restore(snapshot[1])

    tensors, metadata = mx.load(path, return_metadata = True)
    bad_path = tmp_path / 'corrupted.safetensors'
    tensors[f'm.blocks.1.{field}'] = snapshot[1][field]
    mx.save_safetensors(bad_path, tensors, metadata = metadata)
    with pytest.raises(ValidationError, match = err):
        checkpoint.load(bad_path)

    model.blocks[1].commit(snapshot[1], {})
    with pytest.raises(ValidationError, match = err):
        checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    restored, _ = checkpoint.load(path)
    assert model_snapshot(restored) == saved
