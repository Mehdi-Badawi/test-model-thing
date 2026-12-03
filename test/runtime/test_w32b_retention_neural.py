from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import math
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest

from tmt.model.w32b_retention_neural import NeuralReader, TransitionUtility, weighted_mean
from tmt.runtime import w32b_retention_neural as bench


def test_uniform_reader_weights_include_every_real_successor():
    successors = mx.array([[1, 255, 3, 0], [66, 3, 0, 0]])
    losses = mx.reshape(mx.arange(8, dtype=mx.float32), successors.shape)
    grad = mx.grad(weighted_mean)(losses, successors)
    assert grad.tolist() == [[pytest.approx(0.2)] * 3 + [0], [pytest.approx(0.2)] * 2 + [0, 0]]
    assert weighted_mean(losses, successors).item() == pytest.approx(2.4)


def test_transition_utility_is_byte_renaming_invariant_and_causal():
    data = [b'abcd', b'abce', b'abcf', b'bbcg'] * 32
    permutation = bytes(reversed(range(256)))
    writer = TransitionUtility(data)
    renamed = TransitionUtility([stream.translate(permutation) for stream in data])
    prefix = b'abcd'
    full = prefix + b'efgg'
    scores = writer.offers([prefix], len(prefix))
    other = writer.offers([full], len(full))
    assert scores[0, -1].item() > 0.0
    assert mx.array_equal(scores, other[:, :len(prefix)]).item()
    assert mx.array_equal(scores, renamed.offers([prefix.translate(permutation)], len(prefix))).item()


def test_training_fails_if_it_reads_any_generator_annotation(monkeypatch):
    class RawOnly:
        text = b'ka kb kc kd ka kb kc kd ka kb kc kd'

        def __getattr__(self, name):
            pytest.fail(f'training accessed annotation {name}')

    def forbidden(*args, **kwargs):
        pytest.fail('Wave 31 weighted loss was invoked')

    monkeypatch.setattr(bench.w31, 'episode', lambda *args, **kwargs: RawOnly())
    for name in ('byte_weights', 'raw_cache_loss', 'next_byte_loss'):
        monkeypatch.setattr(bench.w31, name, forbidden)
    _, _, _, losses = bench.train(11, replace(bench.HP, updates=2), bench.BANK)
    assert set(losses) == {'w32', 'representation', 'distillation'}
    assert all(math.isfinite(value) for value in losses.values())


def test_reader_learns_with_independent_initial_queries_and_keys():
    mx.random.seed(33)
    reader = NeuralReader(24, 16)
    slots = mx.array([[[1, 3, 5]]])
    valid = mx.array([[[True, True, True]]])
    query = mx.array([[6]])
    stream = mx.array([[20, 11, 19, 12, 20, 13, 20, 13]])
    baseline = mx.zeros((1, 1, 24))
    assert reader(baseline, stream[:, :-1], query, slots, valid)[0, 0, 13].item() < 0.5
    opt = optim.Adam(learning_rate=0.05)
    step = nn.value_and_grad(reader, reader.representation_loss)
    for _ in range(40):
        loss, grad = step(stream)
        opt.update(reader, grad)
        mx.eval(reader.parameters(), opt.state, loss)
    positions = mx.arange(stream.shape[1] - 1)[None]
    all_slots = mx.broadcast_to(slots, (*positions.shape, 3))
    causal_valid = positions[..., None] - all_slots >= 1

    def pointer_loss():
        return reader.distillation_loss(stream, positions, all_slots, causal_valid)

    before, grad = nn.value_and_grad(reader, pointer_loss)()
    assert mx.any(grad['query']['weight'] != 0).item()
    assert mx.abs(grad['log_scale']).item() > 0.0
    for _ in range(20):
        loss, grad = nn.value_and_grad(reader, pointer_loss)()
        opt.update(reader, grad)
        mx.eval(reader.parameters(), opt.state, loss)
    assert pointer_loss().item() < before.item()
    probs = reader(baseline, stream[:, :-1], query, slots, valid)
    assert probs.sum().item() == pytest.approx(1.0)
    assert mx.argmax(probs, axis=-1).item() == 13
    assert mx.array_equal(reader(baseline, stream[:, :-1], query, slots, ~valid), mx.softmax(baseline, axis=-1)).item()


def test_all_readers_and_bank_traces_have_zero_future_delta():
    model = bench.w32.build_model(11, bench.HP)
    model.blocks[-1].sal_cur.bias = mx.full((1,), 8.0)
    reader = NeuralReader(model.encoder.embed.weight.shape[0], 16)
    raw = [b'abc\x90', b'abc\x91', b'abc\x92', b'abc\x93'] * 80
    writer = TransitionUtility(raw)
    prefix = b'abc\x90abc\x91abc\x92abc\x93' * 4
    positions = mx.arange(len(prefix))[None]
    a, b = [prefix + bytes([250]) * 10], [prefix + bytes([17]) * 22]
    first, traces = bench.read(model, writer, reader, bench.BANK, a, positions)
    second, changed = bench.read(model, writer, reader, bench.BANK, b, positions)
    for name in bench.READERS:
        assert mx.max(mx.abs(first[name] - second[name])).item() == 0.0
    for bank in bench.BANKS:
        assert mx.any(traces[bank]['valid'][:, :len(prefix)]).item()
        for field in ('score', 'index', 'valid'):
            assert mx.array_equal(traces[bank][field][:, :len(prefix)], changed[bank][field][:, :len(prefix)]).item()


def test_provenance_cannot_affect_prediction_or_traces(monkeypatch):
    ep = bench.w31.episode(random.Random(11), random.Random(22), 80, 'revised', 0.4)
    changed = replace(ep, code=(True,) * len(ep.text), definitions=(), queries=(0,),
                      answers=((ep.answers[0] + 1) % 4,), value=-1, old_value=1, obsolete=1)
    model = bench.w32.build_model(11, bench.HP)
    reader = NeuralReader(model.encoder.embed.weight.shape[0], 16)
    writer = TransitionUtility([ep.text] * 25)
    capture = []

    class ScoreOnly:
        def __init__(self, data):
            self.text = data.text
            self.data = data
            self.start_count = len(capture)

        def __getattr__(self, name):
            if len(capture) == self.start_count:
                pytest.fail(f'annotation {name} read before prediction')
            return getattr(self.data, name)

    predict = bench.predict

    def capture_prediction(*args):
        result = predict(*args)
        capture.append(result)
        return result

    def forbidden(*args, **kwargs):
        pytest.fail('learned inference invoked a training objective')

    monkeypatch.setattr(bench, 'predict', capture_prediction)
    monkeypatch.setattr(NeuralReader, 'distillation_loss', forbidden)
    monkeypatch.setattr(NeuralReader, 'representation_loss', forbidden)
    original = bench.probe_cell(model, writer, reader, bench.BANK, [ScoreOnly(ep)])
    altered = bench.probe_cell(model, writer, reader, bench.BANK, [ScoreOnly(changed)])
    for name in bench.READERS:
        assert mx.array_equal(capture[0][0][name], capture[1][0][name]).item()
    for bank in bench.BANKS:
        for field in capture[0][1][bank]:
            assert mx.array_equal(capture[0][1][bank][field], capture[1][1][bank][field]).item()
        assert original['bank'][bank]['definition_offers'] > altered['bank'][bank]['definition_offers']
        assert original['bank'][bank]['code_offers'] < altered['bank'][bank]['code_offers']


def test_lock_is_exclusive_and_publication_cannot_clobber(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.DEV_SEEDS)

    def attempt(_):
        try:
            bench.acquire_lock({'commit': 'fixture'})
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(4))) == 1
    out = tmp_path / 'published.json'
    bench.w31.publish_output(out, {'first': True})
    with pytest.raises(FileExistsError):
        bench.w31.publish_output(out, {'second': True})
    assert out.read_text() == '{\n  "first": true\n}\n'


def test_unowned_worker_cannot_start_a_held_out_fit(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', (123,))
    monkeypatch.setattr(bench, 'train', lambda *_: pytest.fail('worker started a fit'))
    with pytest.raises(ValueError, match='outside the active'):
        bench.run_job(123, bench.HP, bench.BANK)
    freeze = {'commit': 'fixture'}
    bench.acquire_lock(freeze)
    with pytest.raises(ValueError, match='requires the owning runner'):
        bench.run_job(123, bench.HP, bench.BANK, freeze)


def test_freeze_requires_committed_lf_bytes_and_clean_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.w31, 'ROOT', tmp_path)
    for name in bench.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'frozen\r\n')
    status = b''

    def git(args, *, cwd):
        assert args[0] == 'git' and cwd == tmp_path
        if args[1] == 'rev-parse':
            return (bench.BASE if args[-1] == 'HEAD^' else 'commit').encode()
        if args[1] == 'diff':
            return '\n'.join(f'A\t{name}' for name in bench.FROZEN_FILES).encode()
        if args[1] == 'show':
            return b'frozen\n'
        assert args[1] == 'status'
        return status

    monkeypatch.setattr(bench.subprocess, 'check_output', git)
    identity = bench.frozen_identity('commit')
    assert identity['lf_sha256'] == dict.fromkeys(bench.FROZEN_FILES, sha256(b'frozen\n').hexdigest())
    status = b' M tracked.py'
    with pytest.raises(ValueError, match='uncommitted'):
        bench.frozen_identity('commit')
    status = b''
    (tmp_path / bench.FROZEN_FILES[0]).write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='committed LF bytes differ'):
        bench.frozen_identity('commit')


def test_holm_inference_keeps_unavailable_pairs_in_the_family(monkeypatch):
    def metric(row, ratio, cell, name, outcome):
        if (row, ratio, cell, name, outcome) == (0, 0.40, 'revised', 'w32_neural', 'acc_given_hit'):
            return None
        return (row + 1) * ratio / 10 if name in ('learned', 'w32b') else 0.0

    monkeypatch.setattr(bench, 'seed_metric', metric)
    results = bench.paired_results(list(range(8)))
    assert {name: len(rows) for name, rows in results.items()} == {
        'recall': 24, 'unrestricted_recall': 24, 'acc_given_hit': 24, 'bank': 14, 'noninferiority': 4,
    }
    for family in results.values():
        available = sorted((row for row in family if row['p_raw'] is not None), key=lambda row: row['holm_rank'])
        assert all(row['df'] == 7 and row['n'] == 8 for row in available)
        assert all(row['ci95_low'] <= row['mean_diff'] <= row['ci95_high'] for row in available)
        adjusted = [row['p_holm'] for row in available]
        assert adjusted == sorted(adjusted)
    missing = [row for row in results['acc_given_hit'] if row['p_raw'] is None]
    assert len(missing) == 1 and missing[0]['n'] == 7 and missing[0]['p_holm'] is None


@pytest.mark.parametrize(('difference', 'adjusted_p'), [(0.0, 0), (-0.02, 1), (-0.03, 1)])
def test_noninferiority_uses_the_registered_margin_in_the_right_direction(monkeypatch, difference, adjusted_p):
    monkeypatch.setattr(bench, 'seed_metric', lambda row, ratio, cell, name, metric:
                        difference if name == 'learned' else 0.0)
    tests = bench.paired_results(list(range(8)))['noninferiority']
    assert all(row['df'] == 7 and row['null_diff'] == -0.02 and row['p_holm'] == adjusted_p for row in tests)
