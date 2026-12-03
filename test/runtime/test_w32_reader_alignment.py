from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import math
import random

import mlx.core as mx
import pytest

from tmt.model.w32_reader_alignment import aligned_log_probs, next_byte_loss, uniform_byte_weights, uniform_cache_loss
from tmt.runtime import w32_reader_alignment as bench


def test_every_real_target_has_weight_one():
    tokens = mx.array([[9, 9, 32, 1, 0], [9, 255, 1, 0, 0]])
    targets = tokens[:, 1:]
    assert uniform_byte_weights(targets).tolist() == [[1, 1, 1, 0], [1, 1, 0, 0]]
    logits = mx.zeros((*targets.shape, 256))
    grad = mx.grad(next_byte_loss)(logits, tokens)
    assert mx.all(grad[:, :, 42] == uniform_byte_weights(targets) / (5 * 256)).item()
    assert next_byte_loss(logits, tokens).item() == pytest.approx(math.log(256))


def test_cache_loss_uses_uniform_targets_and_only_relative_lags():
    tokens = bench.w31.pad_tokens([b'a1xxa2xxxxa2'])
    renamed = bench.w31.pad_tokens([b'QmyyQvyyyyQv'])
    padded = mx.pad(tokens, [(0, 0), (0, 7)])

    def objective(scores, ids):
        return uniform_cache_loss(scores, ids, window=3, cutoff=0.0)

    scores = mx.zeros(tokens[:, :-1].shape)
    value, grad = mx.value_and_grad(objective)(scores, tokens)
    assert value.item() == objective(scores, renamed).item()
    assert value.item() == pytest.approx(objective(mx.pad(scores, [(0, 0), (0, 7)]), padded).item())
    assert grad[0, 1].item() > 0
    assert grad[0, 5].item() < 0


@pytest.mark.parametrize('relaxed', [False, True])
def test_training_forces_failure_on_any_episode_annotation(monkeypatch, relaxed):
    class RawOnly:
        text = b'ka plain bytes and words ka outside the window ka'

        def __getattr__(self, name):
            pytest.fail(f'training accessed annotation {name}')

    def forbidden(*args, **kwargs):
        pytest.fail('Wave 31 weighted loss was invoked')

    monkeypatch.setattr(bench.w31, 'episode', lambda *args, **kwargs: RawOnly())
    monkeypatch.setattr(bench.w31, 'byte_weights', forbidden)
    monkeypatch.setattr(bench.w31, 'raw_cache_loss', forbidden)
    monkeypatch.setattr(bench.w31, 'next_byte_loss', forbidden)
    hp = replace(bench.HP, updates=1, batch_mult=1)
    streams = next(bench.w31.train_batches(11, hp))
    model = bench.build_model(11, hp)
    before = model.blocks[-1].sal_cur.weight
    assert math.isfinite(bench.train_update(model, streams, hp, relaxed=relaxed))
    assert mx.any(before != model.blocks[-1].sal_cur.weight).item()
    with pytest.raises(TypeError, match='raw non-NUL byte streams'):
        bench.train_update(model, [RawOnly()], hp, relaxed=relaxed)


def test_copy_reader_uses_newest_live_matching_slot_for_any_byte():
    tokens = mx.array([list(b'ka!kb!kx!kq')])
    positions = mx.array([[9, 10]])
    logits = mx.zeros((1, 2, 257))
    slots = mx.broadcast_to(mx.array([[4, 1, 7, 0]]), (1, tokens.size, 4))
    live = mx.broadcast_to(mx.array([[True, True, False, True]]), slots.shape)
    output = aligned_log_probs(logits, tokens, positions, slots, live)
    assert mx.argmax(output[:, 0], axis=-1).item() == ord('b')
    assert mx.exp(output[0, 0, ord('b')]).item() == pytest.approx(0.9 + 0.1 / 257)
    assert mx.allclose(output[:, 1], mx.array(-math.log(257))).item()
    assert mx.allclose(mx.exp(output).sum(axis=-1), mx.array(1.0)).item()


def test_future_bytes_do_not_change_either_reader_or_bank():
    model = bench.build_model(11, bench.HP)
    block = model.blocks[-1]
    block.sal_cur.bias = mx.full((1,), 8.0)
    rng = random.Random(33)
    prefix = bytes(rng.randrange(95, 100) for _ in range(61))
    positions = mx.arange(len(prefix))[None]
    a = bench.w31.pad_tokens([prefix + b'A' * 20])
    b = bench.w31.pad_tokens([prefix + b'B' * 31])
    logits, trace = bench.read(model, a, positions)
    other, other_trace = bench.read(model, b, positions)
    assert mx.any(trace['valid'][:, :61]).item()
    for reader in bench.READERS:
        assert mx.max(mx.abs(logits[reader] - other[reader])).item() == 0.0
    for key in ('index', 'valid', 'score'):
        assert mx.array_equal(trace[key][:, :61], other_trace[key][:, :61]).item()
    relaxed, _ = bench.w31.forward(model, a, positions, relaxed=True)
    other_relaxed, _ = bench.w31.forward(model, b, positions, relaxed=True)
    assert mx.max(mx.abs(relaxed - other_relaxed)).item() == 0.0


def test_eval_scores_provenance_after_byte_only_read(monkeypatch):
    class RawPrefix(bytes):
        def __getattr__(self, name):
            pytest.fail(f'prediction accessed annotation {name}')

    ep = bench.w31.episode(random.Random(11), random.Random(22), 80, 'revised', 0.4)
    prefix = ep.text[:ep.queries[0] + 1]
    altered = replace(ep, code=(True,) * len(ep.text), definitions=(), queries=(0,),
                      answers=((ep.answers[0] + 1) % 4,), value=-1, old_value=-1, obsolete=2)
    model = bench.build_model(11, bench.HP)
    for name in ('train_update', 'next_byte_loss', 'uniform_cache_loss', 'write_budget_loss'):
        monkeypatch.setattr(bench, name, lambda *_: pytest.fail('prediction invoked training'))
    with pytest.raises(TypeError, match='raw non-NUL byte streams'):
        bench.predict(model, [RawPrefix(prefix)])
    predict = bench.predict
    observed = []
    prediction_complete = False

    class ScoringOnly:
        def __init__(self, episode):
            self.text = episode.text
            self.episode = episode

        def __getattr__(self, name):
            if not prediction_complete:
                pytest.fail(f'evaluation accessed annotation {name} before prediction')
            return getattr(self.episode, name)

    def capture(model_arg, prefixes):
        nonlocal prediction_complete
        assert prefixes == [prefix]
        outputs = predict(model_arg, prefixes)
        observed.append(outputs)
        prediction_complete = True
        return outputs

    monkeypatch.setattr(bench, 'predict', capture)
    original = bench.probe_cell(model, [ScoringOnly(ep)])
    prediction_complete = False
    changed = bench.probe_cell(model, [ScoringOnly(altered)])
    first, second = observed
    assert original['bank']['definition_offers'] > changed['bank']['definition_offers']
    assert original['bank']['code_offers'] < changed['bank']['code_offers']
    for i in (0, 1):
        for key in first[i]:
            assert mx.array_equal(first[i][key], second[i][key]).item()
    assert mx.array_equal(first[2], second[2]).item()


def test_simultaneous_attempts_cannot_reuse_the_lock(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.DEV_SEEDS)

    def attempt(_):
        try:
            bench.acquire_lock({'commit': 'fixture'})
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(4))) == 1
    assert lock.read_text().endswith('\n}\n')


def test_freeze_requires_exact_additions_clean_head_and_lf_digests(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.w31, 'ROOT', tmp_path)
    for name in bench.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'frozen\r\n')
    status = ''

    def git(args, *, cwd, text):
        assert args[0] == 'git' and cwd == tmp_path and text
        if args[1] == 'rev-parse':
            return bench.BASE if args[-1] == 'HEAD^' else 'freeze'
        if args[1] == 'diff':
            return '\n'.join(f'A\t{name}' for name in bench.FROZEN_FILES)
        assert args[1] == 'status'
        return status

    monkeypatch.setattr(bench.subprocess, 'check_output', git)
    assert bench.frozen_identity('freeze') == dict(
        commit='freeze', lf_sha256=dict.fromkeys(bench.FROZEN_FILES, sha256(b'frozen\n').hexdigest()),
    )
    status = ' M ' + bench.FROZEN_FILES[0]
    with pytest.raises(ValueError, match='uncommitted'):
        bench.frozen_identity('freeze')


def test_holm_keeps_full_family_and_df_for_complete_pairs(monkeypatch):
    def metric(row, ratio, cell, reader, outcome):
        if outcome == 'acc_given_hit' and ratio == 0.4 and cell == 'revised' and row == 0:
            return None
        return (row + 1) * ratio / 10 if reader == 'aligned' else 0

    monkeypatch.setattr(bench, 'seed_metric', metric)
    results = bench.paired_results(list(range(8)))
    for family in results.values():
        assert len(family) == 12
        available = sorted((row for row in family if row['p_raw'] is not None), key=lambda row: row['holm_rank'])
        assert all(row['df'] == 7 and row['n'] == 8 for row in available)
        assert all(row['ci95_low'] <= row['mean_diff'] <= row['ci95_high'] for row in available)
        assert all('holm_ci_low' not in row for row in available)
        adjusted = [row['p_holm'] for row in available]
        assert adjusted == sorted(adjusted)
    absent = next(row for row in results['acc_given_hit'] if row['p_raw'] is None)
    assert absent['n'] == 7 and absent['p_holm'] is None
