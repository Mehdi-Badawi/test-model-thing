from __future__ import annotations

import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.model import WindowMetrics
from tmt.util.validation import ValidationError


def capture_gradients(monkeypatch, model, *, update=True):
    captured = []
    apply = model.optimizer.apply

    def capture(model, grads):
        arrays = dict(util.tree_flatten(grads))
        mx.eval(arrays)
        captured.append(arrays)
        if update:
            apply(model, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)
    return captured


@pytest.mark.parametrize('block_name', ['tmt0', 'tmt1'])
def test_single_token_window_is_exact(monkeypatch, model_init, model_snapshot, block_name):
    scalar = model_init({'layers': 2, 'block': block_name})
    windowed = model_init({'layers': 2, 'block': block_name, 'batch_size': 1, 'seq_len': 1})
    scalar_grads = capture_gradients(monkeypatch, scalar)
    window_grads = capture_gradients(monkeypatch, windowed)

    for current, target in [(65, 66), (66, 65), (65, 256)]:
        terms = {}
        loss, (logits, stop) = scalar.train_step((current, target, target == 256), terms)
        metrics = WindowMetrics()
        packed_loss, (packed_logits, packed_stop) = windowed.train_window([[current]], [[target]], metrics)
        for expected, actual in [(loss, packed_loss), (logits, packed_logits[0, 0]), (stop, packed_stop[0, 0])]:
            assert mx.array_equal(expected, actual).item()
        assert metrics.components == terms
        assert metrics.nll_sum == (0.0 if target == 256 else terms['crossentropy'])
        assert scalar_grads[-1].keys() == window_grads[-1].keys()
        for key, expected in scalar_grads[-1].items():
            assert mx.array_equal(expected, window_grads[-1][key]).item(), key
        assert model_snapshot(scalar) == model_snapshot(windowed)


@pytest.mark.parametrize('batch_size', [1, 3])
@pytest.mark.parametrize('loss', ['ceonly', 'tmt0'])
@pytest.mark.parametrize('block_name', ['tmt0', 'tmt1'])
def test_window_gradients_match_full_recurrence(monkeypatch, model_init, batch_size, loss, block_name):
    settings = {'layers': 2, 'loss': loss, 'batch_size': batch_size, 'seq_len': 3, 'block': block_name}
    model = model_init(settings)
    reference = model_init(settings)
    gradients = capture_gradients(monkeypatch, model, update=False)

    past = [[65, 65], [71, 76, 79], [82]][:batch_size]
    current = [[67, 65, 67], [71], []][:batch_size]
    targets = [[65, 67, 256], [72], []][:batch_size]
    resets = [False, True, False][:batch_size]
    count = sum(map(len, current))
    model.train_window(past, past)
    metrics = WindowMetrics()
    packed_loss, (logits, stop) = model.train_window(current, targets, metrics, reset=resets)

    def objective(parameters):
        reference.update(parameters)
        total = mx.array(0.0)
        nll_sum = mx.array(0.0)
        for history, tokens, expected, reset in zip(past, current, targets, resets):
            history = [] if reset else history
            states = [mx.zeros_like(block.states) for block in reference.blocks]
            for position, token in enumerate(history + tokens):
                x = enc = reference.encoder(mx.array(token))
                for index, block in enumerate(reference.blocks):
                    if block_name == 'tmt1':
                        retention = mx.sigmoid(block.decay + block.retention_weight * enc)
                        write = mx.sigmoid(block.write_bias + block.write_weight * enc)
                        states[index] = retention * states[index] + write * enc
                    else:
                        states[index] = mx.sigmoid(block.decay) * states[index] + enc
                    x = x + block.silu(block.weights(block.norm(states[index])))
                if position < len(history):
                    continue

                target = expected[position - len(history)]
                output, _ = reference.decoder(x)
                terms = {}
                total += reference.loss.loss({
                    'x': x, 'output': output, 'target': mx.array(target),
                    'target_emb': mx.stop_gradient(reference.encoder(mx.array(target)))
                }, terms)
                if target != 256:
                    nll_sum += terms[reference.loss.nll]
        return total / count, nll_sum

    (expected_loss, expected_nll), expected = mx.value_and_grad(objective)(reference.trainable_parameters())
    assert logits.shape == (batch_size, 3, 257)
    assert stop.shape == (batch_size, 3, 1)
    assert packed_loss.item() == pytest.approx(expected_loss.item(), abs=2e-6)
    assert metrics.nll_sum == pytest.approx(expected_nll.item(), abs=2e-6)
    for key, value in util.tree_flatten(expected):
        assert mx.allclose(gradients[-1][key], value, atol=2e-6, rtol=1e-5).item(), key

    for block in model.blocks:
        decay = mx.sigmoid(block.decay)
        expected_fields = {field: [] for field in block.batchfields}
        pairs, rows = [], []
        for lane, (history, tokens, reset) in enumerate(zip(past, current, resets)):
            previous = mx.zeros_like(decay)
            traces = {field: mx.zeros_like(decay) for field in block.batchfields if field != 'states'}
            compact = {}
            for token in ([] if reset else history) + tokens:
                enc = model.encoder(mx.array(token))
                if block_name == 'tmt1':
                    retention = mx.sigmoid(block.decay + block.retention_weight * enc)
                    write = mx.sigmoid(block.write_bias + block.write_weight * enc)
                    dr = retention * (1.0 - retention) * previous
                    dw = write * (1.0 - write) * enc
                    local = (dr, dr * enc, dw, dw * enc)
                    enc_derivative = write + dr * block.retention_weight + dw * block.write_weight
                else:
                    retention, write = decay, 1.0
                    local = (retention * (1.0 - retention) * previous,)
                    enc_derivative = 1.0
                traces = {field: retention * value + additional
                          for (field, value), additional in zip(traces.items(), local, strict=True)}
                previous = retention * previous + write * enc
                compact = {key: retention * value for key, value in compact.items()}
                compact[token] = compact.get(token, mx.zeros_like(decay)) + enc_derivative
            for field, value in {'states': previous, **traces}.items():
                expected_fields[field].append(value)
            pairs.extend((lane, token) for token in compact)
            rows.extend(compact.values())

        actual_ids = block.embedids.tolist()
        actual_keys = [tuple(pair) for pair in actual_ids] if batch_size > 1 else [(0, token) for token in actual_ids]
        assert set(actual_keys) == set(pairs)
        for key, row in zip(pairs, rows):
            assert mx.allclose(block.embedrows[actual_keys.index(key)], row, atol=2e-6).item()
        for name, expected in expected_fields.items():
            expected = mx.stack(expected) if batch_size > 1 else expected[0]
            assert mx.allclose(getattr(block, name), expected, atol=2e-6).item()


def test_multilane_reset_restore_and_reproducibility(monkeypatch, model_init, model_snapshot):
    config = {'batch_size': 2, 'seq_len': 3, 'layers': 2}
    first, second = model_init(config), model_init(config)
    gradients = capture_gradients(monkeypatch, first)
    initial = model_snapshot(first)
    for model in (first, second):
        for current, target in [([[65, 65], [65]], [[66, 67], [66]]), ([[68], [69, 70]], [[256], [70, 71]])]:
            loss, _ = model.train_window(current, target)
            assert math.isfinite(loss.item())

    assert model_snapshot(first) == model_snapshot(second)
    for value in gradients[-1].values():
        assert mx.all(mx.isfinite(value)).item()
    for group in ('blocks.', 'encoder.', 'decoder.'):
        assert any(mx.any(value != 0).item() for key, value in gradients[-1].items() if key.startswith(group))
        assert any(value != initial[key] for key, value in model_snapshot(first).items()
                   if key.startswith(f'parameters.{group}'))

    before = model_snapshot(first)
    snapshot = first.snapshot()
    first.reset(batch_size=2)
    for block in first.blocks:
        assert block.states.shape == block.decaytrace.shape == (2, 4)
        assert block.embedids.shape == (0, 2)
        assert block.embedrows.shape == (0, 4)
        assert mx.all(block.states == 0).item() and mx.all(block.decaytrace == 0).item()
    first.reset()
    first.restore(snapshot)
    assert model_snapshot(first) == before

    for model in (first, second):
        model.train_window([[65], [65]], [[66], [66]])
    assert model_snapshot(first) == model_snapshot(second)


def test_repeated_tokens_accumulate_deterministically(model_init):
    # Many copies of the same token exercise CUDA scatter contention in both
    # direct encoder gradients and cross-window eligibility.
    models = [model_init({'dim': 64, 'layers': 2, 'batch_size': 32, 'seq_len': 16}) for _ in range(2)]
    for model in models:
        for step in range(3):
            inputs = [[65 + (lane + token + step) % 3 for token in range(16)] for lane in range(32)]
            targets = [[65 + (lane + token + step + 1) % 3 for token in range(16)] for lane in range(32)]
            model.train_window(inputs, targets)

    left, right = [dict(util.tree_flatten((model.parameters(), model.optimizer.opt.state))) for model in models]
    assert left.keys() == right.keys()
    for name, expected in left.items():
        assert mx.array_equal(expected, right[name]).item(), name


@pytest.mark.parametrize(('ids', 'rows', 'message'), [
    ([[0, 65], [0, 65]], 2, 'not unique'),
    ([[2, 65]], 1, 'lane outside batch'),
    ([[1, 257]], 1, 'id outside vocabulary'),
    ([[0, 65]], 2, 'differ in length'),
    ([65], 1, 'non-matching shape'),
])
def test_invalid_batched_runtime(model_init, ids, rows, message):
    model = model_init({'batch_size': 2, 'layers': 2})
    model.reset(batch_size=2)
    snapshot = model.snapshot()
    snapshot[1]['embedids'] = mx.array(ids, dtype=mx.int32)
    snapshot[1]['embedrows'] = mx.zeros((rows, 4))
    with pytest.raises(ValidationError, match=message):
        model.blocks[1].validate_runtime(snapshot[1])
    with pytest.raises(ValidationError, match=message):
        model.restore(snapshot)
    assert all(block.embedids.size == 0 for block in model.blocks)


@pytest.mark.parametrize(('current', 'target', 'reset', 'message'), [
    ([[65]], [[66]], None, 'batch_size lanes'),
    ([[], []], [[], []], None, 'window length'),
    ([[65, 66, 67], []], [[66, 67, 68], []], None, 'window length'),
    ([[65], []], [[], []], None, 'lengths differ'),
    ([[257], []], [[66], []], None, 'outside vocabulary'),
    ([[65], []], [[66], []], [True], 'one boolean'),
])
def test_invalid_window(model_init, current, target, reset, message):
    model = model_init({'batch_size': 2, 'seq_len': 2})
    with pytest.raises(ValidationError, match=message):
        model.train_window(current, target, reset=reset)
    assert model.optimizer.opt.state['step'].item() == 0
