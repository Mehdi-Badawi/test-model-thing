import json
import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS, TitansBlock
from tmt.runtime import checkpoint
from tmt.util.validation import ValidationError


@pytest.mark.parametrize(('dtype', 'threshold'), [(mx.float32, 1e-100), (mx.float16, 0.05)])
def test_titans_fields_and_dtypes(model_settings, dtype, threshold):
    assert BLOCKS['titans'] is TitansBlock
    config = {**model_settings, 'block': 'titans', 'titans_surprise_threshold': threshold}
    block = TitansBlock(config, {'vocab': 257})
    assert block.fields() == ('M', 'S', 'prevkey')
    assert block.dynamicfields == ()
    assert block.create_schema() == {
        'M': ((4, 4), mx.float32), 'S': ((4, 4), mx.float32), 'prevkey': ((4,), mx.float32),
    }
    assert set(block.fields()).isdisjoint(dict(util.tree_flatten(block.trainable_parameters())))
    x = mx.ones((4,), dtype = dtype)
    output, state, _ = block({'x': x, 'enc': x}, block.probe())
    block.validate_output(output, x, state)
    assert mx.array_equal(output, x).item()
    assert mx.array_equal(state['M'], block.M).item()


def test_titans_online_state_and_determinism(model_init, model_snapshot):
    model = model_init({'block': 'titans'})
    initial = model_snapshot(model)
    model.step(mx.array(65))
    assert initial == model_snapshot(model)

    def run():
        logits = []
        for token in (65, 66, 65, 67, 65):
            _, (scores, _) = model.step(mx.array(token), frozen = True)
            logits.append(scores.tolist())
        return logits

    first = run()
    assert not mx.array_equal(model.blocks[0].M, mx.zeros((4, 4))).item()
    assert not mx.array_equal(model.blocks[0].S, mx.zeros((4, 4))).item()
    warmed = model_snapshot(model)
    assert {name for name in warmed if warmed[name] != initial[name]} == {
        'runtime.0.M', 'runtime.0.S', 'runtime.0.prevkey',
    }
    model.reset()
    assert model_snapshot(model) == initial
    assert first == run()
    assert model_snapshot(model) == warmed


def test_titans_checkpoint_resume(tmp_path, model_init, model_snapshot):
    model = model_init({'block': 'titans', 'layers': 2, 'titans_surprise_threshold': 0.11})
    config = checkpoint.group_config(model.config)
    assert config['custom'] == {'titans_surprise_threshold': 0.11}
    assert checkpoint.ungroup_config(json.loads(json.dumps(config))) == model.config
    for current, target in ((65, 66), (66, 65), (65, 66)):
        model.train_step((current, target, False))
    model.step(mx.array(66), frozen = True)
    path = tmp_path / 'titans.safetensors'
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    restored, settings = checkpoint.load(path)
    assert settings == model.config
    assert model_snapshot(restored) == model_snapshot(model)

    for worker in (model, restored):
        worker.step(mx.array(65), frozen = True)
        worker.train_step((67, 68, True))
    assert model_snapshot(restored) == model_snapshot(model)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')], ids = ['nan', 'inf'])
def test_titans_save_rejects_invalid_memory(tmp_path, model_init, model_snapshot, invalid):
    model = model_init({'block': 'titans'})
    path = tmp_path / 'valid.safetensors'
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    original = model_snapshot(model)
    block = model.blocks[0]
    fields = block.snapshot()
    fields['M'] = fields['M'].at[0, 0].add(invalid)
    block.commit(fields, {})

    for destination in (path, tmp_path / 'new.safetensors'):
        with pytest.raises(ValidationError, match = 'titans M is non-finite'):
            checkpoint.save(destination, model, model.config, model.tokenizer.mergelist())
    assert list(tmp_path.iterdir()) == [path]
    restored, _ = checkpoint.load(path)
    assert model_snapshot(restored) == original


@pytest.mark.parametrize('threshold', [-0.01, 1.01, float('nan'), True])
def test_titans_invalid_threshold(model_settings, threshold):
    with pytest.raises(ValidationError, match = 'titans_surprise_threshold'):
        checkpoint.validate_config({**model_settings, 'block': 'titans', 'titans_surprise_threshold': threshold})


def test_titans_associative_gradient_and_threshold(model_init):
    model = model_init({'block': 'titans', 'titans_surprise_threshold': 0})
    block = model.blocks[0]
    key = mx.array([1., 0., 0., 0.])
    value = mx.array([0., 1., 0., 0.])
    memory = (value[:, None] * key[None, :]) * 0.99
    momentum = (value[:, None] * key[None, :]) * 0.01
    block.restore({'M': memory, 'S': momentum, 'prevkey': key})
    _, eta, theta = mx.sigmoid(block.gates(value))

    def loss(matrix):
        return 0.5 * mx.sum(mx.square(matrix @ key - value / math.sqrt(1.0 + 1e-6)))

    grad = mx.grad(loss)(memory)
    _, states, _ = block({'x': value}, block.probe())
    assert mx.allclose(states['S'], 0.5 * (theta * momentum - eta * grad)).item()
    assert loss(states['M']).item() < loss(memory).item()

    gated = model_init({'block': 'titans', 'titans_surprise_threshold': 0.2}).blocks[0]
    gated.restore(block.snapshot())
    _, gated_states, _ = gated({'x': value}, gated.probe())
    assert mx.max(mx.abs(gated_states['S'])).item() < 0.01 * mx.max(mx.abs(states['S'])).item()
    assert mx.linalg.norm(gated_states['M'] - memory).item() < mx.linalg.norm(states['M'] - memory).item()


def test_titans_outer_gradients(model_init):
    model = model_init({'block': 'titans'})
    for token in (65, 66, 65):
        model.step(mx.array(token), frozen = True)
    block = model.blocks[0]
    params = block.trainable_parameters()
    x = model.encoder(mx.array(67))

    def loss(parameters):
        block.update(parameters)
        _, state, _ = block({'x': x}, block.probe())
        # Isolate the read contribution to resolve the small alpha derivative in fp32.
        return mx.sum(mx.square(state['M'] @ state['prevkey']))

    grads = mx.grad(loss)(params)
    for name, grad in util.tree_flatten(grads):
        assert mx.all(mx.isfinite(grad)).item(), name
        assert mx.any(grad != 0).item(), name

    bias = params['gates']['bias']
    for index in range(bias.size):
        # A wider central difference avoids fp32 cancellation on Metal.
        # The original 0.02 perturbation left too little separation between the losses.
        # Keep the 2% relative tolerance and 1e-7 absolute tolerance for the slope check.
        epsilon = 0.06
        plus = loss({**params, 'gates': {'bias': bias.at[index].add(epsilon)}}).item()
        minus = loss({**params, 'gates': {'bias': bias.at[index].add(-epsilon)}}).item()
        derivative = grads['gates']['bias'][index].item()
        assert abs(derivative) > 1e-7
        assert derivative == pytest.approx((plus - minus) / (2 * epsilon), rel = 0.02, abs = 1e-7)
    block.update(params)


def test_titans_long_stream_is_finite_and_bounded(model_init):
    model = model_init({'block': 'titans', 'dim': 16})
    block = model.blocks[0]
    for start in range(0, 8192, 64):
        checks = []
        for index in range(start, start + 64):
            token = (index * 31 + (index >> 4)) % 256
            _, (logits, _) = model.step(mx.array(token), frozen = True)
            checks.append(
                mx.all(mx.isfinite(logits))
                & (mx.sum(mx.square(block.M)) <= 16.0001)
                & (mx.sum(mx.square(block.S)) <= 1.00001)
                & (mx.sum(mx.square(block.prevkey)) <= 1.00001)
            )
        assert mx.all(mx.stack(checks)).item()
