import subprocess
import sys

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.ops import CompiledChunkedBackend, dispatch_batched_lm_head
from tmt.runtime import checkpoint, d51_local_ce_async_pipeline as pipeline, w30_unlearning as unlearning


@pytest.fixture
def showcase_model():
    config = {
        **checkpoint.DEFAULT_CONFIG,
        'dim': 8,
        'layers': 1,
        'block': 'salience_kv',
        'swa_heads': 2,
        'swa_head_dim': 4,
        'swa_window': 4,
        'kv_slots': 3,
        'ops_backend': 'compiled_chunked',
        'tie_weights': True,
        'tied_head_mode': 'partial_vocab',
        'untied_vocab_prefix': 16,
        'tied_head_alpha': 0.25,
        'tied_head_rank': 2,
    }
    with checkpoint.preserve_seed():
        checkpoint.seed(11)
        return Model(config)


def test_tied_heads_and_compiled_salience_step_batch_parity(showcase_model):
    partial = showcase_model
    partial.decoder.untied_prefix = partial.decoder.untied_prefix + 0.5
    grad_config = {key: value for key, value in partial.config.items() if key != 'untied_vocab_prefix'}
    grad = Model({**grad_config, 'tied_head_mode': 'grad_decoupled'})
    grad.decoder.bias = mx.linspace(-0.25, 0.25, grad.aux['vocab'])
    tokens = mx.array([list(range(12)), list(range(12, 24))])

    for model in (partial, grad):
        model.ops_backend = None
        eager = model.forward_batched(tokens)
        backend = CompiledChunkedBackend()
        model.ops_backend = backend
        assert model.blocks[0].fixed_backend is backend
        batch = model.forward_batched(tokens)
        assert batch.shape == (2, 12, 257)
        assert mx.allclose(batch, eager, rtol=1e-5, atol=1e-5).item()
        for lane, sequence in enumerate(tokens):
            model.reset()
            for position, token in enumerate(sequence):
                (hidden, _, _), (logits, stop) = model.step(token, frozen=True)
                direct_logits, direct_stop = model.decoder(hidden)
                assert mx.allclose(batch[lane, position], logits, rtol=1e-5, atol=1e-5).item()
                assert mx.allclose(logits, direct_logits, rtol=1e-5, atol=1e-6).item()
                assert mx.allclose(stop, direct_stop, rtol=1e-5, atol=1e-6).item()


def test_partial_vocab_checkpoint_round_trip_and_mlx_free_validation(showcase_model, tmp_path):
    model = showcase_model
    model.decoder.untied_prefix = model.decoder.untied_prefix + 0.5
    for token in mx.arange(8):
        model.step(token, frozen=True)
    path = tmp_path / 'showcase.safetensors'
    checkpoint.save(path, model, model.config, None)

    script = """
import sys
from importlib.abc import MetaPathFinder

class BlockMLX(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise AssertionError(f'checkpoint validation tried to import {fullname}')

sys.meta_path.insert(0, BlockMLX())
from tmt.runtime.checkpoint import validate_config, validate_headers

config, merges = validate_headers(sys.argv[1])
validate_config(config, check_registry=False)
assert merges is None
assert config['tied_head_mode'] == 'partial_vocab'
assert config['untied_vocab_prefix'] == 16
assert config['tied_head_alpha'] == 0.25
"""
    result = subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    restored, config = checkpoint.load(path)
    assert config == model.config
    assert mx.array_equal(restored.decoder.untied_prefix, model.decoder.untied_prefix).item()
    next_token = mx.array(8)
    expected, _ = model.step(next_token, frozen=True)[1]
    actual, _ = restored.step(next_token, frozen=True)[1]
    assert mx.allclose(actual, expected, rtol=1e-5, atol=1e-6).item()


def test_dispatched_partial_vocab_preserves_split_head_gradients(showcase_model):
    model = showcase_model
    backend = CompiledChunkedBackend()
    probe = mx.ones((2, 3, model.config['dim']))
    params = model.trainable_parameters()

    def loss(weights, *, dispatched):
        model.update(weights)
        if dispatched:
            hidden, weight, bias = model.decoder.lm_head_inputs(probe)
            return dispatch_batched_lm_head(backend, hidden, weight, bias=bias).sum()
        return model.decoder.decode(probe).sum()

    try:
        direct = mx.grad(loss)(params, dispatched=False)
        compiled = mx.grad(loss)(params, dispatched=True)
    finally:
        model.update(params)

    embedding = compiled['encoder']['embed']['weight']
    prefix = compiled['decoder']['untied_prefix']
    assert mx.all(embedding[:prefix.shape[0]] == 0).item()
    assert mx.any(embedding[prefix.shape[0]:] != 0).item()
    assert mx.any(prefix != 0).item()
    assert mx.allclose(embedding, direct['encoder']['embed']['weight'], atol=1e-6).item()
    assert mx.allclose(prefix, direct['decoder']['untied_prefix'], atol=1e-6).item()


def test_local_ce_pipeline_config_and_unlearning_causality():
    hp = pipeline.LocalCEAsyncHyperparams()
    stack = 'tmt0x7+swa'
    config = pipeline.build_stack_configs(hp, (stack,))[stack]
    assert config['block_stack'] == ('tmt0',) * 7 + ('swa',)
    assert config['swa_window'] == hp.swa_window == 24
    assert pipeline.parse_regime_name('ce_k4_1223_tau1') == ('local_ce', (1, 2, 2, 3), 1)

    model = unlearning.new_model(unlearning.DEV_SEEDS[0], unlearning.KV)
    assert model.config['dim'] == 48
    assert unlearning.causality_delta(model, tuple(range(72))) == 0.0
