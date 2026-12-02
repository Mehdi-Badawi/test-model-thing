import subprocess
import sys

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.runtime.checkpoint import DEFAULT_CONFIG


MODES = ('plain', 'rmsnorm_scale', 'lowrank_proj')


@pytest.mark.parametrize('mode', MODES)
def test_checkpoint_config_validation_without_mlx(mode):
    script = """
import sys
from importlib.abc import MetaPathFinder

class BlockMLX(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise AssertionError(f'checkpoint validation tried to import {fullname}')

assert 'mlx' not in sys.modules
sys.meta_path.insert(0, BlockMLX())

from tmt.runtime.checkpoint import DEFAULT_CONFIG, validate_config

config = {**DEFAULT_CONFIG, 'tie_weights': True, 'tied_head_mode': sys.argv[1]}
validate_config(config, check_registry=False)
"""
    result = subprocess.run([sys.executable, '-c', script, mode], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('backend', ('generic_mlx', 'compiled_chunked'))
def test_tied_head_scalar_and_batched_dispatch_parity(mode, backend):
    config = {**DEFAULT_CONFIG, 'dim': 24, 'layers': 2}
    model = Model(config, None, True, mode)
    if mode != 'plain':
        model.decoder.bias = mx.linspace(-0.25, 0.25, model.aux['vocab'])

    tokens = mx.array([[65, 66, 67, 68], [70, 71, 72, 73]])
    direct = model.forward_batched(tokens)
    batched = model.forward_batched(tokens, ops_backend=backend)
    assert batched.shape == (2, 4, 257)
    assert mx.allclose(direct, batched, rtol=1e-5, atol=1e-6).item()

    reference = []
    for lane in tokens:
        model.reset()
        logits = [model.step(token, frozen=True)[1][0] for token in lane]
        reference.append(mx.stack(logits))
    assert mx.allclose(batched, mx.stack(reference), rtol=1e-5, atol=1e-6).item()

    model.ops_backend = backend
    model.reset()
    for position, token in enumerate(tokens[0]):
        (hidden, _, _), (logits, stop) = model.step(token, frozen=True)
        expected_logits, expected_stop = model.decoder(hidden)
        assert mx.allclose(batched[0, position], logits, rtol=1e-5, atol=1e-6).item()
        assert mx.allclose(logits, expected_logits, rtol=1e-5, atol=1e-6).item()
        assert stop.shape == (1,)
        assert mx.allclose(stop, expected_stop, rtol=1e-5, atol=1e-6).item()
