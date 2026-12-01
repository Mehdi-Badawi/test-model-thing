from pathlib import Path
from runpy import run_path

import mlx.core as mx
import pytest


@pytest.fixture(scope = 'module')
def benchmark():
    return run_path(str(Path(__file__).resolve().parents[2] / 'scripts' / 'benchmark_titans.py'))


def test_titans_probe_measures_stored_matrix_only(benchmark, model_init, model_snapshot, monkeypatch):
    model = model_init({'block': 'titans'})
    block = model.blocks[0]
    key = 160
    other, target, *_ = benchmark['VALUES']
    wrapper = benchmark['PROBE']
    basis = mx.eye(4)
    embed = model.encoder.embed
    embed.weight = mx.zeros_like(embed.weight).at[key].add(basis[0]).at[target].add(basis[1])
    embed.weight = embed.weight.at[128].add(basis[2]).at[wrapper].add(basis[2])
    block.key.weight = basis
    block.gates.weight = mx.zeros_like(block.gates.weight)
    block.gates.bias = mx.zeros_like(block.gates.bias)
    decoder = model.decoder.decode
    decoder.weight = mx.zeros_like(decoder.weight).at[target].add(basis[1])
    decoder.bias = mx.zeros_like(decoder.bias).at[other].add(0.1)
    mapping = {key: target}

    assert benchmark['accuracy_arms'](model, mapping) == {'live': 0, 'reset_M': 0, 'slow_only': 0}
    for token in (128, key, target) * 2:
        model.step(mx.array(token), frozen = True)
    warmed = model_snapshot(model)

    incoming = []
    step = model.step

    def probe_step(token, *args, **kwargs):
        if token.item() == wrapper:
            incoming.append(model_snapshot(model))
        return step(token, *args, **kwargs)

    monkeypatch.setattr(model, 'step', probe_step)
    scores = benchmark['accuracy_arms'](model, mapping)
    assert scores == {'live': 100, 'reset_M': 0, 'slow_only': 0}
    live, reset = incoming
    assert live == warmed
    assert {name for name in live if live[name] != reset[name]} == {'runtime.0.M'}
    assert reset['runtime.0.M'] == mx.zeros((4, 4)).tolist()
    assert model_snapshot(model) == warmed


def test_titans_episodic_wake_freezes_slow_weights(benchmark, model_init, model_snapshot, monkeypatch, forbid_call):
    model = model_init({'block': 'titans'})
    model.train_step((65, 66, False))
    model.step(mx.array(66), frozen = True)
    snapshot = model_snapshot(model)
    monkeypatch.setattr(model, 'train_step', forbid_call)
    monkeypatch.setattr(model.optimizer, 'apply', forbid_call)

    result = benchmark['episodic_recall'](model, seed = 11)
    assert result['live']['before_pct'] == result['reset_M']['before_pct']
    assert result['slow_only']['gain_pp'] == 0
    assert result['live_minus_reset_M_pp'] == result['live']['after_pct'] - result['reset_M']['after_pct']
    assert model_snapshot(model) == snapshot
