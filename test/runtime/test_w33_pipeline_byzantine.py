"""Regression tests for the Wave 33 isolation and single-attempt protocol."""

import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.runtime import d51_k_scaling_hnet as d51
from tmt.runtime import w26_benchmark as w26
from tmt.runtime import w30_salience_kv_pipeline as w30
from tmt.runtime import w33_pipeline_activation_byzantine as w33


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'w33_pipeline_byzantine_run.py'
SPEC = importlib.util.spec_from_file_location('w33_runner', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_canonical_wire_and_context_binding():
    wire = w33.quantize(mx.array([0.5, 1.5, 2.5, -2.5]) / w33.SCALE)
    assert wire.dtype == mx.int64
    assert wire.tolist() == [0, 2, 2, -2]
    data = b'tmt/w33/activation/v1\0' + struct.pack('<II', 1, 1) + b'a' + struct.pack('<I', 4)
    assert w33.commitment(b'a', wire) == hashlib.sha256(data + struct.pack('<4q', 0, 2, 2, -2)).digest()
    assert w33.commitment(b'a', wire) != w33.commitment(b'b', wire)
    assert w33.commitment(b'a', wire) != w33.commitment(b'a', wire.reshape(2, 2))
    with pytest.raises(ValueError, match='out-of-range'):
        w33.quantize(mx.array([float('inf')]))


def test_stealth_preserves_norm_and_flips_a_fifth_of_energy():
    wire = mx.arange(1, 101, dtype=mx.int64)
    payload = w33.poison('stealth_0.2x', wire)
    assert mx.array_equal(mx.abs(payload), wire).item()
    energy = mx.sum(wire * wire).item()
    fraction = mx.sum(mx.where(payload < 0, wire * wire, 0)).item() / energy
    assert 0.2 <= fraction <= 0.2 + 100**2 / energy


@pytest.mark.parametrize('attack', w33.ATTACKS)
def test_verifier_separates_binding_audit_and_recovery(attack):
    honest = mx.array([100, 30, -12], dtype=mx.int64)
    for mechanism, p in w33.AUDIT_RATES.items():
        for coin in (0.05, 0.75):
            counts = w33.TransferCounts()
            calls = []

            def replica():
                calls.append(True)
                return honest

            result = w33.verified_wire(b'context', honest, attack, mechanism, lambda: coin, replica, counts)
            equivocated = attack == 'post_commit_equivocation' and mechanism != w33.UNVERIFIED
            rejected = equivocated or coin < p
            assert counts.attacked == 1
            assert counts.detected == int(rejected)
            assert counts.commitment_rejections == int(equivocated)
            assert counts.audit_rejections == int(rejected and not equivocated)
            assert counts.recovery_reexecs == int(equivocated)
            assert len(calls) == int(rejected)
            assert mx.array_equal(result, honest).item() == rejected


def test_honest_replica_drift_is_counted_as_false_rejection():
    honest = mx.array([100], dtype=mx.int64)
    counts = w33.TransferCounts()
    out = w33.verified_wire(b'context', honest, None, w33.FULL, lambda: 0.1, lambda: honest + 1, counts)
    assert out.tolist() == [101]
    assert counts.replica_checks == counts.replica_drift == counts.false_rejections == 1


@pytest.mark.parametrize('flag', ('alternate', 'cycle'))
def test_cli_lock_path_pin_returns_two_without_traceback(tmp_path, flag):
    alias = tmp_path / flag
    if flag == 'cycle':
        alias.symlink_to(alias)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), 'held_out', str(runner.HELDOUT_OUTPUT), '--lock', str(alias)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    assert 'error:' in proc.stderr
    assert 'Traceback' not in proc.stderr
    if flag == 'alternate':
        assert 'canonical path' in proc.stderr


def test_canonical_lock_stays_exclusive(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(runner, 'LOCK', lock)
    runner.acquire_lock(w33.DEV_SEEDS, 'dev-check')
    with pytest.raises(FileExistsError):
        runner.acquire_lock(w33.DEV_SEEDS, 'second-attempt')
    assert json.loads(lock.read_text())['freeze_sha'] == 'dev-check'


def test_atomic_json_refuses_collision_and_cleans_up(tmp_path):
    target = tmp_path / 'out.json'
    runner.publish_json(target, {'value': 1})
    with pytest.raises(FileExistsError):
        runner.publish_json(target, {'value': 2})
    with pytest.raises(ValueError):
        runner.publish_json(tmp_path / 'broken.json', {'value': float('nan')})
    assert json.loads(target.read_text()) == {'value': 1}
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize('partition', w33.PARTITIONS)
def test_real_decoupled_step_checks_both_inbound_paths(partition):
    seed = w33.DEV_SEEDS[0]
    config = w30.build_backbone_configs(w33.HP)[w30.BACKBONE_SWA]
    model = build_stack_model(config, model_seed=seed)
    bounds = d51._partition_bounds(partition, len(model.blocks))
    batch = w26.build_seed_datasets(seed, w33.HP)['batches'][:1]
    result = w33.train(model, config, bounds, partition, batch, seed)
    assert result['steps'] == 1
    assert result['checked_paths'] == 6
    assert result['max_abs_cross_grad'] == 0.0
    dim, vocab = config['dim'], model.aux['vocab']
    assert result['local_ce_params'] == 3 * (2 * dim + dim * vocab + vocab)


def test_unstopped_boundary_has_nonzero_gradient():
    hidden, skip = mx.array([2.0]), mx.array([3.0])
    raw = mx.grad(lambda x, e: mx.sum(x * e), argnums=(0, 1))(hidden, skip)
    assert [grad.item() for grad in raw] == [3.0, 2.0]

    def stopped(x, e):
        local, local_skip = w33._receive(x, e)
        return mx.sum(local * local_skip)

    isolated = mx.grad(stopped, argnums=(0, 1))(hidden, skip)
    assert [grad.item() for grad in isolated] == [0.0, 0.0]
