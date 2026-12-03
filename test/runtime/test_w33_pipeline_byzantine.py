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
        [sys.executable, str(SCRIPT), 'held_out', str(w33.HELDOUT_OUTPUT), '--lock', str(alias)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    assert 'error:' in proc.stderr
    assert 'Traceback' not in proc.stderr
    if flag == 'alternate':
        assert 'canonical path' in proc.stderr


def test_canonical_lock_stays_exclusive(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(w33, 'LOCK', lock)
    w33.acquire_lock(w33.DEV_SEEDS, 'dev-check')
    with pytest.raises(FileExistsError):
        w33.acquire_lock(w33.DEV_SEEDS, 'second-attempt')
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


@pytest.fixture
def protocol_paths(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    output = tmp_path / 'held_out.json'
    monkeypatch.setattr(w33, 'ROOT', tmp_path)
    monkeypatch.setattr(w33, 'LOCK', lock)
    monkeypatch.setattr(w33, 'HELDOUT_OUTPUT', output)
    return lock, output


@pytest.mark.parametrize(('case', 'message'), [
    ('missing_freeze', 'pinned freeze SHA'),
    ('wrong_freeze', 'pinned freeze SHA'),
    ('missing_output', 'output must be specified'),
    ('wrong_output', 'reserved for held_out'),
    ('missing_lock', 'canonical path'),
    ('aliased_lock', 'canonical path'),
    ('symlink_lock', 'canonical path'),
    ('workers', '4 workers'),
    ('nice', 'nice -n 10'),
    ('wrong_parent', 'HEAD\u005e == BASE'),
    ('changed_freeze', 'intact frozen files'),
    ('dirty_tree', 'clean checkout'),
    ('collision', 'output already exists'),
])
def test_direct_held_out_rejects_before_lock_or_work(case, message, protocol_paths, monkeypatch):
    lock, output = protocol_paths
    args = {'workers': 4, 'freeze_sha': w33.BASE, 'output': output, 'lock': lock}
    args.update({
        'missing_freeze': {'freeze_sha': None}, 'wrong_freeze': {'freeze_sha': 'bogus'},
        'missing_output': {'output': None}, 'wrong_output': {'output': output.with_name('other.json')},
        'missing_lock': {'lock': None}, 'aliased_lock': {'lock': lock.with_name('alias.lock')},
        'workers': {'workers': 3},
    }.get(case, {}))
    if case == 'symlink_lock':
        lock.symlink_to(lock.with_name('other.lock'))
    if case == 'collision':
        output.write_text('existing result')
    monkeypatch.setattr(w33.os, 'nice', lambda _: 9 if case == 'nice' else 10)

    def git(command, *_):
        return {
            'rev-list': f'launch {"wrong" if case == "wrong_parent" else w33.BASE}',
            'status': '?? untracked' if case == 'dirty_tree' else '',
            'diff': w33.FREEZE_FILES[0] if case == 'changed_freeze' else '',
        }[command]

    monkeypatch.setattr(w33, '_git', git)
    monkeypatch.setattr(w33, 'acquire_lock', lambda *_: pytest.fail('attempted to create held-out lock'))
    monkeypatch.setattr(w33, 'ProcessPoolExecutor', lambda **_: pytest.fail('attempted to start held-out work'))
    with pytest.raises((ValueError, FileExistsError)) as error:
        w33.run('held_out', **args)
    assert message in str(error.value)
    assert not lock.exists()


def test_cli_exits_two_if_atomic_publication_loses_race(protocol_paths, monkeypatch, capsys):
    lock, held_out = protocol_paths
    target = held_out.with_name('dev.json')

    def run_dev(mode, workers):
        assert mode == 'dev'
        target.write_text('racing result')
        return {'wall_sec': 0.0}

    monkeypatch.setattr(w33, 'run', run_dev)
    with pytest.raises(SystemExit) as error:
        runner.main(['dev', str(target), '--lock', str(lock)])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert f'error: output already exists at {target}' in stderr
    assert 'Traceback' not in stderr
    assert target.read_text() == 'racing result'
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize('nice', [13, None])
def test_report_uses_payload_metadata_from_any_commit(nice, protocol_paths, monkeypatch, capsys):
    lock, output = protocol_paths
    payload = {
        'mode': 'held_out', 'seeds': w33.HELDOUT_SEEDS, 'freeze_sha': w33.BASE,
        'workers': 4, 'wall_sec': 1.5, 'summary': {'rates': [], 'contrasts': []},
        'backbone_spread': 0.01, 'head_spread': 0.02, 'trainable_spread': 0.03,
        'cells': [{
            'cell': 'example', 'dim': 30, 'backbone_params': 20, 'eval_microbatches': 1,
            'train': {'steps': 1, 'checked_paths': 6, 'max_abs_cross_grad': 0.0, 'local_ce_params': 2},
            'arms': {'clean': {w33.FULL: {'stage_constraint_totals': [1, 2, 3]}}},
        }],
    }
    if nice is not None:
        payload['nice'] = nice
    output.write_text(json.dumps(payload))
    monkeypatch.setattr(w33, '_git', lambda *_: pytest.fail('report checked Git'))
    monkeypatch.setattr(w33, 'run', lambda *_: pytest.fail('report started work'))
    runner.main(['report', str(output), '--lock', str(lock)])
    report = capsys.readouterr().out
    assert ('4 workers, nice 13' if nice is not None else '4 workers, niceness unrecorded') in report
    assert '`HEAD^ == BASE`' in report
    assert '`report` mode can render the artifact from any commit' in report
    # Exercise the formatter independently of the four-worker held-out contract.
    runner.render_report(dict(payload, workers=2), 'hash')
    assert '2 concurrent workers' in capsys.readouterr().out


def _train_fixture(partition, backbone=w30.BACKBONE_SWA):
    seed = w33.DEV_SEEDS[0]
    config = w30.build_backbone_configs(w33.HP)[backbone]
    model = build_stack_model(config, model_seed=seed)
    bounds = d51._partition_bounds(partition, len(model.blocks))
    batch = w26.build_seed_datasets(seed, w33.HP)['batches'][:1]
    return model, config, bounds, partition, batch, seed


@pytest.mark.parametrize('partition', w33.PARTITIONS)
@pytest.mark.parametrize('backbone', tuple(w30.build_backbone_configs(w33.HP)))
def test_real_decoupled_step_checks_every_stage(partition, backbone, monkeypatch):
    verify = w33._verify_upstream_gradients
    require_finite = w33._require_finite
    upstream_counts = []
    finite_stages = []

    def record_closure_check(loss, upstream, location):
        upstream_counts.append(len(upstream))
        verify(loss, upstream, location)

    def record_finite_check(tree, description, location):
        if description == 'updated own-stage parameters':
            finite_stages.append(int(location.rsplit(' ', 1)[1]))
        require_finite(tree, description, location)

    monkeypatch.setattr(w33, '_verify_upstream_gradients', record_closure_check)
    monkeypatch.setattr(w33, '_require_finite', record_finite_check)
    args = _train_fixture(partition, backbone)
    model, config = args[:2]
    result = w33.train(*args)
    assert upstream_counts == [1, 2, 3]
    assert finite_stages == [0, 1, 2, 3]
    assert result['steps'] == 1
    assert result['checked_paths'] == 6
    assert result['max_abs_cross_grad'] == 0.0
    dim, vocab = config['dim'], model.aux['vocab']
    assert result['local_ce_params'] == 3 * (2 * dim + dim * vocab + vocab)


@pytest.mark.parametrize('leaking_stage', range(3))
def test_parameter_closure_detects_leak_in_any_upstream_tree(leaking_stage):
    upstream = [{'blocks': [{'weight': mx.array([2.0])}]} for _ in range(3)]

    def loss(traced):
        hidden = traced[leaking_stage]['blocks'][0]['weight'] * 3
        stopped_hidden, _ = w33._receive(hidden, hidden)
        return mx.sum(stopped_hidden + hidden)

    with pytest.raises(ValueError, match=f'upstream parameter gradient from stage {leaking_stage}'):
        w33._verify_upstream_gradients(loss, upstream, 'test')


@pytest.mark.parametrize('path', ['hidden', 'skip'])
def test_real_step_parameter_closure_detects_unstopped_input(path, monkeypatch):
    def receive(hidden, skip):
        if path == 'hidden':
            return hidden, mx.stop_gradient(skip)
        return mx.stop_gradient(hidden), skip

    monkeypatch.setattr(w33, '_receive', receive)
    with pytest.raises(ValueError, match=r'upstream parameter gradient from stage 0.*step 0, stage 1'):
        w33.train(*_train_fixture(w33.PARTITIONS[0]))


def test_stage_zero_checks_own_parameters(monkeypatch):
    update = w33.opt.AdamW.apply_gradients

    def nonfinite_update(self, gradients, params):
        updated = update(self, gradients, params)
        updated['head']['decode']['bias'] = updated['head']['decode']['bias'] * float('nan')
        return updated

    monkeypatch.setattr(w33.opt.AdamW, 'apply_gradients', nonfinite_update)
    with pytest.raises(ValueError, match=r'non-finite updated own-stage parameters.*step 0, stage 0'):
        w33.train(*_train_fixture(w33.PARTITIONS[0]))


def test_unstopped_boundary_has_nonzero_gradient():
    hidden, skip = mx.array([2.0]), mx.array([3.0])
    raw = mx.grad(lambda x, e: mx.sum(x * e), argnums=(0, 1))(hidden, skip)
    assert [grad.item() for grad in raw] == [3.0, 2.0]

    def stopped(x, e):
        local, local_skip = w33._receive(x, e)
        return mx.sum(local * local_skip)

    isolated = mx.grad(stopped, argnums=(0, 1))(hidden, skip)
    assert [grad.item() for grad in isolated] == [0.0, 0.0]
