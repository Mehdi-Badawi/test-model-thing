from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tmt.runtime import checkpoint, runtime
from tmt.util.validation import ValidationError


def _inputs(tmp_path, grid):
    train = tmp_path / 'train'
    train.mkdir()
    (train / 'a.txt').write_bytes(b'abcd')
    (train / 'b.txt').write_bytes(b'tmt')
    held = tmp_path / 'held.txt'
    held.write_bytes(b'parallel')
    config = tmp_path / 'model.json'
    checkpoint.write_json(config, checkpoint.group_config({
        **checkpoint.DEFAULT_CONFIG, 'dim': 4, 'layers': 1, 'spread': 4,
    }, check_registry=False))
    grid_path = tmp_path / 'grid.json'
    checkpoint.write_json(grid_path, grid)
    return str(train / '*.txt'), str(held), str(held), grid_path, config


def _sweep(inputs, output, **kwargs):
    return runtime.sweep(
        *inputs, output, 'model', 11, 3, (1, 10, 10, 10), ('T', 11, 1), 8, **kwargs
    )


def _rows(output):
    raw = (output / 'results.jsonl').read_text()
    assert raw.endswith('\n')
    rows = [json.loads(line) for line in raw.splitlines()]
    indices = [row['run']['index'] for row in rows]
    assert indices == sorted(set(indices))
    return rows


def test_parallel_sweep_matches_serial(tmp_path):
    import mlx.core as mx

    inputs = _inputs(tmp_path, {'seed': [17, 29, 17]})
    serial = tmp_path / 'serial'
    parallel = tmp_path / 'parallel'
    best = _sweep(inputs, serial)

    # A fresh interpreter exercises the CLI and makes any parent MLX import fail.
    # The WSL source tree has no installed distribution metadata.
    script = """
import sys
sys.modules['mlx'] = None
from tmt.cli import cli
cli.version = lambda: 'tmt test'
cli.main()
"""
    train, held, dev, grid, config = inputs
    # Allow fresh MLX workers to compile CPU kernels on a busy host.
    subprocess.run([
        sys.executable, '-c', script, 'sweep', str(grid), str(parallel),
        '--workers', '2', '--seed', '11', '--data', train, '--eval-data', held,
        '--dev-data', dev, '--config', str(config), '--updates', '3', '--max-bytes', '8',
        '--log-interval', '1', '--save-interval', '10', '--eval-interval', '10',
        '--sample-interval', '10', '--sample-prompt', 'T', '--sample-length', '1',
    ], check=True, timeout=240)

    serial_rows, parallel_rows = _rows(serial), _rows(parallel)
    assert best == min(serial_rows, key=lambda row: row['eval']['full']['bpb'])
    assert len(serial_rows) == len(parallel_rows) == 3
    assert [row['training']['seed'] for row in parallel_rows] == [17, 29, 17]
    assert parallel_rows[0]['eval'] == parallel_rows[2]['eval']
    assert parallel_rows[0]['eval'] != parallel_rows[1]['eval']

    for expected, actual in zip(serial_rows, parallel_rows):
        run = actual['run']
        assert run['status'] == 'complete'
        assert run['error'] is None
        assert run['elapsed'] > 0
        assert expected == {**actual, 'run': {'index': run['index'], 'checkpoint': expected['run']['checkpoint']}}

        path = Path(run['checkpoint'])
        assert path.parent == parallel / f'model_{run["index"]:04d}'
        model = mx.load(path)
        reference = mx.load(expected['run']['checkpoint'])
        assert model.keys() == reference.keys()
        assert all(mx.array_equal(tensor, reference[key]).item() for key, tensor in model.items())

    summary = checkpoint.read_json(parallel / 'sweep.json')
    assert summary['progress'] == {'completed': 3, 'current': 3, 'failed': 0}
    assert summary['run']['status'] == 'complete'
    assert summary['run']['workers'] == 2


def _run_with_faults(candidate, output, *args):
    index = candidate[0]
    if index == 1:
        # Index 2 has to be published while this worker is still running.
        path = output / 'results.jsonl'
        deadline = time.monotonic() + 15
        while not path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('other worker did not publish a result')
            time.sleep(0.02)
        assert _rows(output)[0]['run']['index'] == 2
    if index == 2:
        os._exit(23)
    if index == 3:
        raise RuntimeError('candidate failed\non two lines')
    if index == 4:
        return {'eval': {'full': {'bpb': float('nan')}}}
    return runtime._execute_candidate(candidate, output, *args)


def test_parallel_sweep_keeps_results_after_worker_failures(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, {'seed': [17, 29, 31, 37, 17]})
    output = tmp_path / 'faults'
    monkeypatch.setattr(runtime, '_execute_candidate', _run_with_faults)
    best = _sweep(inputs, output, workers=2)

    rows = _rows(output)
    assert [row['run']['index'] for row in rows] == [1, 2, 3, 4, 5]
    assert [row['run']['status'] for row in rows] == ['complete', 'failed', 'failed', 'failed', 'complete']
    assert rows[1]['run']['error']['type'] == 'WorkerExit'
    assert 'code 23' in rows[1]['run']['error']['msg']
    assert rows[2]['run']['error'] == {'type': 'RuntimeError', 'msg': 'candidate failed\non two lines'}
    assert rows[3]['run']['error']['type'] == 'ValueError'
    assert all(row['eval'] is None for row in rows[1:4])
    assert rows[0]['eval'] == rows[4]['eval']
    assert best == rows[0]
    assert all(row['run']['elapsed'] > 0 for row in rows)
    assert not list(output.glob('.results.jsonl.*'))

    summary = checkpoint.read_json(output / 'sweep.json')
    assert summary['progress'] == {'completed': 2, 'current': 5, 'failed': 3}
    assert summary['run']['status'] == 'complete_with_errors'


def test_parallel_sweep_reports_when_all_candidates_fail(tmp_path):
    inputs = _inputs(tmp_path, {'loss': ['missing-loss']})
    output = tmp_path / 'failed'
    with pytest.raises(ValidationError, match='all sweep candidates failed'):
        _sweep(inputs, output, workers=2)
    row, = _rows(output)
    assert row['run']['status'] == 'failed'
    assert row['run']['error']['type'] == 'ValidationError'
    assert 'missing-loss' in row['run']['error']['msg']
    summary = checkpoint.read_json(output / 'sweep.json')
    assert summary['progress'] == {'completed': 0, 'current': 1, 'failed': 1}
    assert summary['run']['status'] == 'failed'


def test_atomic_jsonl_keeps_previous_snapshot_on_failed_publish(tmp_path, monkeypatch):
    path = tmp_path / 'results.jsonl'
    original = '{"run": {"index": 1}}\n'
    updated = original + '{"run": {"index": 2}}\n'
    checkpoint.write_atomic_text(path, original)

    def fail_replace(source, destination):
        assert destination == path
        assert source.parent == destination.parent
        assert source.read_text() == updated
        assert destination.read_text() == original
        raise OSError('injected publish failure')

    monkeypatch.setattr(checkpoint.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='injected publish failure'):
        checkpoint.write_atomic_text(path, updated)
    assert path.read_text() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('workers', [0, -1, 1.5, True])
def test_sweep_validates_worker_count_before_reading_inputs(tmp_path, workers):
    with pytest.raises(ValidationError, match='workers must be an integer >= 1'):
        _sweep((None,) * 5, tmp_path / 'invalid', workers=workers)
    assert not list(tmp_path.iterdir())
