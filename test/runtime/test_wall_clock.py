from types import SimpleNamespace

import pytest

from tmt.cli.cli import setup
from tmt.cli.handlers import training_updates
from tmt.model.model import Model
from tmt.runtime import budget, checkpoint, runtime
from tmt.util.validation import ValidationError


@pytest.fixture
def train_data(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'a.txt').write_bytes(b'ABCDEFGHIJ')
    return str(data / '*')


@pytest.fixture
def training_clock(monkeypatch):
    now = 0.0
    monkeypatch.setattr(budget, 'time', SimpleNamespace(perf_counter = lambda: now))
    def timed(original):
        def advance(self, *args, **kwargs):
            nonlocal now
            now += 0.4
            return original(self, *args, **kwargs)
        return advance

    monkeypatch.setattr(Model, 'train_step', timed(Model.train_step))
    monkeypatch.setattr(Model, 'train_window', timed(Model.train_window))


@pytest.mark.parametrize('updates,expected,reason', [(None, 3, 'wall_clock_seconds'), (2, 2, 'updates')])
@pytest.mark.parametrize('size', [1, 2])
def test_training_run_stops_at_first_limit(tmp_path, train_data, training_clock, model_settings, updates, expected, reason, size):
    run = runtime.TrainingRun(
        tmp_path / 'model.safetensors', train_data, train_data, model_settings, None, 11, updates,
        (100, 100, 100, 100), ('A', 11, 4), max_bytes = 32, wall_clock_seconds = 1, batch_size = size, seq_len = size,
    )
    run.run()
    manifest = checkpoint.read_json(run.manifest_dir / 'manifest.json')
    assert manifest['training']['wall_clock_seconds'] == 1
    assert manifest['progress']['completed'] == run.opt_step == expected
    assert manifest['progress']['elapsed_seconds'] == pytest.approx(0.4 * expected)
    assert manifest['progress']['stop_reason'] == reason
    assert manifest['run']['status'] == 'complete'


def test_timed_sweep_preserves_each_candidates_budget(tmp_path, train_data, training_clock, model_settings):
    config, grid, output = (tmp_path / name for name in ('model.json', 'grid.json', 'sweep'))
    checkpoint.write_json(config, checkpoint.group_config(model_settings))
    checkpoint.write_json(grid, {'dim': [4, 8]})
    best = runtime.sweep(
        train_data, train_data, train_data, grid, config, output, 'model', 11, None,
        (100, 100, 100, 100), ('A', 11, 4), max_bytes = 32, wall_clock_seconds = 1,
    )
    assert best['training'] == {
        'seed': 11, 'updates': None, 'wall_clock_seconds': 1, 'completed': 3,
        'elapsed_seconds': pytest.approx(1.2), 'stop_reason': 'wall_clock_seconds',
    }
    assert len((output / 'results.jsonl').read_text().splitlines()) == 2
    manifest = checkpoint.read_json(output / 'sweep.json')
    assert manifest['training']['wall_clock_seconds'] == 1
    for path in output.glob('*/manifest/*/manifest.json'):
        assert checkpoint.read_json(path)['progress']['completed'] == 3


@pytest.mark.parametrize('seconds', [None, 0, -1, float('inf'), float('nan')])
def test_budget_validation(seconds):
    with pytest.raises(ValidationError):
        budget.validate_budget(None, seconds)


def test_wall_clock_flag_uses_time_only_without_update_flag():
    parser = setup()
    untimed = parser.parse_args(['train', '--seed', '11'])
    timed = parser.parse_args(['sweep', 'grid.json', 'output', '--seed', '11', '--wall-clock-seconds', '2.5'])
    assert training_updates(untimed) == 10000
    assert timed.wall_clock_seconds == 2.5
    assert training_updates(timed) is None
