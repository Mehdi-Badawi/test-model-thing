from __future__ import annotations

import json
import math

import mlx.core as mx
import pytest

from tmt.cli.cli import main
from tmt.runtime import benchmark, checkpoint, runtime
from tmt.util.validation import ValidationError


@pytest.mark.parametrize('block_name', ['tmt0', 'tmt1'])
def test_batched_checkpoint_loads_scalar(tmp_path, model_init, model_snapshot, block_name):
    model = model_init({'batch_size': 3, 'seq_len': 2, 'layers': 2, 'block': block_name})
    model.train_window([[65, 66], [65, 67], [68]], [[66, 256], [67, 256], [256]])
    before = model_snapshot(model)
    path = tmp_path / 'batched.safetensors'
    checkpoint.save(path, model, model.config, None)

    loaded, settings = checkpoint.load(path)
    scalar, scalar_config = checkpoint.load(path, batch_size=1, seq_len=1)
    assert settings == model.config
    assert 'batch_size' not in scalar_config and 'seq_len' not in scalar_config
    assert model_snapshot(loaded) == model_snapshot(scalar)
    for block, restored in zip(model.blocks, scalar.blocks):
        for field in block.batchfields:
            assert mx.array_equal(getattr(restored, field), getattr(block, field)[0]).item()
        assert restored.embedids.tolist() == [65, 66]
        assert mx.array_equal(restored.embedrows, block.embedrows[:2]).item()
    for key, value in model_snapshot(scalar).items():
        if not key.startswith('runtime.'):
            assert value == before[key]

    assert runtime.sample(model, 'ABC', 3, 19) == runtime.sample(scalar, 'ABC', 3, 19)
    assert model_snapshot(model) == before
    assert runtime.generate(loaded, 'ABC', 3, 19) == runtime.generate(scalar, 'ABC', 3, 19)
    assert benchmark.bpb_score(model, [b'ABCD']) == benchmark.bpb_score(scalar, [b'ABCD'])
    assert model_snapshot(model) == before
    assert benchmark.cola_rollout(loaded, b'ABC').shape == (4,)


@pytest.mark.parametrize('block_name', ['tmt0', 'tmt1'])
def test_windowed_run_counts_targets_and_restores_live_lanes(tmp_path, model_settings, monkeypatch, block_name):
    train = tmp_path / 'train'
    train.mkdir()
    for index, document in enumerate((b'ABCDE', b'F', b'GHI')):
        (train / str(index)).write_bytes(document)
    evaluation = tmp_path / 'eval.txt'
    evaluation.write_bytes(b'QRS')

    run = runtime.TrainingRun(
        tmp_path / 'candidate.safetensors', str(train / '*'), str(evaluation),
        {**model_settings, 'block': block_name}, None, 11, 3, (1, 1, 1, 1), ('A', 1, 1), batch_size=2, seq_len=2,
    )
    run.files.paths.sort()
    calls = []
    train_window = run.model.train_window

    def capture(current, target, metrics, *, reset):
        result = train_window(current, target, metrics, reset=reset)
        calls.append((current, target, reset, metrics))
        return result

    monkeypatch.setattr(run.model, 'train_window', capture)
    trained = run.run()
    assert [(list(map(list, current)), target, reset) for current, target, reset, _ in calls] == [
        ([[65, 66], [70]], [[66, 67], [256]], [True, True]),
        ([[67, 68], [71, 72]], [[68, 69], [72, 73]], [False, True]),
        ([[69], [73]], [[256], [256]], [False, False]),
    ]
    layer = trained.blocks[0]
    assert layer.embedids.tolist() == [[0, 65], [0, 66], [0, 67], [0, 68], [1, 71], [1, 72], [0, 69], [1, 73]]
    assert run.completed == run.opt_step == 3
    loss_rows = [json.loads(line) for line in (run.manifest_dir / 'loss.jsonl').read_text().splitlines()]
    assert [row['train_scored_bytes'] for row in loss_rows] == [2, 4, 0]
    for row, (_, _, _, metrics) in zip(loss_rows, calls):
        count = row['train_scored_bytes']
        expected = metrics.nll_sum / (math.log(2.0) * count) if count else None
        assert row['train_bpb'] == expected
    manifest = checkpoint.read_json(run.manifest_dir / 'manifest.json')
    assert manifest['run']['status'] == 'complete'
    assert manifest['model']['custom'] == {'batch_size': 2, 'seq_len': 2}


def test_cli_resumes_scalar_checkpoint_with_windows(tmp_path, model_init, model_snapshot):
    path = tmp_path / 'candidate.safetensors'
    train = tmp_path / 'train.txt'
    train.write_bytes(b'ABCD')
    eval_data = tmp_path / 'eval.txt'
    eval_data.write_bytes(b'BCD')
    scalar = model_init({'loss': 'ceonly'})
    scalar.train_step((65, 66, False))
    checkpoint.save(path, scalar, scalar.config, None)

    expected, config = checkpoint.load(path, batch_size=2, seq_len=2)
    assert expected.optimizer.opt.state['step'].item() == 1
    assert checkpoint.ungroup_config(checkpoint.group_config(config)) == config
    expected.train_window([[65, 66], []], [[66, 67], []], reset=[True, True])

    main([
        'train', str(path), '--resume', '--data', str(train), '--eval-data', str(eval_data),
        '--seed', '11', '--updates', '1', '--batch-size', '2', '--seq-len', '2',
    ])
    actual, resumed_config = checkpoint.load(path)
    assert resumed_config == config
    state = model_snapshot(actual)
    expected_state = model_snapshot(expected)
    assert all(value == expected_state[key] for key, value in state.items() if not key.startswith('runtime.'))
    assert actual.optimizer.opt.state['step'].item() == 2


@pytest.mark.parametrize(('name', 'value'), [('batch_size', 0), ('batch_size', True), ('seq_len', -1), ('seq_len', 1.5)])
def test_invalid_window_config(model_settings, name, value):
    with pytest.raises(ValidationError, match=name):
        checkpoint.validate_config({**model_settings, name: value})
