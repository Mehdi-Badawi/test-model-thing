import json
import statistics

import pytest

from tmt.runtime import cl_matrix as matrix
from tmt.util.validation import ValidationError


def test_cl_matrix_cli_matches_updates_and_controls(tmp_path, capsys):
    output = tmp_path / 'matrix.json'
    matrix.main(['--seeds', '11', '22', '--warmup-updates', '38', '--updates', '38', '--json', str(output)])
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['seeds'] == [11, 22]
    assert report['batch_size'] == report['seq_len'] == 1
    assert tuple(report['aggregate']) == matrix.ARMS
    assert capsys.readouterr().out == matrix.markdown(report) + '\n'

    for run in report['runs']:
        arms = run['arms']
        assert arms['R0']['after'] == run['before']['tmt0']
        assert arms['R0']['training']['elapsed_seconds'] == 0
        for name, row in arms.items():
            training = row['training']
            block = 'tmt1' if name.endswith('-tmt1') else 'tmt0'
            method = 'sleep' if name.startswith('Sleep-') else 'online'
            control = run['controls'][block][method]
            delta = row['after']['unchanged_bpb'] - run['before'][block]['unchanged_bpb']
            assert row['forgetting_delta'] == delta
            assert row['format_control_delta'] == pytest.approx(
                row['after']['unchanged_bpb'] - control['after']['unchanged_bpb']
            )
            assert training['updates'] == (0 if name == 'R0' else 38)
            assert control['training']['updates'] == 38
            assert training['elapsed_seconds'] >= 0
            if name.startswith('R2-'):
                assert training['replay_updates'] == 19
            if method == 'sleep':
                assert row['sleep']['steps'] == control['sleep']['steps'] == 38
                assert training['shift_wake_arrivals'] == 38
                assert training['prior_wake_arrivals'] == 304
                assert training['elapsed_seconds'] == training['wake_seconds'] + training['sleep_seconds']
                assert training['fast_parameters'] == 257 * 64
            expected_params = {'R0': 0, 'R3-lora-tmt0': 1284}.get(name, 41729 if block == 'tmt0' else 42113)
            assert training['trainable_parameters'] == expected_params

    for arm, stats in report['aggregate'].items():
        paired = [run['arms'][arm]['format_control_delta'] for run in report['runs']]
        assert stats['format_control_delta'] == {'n': 2, 'mean': statistics.mean(paired), 'std': statistics.stdev(paired)}


def test_cl_matrix_rejects_incomplete_replay_pair():
    with pytest.raises(ValidationError, match='positive multiple of 38'):
        matrix.cl_matrix(updates=39)
