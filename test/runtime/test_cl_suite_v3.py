from collections import Counter
from pathlib import Path

import pytest

from tmt.cli import cli, handlers
from tmt.runtime import cl_suite_v3 as suite


def test_default_protocol_and_exact_night_schedules():
    args = cli.setup().parse_args(['cl-suite-v3'])
    config = suite.protocol()
    assert args.json == Path('runs/cl-suite-v3.json')
    assert args.markdown is args.seeds is None
    assert args.nights == 8 and config['horizons'] == (4, 8)
    assert suite.SEEDS == (99, 110, 121, 132, 143)
    assert set(suite.SEEDS).isdisjoint(range(11, 89, 11))
    assert tuple(config['models']) == ('tmt0', 'tmt1', 'gdn', 'cms', 'titans',
                                       'tmt0 + TBPTT (K=8)', 'tmt0 + Modular Adapter')
    assert config['models'][suite.suite.TBPTT]['tbptt_window'] == 8
    assert config['adapter_rank'] == 8
    assert (config['batch_size'], config['seq_len'], config['document_bytes']) == (16, 8, 16)
    assert (config['warmup_updates'], config['warmup_opt_tokens']) == (32, 4096)
    assert (config['full_buffer_documents'], config['hybrid_buffer_documents']) == (64, 6)
    assert len(config['methods']) == 6
    prior, sequence = suite.corpus(11, 8)
    assert suite.corpus(11, 4) == (prior, sequence[:4])
    assert len(prior) == 64
    expected = {
        suite.VIEWS[0]: ((16, 128), (16, 64), (16, 64), (16, 128), (16, 128), (16, 103)),
        suite.VIEWS[1]: ((8, 64), (16, 64), (16, 64), (8, 64), (8, 64), (10, 64)),
        suite.VIEWS[2]: ((16, 128), (32, 128), (32, 128), (16, 128), (16, 128), (20, 128)),
    }
    for view, budgets in expected.items():
        for method, (updates, shift) in zip(config['methods'], budgets, strict=True):
            target = suite.budget(method, view)
            windows = suite.schedule(prior, sequence[0].shift, method, target)
            assert len(windows) == target.updates == updates
            assert target.shift_docs == shift
            assert target.report()['opt_tokens'] == updates * 128
            assert target.report()['shift_epochs'] == shift / 64
            assert sum(window.replay_tokens for window in windows) == updates * 128 - shift * 16
            counts = Counter(index for window in windows if window.reset for index in window.document_ids if index >= 64)
            assert len(counts) == 64
            assert list(counts.values()) == [1 + ((shift - index - 1) // 64) for index in range(64)]


def test_suite_report_replaces_atomically_and_cleans_up_on_failure(tmp_path, monkeypatch):
    path = tmp_path / 'report.md'
    handlers.atomic_report(path, 'first\n')

    def fail_after_staging(staged, destination):
        assert staged.parent == path.parent
        assert staged.read_bytes() == 'second ±\n'.encode('utf-8')
        assert destination.read_bytes() == b'first\n'
        raise OSError('replacement failed')

    monkeypatch.setattr(handlers.os, 'replace', fail_after_staging)
    with pytest.raises(OSError, match='replacement failed'):
        handlers.atomic_report(path, 'second ±\n')
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b'first\n'
