import mlx.core as mx
import pytest

from tmt.runtime import metal_eight_night as experiment, scaled_archs as scaled
from tmt.runtime import checkpoint, metal_matrix as matrix


def test_revision_schedule_tracks_previous_and_cycles():
    original = scaled.make_corpus(11)
    nights = [experiment.night_corpus(original, 11, i) for i in range(8)]
    for i, night in enumerate(nights):
        assert len(night.base) == len(night.shift) == 64
        for j, fact in enumerate(night.updated):
            old = original.updated[j].alternative if i == 0 else nights[i - 1].updated[j].target
            assert fact.alternative == old
            assert fact.target != old
            assert any(f'{fact.name}{old}.'.encode() in doc for doc in night.base)
            assert any(f'{fact.name}{fact.target}.'.encode() in doc for doc in night.shift)
    assert [f.target for f in nights[0].updated] == [f.target for f in nights[4].updated]


@pytest.fixture
def tiny_eight_night(monkeypatch):
    config = matrix.config

    def tiny_config(name, dim):
        return {**config(name, dim), 'dim': 4, 'spread': 4, 'layers': 1, 'ffn_dim': 8}

    monkeypatch.setattr(matrix, 'config', tiny_config)
    monkeypatch.setattr(experiment, 'NIGHTS', 2)
    monkeypatch.setattr(experiment, 'METHODS', ('Online', 'Selective Conflict-Masked LwF'))


def test_run_one_cpu_smoke(tiny_eight_night):
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        result = experiment.run_one('tmt0', 11, warmup=1, updates=1)

    assert result['architecture'] == 'tmt0'
    assert tuple(result['arms']) == ('Online', 'Selective Conflict-Masked LwF')
    for records in result['arms'].values():
        assert len(records) == 2
        for record in records:
            assert record['training']['observed_optimizer_updates'] == 1
            assert record['training']['optimized_tokens'] == scaled.BATCH * scaled.WIDTH
            assert 0.0 <= record['after']['updated_recall_pct'] <= 100.0


def test_run_one_rejects_target_budget_mismatch(tiny_eight_night, monkeypatch):
    train_method = matrix.train_method

    def undercount_targets(*args):
        training = train_method(*args)
        return {**training, 'optimized_tokens': training['optimized_tokens'] - 1}

    monkeypatch.setattr(matrix, 'train_method', undercount_targets)
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        with pytest.raises(RuntimeError, match='optimizer update/target budget mismatch'):
            experiment.run_one('tmt0', 11, warmup=1, updates=1)
