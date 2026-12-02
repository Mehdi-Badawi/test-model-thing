import mlx.core as mx
import pytest

from tmt.runtime import checkpoint, strong_temporal_wiki as strong, metal_temporal_wiki as wiki


def test_development_replay_arms_and_sleep_run_with_matched_row_counts(monkeypatch):
    original = wiki.config
    monkeypatch.setattr(wiki, 'config', lambda arch, dim: {
        **original(arch, dim), 'dim': 4, 'spread': 4, 'layers': 1, 'ffn_dim': 8})
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        result = strong.run_development(256, 'tmt0', 11, pretrain_updates=2, fact_updates=2, updates=2)
    assert tuple(result['arms']) == strong.METHODS
    for arm in result['arms'].values():
        assert arm['training']['optimized_rows'] == 2 * wiki.BATCH
        assert 0 <= arm['after']['unchanged_pct'] <= 100
        assert 0 <= arm['after']['revised_pct'] <= 100
        assert arm['after']['unseen_prose_bpb'] > 0
        assert arm['after']['learned_prose_bpb'] > 0
    assert result['arms']['Salience Micro-Replay']['training']['replay_rows'] == 4
    assert result['arms']['CE Replay (1:1)']['training']['replay_rows'] == wiki.BATCH
    assert result['arms']['Full Sleep Uniform KL']['training']['rows_are_token_contexts']


def test_unfrozen_harness_refuses_held_out_seed():
    with pytest.raises(ValueError, match='development'):
        strong.run_development(256, 'tmt0', 308)


def test_held_out_seeds_are_globally_fresh():
    assert strong.HELD_SEEDS == (308, 319, 330)
    assert not (set(strong.HELD_SEEDS) & set(range(11, 298)))


def test_held_out_marker_rejects_a_second_attempt(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mx, 'default_device', lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, 'is_available', lambda: True)
    monkeypatch.setattr(strong.wiki, 'check_freeze', lambda value: 'f' * 40)
    monkeypatch.setattr(strong.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr(strong, 'HELD_CONFIGS', ((256, 'tmt0'),))
    monkeypatch.setattr(strong, 'HELD_SEEDS', (308,))
    monkeypatch.setattr(strong, '_run_one', lambda *args: {'result': 'stub'})
    monkeypatch.setattr(sys, 'argv', ['experiment', '--output', 'runs/strong-t0/a', '--freeze', 'HEAD'])
    strong.main()
    monkeypatch.setattr(sys, 'argv', ['experiment', '--output', 'runs/strong-t0/b', '--freeze', 'HEAD'])
    with pytest.raises(FileExistsError) as exc_info:
        strong.main()
    assert Path(exc_info.value.filename) == Path('runs/strong-t0/heldout-started')
