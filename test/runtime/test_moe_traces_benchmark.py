import pytest

from tmt.runtime import moe_traces_benchmark as benchmark


def test_development_rejects_held_out_seeds(monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark, 'make_model', lambda *args, **kwargs: calls.append(args))
    for seed in benchmark.HELD:
        with pytest.raises(ValueError, match='development'):
            benchmark.run_development(seed)
        with pytest.raises(ValueError, match='phase'):
            benchmark.run_one('moe_trace', seed, [])
        with pytest.raises(ValueError, match='phase'):
            list(benchmark.study(seed, [], heldout=True))
    assert calls == []


def test_calibration_uses_only_dev_seeds(monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark, 'make_model', lambda block, seed, merges, **opts: (calls.append(seed), seed)[1])
    monkeypatch.setattr(benchmark, 'train', lambda model, seed, **kw: None)
    monkeypatch.setattr(benchmark, 'prose_bpb', lambda model: float(model))
    monkeypatch.setattr(benchmark, 'generation_metrics', lambda model, seed: {})
    results = benchmark.dev_calibration()
    assert calls == list(benchmark.DEV) * len(benchmark.DEV_BUDGETS)
    assert [(row['updates'], row['seed']) for row in results] == [
        (updates, seed) for updates in benchmark.DEV_BUDGETS for seed in benchmark.DEV]


def test_freeze_rejection_precedes_heldout_and_marker(tmp_path, monkeypatch):
    calls = []
    def reject(_):
        raise RuntimeError('dirty')
    monkeypatch.setattr(benchmark.wiki, 'check_freeze', reject)
    monkeypatch.setattr(benchmark, 'study', lambda *args: calls.append(args))
    with pytest.raises(ValueError, match='exact full'):
        benchmark.heldout('HEAD', tmp_path / 'out')
    with pytest.raises(RuntimeError, match='dirty'):
        benchmark.heldout('f' * 40, tmp_path / 'out')
    assert not list(tmp_path.iterdir())
    assert calls == []


def test_paired_student_interval_uses_seedwise_differences():
    result = benchmark.paired_ci([2, 4, 6], [1, 2, 3])
    assert result['mean_difference'] == 2
    assert result['ci95'] == pytest.approx([-0.4841377117, 4.4841377117])
    with pytest.raises(ValueError):
        benchmark.paired_ci([1, 2], [1, 2])


def test_development_and_heldout_evaluation_material_are_distinct():
    training = {text.decode() for text in benchmark.TRAIN}
    assert not (set(benchmark.HELD_PROSE) & (set(benchmark.data.UNSEEN_PROSE) | training))
    assert not ({prompt for prompt, _ in benchmark.HELD_CODE} &
                {prompt for prompt, _ in benchmark.CODE_TEST})
    assert all(prompt not in training for prompt, _ in benchmark.HELD_CODE)


def test_heldout_single_attempt_and_freeze_checks_with_fake_dev_seeds(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    checks, calls = [], []
    monkeypatch.setattr(benchmark, 'HELD', benchmark.DEV)
    monkeypatch.setattr(benchmark.wiki, 'check_freeze', lambda value: checks.append(value))
    monkeypatch.setattr(benchmark.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *a, **kw: str(tmp_path))
    def fake_study(seed, merges, *, heldout, _permit):
        assert _permit is benchmark._HELD_PERMIT
        calls.append((seed, heldout))
        yield {'label': 'stub'}
    monkeypatch.setattr(benchmark, 'study', fake_study)
    path = tmp_path / 'run.jsonl'
    digest = benchmark.heldout('f' * 40, path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert checks == ['f' * 40, 'f' * 40]
    assert calls == [(seed, True) for seed in benchmark.DEV]
    with pytest.raises(FileExistsError):
        benchmark.heldout('f' * 40, tmp_path / 'second.jsonl')
    assert calls == [(seed, True) for seed in benchmark.DEV]


def test_training_includes_end_of_document_target(monkeypatch):
    import mlx.core as mx
    from types import SimpleNamespace

    observed = []
    monkeypatch.setattr(benchmark, 'TRAIN', (b'abc',))
    monkeypatch.setattr(benchmark, 'BATCH', 1)
    monkeypatch.setattr(benchmark, 'WIDTH', 8)
    monkeypatch.setattr(benchmark, 'UPDATES', 1)
    model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda raw: list(raw)),
                            train_window=lambda source, target, **kw: (observed.append((source, target)) or mx.array(0.), None))
    benchmark.train(model, 11)
    assert observed == [([[97, 98, 99]], [[98, 99, 256]])]


def test_generation_decodes_invalid_and_partial_utf8_for_scoring():
    import mlx.core as mx
    from types import SimpleNamespace

    class FakeModel:
        tokenizer = SimpleNamespace(encode=lambda _: [65], decode=lambda token: {1: b'\xff', 2: b'\xe2\x82'}[token])

        def __init__(self):
            self.calls = 0

        def reset(self):
            self.calls = 0

        def rollout_window(self, rows, **kwargs):
            token = (1, 2, 256)[min(self.calls, 2)]
            self.calls += 1
            logits = mx.zeros((1, 1, 257)).at[0, 0, token].add(1)
            return None, logits

    text = benchmark.generate(FakeModel(), 'prompt', mx.random.key(1), False)
    assert text == '\ufffd\ufffd'
    assert isinstance(benchmark.coherence.valid_indentation(text), bool)
    assert benchmark.coherence.completion_scores([('def f():\n    ', '', text)])['count'] == 1
