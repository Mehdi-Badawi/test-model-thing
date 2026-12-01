"""Behavioral checks for the Metal continual-learning experiment."""
import mlx.core as mx
import pytest
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_matrix as matrix, scaled_archs as scaled


@pytest.mark.parametrize('dim', (128, 256))
def test_parameter_match_includes_adapter(dim):
    counts = []
    for name in matrix.ARCHS:
        model = Model(matrix.config(name, dim))
        extra = matrix.array_bytes(cl.DecoderAdapter(model, matrix.RANK, 11).parameters()) // 4 if name == matrix.ARCHS[-1] else 0
        counts.append(model.count() + extra)
    assert max(counts) <= 1.05 * min(counts)


def test_kl_is_zero_for_equal_logits_and_detects_difference():
    logits = mx.array([[[0.0, 1.0, -1.0]]])
    assert matrix.kl(logits, logits).item() == pytest.approx(0.0, abs=1e-7)
    assert matrix.kl(logits, -logits).item() > 0.1


def test_conflict_mask_and_hybrid_replay_mask():
    teacher = mx.array([[[0.0, 2.0], [3.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
    targets = mx.array([[1, 1], [0, 0]])
    assert matrix.lwf_mask(teacher, targets, False).tolist() == [[True, True], [True, True]]
    assert matrix.lwf_mask(teacher, targets, True).tolist() == [[True, False], [True, False]]
    assert matrix.lwf_mask(teacher, targets, True, 1).tolist() == [[False, False], [True, False]]


def test_detach_parity_after_adapter_training(model_init):
    with mx.stream(mx.cpu):
        model = model_init({'batch_size': scaled.BATCH, 'seq_len': scaled.WIDTH, 'loss': 'ceonly'})
        corpus = scaled.make_corpus(11)
        warmup_params = model.trainable_parameters()
        adapter = cl.DecoderAdapter(model, 2, 11)
        current, target = next(scaled.batches(corpus.shift, stop=True))
        matrix.train_window(model, adapter, current, target)
        assert mx.any(adapter.up != 0).item()
        assert matrix.check_detach_parity(model, warmup_params, corpus) == 0.0

        matrix.train_window(model, None, current, target)
        with pytest.raises(RuntimeError, match='changed baseline logits'):
            matrix.check_detach_parity(model, warmup_params, corpus)


def test_wake_to_sleep_requires_ceonly_loss(model_init):
    model = model_init({'batch_size': scaled.BATCH, 'seq_len': scaled.WIDTH, 'loss': 'tmt0'})
    corpus = scaled.make_corpus(11)
    state = model.trainable_parameters(), model.optimizer.opt.state
    with pytest.raises(ValueError, match='requires ceonly loss'):
        matrix.train_method(model, state, corpus, 11, matrix.METHODS[2], 1, None)


@pytest.mark.parametrize('arch', ('tmt0', matrix.ARCHS[-1]))
def test_run_one_cpu_smoke(monkeypatch, arch):
    config = matrix.config

    def tiny_config(name, dim):
        return {**config(name, dim), 'dim': 4, 'spread': 4, 'layers': 1, 'ffn_dim': 8}

    monkeypatch.setattr(matrix, 'config', tiny_config)
    monkeypatch.setattr(scaled, 'LM_UPDATES', 1)
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        result = matrix.run_one(128, arch, 11, warmup=1, updates=1)

    assert result['architecture'] == arch
    assert result['lm']['optimized_tokens'] == scaled.BATCH * scaled.WIDTH
    assert tuple(result['arms']) == matrix.METHODS
    for method, arm in result['arms'].items():
        assert arm['training']['updates'] == 1
        assert arm['training']['optimized_tokens'] == scaled.BATCH * (1 if method == matrix.METHODS[2] else scaled.WIDTH)
        assert 0.0 <= arm['after']['updated_recall_pct'] <= 100.0
        if arch == matrix.ARCHS[-1]:
            assert arm['detach_max_abs_logit_difference'] == 0.0
        else:
            assert 'detach_max_abs_logit_difference' not in arm


@pytest.mark.parametrize('method', matrix.METHODS)
@pytest.mark.parametrize('use_adapter', (False, True))
def test_methods_run_and_account_for_actual_budgets(model_init, method, use_adapter):
    model = model_init({'block': 'tmt0', 'batch_size': 16, 'seq_len': 16, 'loss': 'ceonly'})
    corpus = scaled.make_corpus(11)
    state = model.trainable_parameters(), tree_map(lambda a: a, model.optimizer.opt.state)
    adapter = cl.DecoderAdapter(model, 2, 11) if use_adapter else None
    before_step = model.optimizer.opt.state['step'].item()
    result = matrix.train_method(model, state, corpus, 11, method, 2, adapter)
    assert result['updates'] == 2
    assert result['optimized_tokens'] == 2 * 16 * (1 if method == matrix.METHODS[2] else 16)
    assert result['peak_buffer_payload_bytes'] >= result['prior_buffer_bytes']
    assert result['anchor_bytes'] == (matrix.array_bytes(state[0]) if method in matrix.METHODS[3:] else 0)
    if method == matrix.METHODS[-1]:
        assert result['prior_buffer_bytes'] == 6 * 16
        assert result['replay_tokens'] == 3 * 16
    if method == matrix.METHODS[1]:
        assert result['prior_buffer_bytes'] == 64 * 16
        assert result['replay_tokens'] == 16 * 16
    if method == matrix.METHODS[2]:
        assert result['wake_tokens'] == 64 * 16
        assert result['peak_buffer_payload_bytes'] > result['prior_buffer_bytes'] > 0
    if adapter:
        assert adapter.optimizer_step == before_step + 2
        assert model.optimizer.opt.state['step'].item() == before_step
    else:
        assert model.optimizer.opt.state['step'].item() == before_step + 2
