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
