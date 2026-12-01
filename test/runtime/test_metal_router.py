import mlx.core as mx
import pytest

from tmt.runtime import metal_router as router
from tmt.runtime import checkpoint, metal_eight_night as experiment, metal_matrix as matrix, scaled_archs as scaled


def doc(key):
    return f'Save code -> {key}1.'.encode('ascii')


@pytest.mark.parametrize('slots', (2, 4))
def test_router_distinguishes_colliding_off_and_unseen_keys(slots):
    table = router.KeyRouter(slots)
    keys = 'BDFHJLNPRTVX'
    table.observe([doc(k) for k in keys] + [doc('A')])
    assert table.route(ord('A')) is None
    assert table.route(ord('Z')) is None
    occupied = [table.route(ord(k)) for k in keys]
    assert set(occupied) == set(range(slots))
    assert len(occupied) > len(set(occupied))
    assert table.gates([doc('B'), doc('A'), doc('Z')]).tolist() == [
        [float(i == table.route(ord('B'))) for i in range(slots)], [0.0] * slots, [0.0] * slots]


def test_adapter_zero_initialization_and_independent_slots(model_init):
    model = model_init({'block': 'tmt0', 'batch_size': 16, 'seq_len': 16, 'loss': 'ceonly'})
    adapter = router.SlotAdapter(model, 2, 11)
    x = mx.ones((2, 3, model.config['dim']))
    logits = mx.zeros((2, 3, model.aux['vocab']))
    gates = mx.array([[1., 0.], [0., 1.]])
    assert mx.array_equal(adapter(x, logits, gates), logits).item()
    adapter.up = adapter.up.at[0, :, :].add(1.)
    output = adapter(x, logits, gates)
    assert mx.max(mx.abs(output[0])).item() > 0
    assert mx.max(mx.abs(output[1])).item() == 0.0
    assert mx.array_equal(adapter(x, logits, mx.zeros_like(gates)), logits).item()


def test_training_only_changes_routed_output_and_leaves_base(model_init):
    model = model_init({'block': 'tmt0', 'batch_size': 16, 'seq_len': 16, 'loss': 'ceonly'})
    adapter = router.SlotAdapter(model, 2, 11)
    rows = [list(doc('B')) for _ in range(16)]
    targets = [row[1:] + [256] for row in rows]
    features, base = model.rollout_window(rows, reset=True, fast=False)
    gates = mx.array([[1., 0.]] * 16)
    adapter.train_window(model, rows, targets, gates)
    _, after = model.rollout_window(rows, reset=True, fast=False)
    assert mx.array_equal(base, after).item()
    assert mx.max(mx.abs(adapter(features, base, gates) - base)).item() > 0
    assert mx.array_equal(adapter(features, base, mx.zeros_like(gates)), base).item()
    assert mx.array_equal(adapter(features, base, mx.array([[0., 1.]] * 16)), base).item()


@pytest.fixture
def tiny_router(monkeypatch):
    config = matrix.config

    def tiny_config(name, dim):
        return {**config(name, dim), 'dim': 4, 'spread': 4, 'layers': 1, 'ffn_dim': 8}

    monkeypatch.setattr(matrix, 'config', tiny_config)
    monkeypatch.setattr(experiment, 'NIGHTS', 2)


def test_run_one_cpu_smoke(tiny_router):
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        result = router.run_one(11, 2, warmup=1, updates=1)

    arms = result['arms']
    assert tuple(arms) == ('Single-Slot Adapter', 'Multi-Slot Key-Routed Adapter',
                           'Oracle Multi-Slot', 'Base + Selective LwF')
    full_budget = scaled.BATCH * scaled.WIDTH
    for name, arm in arms.items():
        assert len(arm['nights']) == 2
        is_base = name == 'Base + Selective LwF'
        expected_parity = None if is_base else 0.0
        assert arm['detach_max_abs_logit_difference'] == expected_parity
        assert arm['off_unseen_max_abs_logit_difference'] == expected_parity
        assert arm['written_off_false_positives'] == arm['unseen_false_positives'] == 0
        for record in arm['nights']:
            training = record['training']
            assert training['observed_optimizer_updates'] == 1
            assert training['optimized_tokens'] == full_budget
            if is_base:
                assert training['adapter_active_targets'] is None
            else:
                assert 0 < training['adapter_active_targets'] < full_budget

    for routed, oracle in zip(arms['Multi-Slot Key-Routed Adapter']['nights'],
                              arms['Oracle Multi-Slot']['nights'], strict=True):
        assert routed['after'] == oracle['after']
        assert routed['training']['adapter_active_targets'] == oracle['training']['adapter_active_targets']


def test_run_one_rejects_optimizer_budget_mismatch(tiny_router, monkeypatch):
    def skip_update(self, model, current, target, gates):
        pass

    monkeypatch.setattr(router.SlotAdapter, 'train_window', skip_update)
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        with pytest.raises(RuntimeError, match='optimizer budget mismatch'):
            router.run_one(11, 2, warmup=1, updates=1)


def test_run_one_rejects_nonzero_detach_difference(tiny_router, monkeypatch):
    class ShiftedReference(router.Model):
        def rollout_window(self, *args, **kwargs):
            features, logits = super().rollout_window(*args, **kwargs)
            return features, logits + 1.0

    model_types = iter((router.Model, ShiftedReference))
    monkeypatch.setattr(router, 'Model', lambda config: next(model_types)(config))
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        with pytest.raises(RuntimeError, match='detached model differs from warmup'):
            router.run_one(11, 2, warmup=1, updates=1)
