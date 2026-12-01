import mlx.core as mx
import pytest

from tmt.runtime import metal_router as router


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
