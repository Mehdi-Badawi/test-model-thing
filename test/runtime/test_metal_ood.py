import mlx.core as mx
import pytest

from tmt.runtime import metal_ood as ood


@pytest.fixture(params=['cpu', 'gpu'])
def device(request):
    if request.param == 'gpu' and not mx.metal.is_available():
        pytest.skip('Metal unavailable')
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == 'cpu' else mx.gpu)
    yield
    mx.set_default_device(previous)


def test_ood_router_rejects_unseen_and_base_negative_without_lookup(device):
    class Model:
        def rollout_window(self, rows, **kwargs):
            vectors = {ord('A'): [1., 0., 0.], ord('B'): [0., 1., 0.],
                       ord('C'): [0., 0., 1.], ord('D'): [-1., 0., 0.], ord('?'): [0., 0., 0.]}
            out = mx.zeros((len(rows), max(map(len, rows)), 3))
            for i, row in enumerate(rows):
                pos = len(row) - (3 if row[-1] == ord('.') else 2)
                out = out.at[i, pos].add(mx.array(vectors[row[pos]]))
            return out, None
    model = Model()
    router = ood.OODRouter(model, 2, [b'Save code -> A1.', b'Save code -> B1.'], [b'Save code -> C1.'])
    assert not hasattr(router, 'table')
    assert router.gates([b'Give code -> A1', b'Please Save code -> B1',
                         b'Rave code -> C1', b'Rave code -> D1']).tolist() == [
                             [1., 0.], [0., 1.], [0., 0.], [0., 0.]]


def test_active_slot_loss_excludes_off_rows_and_normalizes_each_slot(device):
    gates = mx.array([[1., 0.], [1., 0.], [0., 1.], [0., 0.]])
    losses = mx.array([[2., 4.], [4., 6.], [10., 14.], [1000., 1000.]])
    assert ood.active_slot_loss(losses, gates).item() == pytest.approx(16.)
    grad = mx.grad(ood.active_slot_loss)(losses, gates)
    assert grad.tolist() == [[.25, .25], [.25, .25], [.5, .5], [0., 0.]]
    assert ood.active_slot_loss(losses, mx.zeros_like(gates)).item() == 0.


def test_run_one_smoke_checks_budget_and_detach(device):
    result = ood.run_one(256, 11, 2, warmup=1, updates=1)
    for name in ('Active-Normalized OOD Multi-Slot', 'Zero-Gated Baseline Multi-Slot'):
        training = result['arms'][name]['training']
        assert training['observed_optimizer_updates'] == 1
        assert training['optimized_tokens'] == 256
        assert 0 <= training['adapter_active_targets'] <= 256
        assert training['detach_max_abs_logit_difference'] == 0.0
