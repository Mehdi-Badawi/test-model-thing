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


class SymbolModel:
    def __init__(self, vectors):
        self.vectors = {ord(symbol): vector for symbol, vector in vectors.items()}
        self.vectors[ord('?')] = [0., 0., 0.]

    def rollout_window(self, rows, **kwargs):
        out = mx.zeros((len(rows), max(map(len, rows)), 3))
        for i, row in enumerate(rows):
            pos = len(row) - (3 if row[-1] == ord('.') else 2)
            out = out.at[i, pos].add(mx.array(self.vectors[row[pos]]))
        return out, None


def test_ood_router_rejects_unseen_and_base_negative_without_lookup(device):
    model = SymbolModel({'A': [1., 0., 0.], 'B': [0., 1., 0.],
                         'C': [0., 0., 1.], 'D': [-1., 0., 0.]})
    router = ood.OODRouter(model, 2, [b'Save code -> A1.', b'Save code -> B1.'], [b'Save code -> C1.'])
    assert not hasattr(router, 'table')
    assert router.gates([b'Give code -> A1', b'Please Save code -> B1',
                         b'Rave code -> C1', b'Rave code -> D1']).tolist() == [
                             [1., 0.], [0., 1.], [0., 0.], [0., 0.]]


@pytest.mark.parametrize('device', ['cpu'], indirect=True)
def test_ood_router_rejects_above_threshold_when_background_is_closer(device):
    model = SymbolModel({'A': [1., 0., 0.], 'B': [0., 1., 0.], 'C': [4., 1., 0.]})
    router = ood.OODRouter(model, 2, [b'Save code -> A1.', b'Save code -> B1.'], [b'Save code -> C1.'])
    queries = [b'Rave code -> A1', b'Rave code -> C1']
    negative = router.embed(queries)[1]
    best = mx.max(router.prototypes @ negative).item()
    background = mx.max(router.negatives @ negative).item()

    assert best > 0.94
    assert best >= ood.THRESHOLD
    assert best < background
    assert best <= background + ood.MARGIN
    assert router.gates(queries).tolist() == [[1., 0.], [0., 0.]]


def test_active_slot_loss_excludes_off_rows_and_normalizes_each_slot(device):
    gates = mx.array([[1., 0.], [1., 0.], [0., 1.], [0., 0.]])
    losses = mx.array([[2., 4.], [4., 6.], [10., 14.], [1000., 1000.]])
    assert ood.active_slot_loss(losses, gates).item() == pytest.approx(16.)
    grad = mx.grad(ood.active_slot_loss)(losses, gates)
    assert grad.tolist() == [[.25, .25], [.25, .25], [.5, .5], [0., 0.]]
    assert ood.active_slot_loss(losses, mx.zeros_like(gates)).item() == 0.


def test_run_one_smoke_checks_budget_and_detach(device):
    result = ood.run_one(256, 11, 2, warmup=1, updates=1)
    stress = result['stress']
    for name in ('exact', 'altered', 'typo', 'shifted'):
        metrics = stress[name]
        assert metrics['total'] == 32
        assert 0 <= metrics['correct_slot'] <= metrics['active'] <= metrics['total']
    for name, total in [('off_key', 20), ('warmup_only', 16), ('never_seen', 4)]:
        metrics = stress[name]
        assert metrics['total'] == total
        assert 0 <= metrics['active'] <= total
    assert stress['off_key']['active'] == stress['warmup_only']['active'] + stress['never_seen']['active']

    for name in ('Active-Normalized OOD Multi-Slot', 'Zero-Gated Baseline Multi-Slot'):
        training = result['arms'][name]['training']
        assert training['observed_optimizer_updates'] == 1
        assert training['optimized_tokens'] == 256
        assert 0 <= training['adapter_active_targets'] <= 256
        assert training['detach_max_abs_logit_difference'] == 0.0


@pytest.mark.parametrize('device', ['cpu'], indirect=True)
def test_run_one_rejects_detached_base_parameter_drift(device, monkeypatch):
    train_method = ood.matrix.train_method

    def train_with_drift(model, state, corpus, seed, method, updates, adapter):
        result = train_method(model, state, corpus, seed, method, updates, adapter)
        # Byte 255 is absent from the fact queries, so this exercises the parameter check.
        model.encoder.embed.weight = model.encoder.embed.weight.at[255, 0].add(1.)
        return result

    monkeypatch.setattr(ood.matrix, 'train_method', train_with_drift)
    with pytest.raises(RuntimeError, match='^detached model differs from reference$'):
        ood.run_one(256, 11, 2, warmup=1, updates=1)
