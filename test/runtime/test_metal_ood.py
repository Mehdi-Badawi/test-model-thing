import mlx.core as mx
import pytest

from tmt.runtime import metal_ood as ood
from tmt.runtime import metal_frontier as frontier, scaled_archs as scaled
from tmt.runtime import checkpoint, metal_adapter_recall as recall, metal_matrix as matrix
from tmt.model.model import Model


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
                out = out.at[i, pos].add(mx.array(vectors.get(row[pos], [-1., 0., 0.])))
            return out, None
    model = Model()
    router = ood.OODRouter(model, 2, [b'Save code -> A1.', b'Save code -> B1.'], [b'Save code -> C1.'])
    assert not hasattr(router, 'table')
    assert router.gates([b'Give code -> A1', b'Please Save code -> B1',
                         b'Rave code -> C1', b'Rave code -> D1']).tolist() == [
                             [1., 0.], [0., 1.], [0., 0.], [0., 0.]]
    unseen = [f'Rave code -> {name}1'.encode() for name in 'DEFGHIJKLMNO']
    assert len({row[-2] for row in unseen}) == 12
    assert router.gates(unseen).tolist() == [[0., 0.]] * 12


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


def test_stress_checks_distinct_never_seen_names(device):
    class RejectAll:
        def __init__(self):
            self.rows = []

        def gates(self, rows):
            self.rows.append(rows)
            if len(self.rows) == 1:
                return mx.array([[1., 0.]] * len(rows))
            return mx.zeros((len(rows), 2))

    corpus = scaled.make_corpus(11)
    router = RejectAll()
    result = ood.stress(router, corpus)
    keys = [chr(row[-2]) for row in router.rows[-1]]
    assert len(keys) >= 12 and len(set(keys)) == len(keys)
    assert set(keys).isdisjoint(f.name for f in corpus.unchanged + corpus.new + corpus.updated)
    assert result['never_seen'] == {'total': len(keys), 'active': 0}


def test_disjoint_development_and_heldout_byte_names(device):
    class Router:
        def gates(self, rows):
            self.keys = [row[-2] for row in rows]
            return mx.zeros((len(rows), 2))
    router = Router()
    dev = recall.unseen_byte_stress(router, 11)
    dev_keys = set(router.keys)
    heldout = recall.unseen_byte_stress(router, 132)
    heldout_keys = set(router.keys)
    assert dev['active'] == heldout['active'] == 0
    assert len(dev_keys) == len(heldout_keys) == 16
    assert dev_keys.isdisjoint(heldout_keys)


@pytest.mark.parametrize('direction', [1, -1])
def test_detach_rejects_parameter_and_logit_drift(device, direction):
    class Model:
        def __init__(self):
            self.weight = mx.array([1.])
            self.logit_offset = 0.

        def trainable_parameters(self):
            return {'weight': self.weight}

        def rollout_window(self, rows, **kwargs):
            return None, mx.ones((len(rows), 1, 1)) * (self.weight + self.logit_offset)

    model, reference = Model(), Model()
    rows = [[1]]
    assert ood.assert_detached(model, reference, rows) == 0.0
    model.weight = reference.weight + direction
    with pytest.raises(RuntimeError, match='parameters'):
        ood.assert_detached(model, reference, rows)
    model.weight = reference.weight
    model.logit_offset = direction * 0.01
    with pytest.raises(RuntimeError, match='logits'):
        ood.assert_detached(model, reference, rows)
    model.logit_offset = float('nan')
    with pytest.raises(RuntimeError, match='non-finite'):
        ood.assert_detached(model, reference, rows)


def test_run_router_smoke(device):
    result = frontier.run_router(256, 11, 2, warmup=1, updates=1)
    assert result['detach_max_abs_logit_difference'] == 0.0
    assert all(night['training']['observed_optimizer_updates'] == 1 for night in result['nights'])


@pytest.mark.parametrize('placement', ['readout', 'final-ffn', 'all-ffn'])
def test_adapter_forward_matches_base_when_disabled(device, placement):
    model = Model(matrix.config('tmt0', 256))
    class Router:
        slots = 2
    adapter = recall.Adapter(model, Router(), 16, 11, placement, .003, 0, 'zero')
    rows = [list(b'Rave code -> A1'), list(b'Rave code -> B2')]
    _, logits = model.rollout_window(rows, reset=True, fast=False)
    assert mx.max(mx.abs(adapter.forward(rows, mx.zeros((2, 2))) - logits)).item() == 0.0
    assert mx.max(mx.abs(adapter.forward(rows, mx.ones((2, 2))) - logits)).item() == 0.0
    adapter.readout.up = adapter.readout.up + 1.
    assert mx.max(mx.abs(adapter.forward(rows, mx.zeros((2, 2))) - logits)).item() == 0.0
    assert mx.max(mx.abs(adapter.forward(rows, mx.ones((2, 2))) - logits)).item() > 0.0


def test_contrast_adapter_training_smoke(device):
    result = recall.run_one(256, 11, 2, 16, 'readout', .003, 0, 'zero', 1,
                            base_warmup=1, fact_weight=32, contrast=True)
    training = result['adapter']['training']
    assert training['observed_optimizer_updates'] == 1
    assert training['optimized_tokens'] == 256
    assert training['detach_max_abs_logit_difference'] == 0.0
    assert result['stress']['never_seen']['total'] >= 12


@pytest.mark.parametrize('seed', recall.DEV_SEEDS + recall.HELDOUT_SEEDS)
def test_stress_byte_ranges_are_absent_from_training_corpus(seed):
    corpus = scaled.make_corpus(seed)
    documents = corpus.base + corpus.shift + corpus.control
    training_bytes = {byte for row in documents for byte in row}
    assert training_bytes
    assert training_bytes.isdisjoint(range(128, 144))
    assert training_bytes.isdisjoint(range(144, 160))
    assert max(training_bytes) < 128


def test_router_threshold_and_nonorthogonal_background():
    with mx.stream(mx.cpu):
        router = ood.OODRouter.__new__(ood.OODRouter)
        router.slots = 1
        router.threshold = 0.96
        router.prototypes = mx.array([[1., 0., 0.]])
        router.assignments = mx.array([0])
        router.negatives = mx.array([[.96, .28, 0.]])
        vectors = mx.array([
            [.96, -.28, 0.],      # Exactly at threshold, weaker background.
            [.959, -.2834, 0.],   # Below threshold, weaker background.
            [.96, .28, 0.],       # At threshold, stronger background.
        ])
        router.embed = lambda rows: vectors
        assert router.gates(range(len(vectors))).tolist() == [[1.], [0.], [0.]]

        # Both normalized references have exactly the same score for this query.
        router.prototypes = mx.array([[.96, .28, 0.]])
        router.negatives = mx.array([[.96, 0., .28]])
        vectors = mx.array([[1., 0., 0.]])
        assert router.gates([0]).tolist() == [[0.]]


@pytest.mark.parametrize('active', [True, False])
def test_contrast_training_normalizes_fact_weight(monkeypatch, active):
    class Router:
        slots = 1

        def gates(self, rows):
            return mx.full((len(rows), self.slots), float(active))

    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        checkpoint.seed(11)
        model = Model(matrix.config('tmt0', 256))
        router = Router()
        adapter = recall.Adapter(model, router, 2, 11, 'readout', .003, 0, 'zero',
                                 fact_weight=32, contrast=True)
        rows = [list(b'Rave code -> A1.')]
        targets = [rows[0][1:] + [256]]
        gates = router.gates(rows)
        features, base = model.rollout_window(rows, reset=True, fast=False)
        neutral = [list(b'Rave code -> ?1.')]
        background, _ = model.rollout_window(neutral, reset=True, fast=False)
        adapter.readout.up = mx.ones_like(adapter.readout.up) * .01
        logits = base + adapter.readout(features - background, gates)
        actual = adapter.forward(rows, gates)
        assert mx.array_equal(actual, logits).item()
        if active:
            assert not mx.array_equal(actual, base + adapter.readout(features, gates)).item()
        else:
            assert mx.array_equal(actual, base).item()

        dest = mx.array(targets)[..., None]
        ce = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, dest, axis=-1)[..., 0]
        weights = mx.array([1.] * 13 + [32., 1., 1.])
        expected = ce * weights * (16 / 47)
        observed = []
        active_slot_loss = ood.active_slot_loss

        def capture_loss(losses, loss_gates):
            loss = active_slot_loss(losses, loss_gates)
            observed.append((losses, loss))
            return loss

        monkeypatch.setattr(ood, 'active_slot_loss', capture_loss)
        adapter.train_window(model, rows, targets)
        [(weighted, scalar)] = observed
        assert mx.allclose(weighted, expected).item()
        assert scalar.item() == pytest.approx(mx.mean(expected).item() if active else 0.)
