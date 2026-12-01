import mlx.core as mx
import pytest

from tmt.runtime import metal_adapter_recall as recall, metal_ood as ood, metal_trained_ood as experiment


@pytest.fixture(params=['cpu', 'gpu'])
def device(request):
    if request.param == 'gpu' and not mx.metal.is_available():
        pytest.skip('Metal unavailable')
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == 'cpu' else mx.gpu)
    yield
    mx.set_default_device(previous)


def test_warmup_keys_are_distinct_present_and_excluded_from_enrollment():
    trained, untrained = experiment.pools()
    assert len(set().union(*(set(trained[s]) for s in experiment.HELDOUT_SEEDS))) == 16 * len(experiment.HELDOUT_SEEDS)
    for seed in experiment.SEEDS:
        corpus = experiment.warmup_corpus(seed)
        active = {ord(f.name) for f in corpus.new + corpus.updated}
        background = {ord(f.name) for f in corpus.unchanged}
        assert set(trained[seed]).isdisjoint(active | background | set(untrained[seed]))
        assert all(sum(row[13] == key for row in corpus.base) > 0 for key in trained[seed])
        assert all(sum(row.count(key) for row in corpus.base) == 0 for key in untrained[seed])


def test_detach_rejects_negative_parameter_drift(device):
    class Model:
        def __init__(self, value): self.value = value
        def trainable_parameters(self): return {'weight': mx.array([self.value])}
    with pytest.raises(RuntimeError, match='parameters'):
        ood.assert_detached(Model(.99), Model(1.), [[1]])


def test_threshold_and_background_margin_boundaries(device):
    class Model:
        def rollout_window(self, rows, **kwargs):
            values = {ord('A'): [1., 0.], ord('B'): [.98, .2], ord('C'): [.96, .28], ord('?'): [0., 0.]}
            out = mx.zeros((len(rows), len(rows[0]), 2))
            for i, row in enumerate(rows): out = out.at[i, -2].add(mx.array(values[row[-2]]))
            return out, None
    router = ood.OODRouter(Model(), 1, [b'A1'], [b'B1'], threshold=.96)
    assert (router.embed([b'B1']) @ router.prototypes.T).item() >= .96
    assert router.gates([b'A1', b'B1']).tolist() == [[1.], [0.]]
    # Derive an exactly representable boundary from the same comparison operation.
    score = mx.max(router.embed([b'C1']) @ router.prototypes.T).item()
    router.negatives = mx.array([[-1., 0.]])
    router.threshold = score
    assert router.gates([b'C1']).tolist() == [[1.]]
    router.threshold = score + 1e-5
    assert router.gates([b'C1']).tolist() == [[0.]]


def test_weighted_contrast_loss_and_zero_gate(device):
    losses = mx.ones((2, 16))
    weighted = recall.weighted_fact_losses(losses, 32.)
    assert mx.sum(weighted[0]).item() == pytest.approx(16.)
    assert (weighted[0, 13] / weighted[0, 0]).item() == pytest.approx(32.)
    gates = mx.array([[1., 0.], [0., 0.]])
    assert ood.active_slot_loss(weighted, gates).item() == pytest.approx(1.)
    assert ood.active_slot_loss(weighted, mx.zeros_like(gates)).item() == 0.
    layer = recall.LowRank(2, 4, 3, 2, 11, 'random')
    assert mx.max(mx.abs(layer(mx.ones((2, 16, 4)), mx.zeros_like(gates)))).item() == 0.


def test_canonical_routing_and_detach_nights(device):
    result = experiment.run_one(256, 11, warmup=6, updates=1, nights=2)
    assert min(result['stress']['warmup_embedding_max_abs_changes_beyond_decay']) > 0.
    for route in result['routes'].values():
        assert route['correct_slot'] == route['total'] == 32
    for night in result['arms']['Adapter']:
        assert night['training']['detach_max_abs_logit_difference'] == 0.


def test_contrast_adapter_uses_neutral_features_and_zero_gates(device):
    from tmt.model.model import Model
    from tmt.runtime import metal_matrix as matrix
    model = Model(matrix.config('tmt0', 256))
    class Router: slots = 1
    adapter = recall.Adapter(model, Router(), 4, 11, 'readout', .003, 0, 'random', contrast=True)
    rows = [list(b'Save code -> A1.')]
    neutral = [list(b'Save code -> ?1.')]
    features, logits = model.rollout_window(rows, reset=True, fast=False)
    background, _ = model.rollout_window(neutral, reset=True, fast=False)
    gate = mx.ones((1, 1))
    expected = logits + adapter.readout(features - background, gate)
    assert mx.allclose(adapter.forward(rows, gate), expected, atol=1e-5).item()
    assert mx.allclose(adapter.forward(rows, mx.zeros_like(gate)), logits, atol=1e-6).item()
