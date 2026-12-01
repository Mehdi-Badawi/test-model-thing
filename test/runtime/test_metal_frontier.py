import mlx.core as mx
import pytest

from tmt.runtime import metal_frontier as frontier, scaled_archs as scaled


@pytest.mark.parametrize('dim', (128, 256, 512))
def test_parameter_spread_includes_all_four_slots(dim):
    counts = frontier.count_parameters(dim)
    assert max(counts.values()) <= 1.05 * min(counts.values())


@pytest.mark.parametrize('slots', (2, 4))
def test_prototype_router_uses_vectors_and_rejects_other_symbols(model_init, slots):
    model = model_init({'block': 'tmt0', 'batch_size': 16, 'seq_len': 16, 'loss': 'ceonly'})
    corpus = scaled.make_corpus(11)
    router = frontier.PrototypeRouter(model, slots, corpus.shift)
    assert not hasattr(router, 'table')
    stress = frontier.route_stress(router, corpus)
    assert stress['Read code -> ']['correct_slot'] == 32
    assert 0 <= stress['off_key']['active'] <= stress['off_key']['total']
    assert set(mx.argmax(router.gates(corpus.shift), axis=1).tolist()) == set(range(slots))


def test_routed_adapter_keeps_base_and_uses_gate(model_init):
    model = model_init({'block': 'tmt0', 'batch_size': 16, 'seq_len': 16, 'loss': 'ceonly'})
    corpus = scaled.make_corpus(11)
    router = frontier.PrototypeRouter(model, 2, corpus.shift)
    adapter = frontier.RoutedAdapter(model, 2, 11, router)
    rows = [list(row) for row in corpus.shift[:16]]
    targets = [row[1:] + [256] for row in rows]
    _, before = model.rollout_window(rows, reset=True, fast=False)
    adapter.train_window(model, rows, targets)
    features, after = model.rollout_window(rows, reset=True, fast=False)
    assert mx.array_equal(before, after).item()
    assert mx.max(mx.abs(adapter.apply(features, after, rows) - after)).item() > 0


def test_cosine_router_rejects_dissimilar_queries_and_tolerates_small_perturbations():
    class Features:
        def rollout_window(self, rows, **kwargs):
            vectors = {1: [1.0, 0.0], 2: [0.999, 0.04], 3: [0.0, 1.0], 4: [-1.0, 0.0]}
            result = mx.zeros((len(rows), 14, 2))
            result = result.at[:, 13, :].add(mx.array([vectors[row[13]] for row in rows]))
            return result, None
    router = frontier.PrototypeRouter.__new__(frontier.PrototypeRouter)
    router.model = Features()
    router.slots = 2
    router.prototypes = mx.array([[1.0, 0.0], [0.0, 1.0]])
    router.assignments = mx.array([0, 1])
    rows = [[0] * 13 + [i] for i in (1, 2, 3, 4)]
    assert router.gates(rows).tolist() == [[1., 0.], [1., 0.], [0., 1.], [0., 0.]]
