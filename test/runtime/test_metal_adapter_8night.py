import mlx.core as mx
import pytest

from tmt.runtime import metal_adapter_8night as experiment, metal_ood as ood, scaled_archs as scaled


@pytest.fixture(params=['cpu', 'gpu'])
def device(request):
    if request.param == 'gpu' and not mx.metal.is_available():
        pytest.skip('Metal unavailable')
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == 'cpu' else mx.gpu)
    yield
    mx.set_default_device(previous)


def test_pools_are_seed_specific_and_disjoint_from_corpus():
    pools = experiment.ood_pools()
    assert set(pools) == set(experiment.SEEDS)
    all_keys = [key for pool in pools.values() for key in pool]
    assert len(all_keys) == len(set(all_keys)) == 16 * len(experiment.SEEDS)
    for seed, pool in pools.items():
        corpus = scaled.make_corpus(seed)
        assert set(pool).isdisjoint(row[13] for row in corpus.base + corpus.shift)
    assert pools == experiment.ood_pools()


def test_nonorthogonal_background_margin_rejects_high_similarity(device):
    class Model:
        def rollout_window(self, rows, **kwargs):
            vectors = {ord('A'): [1., 0.], ord('B'): [.98, .2], ord('?'): [0., 0.]}
            output = mx.zeros((len(rows), len(rows[0]), 2))
            for i, row in enumerate(rows):
                output = output.at[i, -2].add(mx.array(vectors[row[-2]]))
            return output, None
    router = ood.OODRouter(Model(), 1, [b'A1'], [b'B1'], threshold=.96)
    assert (router.embed([b'B1']) @ router.prototypes.T).item() > .96
    assert router.gates([b'A1', b'B1']).tolist() == [[1.], [0.]]


def test_router_accepts_exact_threshold_and_rejects_just_below(monkeypatch):
    with mx.stream(mx.cpu):
        threshold = mx.array(0.96, dtype=mx.float32).item()
        just_below = threshold - 2 ** -24  # One float32 step at this magnitude.
        embeddings = {
            b'A1': [1., 0.],
            b'B1': [0., 1.],
            b'C1': [threshold, 0.],
            b'D1': [just_below, 0.],
        }

        def embed(self, rows):
            return mx.array([embeddings[row] for row in rows], dtype=mx.float32)

        monkeypatch.setattr(ood.OODRouter, 'embed', embed)
        router = ood.OODRouter(None, 1, [b'A1'], [b'B1'], threshold=threshold)
        queries = [b'C1', b'D1']
        vectors = router.embed(queries)
        best = mx.max(vectors @ router.prototypes.T, axis=1)
        background = mx.max(vectors @ router.negatives.T, axis=1)
        assert best.tolist() == [threshold, just_below]
        assert mx.all(best > background + ood.MARGIN).item()
        assert router.gates(queries).tolist() == [[1.], [0.]]


def test_detach_detects_negative_logit_drift(device):
    class Model:
        def __init__(self, offset):
            self.offset = offset
        def trainable_parameters(self):
            return {'weight': mx.array([1.])}
        def rollout_window(self, rows, **kwargs):
            return None, mx.ones((len(rows), 1, 1)) * self.offset
    with pytest.raises(RuntimeError, match='logits'):
        ood.assert_detached(Model(-.01), Model(0.), [[1]])


def test_eight_night_runner_smoke(device):
    result = experiment.run_one(256, 11, warmup=1, budgets=(1,), nights=2)
    assert set(result['arms']) == {'Adapter 1', 'Online 1', 'Selective LwF 1'}
    for name, nights in result['arms'].items():
        assert len(nights) == 2
        for night in nights:
            training = night['training']
            assert training['observed_optimizer_updates'] == 1
            assert training['optimized_tokens'] == 256
            if name.startswith('Adapter'):
                assert training['detach_max_abs_logit_difference'] == 0.0
    assert result['stress']['trained_background']['total'] == 16
    assert result['stress']['fresh_untrained_bytes']['total'] == 16


def test_freeze_requires_exact_head_and_clean_worktree(monkeypatch):
    state = {'head': 'abc', 'status': ''}
    def git(args, **kwargs):
        return state['head'] + '\n' if args[1] == 'rev-parse' else state['status']
    monkeypatch.setattr(experiment.subprocess, 'check_output', git)
    experiment.check_freeze('abc')
    with pytest.raises(RuntimeError, match='clean working tree'):
        experiment.check_freeze('wrong')
    state['status'] = '?? unrelated-file\n'
    with pytest.raises(RuntimeError, match='clean working tree'):
        experiment.check_freeze('abc')
