import mlx.core as mx
import pytest

from tmt.runtime.metal_maxsim import MaxSimRouter


@pytest.fixture(params=['cpu', 'gpu'])
def device(request):
    if request.param == 'gpu' and not mx.metal.is_available():
        pytest.skip('Metal unavailable')
    previous = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == 'cpu' else mx.gpu)
    yield
    mx.set_default_device(previous)


class TokenFeatures:
    """A frozen model fixture where different token ids may have similar vectors."""
    vectors = {
        1: [1., 0., 0., 0.], 2: [0., 1., 0., 0.],
        3: [0., 0., 1., 0.], 4: [0., 0., 0., 1.],
        5: [0., 0., .99, .01], 6: [0., 0., .01, .99],
        7: [0., 0., -.7, -.7],
    }

    def rollout_window(self, rows, **kwargs):
        width = max(map(len, rows))
        values = [list(map(self.vectors.__getitem__, row)) + [[0.] * 4] * (width - len(row)) for row in rows]
        return mx.array(values), None


def test_late_interaction_handles_variable_positions_and_background(device):
    router = MaxSimRouter(TokenFeatures(), 2, [[1, 3, 2], [2, 4, 1]],
                          [[1, 2, 1]], top_tokens=1, suppression=.99,
                          background_weight=.25, threshold=.8)
    assert router.gates([[3, 1], [2, 1, 4], [1, 5, 2], [6, 1], [1, 2], [7, 1]]).tolist() == [
        [1., 0.], [0., 1.], [1., 0.], [0., 1.], [0., 0.], [0., 0.]]
    scores = router.scores([[1, 5, 2], [1, 2]])
    assert scores[0]['cosine'] > .99
    assert scores[0]['score'] == pytest.approx(scores[0]['cosine'] - .25 * scores[0]['background_cosine'])
    assert not scores[1]['active']


def test_rejects_empty_and_fully_suppressed_enrollment(device):
    router = MaxSimRouter(TokenFeatures(), 1, [[1, 2]], [[1, 2]])
    assert router.gates([[1, 2], [3]]).tolist() == [[0.], [0.]]
    with pytest.raises(ValueError, match='nonempty'):
        MaxSimRouter(TokenFeatures(), 1, [[]], [[1]])


def test_entity_pools_are_globally_disjoint_and_multi_token():
    from tmt.model.tokenizers import BPE
    from tmt.runtime.metal_maxsim_prose import merges, pools
    tokenizer = BPE(merges())
    groups = [set(group) for by_seed in pools().values() for group in by_seed.values()]
    assert all(groups[i].isdisjoint(other) for i, group in enumerate(groups) for other in groups[i + 1:])
    assert all(len(tokenizer.encode(name.encode())) >= 2 for group in groups for name in group)
    assert all(name.islower() for group in groups for name in group)


def test_warmup_moves_ood_entity_embeddings(device):
    from tmt.runtime.metal_maxsim_prose import prepare
    _, _, _, audit = prepare(256, 11, warmup=4)
    assert len(audit['movements']) == len(audit['counts']) == 16
    assert min(audit['movements'].values()) > 1e-7
    assert min(audit['counts'].values()) >= 2


def test_prose_night_arms_match_budgets_and_detach(device):
    from tmt.runtime.metal_maxsim_prose_nights import run_one
    result = run_one(256, 11, warmup=4, updates=1, nights=1)
    arms = result['arms']
    training = [nights[0] for nights in arms.values()]
    assert all(row['updates'] == 1 for row in training)
    assert len({row['optimized_tokens'] for row in training}) == 1
    adapter = next(rows[0] for name, rows in arms.items() if name.startswith('Adapter '))
    assert adapter['detach_max_abs_logit_difference'] == 0.0
    assert all(route['total'] == (16 if kind.endswith('_ood') else 32)
               for kind, route in result['routes'].items())


def test_batched_scores_match_individual_maxsim(device):
    router = MaxSimRouter(TokenFeatures(), 2, [[1, 3, 4], [2, 4], [1, 2]],
                          [[1, 2]], top_tokens=2, suppression=.99, threshold=.2)
    rows = [[2, 5, 6], [1, 7], [1, 2]]
    for row, result in zip(rows, router.scores(rows), strict=True):
        query, background = router._select(router._features([row])[0])
        expected = [router._pair(proto, query, background) for proto in router.prototypes]
        best = max(range(len(expected)), key=lambda i: expected[i][2])
        assert result['score'] == pytest.approx(expected[best][2], abs=1e-6)
        assert result['slot'] == router.assignments[best]
