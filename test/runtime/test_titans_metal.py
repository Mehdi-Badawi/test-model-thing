"""GPU regressions use behavioral parity, never machine-specific timing thresholds."""

from itertools import combinations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from scripts.benchmark_titans_metal import max_error, timed
from tmt.runtime import consolidation, episodic, three_tier_benchmark as bench, titans_multisession as multi
from tmt.util.validation import ValidationError


@pytest.fixture
def metal():
    if not mx.metal.is_available():
        pytest.skip('native Metal GPU required')
    previous_limit = mx.set_cache_limit(64 * 1024 ** 2)
    try:
        with mx.stream(mx.gpu):
            yield
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_cache_limit(previous_limit)


@pytest.mark.parametrize('dim', (128, 256))
@pytest.mark.parametrize('chunk_size', (8, 16, 32, 64))
@pytest.mark.parametrize('checkpoint_chunks', (False, True))
def test_metal_buckets_match_eager_logits_state_loss_and_all_gradients(
    metal, model_init, dim, chunk_size, checkpoint_chunks,
):
    model = model_init({'block': 'titans', 'loss': 'ceonly', 'dim': dim,
                        'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
                        'titans_chunk_size': chunk_size, 'titans_checkpoint_chunks': checkpoint_chunks})
    tokens = ((mx.arange(2 * (chunk_size + 1)) * 53 + 17) % 256).reshape(2, -1)
    # Warm the recurrent state so a remainder cannot accidentally reset M/S/key.
    _, state = episodic.rollout(model, tokens[:, :3], episodic.initial_state(model, 2), trace = [])
    mx.eval(state)
    params = model.trainable_parameters()
    targets = mx.array([220, 221])

    def objective(parameters, trace):
        model.update(parameters)
        hidden, final = episodic.rollout(model, tokens, state, trace = trace)
        logits = model.decoder.decode(hidden)
        loss = nn.losses.cross_entropy(logits[:, -1], targets, reduction = 'mean')
        return loss, (logits, final)

    mx.disable_compile()
    try:
        reference = mx.value_and_grad(objective)(params, [])
        mx.eval(reference)
    finally:
        mx.enable_compile()
        model.update(params)
    actual = mx.value_and_grad(objective)(params, None)
    mx.eval(actual)
    assert max_error(actual, reference)['max_abs_error'] <= 1e-6
    assert len(tree_flatten(actual)) > 10  # Includes every parameter gradient.


@pytest.mark.parametrize('dim', (128, 256))
def test_metal_batched_wake_preserves_all_teacher_logits_and_source(metal, model_init, model_snapshot, dim):
    model = model_init({'block': 'titans', 'dim': dim, 'titans_learned_memory': True,
                        'titans_surprise_threshold': 0.65, 'titans_working_memory': True})
    model.blocks[-1].weights.weight = mx.ones_like(model.blocks[-1].weights.weight) * 0.05
    before = model_snapshot(model)
    session = multi.sessions(11)['disjoint'][0]
    wrappers = bench.training_wrappers(100_012)
    serial = []
    for index, pairs in enumerate(wrappers):
        replay, context = bench.presentations(session, pairs, noise_seed = 130_011 + index)
        serial.append(consolidation.ReplayBatch(replay.query, consolidation.wake(model, context, replay.query)['live']))
    batched = bench._wake_cache(model, session, wrappers, 130_011, batch_presentations = 8)
    assert max_error(tuple((b.query, b.targets) for b in batched),
                     tuple((b.query, b.targets) for b in serial))['max_abs_error'] <= 1e-6
    assert model_snapshot(model) == before


@pytest.mark.parametrize('seed', (11, 22, 33, 44, 55))
def test_eight_nights_preserve_prefix_and_keep_pretraining_and_morning_ids_disjoint(seed):
    original = multi.sessions(seed)
    extended = multi.sessions(seed, 8)
    forbidden = {*bench.SPLITS['train'][0], *bench.CHATTER, *bench.WRAPPERS, *bench.VALUES,
                 *range(8, 12), *(token for pair in bench.MORNING_WRAPPERS for token in pair)}
    for scenario in multi.SCENARIOS:
        assert extended[scenario][:4] == original[scenario]
        assert len(extended[scenario]) == 8
        for session in extended[scenario]:
            keys = {key for key, _ in session.facts}
            assert len(keys) == 16 and keys.isdisjoint(forbidden)
            assert all(0 <= key < 256 for key in keys)
    disjoint, shared = extended.values()
    assert all({k for k, _ in left.facts}.isdisjoint(k for k, _ in right.facts)
               for left, right in combinations(disjoint, 2))
    latest = {}
    for index, session in enumerate(shared):
        current = dict(session.facts)
        overlap = latest.keys() & current.keys()
        assert len(overlap) == (8 if index in (2, 4, 6) else 0)
        assert all(latest[key] != current[key] for key in overlap)
        assert [v for _, v in session.facts] == [v for _, v in disjoint[index].facts]
        latest.update(current)
    assert len(multi.Probe.build(shared).latest) == 104


@pytest.mark.parametrize('value', (0, 7, 128, True, 8.0))
def test_invalid_chunk_bucket_rejected(model_init, value):
    with pytest.raises(ValidationError, match = 'titans_chunk_size'):
        model_init({'block': 'titans', 'titans_chunk_size': value})


@pytest.mark.parametrize('bad', (float('nan'), float('inf'), 2e-6))
def test_benchmark_oracle_rejects_nonfinite_or_out_of_tolerance_leaf(bad):
    with pytest.raises(AssertionError, match = 'absolute error'):
        max_error({'hidden': mx.array([bad])}, {'hidden': mx.array([0.0])})


def test_benchmark_timing_evaluates_warmup_and_every_repeat():
    calls = []

    def lazy():
        calls.append(len(calls))
        return mx.exp(mx.array([len(calls)], dtype = mx.float32))

    result, timing = timed(lazy, 2)
    assert calls == [0, 1, 2]
    assert result.item() == pytest.approx(mx.exp(mx.array(3.0)).item())
    assert len(timing['samples_s']) == 2 and timing['first_call_s'] > 0


def test_benchmark_oracle_compares_empty_runtime_leaves_and_rejects_shape_changes():
    empty = {'ids': mx.array([], dtype = mx.int32)}
    assert max_error(empty, empty) == {'leaves': 1, 'max_abs_error': 0.0}
    with pytest.raises(AssertionError, match = 'structure differs'):
        max_error(empty, {'ids': mx.array([0], dtype = mx.int32)})


@pytest.mark.parametrize('dim', (128, 256))
def test_metal_full_scoped_night_matches_eager_parameters_optimizer_and_morning_state(metal, model_init, dim):
    # One realistic 64-update night compares every persisted tensor, not accuracy
    # alone. The source is shared; Wake never mutates it.
    source = model_init({'block': 'titans', 'dim': dim, 'loss': 'ceonly',
                         'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
                         'titans_checkpoint_chunks': True})
    seen = multi.sessions(11)['disjoint'][:1]
    mx.disable_compile()
    try:
        reference, expected_metrics = multi._night(source, 'sleep_kl_scoped', seen, 11)
        mx.eval(reference.parameters(), reference.optimizer.opt.state, reference.snapshot())
    finally:
        mx.enable_compile()
    candidate, metrics = multi._night(source, 'sleep_kl_scoped', seen, 11, wake_batch_size = 2)
    assert max_error((candidate.parameters(), candidate.optimizer.opt.state, candidate.snapshot()),
                     (reference.parameters(), reference.optimizer.opt.state, reference.snapshot()))['max_abs_error'] <= 1e-6
    assert metrics['updates'] == expected_metrics['updates'] == 64
    assert all(mx.all(block.M == 0).item() for block in candidate.blocks if hasattr(block, 'M'))


@pytest.mark.parametrize('dim', (128, 256))
def test_eight_night_scaling_checks_exact_prior_drift_and_budget(metal, monkeypatch, dim):
    monkeypatch.setattr(multi, 'SLEEP_STEPS', 2)
    report = multi.run((11,), pretrain_steps = 2, batch_size = 2, through_night = 8,
                       dim = dim, wake_batch_size = 8, checkpoint_chunks = True, arms = ('sleep_kl_scoped',))
    assert report['settings']['dim'] == dim
    for scenario in multi.SCENARIOS:
        rows = report['seeds']['11'][scenario]['sleep_kl_scoped']
        assert len(rows) == 8 and [row['updates'] for row in rows] == [2] * 8
        assert [row['unchanged_prior_logit_drift'] for row in rows] == [None] + [0.0] * 7
        assert rows[-1]['latest']['accuracy'] >= 0
        if scenario == 'shared':
            assert all(rows[index]['revision']['logit_drift'] > 0 for index in (2, 4, 6))
            assert all(rows[index]['revision']['logit_drift'] == 0 for index in (3, 5, 7))
