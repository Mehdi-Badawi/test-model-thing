"""Wave 57 model, benchmark and freeze evidence regressions."""

from collections import Counter
from concurrent.futures import Future
from copy import deepcopy
import json
import math
import random
import runpy
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.w57_bpe_surprisal_content_write_symmetry import (
    ARMS, MERGES, STOP, VOCAB, TokenModel, centered_surprisal, parameter_count, parameter_gates, slots_of,
    training_loss,
)
from tmt.runtime import w57_bpe_surprisal_content_write_symmetry as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
EPISODES = bench.SETTINGS.eval_episodes
PURE_UNTIED, BASELINE, SURPRISAL, CONTENT, COMBINED, ORACLE = ARMS


@pytest.fixture(params=(0o177, 0o277), ids=('umask177', 'umask277'))
def restrictive_umask(request, tmp_path):
    # Depending on tmp_path makes pytest create it before the process umask tightens.
    assert tmp_path.is_dir()
    previous = bench.os.umask(request.param)
    try:
        yield request.param
    finally:
        bench.os.umask(previous)


@pytest.fixture
def fake_seeds(monkeypatch):
    """Keep every unit test off the registered held-out seeds, which stay unopened before the freeze."""
    seeds = tuple(range(101, 109))
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(bench, 'KNOWN_SEEDS', (*bench.DEV_SEEDS, *seeds))
    return seeds


# Mock evidence


def _mock_counts(seed, rate=0.25, **bands):
    """Self-consistent per-band counts for the registered evaluation set."""
    totals = bench.eval_totals(seed, EPISODES)
    counts = {}
    for band in bench.BANDS:
        n, revised = totals[band]
        hits = round(bands.get(band, rate) * n)
        latest = max(0, hits - (n - revised))
        pair = latest + (revised - latest) // 4
        stale = min((revised - pair) // 2, n - hits)
        counts[band] = bench._count(hits, n)
        for name, value in zip(bench.OVERWRITE_METRICS, (latest, stale, pair), strict=True):
            counts[f'{band}/{name}'] = bench._count(value, revised)
    counts['beyond_window'] = bench._count(sum(counts[band]['correct'] for band in bench.BEYOND),
                                           sum(totals[band][0] for band in bench.BEYOND))
    for name in bench.OVERWRITE_METRICS:
        counts[name] = bench._count(sum(counts[f'{band}/{name}']['correct'] for band in bench.BANDS),
                                    sum(totals[band][1] for band in bench.BANDS))
    return counts


def perturb(model, sigma):
    params = tree_flatten(model.trainable_parameters())
    model.update(tree_unflatten([(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]))


# Registered parity gates. Future-token influence is exactly 0.0 in every dtype. On Host R WSL1 CPU the float64
# streaming and sequence logits are bit-identical, so that gate is exactly 0.0. Float32 is bounded by a tolerance
# because 0.995-retention recurrences amplify one-ulp differences across the sequence.
PARITY = {(mx.float32, 0.0): 1e-5, (mx.float64, 0.0): 0.0, (mx.float64, 0.5): 0.0, (mx.float32, 0.5): 1e-4}


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('dtype, sigma', list(PARITY), ids=lambda value: str(value).replace('mlx.core.', ''))
def test_future_causality_and_streaming_parity(arm, dtype, sigma):
    mx.random.seed(11)
    model = TokenModel(arm)
    if sigma:
        perturb(model, sigma)
    if dtype == mx.float64:
        model.set_dtype(mx.float64, lambda current: current == mx.float32)
    seq, *_ = bench.episode(random.Random(11), 2, True)
    # Mix registered episode tokens with merged tokens so the full 1025-token table is exercised.
    tokens = mx.array(seq[:120] + [300 + 11 * index % 700 for index in range(len(seq) - 120)])
    expected = model(tokens[None, :])[0]
    assert expected.dtype == dtype
    for pivot in (1, 31, 32, 63, 128, len(seq) - 1):
        changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % VOCAB])
        actual = model(changed[None, :])[0]
        assert mx.max(mx.abs(actual[:pivot] - expected[:pivot])).item() == 0.0
    state = model.initial_state()
    logits = []
    for token in tokens:
        output, state = model.step(token, state)
        mx.eval(output, state)
        logits.append(output)
    drift = mx.max(mx.abs(mx.stack(logits) - expected)).item()
    assert drift == 0.0 if PARITY[dtype, sigma] == 0.0 else drift < PARITY[dtype, sigma]


def test_parity_report_covers_every_arm_dtype_and_noise_level():
    report = bench.parity_report(arms=(COMBINED, ORACLE), length=24)
    assert set(report) == {COMBINED, ORACLE}
    for entry in report.values():
        assert set(entry) == {'float32_init', 'float32_noise', 'float64_init', 'float64_noise', 'future_influence',
                              'surprisal_future_influence'}
        assert entry['future_influence'] == entry['surprisal_future_influence'] == 0.0
        assert entry['float64_noise'] == 0.0 and entry['float64_init'] == 0.0
        assert entry['float32_init'] < 1e-5 and entry['float32_noise'] < 1e-4


def test_backbone_and_total_parameter_gates():
    models = list(map(TokenModel, ARMS))
    gates = parameter_gates(models)
    assert gates['treatment_extra_parameters'] == 0
    assert 0.44 < gates['baseline_vs_pure_reduction'] < 0.45
    for arm, model in zip(ARMS, models, strict=True):
        assert (parameter_count(model), parameter_count(model, backbone_only=True)) == bench.REGISTERED_COUNTS[arm]


@pytest.mark.parametrize('arm', (SURPRISAL, COMBINED))
@pytest.mark.parametrize('dtype', (mx.float32, mx.float64))
def test_surprisal_uses_full_prior_prediction_and_every_prefix_is_invariant(arm, dtype):
    mx.random.seed(11)
    model = TokenModel(arm)
    model.set_dtype(dtype, lambda current: current == mx.float32)
    tokens = mx.array([[65, 58, 87, 300, 412, 65, 58, 88, 63, 65]])
    features, trace = model.features(tokens, trace_surprisal=True)
    logits = model.decode(features)
    mean = math.log(VOCAB)
    assert trace[0, 0].item() == 0
    for step in range(1, tokens.shape[1]):
        prediction = logits[0, step - 1]
        nll = (mx.logsumexp(prediction) - prediction[tokens[0, step]]).item()
        assert trace[0, step].item() == pytest.approx(nll - mean, abs=3e-6)
        mean += 0.05 * (nll - mean)
    for pivot in range(1, tokens.shape[1]):
        changed = mx.concatenate([tokens[:, :pivot], (tokens[:, pivot:] + 271) % VOCAB], axis=1)
        _, candidate = model.features(changed, trace_surprisal=True)
        assert mx.array_equal(candidate[:, :pivot], trace[:, :pivot]).item()
        changed = mx.concatenate([tokens[:, :pivot], (tokens[:, pivot:pivot + 1] + 271) % VOCAB,
                                  tokens[:, pivot + 1:]], axis=1)
        _, candidate = model.features(changed, trace_surprisal=True)
        assert mx.array_equal(candidate[:, :pivot], trace[:, :pivot]).item()


def test_surprisal_gradient_is_stopped():
    token = mx.array(2)
    mean = mx.array(0.)
    gradient = mx.grad(lambda logits: centered_surprisal(logits, token, mean)[0])(mx.arange(4).astype(mx.float32))
    assert mx.array_equal(gradient, mx.zeros_like(gradient)).item()


@pytest.mark.parametrize('arm', ARMS)
def test_last_feature_matches_full_sequence(arm):
    mx.random.seed(22)
    model = TokenModel(arm)
    tokens = mx.array([list(b'A:WB:ZA:X?A'), list(b'C:XD:WC:Y?C')])
    last = model.features(tokens, last_only=True)
    expected = model.features(tokens)[:, -1:]
    assert mx.max(mx.abs(last - expected)).item() < 1e-6


@pytest.mark.parametrize('arm', (SURPRISAL, CONTENT, COMBINED))
def test_label_free_training_has_finite_gradients_through_empty_and_written_slots(arm):
    mx.random.seed(22)
    model = TokenModel(arm)
    recall = mx.array([list(b'A:WB:ZA:X?A')])
    prose = mx.array([[STOP, 511, 712, 1, 302, 87]])
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, recall, mx.array([1]), prose, mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    assert all(mx.all(mx.isfinite(gradient)).item() for _, gradient in tree_flatten(gradients))
    gate = gradients['attention']['sal_cur']['weight']
    assert mx.any(gate != 0).item()


def test_content_routes_match_to_existing_slot_and_novel_offer_away():
    writer = TokenModel(CONTENT).attention
    matching = writer._anchors[0]
    novel = writer._anchors[1]
    value = mx.ones_like(matching)
    bank = mx.zeros((16, 33))
    bank[6] = mx.concatenate([matching, -value, mx.ones((1,))])
    updated, _, reused = writer.write(matching, value, mx.array(20.), bank)
    _, _, allocated = writer.write(novel, value, mx.array(20.), bank)
    assert reused.argmax().item() == 6
    assert allocated.argmax().item() == 1
    assert updated[6, 16].item() > 0


def test_oracle_overwrites_same_slot_after_read():
    model = TokenModel(ORACLE)
    tokens = mx.array(list(b'A:WA:X?A'))
    state = model.initial_state()
    for position, token in enumerate(tokens):
        _, state = model.step(token, state)
        if position == 2:
            before = state[2][1][0]
            assert model.attention.used_slots(state[2]) == 1
        if position == 5:
            after = state[2][1][0]
            assert model.attention.used_slots(state[2]) == 1
    assert mx.max(mx.abs(after - before)).item() > 0


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(TokenModel(arm), [300 + index % 500 for index in range(300)])
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == (0 if arm == ORACLE else slots_of(arm))


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, [1, 2, 3])


# Episode generator


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('overwrite', (False, True))
def test_episode_overload_and_revision_semantics(seed, overwrite):
    rng = random.Random(seed)
    for answer in range(4):
        tokens, supports, address, latest, stale = bench.episode(rng, answer, overwrite)
        query = tokens[-1]
        assert len(tokens) == bench.QUERY + 1 == 159 and tokens[-2] == bench.QUERY_MARKER and query in bench.KEYS
        assert len(supports) == len(set(supports)) == 12 and supports == sorted(supports)
        assert len(latest) == len(set(latest)) == 8 and set(latest) <= set(supports)
        assert tokens.count(bench.BINDING_MARKER) == 12 and ord(';') not in tokens
        assert supports[0] >= 2 and supports[-1] <= bench.QUERY - bench.MIN_LAG
        assert all(later - earlier >= 3 for earlier, later in zip(supports, supports[1:]))
        bound = {pos for pos in range(2, len(tokens) - 2)
                 if tokens[pos - 2] in bench.KEYS and tokens[pos - 1] == bench.BINDING_MARKER
                 and tokens[pos] in bench.VALUES}
        assert bound == set(supports)
        assert {tokens[pos - 2] for pos in latest} == set(bench.KEYS)
        assert sum(byte in bench.VALUES for byte in tokens) == 24
        multiplicity = Counter(tokens[pos - 2] for pos in supports)
        assert sorted(multiplicity.values()) == [1] * 4 + [2] * 4
        assert tokens[supports[address] - 2] == query and tokens[supports[address]] == bench.VALUES[answer]
        assert supports[address] in latest
        earlier = set(supports) - set(latest)
        for pos in earlier:
            current = next(i for i in latest if tokens[i - 2] == tokens[pos - 2])
            assert pos < current and tokens[current] != tokens[pos]
        query_stale = [bench.VALUES.index(tokens[pos]) for pos in earlier if tokens[pos - 2] == query]
        assert query_stale == ([stale] if overwrite else []) and (stale >= 0) == overwrite
        assert (multiplicity[query] == 2) == overwrite
        # Latest values hold each of the four values exactly twice, so the value histogram reveals nothing.
        assert sorted(Counter(tokens[pos] for pos in latest).values()) == [2, 2, 2, 2]


def test_episode_has_no_delimiter_stride_or_anchor_structure():
    rng = random.Random(53)
    episodes = [bench.episode(rng, i % 4, bool(i % 2))[1] for i in range(2000)]
    ends = Counter(position for supports in episodes for position in supports)
    # Every admissible value-byte index occurs, with no fixed anchor lags or stride grid.
    assert set(ends) == set(range(2, bench.QUERY - bench.MIN_LAG + 1))
    residues = Counter(position % 3 for supports in episodes for position in supports)
    assert max(residues.values()) / sum(residues.values()) < 0.36
    anchored = {bench.QUERY - lag for lag in (30, 78, 110, 142)}
    share = sum(ends[position] for position in anchored) / sum(ends.values())
    assert share < 4 / (bench.MAX_LAG - bench.MIN_LAG + 1) * 1.4
    assert all(len(set(later - earlier for earlier, later in zip(s, s[1:]))) > 1 for s in episodes[:50])


def test_colon_positions_are_independent_of_the_queried_key():
    rng = random.Random(54)
    lags, spans = {key: [] for key in bench.KEYS}, {key: [] for key in bench.KEYS}
    for key, answer, revised in bench._balanced_grid(rng, 64 * 75):
        tokens, supports, address, _, _ = bench.episode(rng, answer, revised, queried=key)
        lags[tokens[-1]].append(bench.QUERY - supports[address])
        spans[tokens[-1]].append(sum(supports) / len(supports))
    for samples, limit in ((lags, 10.0), (spans, 3.0)):
        means = [sum(values) / len(values) for values in samples.values()]
        assert max(means) - min(means) < limit


@pytest.mark.parametrize('revised', (False, True))
def test_label_free_generation_returns_identical_tokens_without_teachers(revised):
    expected, *_ = bench.episode(random.Random(33), 2, revised)
    tokens = bench.episode(random.Random(33), 2, revised, tokens_only=True)
    assert tokens == expected


@pytest.mark.parametrize('lag,band', [(1, None), (2, None), (15, None), (16, 'in_window'), (24, 'in_window'), (25, 'mid'), (64, 'mid'),
                                      (65, 'far'), (104, 'far'), (105, 'deep'), (156, 'deep'),
                                      (157, None), (0, None), (-3, None)])
def test_lag_band_boundaries(lag, band):
    assert bench.band_of(lag) == band


def test_eval_balances_keys_answers_and_revisions_jointly():
    expected = {(key, value, revised): EPISODES // 64 for key in bench.KEYS
                for value in range(4) for revised in (False, True)}
    for seed in (11, 101):
        tokens, labels, stale, lags = bench._evaluation_batches(seed, EPISODES)
        actual = Counter((key, label, old >= 0)
                         for key, label, old in zip(tokens[:, -1].tolist(), labels.tolist(), stale.tolist(), strict=True))
        assert actual == expected and len(lags) == EPISODES


@pytest.mark.parametrize('seed', (11, 22, 33, 101, 108))
def test_eval_totals_partition_the_registered_set(seed):
    totals = bench.eval_totals(seed, EPISODES)
    assert tuple(totals) == bench.BANDS
    assert sum(n for n, _ in totals.values()) == EPISODES
    assert sum(r for _, r in totals.values()) == EPISODES // 2
    assert all(0 < r <= n for n, r in totals.values())
    _, labels, stale, lags = bench._evaluation_batches(seed, EPISODES)
    assert all(16 <= lag <= 156 for lag in lags)
    assert Counter(bench.band_of(lag) for lag in lags) == Counter({band: n for band, (n, _) in totals.items()})


def test_eval_set_is_deterministic_and_seed_specific():
    first = bench._evaluation_set(11, EPISODES)
    bench._evaluation_set.cache_clear()
    assert bench._evaluation_set(11, EPISODES) == first
    assert bench._evaluation_set(22, EPISODES) != first


def test_balanced_grid_rejects_unbalanced_counts():
    with pytest.raises(ValidationError, match='balance'):
        bench._balanced_grid(random.Random(1), 100)


# Key-blind cue control


def test_key_blind_predictors_cap_at_thirty_percent_on_four_thousand_episodes():
    control = bench.key_blind_control()
    assert control['episodes'] >= 4096 and control['fit_episodes'] > 0
    bench._verify_key_blind(control)
    for family in ('position_only', 'full_context'):
        assert control[family]['overall']['total'] == 4096
        assert control[family]['beyond_window']['total'] < 4096
        assert control[family]['overall']['rate'] <= 0.30
        assert control[family]['beyond_window']['rate'] <= 0.30


def test_cutoff_can_raise_conditional_key_blind_accuracy():
    result = bench.cutoff_control()
    assert 0.25 < result['conditional_pigeonhole_floor'] <= result['conditional_bayes_rate']
    assert result['overall']['rate'] <= 0.30
    assert result['overall']['rate'] < result['beyond_window']['rate'] <= 0.35
    assert 0.276 < float(bench.exact_pigeonhole_floor()) < 0.277


def test_position_readers_detect_a_planted_anchor():
    # The Wave 48 leak: a fixed lag anchor lets a colon-position reader recover the queried value.
    rng, reader = random.Random(48), bench.FULL_CONTEXT_READERS.index(('lag', 30))
    hits = 0
    for _ in range(500):
        answer = rng.randrange(4)
        free = [position for position in range(2, 150) if position != bench.QUERY - 30]
        bound = [(position, ord('A'), bench.VALUES[answer if position == bench.QUERY - 30 else rng.randrange(4)])
                 for position in rng.sample(free, 11) + [bench.QUERY - 30]]
        view = {'bound': bound, 'latest': [], 'stale': [], 'noise': []}
        hits += bench._predictions(view)[reader] == answer
    assert hits == 500


def test_generator_gives_a_fixed_lag_reader_no_advantage():
    rng, hits = random.Random(49), Counter()
    for index in range(1024):
        tokens, supports, address, _, _ = bench.episode(rng, index % 4, bool(index % 2))
        predictions = bench._predictions(bench._view(tokens[:-1]))
        for reader in (30, 78, 110, 142):
            hits[reader] += predictions[bench.FULL_CONTEXT_READERS.index(('lag', reader))] == index % 4
    assert all(count / 1024 < 0.34 for count in hits.values())


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w57.lock'
    original_fsync = bench.os.fsync
    synced = []

    def record_sync(fd):
        synced.append(bench.stat.S_ISDIR(bench.os.fstat(fd).st_mode))
        original_fsync(fd)

    monkeypatch.setattr(bench.os, 'fsync', record_sync)
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600
    assert synced == [False, True]


def test_lock_refuses_a_symlink(tmp_path):
    target = tmp_path / 'outside'
    lock = tmp_path / 'held_out_w57.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def test_failed_permission_restore_removes_exclusive_artifact(tmp_path, monkeypatch):
    path = tmp_path / 'lock'

    def fail_chmod(fd, permissions):
        raise PermissionError('injected chmod failure')

    with monkeypatch.context() as patch:
        patch.setattr(bench.os, 'fchmod', fail_chmod)
        with pytest.raises(PermissionError, match='chmod failure'):
            bench.acquire_lock(path, FREEZE, 'a' * 64, 'b' * 64)
    assert not path.exists()
    bench.acquire_lock(path, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(path.stat().st_mode) == 0o600


def test_artifact_permissions_under_restrictive_umask(tmp_path, restrictive_umask):
    parent = tmp_path / 'private'
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    output = parent / 'evidence.json'
    bench.write_json_excl(output, {'complete': True})
    assert bench.stat.S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(output.read_bytes()) == {'complete': True}
    assert [entry.name for entry in parent.iterdir()] == ['evidence.json']


def test_new_root_restores_owner_bits_under_restrictive_umask(tmp_path, restrictive_umask):
    root = tmp_path / 'fresh-locked-root'
    bench.ensure_root(root, create=True)
    lock = root / 'lock'
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(root.stat().st_mode) == 0o700
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600


def test_lock_is_exclusive_under_restrictive_umask(tmp_path, restrictive_umask):
    lock = tmp_path / 'held_out_w57.lock'
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_restrictive_umask_fixture_creates_tmp_path_before_changing_umask(tmp_path, restrictive_umask):
    assert tmp_path.is_dir()
    assert bench.os.umask(restrictive_umask) == restrictive_umask


@pytest.mark.parametrize('seed', (*bench.DEV_SEEDS, 101))
def test_mock_counts_satisfy_the_polytope(seed, fake_seeds):
    for rate in (0.0, 0.25, 0.6, 1.0):
        bench._validate_counts(_mock_counts(seed, rate), seed, EPISODES)


@pytest.mark.parametrize('field,delta', (
    ('mid', 10**6), ('far/overwrite_latest', 5), ('deep/overwrite_stale', 200), ('in_window/overwrite_pair', 1),
))
def test_count_polytope_rejects_inconsistent_band_counts(field, delta):
    counts = _mock_counts(11, 0.5)
    total = counts[field]['total']
    forged = min(total, counts[field]['correct'] + delta)
    if forged == counts[field]['correct']:
        forged = counts[field]['correct'] - 1
    counts[field] = bench._count(forged, total)
    with pytest.raises(ValidationError, match='inconsistent|invalid journal recall'):
        bench._validate_counts(counts, 11, EPISODES)


def test_count_polytope_enforces_latest_bounds_from_hits():
    counts = _mock_counts(11, 0.5)
    n, revised = bench.eval_totals(11, EPISODES)['mid']
    counts['mid'] = bench._count(n, n)
    counts['mid/overwrite_latest'] = bench._count(0, revised)
    with pytest.raises(ValidationError, match='inconsistent lag band'):
        bench._validate_counts(counts, 11, EPISODES)


def test_count_polytope_enforces_stale_at_most_wrong():
    counts = _mock_counts(11, 0.9)
    revised = counts['far/overwrite_latest']['total']
    latest = counts['far/overwrite_latest']['correct']
    counts['far/overwrite_stale'] = bench._count(revised - latest + 1, revised)
    with pytest.raises(ValidationError, match='inconsistent lag band'):
        bench._validate_counts(counts, 11, EPISODES)


def test_count_polytope_enforces_pair_between_latest_and_not_stale():
    counts = _mock_counts(11, 0.9)
    revised = counts['deep/overwrite_pair']['total']
    counts['deep/overwrite_pair'] = bench._count(counts['deep/overwrite_latest']['correct'] - 1, revised)
    with pytest.raises(ValidationError, match='inconsistent lag band'):
        bench._validate_counts(counts, 11, EPISODES)
    counts = _mock_counts(11, 0.9)
    counts['deep/overwrite_pair'] = bench._count(revised - counts['deep/overwrite_stale']['correct'] + 1, revised)
    with pytest.raises(ValidationError, match='inconsistent lag band'):
        bench._validate_counts(counts, 11, EPISODES)


def test_pooled_counts_must_equal_their_bands():
    counts = _mock_counts(11, 0.5)
    pooled = counts['beyond_window']
    counts['beyond_window'] = bench._count(pooled['correct'] - 1, pooled['total'])
    with pytest.raises(ValidationError, match='pooled beyond-window'):
        bench._validate_counts(counts, 11, EPISODES)
    counts = _mock_counts(11, 0.5)
    pooled = counts['overwrite_pair']
    counts['overwrite_pair'] = bench._count(pooled['correct'] + 1, pooled['total'])
    with pytest.raises(ValidationError, match='pooled overwrite'):
        bench._validate_counts(counts, 11, EPISODES)


@pytest.mark.parametrize('mutation', ('total', 'extra', 'missing', 'rate', 'bool'))
def test_counts_reject_forged_totals_and_schema(mutation):
    counts = _mock_counts(11, 0.5)
    if mutation == 'total':
        counts['mid'] = bench._count(counts['mid']['correct'], counts['mid']['total'] + 1)
    elif mutation == 'extra':
        counts['16'] = bench._count(1, 2)
    elif mutation == 'missing':
        counts.pop('far')
    elif mutation == 'rate':
        counts['far']['rate'] += 1e-9
    else:
        counts['far']['correct'] = True
    with pytest.raises(ValidationError, match='invalid journal recall counts'):
        bench._validate_counts(counts, 11, EPISODES)


@pytest.mark.parametrize('seed', (0, 12, -11, True, 11.0, 10**400, '11'))
def test_counts_reject_unregistered_seeds(seed):
    with pytest.raises(ValidationError, match='invalid journal recall seed'):
        bench._validate_counts(_mock_counts(11), seed, EPISODES)


def test_dev_gates_project_the_wall_time_and_report_descriptive_metrics():
    rows = [{'arm': arm, 'seed': seed, 'last_loss': 2.0, 'wall_seconds': 70.0}
            for seed in bench.DEV_SEEDS for arm in ARMS]
    base = {'bytes': 1, 'unigram_nll_nats': 5 * math.log(2), 'bigram_nll_nats': 4 * math.log(2)}
    summary = {'arms': {arm: {'prose_bpb': 3.99, 'beyond_window': 0.3} for arm in ARMS}}
    gates = bench.dev_gates(rows, summary, base)
    assert gates['finite_pass'] and gates['budget_pass']
    assert gates['predicted_held_out_seconds'] == 48 * 70 / 2
    assert gates['beyond_window'][ARMS[0]] == 0.3 and gates['bigram_gain_bpb'][ARMS[0]] == pytest.approx(0.01)
    for row in rows:
        row['wall_seconds'] = 101.0
    assert not bench.dev_gates(rows, summary, base)['budget_pass']
    # Weak dev recall does not block the freeze, so honest difficulty is reported not gated.
    summary['arms'][ARMS[-1]]['beyond_window'] = 0.0
    for row in rows:
        row['wall_seconds'] = 70.0
    gates = bench.dev_gates(rows, summary, base)
    assert gates['budget_pass'] and gates['beyond_window'][ARMS[-1]] == 0.0
    assert set(gates) == {'finite_pass', 'beyond_window', 'prose_gain_bpb', 'bigram_gain_bpb',
                          'predicted_held_out_seconds', 'budget_pass'}
    with pytest.raises(ValidationError, match='all six arms on all three dev seeds'):
        bench.dev_gates(rows[1:], summary, base)


# Row and baseline validators


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf'), 20])
def test_prose_baseline_rejects_invalid_unigram_bit_total(bad):
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline({'bytes': 7, 'unigram_nll_nats': 12, 'bigram_nll_nats': 11, 'ubits': bad})


@pytest.mark.parametrize('count,message', [(0, 'prose baselines'), (10**6 + 1, 'prose baselines'),
                                           (True, 'prose baselines'), (10**400, 'prose baselines'),
                                           (-1, 'prose baselines')])
def test_prose_baseline_bounds_bytes_before_arithmetic(count, message):
    with pytest.raises(ValidationError, match=message):
        bench._validate_baseline({'bytes': count, 'unigram_nll_nats': 12.0, 'bigram_nll_nats': 11.0,
                                  'ubits': 12.0 / math.log(2)})


def test_prose_baseline_accepts_the_registered_range():
    bench._validate_baseline({'bytes': 10**6, 'unigram_nll_nats': 999_999.0, 'bigram_nll_nats': 11.0,
                              'ubits': 999_999.0 / math.log(2)})
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline({'bytes': 10**6, 'unigram_nll_nats': 1_000_000.0, 'bigram_nll_nats': 11.0,
                                  'ubits': 1_000_000.0 / math.log(2)})


def _row():
    counts = _mock_counts(11)
    return {
        'status': 'complete', 'mode': 'dev', 'freeze': None, 'arm': PURE_UNTIED, 'seed': 11,
        'params': 31087, 'backbone_params': 1334, 'bank': {'capacity': 0, 'used': 0},
        'reader': {'kind': 'none', 'head': 'untied'}, 'counts': counts, 'untrained': deepcopy(counts),
        'prose': {'bytes': 64, 'nll_nats': 100.0},
        'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': 0, 'recurrent_peak_bytes': 448},
        'train_seconds': 3.0, 'wall_seconds': 5.0, 'last_loss': 2.0,
        'baselines': {'bytes': 64, 'unigram_nll_nats': 130, 'bigram_nll_nats': 110, 'ubits': 130 / math.log(2)},
    }


@pytest.mark.parametrize('field,value,reason', (
    ('params', 15_235, 'parameter counts'), ('backbone_params', 10**400, 'parameter counts'),
    ('params', True, 'parameter counts'), ('params', 31087.0, 'parameter counts'),
    ('seconds', 5e-324, 'streaming counts'), ('bytes', 10**400, 'prose totals'),
    ('bytes', 0, 'prose totals'), ('bytes', 10**6 + 1, 'baseline bytes|prose totals'), ('bytes', True, 'prose totals'),
    ('seconds', 1, 'streaming counts'), ('seconds', 0, 'streaming counts'), ('seconds', float('inf'), 'streaming counts'),
    ('seconds', bench.sys.float_info.min, 'streaming throughput'), ('seconds', False, 'streaming counts'),
    ('seconds', float('nan'), 'streaming counts'), ('nll_nats', -1, 'prose totals'),
    ('nll_nats', 64_001, 'prose totals'), ('nll_nats', float('inf'), 'prose totals'),
    ('nll_nats', float('nan'), 'prose totals'), ('nll_nats', 10**400, 'prose totals'),
    ('nll_nats', 1_000_000, 'prose totals'), ('nll_nats', True, 'prose totals'),
    ('last_loss', float('nan'), 'loss or timing'), ('last_loss', 0, 'loss or timing'),
    ('wall_seconds', False, 'loss or timing'), ('wall_seconds', 3.5, 'loss or timing'),
    ('train_seconds', 10**400, 'loss or timing'), ('seed', 12, 'recall seed'),
))
def test_validate_row_rejects_forged_metrics(field, value, reason):
    row = _row()

    def validate():
        bench._validate_row(row, bench.SETTINGS, mode='dev', freeze=None, expected_bytes=64)

    validate()
    target = row['stream'] if field == 'seconds' else row['prose'] if field in {'bytes', 'nll_nats'} else row
    target[field] = value
    with pytest.raises(ValidationError, match=reason):
        validate()


@pytest.mark.parametrize('seconds', (1e-3, 1.0, 1000.0))
def test_validate_row_accepts_normal_durations(seconds):
    row = _row()
    row['stream']['seconds'] = seconds
    row['wall_seconds'] = row['train_seconds'] + seconds + 1
    bench._validate_row(row, bench.SETTINGS, mode='dev', freeze=None, expected_bytes=64)


# Journals and hostile JSON


@pytest.mark.parametrize('raw', (b'{"x": 1, "x": 2}\n', b'{"x":NaN}\n', b'{}', b'\xff\n', b'[]\n',
                                 b'{"x": 1e999}\n', b'{"x": -Infinity}\n'))
def test_malformed_journal_is_rejected(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('raw', (
    b'{}\n' * (bench.MAX_JOURNAL_ROWS + 1),
    b'{"x": "' + b'a' * (16 * 1024) + b'"}\n',
    b'{"x": ' + b'[' * 2000 + b'0' + b']' * 2000 + b'}\n',
    b'{"x": ' + b'[' * 100_000 + b']' * 100_000 + b'}\n',
    b'{"x": ' + b'{"a":' * 100_000 + b'0' + b'}' * 100_000 + b'}\n',
    b'{"x": 1e99999}\n',
    b'{"x": ' + b'9' * 4500 + b'}\n',
    b'{"x": 214748364700}\n',
    b'{"x": 1' + b'0' * 400 + b'}\n',
))
def test_journal_rejects_oversized_or_deep_records(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('error', (OverflowError, RecursionError, ValueError))
def test_journal_wraps_decoder_error(monkeypatch, error):
    def overflow(*args, **kwargs):
        raise error('injected decoder failure')

    monkeypatch.setattr(bench.json, 'loads', overflow)
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(b'{}\n')


def test_journal_file_read_is_bounded(monkeypatch, tmp_path):
    path = tmp_path / 'oversized.jsonl'
    with path.open('wb') as stream:
        stream.truncate(bench.MAX_JOURNAL_BYTES + 1)
    monkeypatch.setattr(bench, 'JOURNAL', path)
    with pytest.raises(bench.JournalError, match='byte bounds'):
        bench._read_journal_file()


def test_bpe_vocab_and_training_only_documents():
    train = bench._read_prose('train')
    dev = bench._read_prose('dev')
    bench._check_disjoint(dev, train)
    tokenizer = bench.Tokenizer(bench.fit_bpe(bench._paragraphs(train)))
    assert VOCAB == 1025 == len(tokenizer.pieces)
    assert MERGES == 768 == len(set(tokenizer.merges))
    assert STOP == 256 and bench.verify_reserved_tokens(tokenizer)
    raw = bytes(range(256))
    encoded = tokenizer.encode(raw)
    assert STOP not in encoded and tokenizer.decode(encoded) == raw
    records = bench._paragraphs(dev)
    info = bench._bpe_info(tokenizer, train, records)
    assert info['fit_documents'] == sorted(train)
    assert info['bytes'] == sum(len(p.encode()) + 1 for p in records)
    assert 0 < info['scored_tokens'] < info['bytes']
    assert info['total_tokens'] == info['scored_tokens'] + len(records)


def test_held_out_prose_guard_precedes_git(monkeypatch, forbid_call):
    monkeypatch.setattr(bench, 'recover_freeze', lambda: {'freeze': FREEZE, 'pid': -1})
    monkeypatch.setattr(bench, '_git', forbid_call)
    with pytest.raises(ValidationError, match='requires the acquired freeze lock'):
        bench._read_prose('held_out', freeze=FREEZE)


def test_registered_corpus_contract():
    targets = {'vocab': 1025, 'merges': 768, 'scored_tokens': 1463, 'total_tokens': 1474, 'bytes': 3374}
    samples = ['record'] * 11
    bench._verify_heldout_corpus(samples, 1, targets)
    with pytest.raises(ValidationError, match='registered BPE'):
        bench._verify_heldout_corpus(samples, 1, dict(targets, scored_tokens=1474))
    with pytest.raises(ValidationError, match='registered BPE'):
        bench._verify_heldout_corpus(samples, 1, dict(targets, total_tokens=1463))


@pytest.fixture(scope='module')
def registered_controls():
    return {'key_blind': bench.key_blind_control(), 'cutoff_control': bench.cutoff_control()}


@pytest.mark.parametrize('reader', ('fitted', 'cutoff-aware'))
def test_rejects_key_blind_control_above_its_threshold(registered_controls, reader):
    evidence = deepcopy(registered_controls)
    if reader == 'fitted':
        entry = evidence['key_blind']['full_context']['beyond_window']
        hits = entry['total'] * 30 // 100 + 1
        entry.update(correct=hits, rate=hits / entry['total'])
        match = 'exceeds 30%'
    else:
        entry = evidence['cutoff_control']['beyond_window']
        hits = entry['total'] * 35 // 100 + 1
        entry.update(correct=hits, rate=hits / entry['total'])
        match = 'exceeds 35%'
    bench._verify_registered_controls(registered_controls)
    with pytest.raises(ValidationError, match=match):
        bench._verify_registered_controls(evidence)


def _git_in(repo, *args):
    return subprocess.check_output(
        ['git', '-c', 'user.name=Mehdi-Badawi',
         '-c', 'user.email=313264730+Mehdi-Badawi@users.noreply.github.com', *args],
        cwd=repo, encoding='utf-8', stderr=subprocess.PIPE,
    ).strip()


@pytest.fixture
def audit_evidence(tmp_path, monkeypatch, fake_seeds, registered_controls):
    # Only development and training prose from the real base may be read in tests.
    # Exercise the complete audit against separate, synthetic pinned scoring blobs.
    train = bench._read_prose('train')
    dev = bench._read_prose('dev')
    heldout = {
        'mini-test-a.md': (
            'Counselors rotated the reflective cylinders steadily beside the zigzagging gallery.',
            'Inside the cobalt cabinet, a brass compass pointed toward the narrow galley door.',
            *next(iter(dev.values()))[:1],
        ),
        'mini-test-b.md': (
            'These unusual chrysalis molds splintered across six sloping, snowy embankments.',
            'Wintry clouds covered the small harbor, where long ropes moored empty wooden dories.',
        ),
    }
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git_in(repo, 'init', '--quiet')
    for name, records in (train | dev | heldout).items():
        path = repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('\n\n'.join(records) + '\n', encoding='utf-8')
    _git_in(repo, 'add', '.')
    _git_in(repo, 'commit', '--quiet', '-m', 'Synthetic showcase for lock verification')
    base = _git_in(repo, 'rev-parse', 'HEAD')
    evidence = tmp_path / 'pre-freeze'
    evidence.mkdir(mode=0o700)
    controls_file, dev_file, blind_file = (evidence / filename for filename in ('controls.json', 'dev.json', 'key_blind.json'))
    baseline_dev = _row()['baselines']
    dev_rows = []
    for seed in bench.DEV_SEEDS:
        for arm in ARMS:
            row = _row()
            params, backbone = bench.REGISTERED_COUNTS[arm]
            attn, recurrent = bench._state_budget(arm)
            counts = _mock_counts(seed)
            row.update(seed=seed, arm=arm, params=params, backbone_params=backbone,
                       counts=counts, untrained=counts,
                       bank={'capacity': slots_of(arm), 'used': slots_of(arm)},
                       reader={'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
                       stream=dict(row['stream'], attention_peak_bytes=attn, recurrent_peak_bytes=recurrent))
            dev_rows.append(row)
    control_rows = [{key: row[key] for key in ('mode', 'seed', 'arm', 'untrained')} for row in dev_rows]
    max_rate = max(row['untrained'][metric]['rate'] for row in dev_rows for metric in bench.RECALL_METRICS)
    controls_content = bench._json({'rows': control_rows, 'max_rate': max_rate, **registered_controls})
    controls = bench.hashlib.sha256(controls_content).hexdigest()
    controls_file.write_bytes(controls_content)
    blind_file.write_bytes(bench._json(registered_controls))
    dev_summary = bench.summarize(dev_rows, bench.DEV_SEEDS, bench.SETTINGS, held_out=False, expected_bytes=64)
    gates = bench.dev_gates(dev_rows, dev_summary, baseline_dev)
    dev_content = bench._json(dict(mode='dev', seeds=bench.DEV_SEEDS, settings=bench.asdict(bench.SETTINGS),
                                  controls_sha256=controls, workers=2, baselines=baseline_dev, rows=dev_rows,
                                  summary=dev_summary, dev_gates=gates, wall_seconds=50.0))
    development = bench.hashlib.sha256(dev_content).hexdigest()
    dev_file.write_bytes(dev_content)
    control_pin = bench.hashlib.sha256(bench._json(registered_controls)).hexdigest()
    for name in bench.FREEZE_FILES:
        path = repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(f'Controls LF SHA-256 `{controls}`\nDev LF SHA-256 `{development}`\n'
                        f'Key-blind LF SHA-256 `{control_pin}`\n', encoding='utf-8')
    _git_in(repo, 'add', '.')
    _git_in(repo, 'commit', '--quiet', '-m', 'Synthetic freeze')
    freeze = _git_in(repo, 'rev-parse', 'HEAD')
    _git_in(repo, 'commit', '--quiet', '--allow-empty', '-m', 'Wrong parent for freeze')
    wrong_parent = _git_in(repo, 'rev-parse', 'HEAD')
    _git_in(repo, 'checkout', '--quiet', '--detach', freeze)
    sources = {'train': tuple(train), 'dev': tuple(dev), 'held_out': tuple(heldout)}
    locked = tmp_path / 'locked'
    locked.mkdir(mode=0o700)
    for name, value in {
        'CONTROLS': controls_file, 'DEVELOPMENT': dev_file, 'KEY_BLIND': blind_file,
        'BASE': base, 'REPO': repo, 'PROSE_SOURCES': sources, 'ROOT': locked,
        'LOCK': locked / 'held_out.lock', 'JOURNAL': locked / 'held_out.rows.jsonl', 'OUTPUT': locked / 'held_out.json',
    }.items():
        monkeypatch.setattr(bench, name, value)
    bench.acquire_lock(bench.LOCK, freeze, controls, development)
    bench.verify_freeze_commit(freeze)
    train, dev = map(bench._read_prose, ('train', 'dev'))
    corpus, excluded = bench._heldout_prose(freeze, train, dev)
    training, scoring = map(bench._paragraphs, (train, corpus))
    tokenizer = bench.Tokenizer(bench.fit_bpe(training))
    info = bench._bpe_info(tokenizer, train, scoring)
    assert excluded == 1 and len(scoring) == 4
    monkeypatch.setattr(bench, 'HELDOUT_CORPUS', {
        'records': len(scoring), 'exclusions': excluded,
        **{field: info[field] for field in ('vocab', 'merges', 'scored_tokens', 'total_tokens', 'bytes')},
    })
    baseline = bench._baseline_prose(training, scoring)
    rows = []
    for seed in fake_seeds:
        for arm in ARMS:
            row = _row()
            params, backbone = bench.REGISTERED_COUNTS[arm]
            attn, recurrent = bench._state_budget(arm)
            counts = _mock_counts(seed)
            row.update(seed=seed, arm=arm, mode='held_out', freeze=freeze, params=params, backbone_params=backbone,
                       counts=counts, untrained=counts, baselines=baseline,
                       bank={'capacity': slots_of(arm), 'used': slots_of(arm)},
                       reader={'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
                       prose={'bytes': baseline['bytes'], 'nll_nats': 100.0},
                       stream={'tokens': 256, 'seconds': 1.0,
                               'attention_peak_bytes': attn, 'recurrent_peak_bytes': recurrent})
            rows.append(row)
    summary = bench.summarize(rows, fake_seeds, bench.SETTINGS, held_out=True,
                              expected_bytes=baseline['bytes'], freeze=freeze)
    payload = bench._build_payload('held_out', freeze, 2, fake_seeds, bench.SETTINGS, 150.0, rows, summary,
                                   baseline, b'', train, corpus, scoring, excluded, controls, info, development,
                                   registered_controls=registered_controls,
                                   projected_wall_seconds=gates['predicted_held_out_seconds'])
    metadata = {key: value for key, value in payload.items() if key not in ('rows', 'summary', 'journal_sha256')}

    def publish():
        raw = b''.join(map(bench._json, [*rows, {'run_metadata': metadata}]))
        bench.JOURNAL.write_bytes(raw)
        bench.OUTPUT.write_bytes(bench._json(dict(metadata, rows=rows, summary=summary,
                                                journal_sha256=bench.hashlib.sha256(raw).hexdigest())))

    publish()
    return metadata, wrong_parent, publish


def test_evidence_audit_rebuilds_from_pinned_git_and_corpus(audit_evidence):
    rows, payload = bench.audit_journal(evidence=True, verify_published=False)
    assert len(rows) == 48 and payload['bpe']['vocab'] == 1025
    assert not payload['summary']['decisions']['primary_pass']
    assert payload['summary']['decisions']['collapse_counts'] == dict.fromkeys(ARMS, 8)


@pytest.mark.parametrize('defect', (
    'omitted-bpe', 'empty-bpe', 'partial-bpe', 'vocab', 'merges', 'scored_tokens', 'total_tokens', 'bytes',
    'merges_sha256', 'fit_documents', 'training_prose_sha256', 'scoring_prose_sha256', 'training_documents',
    'scoring_documents', 'scoring_prose_records', 'overlapping_scoring_records_excluded', 'baselines',
    'metadata-freeze', 'nonexistent-freeze', 'wrong-parent-freeze', 'prereg-pin', 'control-record', 'wall_seconds', 'projected_wall_seconds',
))
def test_audit_journal_rejects_forged_corpus_and_freeze_as_journal_error(audit_evidence, defect):
    metadata, wrong_parent, publish = audit_evidence
    if defect == 'omitted-bpe':
        del metadata['bpe']
    elif defect == 'empty-bpe':
        metadata['bpe'] = {}
    elif defect == 'partial-bpe':
        del metadata['bpe']['merges_sha256']
    elif defect in metadata['bpe']:
        metadata['bpe'][defect] = None
    elif defect == 'control-record':
        metadata['registered_controls'] = {}
    elif defect == 'metadata-freeze':
        metadata['freeze'] = '7' * 40
    elif defect in ('nonexistent-freeze', 'wrong-parent-freeze', 'prereg-pin'):
        lock = bench.recover_freeze()
        if defect == 'prereg-pin':
            lock['controls_sha256'] = 'c' * 64
        else:
            lock['freeze'] = wrong_parent if defect == 'wrong-parent-freeze' else '7' * 40
        bench.LOCK.write_bytes(bench._json(lock))
    else:
        metadata[defect] = None
    publish()
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True, verify_published=False)


@pytest.mark.parametrize('wall', (0, 1, 0.0, -1.0, 5e-324, float('inf'), float('nan'), 2400.001, 10**400))
def test_terminal_wall_seconds_checked_before_arithmetic(wall):
    with pytest.raises(ValidationError, match='wall_seconds'):
        bench._verify_run_manifest({'wall_seconds': wall}, [{'wall_seconds': 1.0}], None, FREEZE)


@pytest.mark.parametrize('raw', (b'{"x": NaN}', b'{"x": 1e999}', b'{"x": 5e-324}', b'{"x": 1, "x": 2}'))
def test_evidence_decoder_directly_rejects_nonfinite_and_duplicate_json(raw):
    with pytest.raises(bench.JournalError):
        bench.decode_json(raw)


def test_synthetic_locked_run_and_independent_audit(audit_evidence, tmp_path, monkeypatch):
    metadata, _, _ = audit_evidence
    *reference, _ = bench.read_journal(bench.JOURNAL.read_bytes())
    freeze = metadata['freeze']
    _git_in(bench.REPO, 'checkout', '--detach', freeze)
    original = {(row['seed'], row['arm']): row for row in reference}
    out = tmp_path / 'new-run'
    out.mkdir(mode=0o700)
    for name, value in {'ROOT': out, 'LOCK': out / 'lock', 'OUTPUT': out / 'payload.json',
                        'JOURNAL': out / 'rows.jsonl'}.items():
        monkeypatch.setattr(bench, name, value)

    def fast_cell(job):
        seed, arm, _, _, _, _, expected, _ = job
        assert expected is None and seed in bench.HELDOUT_SEEDS
        row = deepcopy(original[seed, arm])
        row.update(train_seconds=0.0001, wall_seconds=0.001)
        row['stream']['seconds'] = 0.0001
        return row

    class Pool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 2 and mp_context.get_start_method() == 'spawn'

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            pass

        def submit(self, function, job):
            future = Future()
            future.set_result(function(job))
            return future

    controls, development = bench.CONTROLS, bench.DEVELOPMENT
    monkeypatch.setattr(bench, '_run_arm', fast_cell)
    monkeypatch.setattr(bench, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(bench.os, 'nice', lambda increment: 10)

    published = bench.run_benchmark(
        'held_out', 2, str(bench.OUTPUT), lock=str(bench.LOCK), freeze=freeze,
        controls=str(controls), dev_artifact=str(development),
    )
    assert len(published['rows']) == 48 and bench.stat.S_IMODE(bench.LOCK.stat().st_mode) == 0o600
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    runner['_audit_exact_payload'](before_report=True)

    with pytest.raises(FileExistsError):
        bench.run_benchmark('held_out', 2, str(bench.OUTPUT), lock=str(bench.LOCK), freeze=freeze,
                            controls=str(controls), dev_artifact=str(development))


@pytest.mark.parametrize('missing', ('ROOT', 'LOCK'))
def test_missing_root_or_lock_is_journal_error(tmp_path, monkeypatch, missing):
    root = tmp_path / 'locked'
    if missing == 'LOCK':
        root.mkdir(mode=0o700)
    monkeypatch.setattr(bench, 'ROOT', root)
    monkeypatch.setattr(bench, 'LOCK', root / 'lock')
    with pytest.raises(bench.JournalError) as info:
        bench.audit_journal(evidence=True)
    assert isinstance(info.value.__cause__, OSError)


def test_published_digest_verification_is_default(audit_evidence):
    with pytest.raises(bench.JournalError, match='committed held-out report is missing'):
        bench.audit_journal(evidence=True)
    report = bench.REPO / bench.REPORT
    report.parent.mkdir(exist_ok=True)
    digests = {'journal_sha256': bench.JOURNAL, 'payload_sha256': bench.OUTPUT}
    expected = ''.join(f'- {field} `{bench.hashlib.sha256(path.read_bytes()).hexdigest()}`\n'
                       for field, path in digests.items())
    report.write_text(expected)
    _git_in(bench.REPO, 'add', bench.REPORT)
    _git_in(bench.REPO, 'commit', '--quiet', '-m', 'Valid report pins')
    bench.audit_journal(evidence=True)
    for field in digests:
        report.write_text(expected.replace(bench.hashlib.sha256(digests[field].read_bytes()).hexdigest(), 'f' * 64))
        _git_in(bench.REPO, 'commit', '--quiet', '--amend', '-am', 'Invalid report pin')
        with pytest.raises(bench.JournalError, match=field):
            bench.audit_journal(evidence=True)
        bench.audit_journal(evidence=True, verify_published=False)
        report.write_text(''.join(line for line in expected.splitlines(keepends=True) if field not in line))
        _git_in(bench.REPO, 'commit', '--quiet', '--amend', '-am', 'Missing report pin')
        with pytest.raises(bench.JournalError, match=field):
            bench.audit_journal(evidence=True)


@pytest.mark.parametrize('field', ('wall_seconds', 'projected_wall_seconds'))
@pytest.mark.parametrize('bad', (0, 2400.001, float('inf'), float('nan'), 10**400))
def test_payload_rejects_wall_times_before_arithmetic(field, bad):
    times = {'wall_seconds': 12.0, 'projected_wall_seconds': 11.0}
    times[field] = bad
    with pytest.raises(ValidationError, match=field):
        bench._build_payload('held_out', FREEZE, 2, (), bench.SETTINGS, times['wall_seconds'],
                             None, None, None, b'', None, None, None, None, None, None,
                             projected_wall_seconds=times['projected_wall_seconds'])


@pytest.mark.parametrize('bad', (0, -0.01, 2400.001, float('inf'), float('nan'), 10**400))
def test_manifest_rejects_projected_wall_time_before_opening_corpus(bad, monkeypatch, forbid_call):
    monkeypatch.setattr(bench, '_read_prose', forbid_call)
    with pytest.raises(ValidationError, match='projected_wall_seconds'):
        bench._verify_run_manifest({'wall_seconds': 20.0, 'projected_wall_seconds': bad},
                                   [{'wall_seconds': 1.0}], None, FREEZE)


def test_pinned_seed_requires_the_execution_lock(monkeypatch):
    def forbid():
        raise bench.JournalError('no lock')
    monkeypatch.setattr(bench, 'recover_freeze', forbid)
    monkeypatch.setattr(bench, 'LOCKED_COHORT', (101,))
    bench._evaluation_set.cache_clear()
    with pytest.raises(bench.JournalError, match='no lock'):
        bench._evaluation_set(101, EPISODES)


def test_student_tail_matches_independent_quadrature_across_scales():
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    tail = runner['_quadrature_t_tail']
    statistics = (0.0, 1e-12, 1e-8, 1e-5, 0.01, 1.0, 1.53, 2.0, 5.0, 100.0, 1e10, 'inf', '-inf')
    # Even the largest Holm family cannot amplify these errors above 1e-12.
    error = max(abs(tail(t, 7) - bench.student_t_tail(t, 7)) for t in statistics)
    assert error * 72 <= 1e-12
    assert 0.99999998 < bench.student_t_tail(1e-8, 7) < 1.0


def test_holm_family_can_reject_significance_of_a_directional_raw_gain():
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    pair, holm = runner['_audit_pair'], runner['_audit_holm']
    gain = pair([0.04, 0.01, 0.01, 0.03, 0.01, 0.03, -0.006, -0.002])
    assert gain['mean_diff'] > 0 and 0.01 < gain['p_raw'] < 0.05
    holm([gain, *(pair([0.0] * 8) for _ in range(71))])
    assert gain['holm_multiplier'] == 72
    assert not gain['holm_significant']


def test_audit_interval_check_uses_independent_critical_values():
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    pair, holm = runner['_audit_pair'], runner['_audit_holm']
    differences = [0.09, 0.02, -0.01, 0.04, -0.03, 0.01, 0.09, 0.02]
    prose = holm([dict(arm=COMBINED, baseline=BASELINE, **pair(differences))])
    upper = prose[0]['mean_diff'] + bench.student_t_critical(0.10, 7) * prose[0]['se_diff']
    summary = dict(families={'recall': holm([pair(differences)]), 'prose': prose},
                   decisions={'treatments': {COMBINED: {'prose_ci90_upper': upper}}})
    assert runner['_audit_intervals'](summary, 7) <= 1e-12
    summary['decisions']['treatments'][COMBINED]['prose_ci90_upper'] += 0.01
    assert runner['_audit_intervals'](summary, 7) > 1e-3


@pytest.mark.parametrize('defect', ('nll_zero', 'nll_negative', 'nll_subnormal', 'wall_subnormal',
                                    'wall_too_large', 'overflow', 'malformed', 'counts', 'holm', 'decision'))
def test_full_cohort_audit_rejects_mutated_evidence(audit_evidence, defect):
    *rows, trailer = bench.read_journal(bench.JOURNAL.read_bytes())
    payload = bench.decode_json(bench.OUTPUT.read_bytes())
    assert len(rows) == len(payload['rows']) == 48
    if defect.startswith('nll_'):
        rows[-1]['prose']['nll_nats'] = {'nll_zero': 0, 'nll_negative': -1, 'nll_subnormal': 5e-324}[defect]
    elif defect.startswith('wall_'):
        rows[-1]['wall_seconds'] = 5e-324 if defect == 'wall_subnormal' else 2400.001
    if defect in {'overflow', 'malformed'}:
        original = bench.JOURNAL.read_bytes()
        raw = original.replace(b'"last_loss": 2.0', b'"last_loss": 1e999'
                               if defect == 'overflow' else b'"last_loss" broken', 1)
        assert raw != original
        bench.JOURNAL.write_bytes(raw)
    elif defect in {'holm', 'decision', 'counts'}:
        if defect == 'holm':
            payload['summary']['families']['recall'][0]['p_holm'] = 0.01
        elif defect == 'decision':
            payload['summary']['decisions']['treatments'][COMBINED]['joint_pass'] = True
        else:
            payload['rows'][-1]['counts']['beyond_window']['correct'] += 1
        bench.OUTPUT.write_bytes(bench._json(payload))
    else:
        raw = b''.join(map(bench._json, [*rows, trailer]))
        bench.JOURNAL.write_bytes(raw)
        payload['rows'] = rows
        payload['journal_sha256'] = bench.hashlib.sha256(raw).hexdigest()
        bench.OUTPUT.write_bytes(bench._json(payload))
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True, verify_published=False)


def test_audit_cli_reconstructs_verified_snapshot_without_rereading(audit_evidence, monkeypatch):
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    reads = Counter()
    original = type(bench.JOURNAL).open
    artifacts = (bench.LOCK, bench.JOURNAL, bench.OUTPUT, bench.CONTROLS, bench.DEVELOPMENT, bench.KEY_BLIND)
    monkeypatch.setattr(bench, 'LOCKED_COHORT', bench.HELDOUT_SEEDS)

    def open_once(path, *args, **kwargs):
        if path in artifacts:
            reads[path] += 1
            assert reads[path] == 1, f'audit reread {path.name}'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(type(bench.JOURNAL), 'open', open_once)
    runner['_audit_exact_payload'](before_report=True)
    assert reads == dict.fromkeys(artifacts, 1)


@pytest.mark.parametrize('defect', ('dirty', 'outside_lineage', 'changed_frozen_file'))
def test_audit_rejects_checkout_that_differs_from_frozen_code(audit_evidence, defect):
    _, wrong_parent, _ = audit_evidence
    if defect == 'outside_lineage':
        freeze_parent = _git_in(bench.REPO, 'rev-parse', f'{wrong_parent}~2')
        _git_in(bench.REPO, 'checkout', '--detach', freeze_parent)
        message = 'direct report commit'
    else:
        path = bench.REPO / bench.FREEZE_FILES[0]
        path.write_text('changed frozen code\n', encoding='utf-8')
        if defect == 'changed_frozen_file':
            _git_in(bench.REPO, 'commit', '--quiet', '-am', 'Changed frozen code')
        message = 'audit checkout must be clean' if defect == 'dirty' else 'add only the held-out report'
    with pytest.raises(bench.JournalError, match=message):
        bench.audit_journal(evidence=True, verify_published=False)


def test_audit_rechecks_holm_significance_even_with_positive_direction(fake_seeds):
    runner = runpy.run_path('scripts/run_w57_bpe_surprisal_content_write_symmetry.py')
    decisions = runner['_audit_decisions']
    rows = []
    for seed in fake_seeds:
        for arm in ARMS:
            rate = 0.80 if arm in (*bench.TREATMENTS, ORACLE) else 0.25
            counts = _mock_counts(seed, rate)
            rows.append(dict(seed=seed, arm=arm, counts=counts, prose={'bytes': 64, 'nll_nats': 100}))
    measurements = {(row['seed'], row['arm']): runner['_audit_metrics'](row) for row in rows}
    arms = {arm: {'beyond_window': sum(measurements[seed, arm]['beyond_window'] for seed in fake_seeds) / 8}
            for arm in ARMS}
    contrasts = {(arm, reference, metric): {'arm': arm, 'baseline': reference, 'metric': metric,
                                         'mean_diff': 0.55, 'p_holm': 0.001, 'se_diff': 0.0, 'df': 7}
                 for arm, reference in bench.CONTRASTS for metric in ('beyond_window', 'prose_bpb')}
    for arm in bench.TREATMENTS:
        contrasts[arm, BASELINE, 'prose_bpb']['mean_diff'] = 0.05
    families = {'tests': list(contrasts.values())}
    accepted = decisions(measurements, arms, families)
    assert accepted['primary_pass']
    assert accepted == bench.registered_decisions(rows, arms, families)
    contrasts[COMBINED, PURE_UNTIED, 'beyond_window']['p_holm'] = 0.05
    rejected = decisions(measurements, arms, families)
    assert not rejected['primary_pass']
    assert rejected['treatments'][COMBINED]['positive_and_holm_significant_vs_baseline']
    assert rejected == bench.registered_decisions(rows, arms, families)
