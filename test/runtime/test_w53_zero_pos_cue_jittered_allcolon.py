"""Protocol and model regression tests for Wave 53."""

from concurrent.futures import Future
from copy import deepcopy
from collections import Counter
import errno
import hashlib
import itertools
import json
import math
import random
import runpy
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.w53_zero_pos_cue_jittered_allcolon import (
    ARMS, CAPACITY, SUPERVISED, ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime import w53_zero_pos_cue_jittered_allcolon as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
EPISODES = bench.SETTINGS.eval_episodes
LAUNCHER = 'scripts/run_w53_zero_pos_cue_jittered_allcolon.py'


# Fixtures


@pytest.fixture(params=(0o177, 0o277), ids=('umask177', 'umask277'))
def restrictive_umask(request, tmp_path):
    # Depending on tmp_path makes pytest create it before the process umask tightens.
    assert tmp_path.is_dir()
    previous = bench.os.umask(request.param)
    yield request.param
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
        stale = (revised - pair) // 2
        counts[band] = bench._count(hits, n)
        for name, value in zip(bench.OVERWRITE_METRICS, (latest, stale, pair), strict=True):
            counts[f'{band}/{name}'] = bench._count(value, revised)
    counts['beyond_window'] = bench._count(sum(counts[band]['correct'] for band in bench.BEYOND),
                                           sum(totals[band][0] for band in bench.BEYOND))
    for name in bench.OVERWRITE_METRICS:
        counts[name] = bench._count(sum(counts[f'{band}/{name}']['correct'] for band in bench.BANDS),
                                    sum(totals[band][1] for band in bench.BANDS))
    return counts


def _controls():
    rows = [{'mode': 'dev', 'seed': seed, 'arm': arm, 'untrained': _mock_counts(seed)}
            for seed in bench.DEV_SEEDS for arm in ARMS]
    key = {'episodes': 4096, 'fit_episodes': 2048}
    key.update({family: {scope: {'reader': 'lag:81', 'correct': hits, 'total': total, 'rate': hits / total}
                         for scope, total, hits in (('overall', 4096, 1000), ('beyond_window', 3200, 900))}
                for family in ('position_only', 'full_context')})
    return {'rows': rows, 'max_rate': max(row['untrained'][name]['rate'] for row in rows
                                          for name in bench.RECALL_METRICS), 'key_blind': key}


# Model


@pytest.mark.parametrize('seed', bench.DEV_SEEDS)
@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('sigma', (0.0, 0.5), ids=('init', 'perturbed'))
def test_future_causality_and_streaming_parity(arm, sigma, seed):
    mx.random.seed(seed)
    model = ByteModel(arm)
    if sigma:
        params = tree_flatten(model.trainable_parameters())
        perturbed = [(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]
        model.update(tree_unflatten(perturbed))
    seq, *_ = bench.episode(random.Random(seed), 2, True)
    tokens = mx.array(seq)
    expected = model(tokens[None, :])[0]
    assert expected.dtype == mx.float32
    for pivot in (1, 31, 32, 63, 128, len(seq) - 1):
        changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % 256])
        actual = model(changed[None, :])[0]
        assert mx.max(mx.abs(actual[:pivot] - expected[:pivot])).item() == 0.0

    state = model.initial_state()
    logits = []
    for token in tokens:
        output, state = model.step(token, state)
        mx.eval(output, state)
        logits.append(output)
    actual = mx.stack(logits)
    assert actual.dtype == mx.float32
    error = mx.max(mx.abs(actual - expected)).item()
    if sigma == 0:
        assert error < 1e-5
    else:
        scale = max(mx.max(mx.abs(actual)).item(), mx.max(mx.abs(expected)).item())
        assert error <= 1e-5 + 2e-6 * scale


def test_backbone_and_total_parameter_parity():
    models = list(map(ByteModel, ARMS))
    backbone = [parameter_count(model, backbone_only=True) for model in models]
    totals = [parameter_count(model) for model in models]
    assert backbone == [2572, 2545, 2595, 2595, 2595, 2594]
    assert totals == [15213, 15186, 15236, 15236, 15236, 15235]
    assert tuple(bench._model_counts(arm) for arm in ARMS) == tuple(zip(totals, backbone, strict=True))
    assert 'score_scale' in ByteModel(bench.GLOBAL).attention.trainable_parameters()
    assert enforce_spread(backbone) <= 0.02
    assert enforce_spread(totals) <= 0.02
    with pytest.raises(ValidationError, match='spread'):
        enforce_spread([100] * 5 + [103])


def test_arm_registry_and_capacities():
    assert ARMS == ('pure_gdn', 'tmt0_global_attn', 'gdn_soft_kv_e2e_s8', 'gdn_soft_kv_e2e_s16',
                    'gdn_soft_kv_e2e_s16_bal', 'gdn_salience_kv_sup_inplace_s16')
    assert [CAPACITY[arm] for arm in ARMS] == [0, 0, 8, 16, 16, 16]
    assert SUPERVISED == (ARMS[-1],)
    assert len(bench.CONTRASTS) == 12 and len(set(bench.CONTRASTS)) == 12
    assert all(left in ARMS and right in ARMS and left != right for left, right in bench.CONTRASTS)
    assert bench.HELDOUT_SEEDS == (9951001, 9951012, 9951023, 9951034, 9951045, 9951056, 9951067, 9951078)
    assert bench.HELDOUT_WORKERS == 2 and bench.MAX_WALL_SECONDS == 2400


@pytest.mark.parametrize('arm,gate,balance', [(bench.S8, -1.2, 0.0), (bench.S16, -1.2, 0.0), (bench.S16_BAL, -0.4, 0.05)])
def test_soft_arms_register_gate_offsets_and_balance(arm, gate, balance):
    attention = ByteModel(arm).attention
    assert attention._gate == gate and attention.balance == balance


@pytest.mark.parametrize('arm', ARMS)
def test_supervision_is_restricted_to_registered_arms(arm):
    mx.random.seed(44)
    model = ByteModel(arm)
    recall, supports, address, latest, _ = bench.episode(random.Random(17), 1, True)
    recall, labels, choices = mx.array([recall]), mx.array([1]), mx.array(list(bench.VALUES))
    prose = mx.array([list(b'a short test')])
    e2e = 3.0 * nn.losses.cross_entropy(model(recall)[:, -1, choices], labels, reduction='mean')
    e2e += 2.5 * nn.losses.cross_entropy(model(prose[:, :-1]), prose[:, 1:], reduction='mean')
    if arm in SUPERVISED:
        loss = training_loss(model, recall, labels, prose, choices, mx.array([supports]),
                             mx.array([address]), mx.array([latest]))
        assert loss.item() > e2e.item()
        return
    if arm == bench.S16_BAL:
        _, (_, _, _, score, route) = model(recall, projections=True)
        rates = model.attention.soft_rates(route, score).tolist()[0]
        imbalance = sum((sum(slot) / len(slot) - 1 / len(rates[0])) ** 2 for slot in zip(*rates, strict=True))
        e2e += 0.05 * imbalance
        assert abs(training_loss(model, recall, labels, prose, choices, None, None, None).item() - e2e.item()) < 1e-5
    else:
        assert training_loss(model, recall, labels, prose, choices, None, None, None).item() == e2e.item()


@pytest.mark.parametrize('arm', ARMS)
def test_zero_initial_carry_buffers_stay_frozen_across_training(arm):
    mx.random.seed(31)
    model = ByteModel(arm)
    optimizer = optim.Adam(learning_rate=0.003)
    tokens, supports, address, latest, _ = bench.episode(random.Random(19), 2, True)
    inputs = (mx.array([tokens]), mx.array([2]), mx.array([list(b'a short prose test')]),
              mx.array(list(bench.VALUES)))
    if arm in SUPERVISED:
        inputs += tuple(map(mx.array, ([supports], [address], [latest])))
    head_before = model.head.weight
    loss_and_grad = nn.value_and_grad(model, training_loss)
    for _ in range(3):
        loss, grads = loss_and_grad(model, *inputs)
        gradient_names = dict(tree_flatten(grads))
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        for index, block in enumerate(model.blocks):
            for field in block.fields():
                assert f'blocks.{index}.{field}' not in gradient_names
                assert mx.all(getattr(block, field) == 0).item()
        assert all(mx.all(carry == 0).item() for carry in model.initial_state()[1])
    assert mx.any(head_before != model.head.weight).item()


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(ByteModel(arm), ('One predictable passage. ' * 17,))
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == CAPACITY[arm]
    assert stream['attention_peak_bytes'] == dict(zip(ARMS, (0, 20580, 768, 1536, 1536, 1592), strict=True))[arm]


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, ('short',))


def test_inplace_replaces_matching_admitted_key_and_retains_unrelated_keys():
    from tmt.model.w53_zero_pos_cue_jittered_allcolon import KEY_DIM, _inplace_admit, _inplace_sequence

    # Sixteen slots: fifteen unrelated keys plus a higher-ranked A revision of the first key.
    width = 16
    keys = [*[[1.0 if i == j else 0.0 for i in range(KEY_DIM)] for j in range(KEY_DIM)],
            *[[0.0] * KEY_DIM for _ in range(6)], [1.0] + [0.0] * (KEY_DIM - 1), [0.0] * KEY_DIM]
    scores = [float(30 - i) for i in range(width)] + [20.0, 0.0]
    k = mx.array([keys])
    v = mx.broadcast_to(mx.arange(len(keys))[None, :, None], k.shape)
    ranks = mx.array([scores])
    _, values, _, positions = _inplace_sequence(k, v, ranks, width)
    assert positions[0, width].tolist() == list(range(width))
    assert 0 not in positions[0, width + 1].tolist() and width in positions[0, width + 1].tolist()
    assert values[0, width + 1, -1, 0].item() == width
    assert _inplace_admit(list(range(width)), width, keys, mx.array(scores).tolist(), range(len(keys)))[0] == width


@pytest.mark.parametrize('arm', bench.SOFT_ARMS)
def test_soft_loss_backpropagates_into_write_and_address_projections_without_teachers(arm):
    mx.random.seed(11)
    model = ByteModel(arm)
    recall, *_ = bench.episode(random.Random(21), 2, True)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([2]), mx.array([list(b'a short byte stream')]),
        mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    for field in ('q', 'k', 'k_prev', 'v', 'sal_cur', 'sal_prev'):
        gradient = gradients['attention'][field]['weight']
        assert mx.all(mx.isfinite(gradient)).item()
        assert mx.max(mx.abs(gradient)).item() > 0
    assert abs(gradients['attention']['log_temperature'].item()) > 0


@pytest.mark.parametrize('arm,width', ((bench.S8, 10), (bench.S16, 16), (bench.S16_BAL, 16)))
def test_hadamard_anchors_are_fixed_orthonormal_and_temperature_is_learned(arm, width):
    attention = ByteModel(arm).attention
    anchors = attention._anchors
    assert anchors.shape == (CAPACITY[arm], width)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(CAPACITY[arm]))).item() < 1e-6
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)


@pytest.mark.parametrize('teacher', ('supports', 'address_targets', 'latest'))
@pytest.mark.parametrize('arm', ARMS[:-1])
def test_label_free_arm_refuses_teacher_inputs(arm, teacher):
    with pytest.raises(ValidationError, match='label-free arm received a teacher'):
        training_loss(ByteModel(arm), None, None, None, None, **{teacher: mx.array([0])})


def test_supervised_arm_requires_every_teacher():
    with pytest.raises(ValidationError, match='requires all teachers'):
        training_loss(ByteModel(bench.INPLACE), None, None, None, None, supports=mx.array([0]))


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
        assert supports[0] >= 2 and supports[-1] <= bench.QUERY - 2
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
    assert set(ends) == set(range(2, bench.QUERY - 1))
    residues = Counter(position % 3 for supports in episodes for position in supports)
    assert max(residues.values()) / sum(residues.values()) < 0.36
    anchored = {bench.QUERY - lag for lag in (30, 78, 110, 142)}
    share = sum(ends[position] for position in anchored) / sum(ends.values())
    assert share < 4 / (bench.QUERY - 3) * 1.4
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


@pytest.mark.parametrize('lag,band', [(1, 'in_window'), (2, 'in_window'), (24, 'in_window'), (25, 'mid'), (64, 'mid'),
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
    assert all(2 <= lag <= 156 for lag in lags)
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


def _lag_filtered_latest_majority(view):
    """Key-blind reader: keep each key's latest binding, drop lags inside the window, predict the modal value."""
    latest = {}
    for position, key, value in sorted(view['bound']):
        latest[key] = (position, value)
    kept = [bench.VALUES.index(value) for position, value in latest.values()
            if bench.QUERY - position > bench.BAND_BOUNDS['in_window']]
    tally = [kept.count(value) for value in range(len(bench.VALUES))]
    return max(range(len(bench.VALUES)), key=lambda value: (tally[value], -value))


def _lag_filtered_scores(label, episodes):
    rng = random.Random(f'w53:key-blind:{label}')
    hits = total = 0
    for key, answer, revised in bench._balanced_grid(rng, episodes):
        tokens, supports, address, _, _ = bench.episode(rng, answer, revised, queried=key)
        if bench.QUERY - supports[address] <= bench.BAND_BOUNDS['in_window']:
            continue
        total += 1
        hits += _lag_filtered_latest_majority(bench._view(tokens)) == answer
    return hits, total


def test_lag_filtered_reader_keeps_latest_bindings_beyond_the_window_and_takes_the_mode():
    values = bench.VALUES
    bound = [(10, 65, values[0]), (20, 65, values[1]), (30, 66, values[2]), (40, 67, values[2]),
             (bench.QUERY - 8, 68, values[3])]
    assert _lag_filtered_latest_majority({'bound': bound}) == 2
    # Stale bindings and in-window bindings never vote; ties go to the lowest value.
    assert _lag_filtered_latest_majority({'bound': [(10, 65, values[3]), (20, 66, values[1])]}) == 1
    assert _lag_filtered_latest_majority({'bound': [(bench.QUERY - 24, 65, values[3])]}) == 0
    assert _lag_filtered_latest_majority({'bound': [(bench.QUERY - 25, 65, values[3])]}) == 3


def test_lag_filtered_latest_majority_reader_exceeds_the_registered_two_family_gate():
    control = bench.key_blind_control()
    for family in ('position_only', 'full_context'):
        assert [(control[family][scope]['correct'], control[family][scope]['total'])
                for scope in ('overall', 'beyond_window')] == [(1054, 4096), (904, 3220)]
    assert ('lag-filtered', 0) not in bench.FULL_CONTEXT_READERS
    # Conditioning on a beyond-window answer lifts a reader outside the two registered families above 30%.
    registered = _lag_filtered_scores('test', bench.KEY_BLIND_EPISODES)
    independent = _lag_filtered_scores('lag-filter-independent', bench.KEY_BLIND_EPISODES)
    assert registered == (1033, 3220) and independent == (1013, 3248)
    assert all(hits / total > bench.MAX_KEY_BLIND for hits, total in (registered, independent))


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
        predictions = bench._predictions(bench._view(tokens))
        for reader in (30, 78, 110, 142):
            hits[reader] += predictions[bench.FULL_CONTEXT_READERS.index(('lag', reader))] == index % 4
    assert all(count / 1024 < 0.34 for count in hits.values())


@pytest.mark.parametrize('mutate,message', [
    (lambda r: r['position_only']['overall'].update(correct=1400, rate=1400 / 4096), 'exceeds 30%'),
    (lambda r: r['full_context']['beyond_window'].update(correct=900, rate=900 / 3200 + 0.1), 'invalid key-blind control counts'),
    (lambda r: r.update(episodes=4095), 'invalid key-blind control evidence'),
    (lambda r: r['position_only'].pop('overall'), 'invalid key-blind control family'),
    (lambda r: r['full_context']['overall'].update(total=4000, correct=900, rate=900 / 4000), 'invalid key-blind control counts'),
    (lambda r: r.pop('fit_episodes'), 'invalid key-blind control evidence'),
])
def test_key_blind_evidence_validator_rejects_forgery(mutate, message):
    record = _controls()['key_blind']
    bench._verify_key_blind(record)
    mutate(record)
    with pytest.raises(ValidationError, match=message):
        bench._verify_key_blind(record)


# Corpus


def test_real_corpus_is_document_and_paragraph_disjoint():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    bench._check_disjoint(dev, train)
    assert all(records for records in (*train.values(), *dev.values()))
    assert len(bench.PROSE_SOURCES['held_out']) >= 2
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())
    baseline = bench._baseline_prose(bench._paragraphs(train), bench._paragraphs(dev))
    assert 0 < baseline['bigram_nll_nats'] < baseline['unigram_nll_nats']
    assert baseline['bytes'] == sum(len(p.encode()) for p in bench._paragraphs(dev))


@pytest.mark.parametrize('records, message', [
    ({'docs/a.md': ('Unrelated content.',)}, 'source document'),
    ({'docs/b.md': ('Identical first. Different second.',)}, 'paragraph or sentence'),
    ({'docs/b.md': ('Prefix. IDENTICAL FIRST. Unique second.',)}, 'paragraph or sentence'),
    ({'docs/b.md': ('Opening with identical first. original second. and a suffix.',)}, 'paragraph or sentence'),
])
def test_disjointness_rejects_document_and_byte_collisions(records, message):
    with pytest.raises(ValidationError, match=message):
        bench._check_disjoint(records, {'docs/a.md': ('Identical first. Original second.',)})


def test_heldout_prose_guard_precedes_git(monkeypatch):
    monkeypatch.setattr(bench, 'recover_freeze', lambda: {'freeze': FREEZE, 'pid': bench.os.getpid() + 1})
    monkeypatch.setattr(bench, '_git', lambda *args: pytest.fail('read before lock'))
    with pytest.raises(ValidationError, match='requires the acquired'):
        bench._read_prose('held_out', freeze=FREEZE)


def test_registered_heldout_baseline_check_rejects_other_corpora():
    bench._verify_heldout_baseline({'bytes': 3363, 'ubits': 4.849528671 * 3363,
                                    'bigram_nll_nats': 4.084264981 * 3363 * math.log(2)})
    with pytest.raises(ValidationError, match='registered byte count'):
        bench._verify_heldout_baseline({'bytes': 3362, 'ubits': 4.849528671 * 3363,
                                        'bigram_nll_nats': 4.084264981 * 3363 * math.log(2)})


# Freeze and git


@pytest.mark.parametrize('defect, message', [
    (None, None), ('format', 'full SHA'), ('parent', 'direct child'),
    ('extra', 'five registered additions'), ('dirty', 'checkout must be clean'),
])
def test_verify_freeze(monkeypatch, defect, message):
    answers = {
        'rev-list': f'{FREEZE} {bench.BASE}',
        'diff': '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES),
        'status': '',
    }
    if defect == 'parent':
        answers['rev-list'] += ' unexpected-parent'
    if defect == 'extra':
        answers['diff'] += '\nM\tREADME.md'
    if defect == 'dirty':
        answers['status'] = '?? unregistered'
    monkeypatch.setattr(bench, '_git', lambda command, *args: answers[command])
    if message is None:
        bench.verify_freeze(FREEZE)
    else:
        with pytest.raises(ValidationError, match=message):
            bench.verify_freeze('a' if defect == 'format' else FREEZE)


@pytest.mark.parametrize('defect', (None, 'root', 'sibling', 'missing', 'modified'))
def test_freeze_commit_must_be_a_real_direct_child_adding_five_files(monkeypatch, defect):
    answers = {
        'rev-list': f'{FREEZE} {bench.BASE}',
        'diff': '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES),
    }
    if defect == 'root':
        answers['rev-list'] = FREEZE
    if defect == 'sibling':
        answers['rev-list'] = f'{FREEZE} {"b" * 40}'
    if defect == 'missing':
        answers['diff'] = '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES[:-1])
    if defect == 'modified':
        answers['diff'] = answers['diff'].replace('A\tsrc', 'M\tsrc', 1)
    monkeypatch.setattr(bench, '_git', lambda command, *args: answers[command])
    if defect is None:
        bench.verify_freeze_commit(FREEZE)
    else:
        with pytest.raises(ValidationError, match='direct child|five registered'):
            bench.verify_freeze_commit(FREEZE)


def test_freeze_files_are_the_five_registered_w53_files():
    assert len(bench.FREEZE_FILES) == 5 and all('w53' in name for name in bench.FREEZE_FILES)
    assert bench.PREREG in bench.FREEZE_FILES and bench.REPORT not in bench.FREEZE_FILES
    assert str(bench.ROOT).startswith('/var/tmp/tmt-w53-')


def test_git_discovery_uses_path(monkeypatch):
    monkeypatch.setattr(bench.shutil, 'which', lambda name: None)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        bench._git('status')


# Paths, locks and publication


@pytest.mark.parametrize('bad', ('/raw/../test', '/a//b', 'relative', '/bad\ud800', '/' + 'é' * 2100))
def test_raw_path_validation_before_path_construction(monkeypatch, bad):
    if bad == '/raw/../test' or bad == '/a//b' or bad == 'relative':
        with pytest.raises(ValidationError):
            bench._raw_path(bad)
        return
    monkeypatch.setattr(bench, 'Path', lambda *args: pytest.fail('constructed a Path from invalid raw input'))
    with pytest.raises(ValidationError):
        bench._raw_path(bad)


def test_artifact_root_security(monkeypatch, tmp_path):
    root = tmp_path / 'artifact'
    root.mkdir()
    root.chmod(0o755)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(root)
    tmp_path.chmod(0o775)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(tmp_path, create=True)
    tmp_path.chmod(0o700)
    monkeypatch.setattr(bench.os, 'geteuid', lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(ValidationError, match='effective user'):
        bench.ensure_root(tmp_path)


def test_journal_checks_root_at_publication(monkeypatch, tmp_path):
    tmp_path.chmod(0o770)
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'held_out.rows.jsonl')
    with pytest.raises(ValidationError, match='mode 0700'):
        bench._open_journal()
    assert not bench.JOURNAL.exists()


def test_exclusive_stage_keeps_existing_file(tmp_path):
    stage, output = tmp_path / '.stage', tmp_path / 'published.json'
    stage.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        bench.publish(output, stage, b'new')
    assert stage.read_bytes() == b'existing' and not output.exists()


def test_preflight_rejects_symlink_components(tmp_path):
    target = tmp_path / 'real'
    target.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValidationError, match='symlink'):
        bench.preflight_output(str(alias / 'out.json'))


@pytest.mark.parametrize('name', ('.w53tmp.leak', '.w50tmp.leak', '.w45tmp.leak', '.w40tmp.leak'))
def test_preflight_rejects_reserved_temporary_prefixes(tmp_path, name):
    with pytest.raises(ValidationError, match='reserved temporary prefix'):
        bench.preflight_output(str(tmp_path / name))


@pytest.mark.parametrize('directory', (False, True))
def test_fsync_eio_propagates(monkeypatch, tmp_path, directory):
    stage, output = tmp_path / '.stage', tmp_path / 'published.json'
    original_fsync = bench.os.fsync

    def fail_sync(fd):
        if bench.stat.S_ISDIR(bench.os.fstat(fd).st_mode) == directory:
            raise OSError(errno.EIO, 'injected sync failure')
        original_fsync(fd)

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.publish(output, stage, b'new')
    assert error.value.errno == errno.EIO
    assert not stage.exists() and output.exists() == directory


def test_lock_sync_failure_propagates_and_consumes_lock(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w53.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w53.lock'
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
    lock = tmp_path / 'held_out_w53.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def test_artifact_permissions_under_restrictive_umask(tmp_path, restrictive_umask):
    parent = tmp_path / 'private'
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    output = parent / 'evidence.json'
    bench.write_json_excl(output, {'complete': True})
    assert bench.stat.S_IMODE(output.stat().st_mode) == 0o600 & ~restrictive_umask
    assert json.loads(output.read_bytes()) == {'complete': True}
    assert [entry.name for entry in parent.iterdir()] == ['evidence.json']


def test_lock_is_exclusive_under_restrictive_umask(tmp_path, restrictive_umask):
    lock = tmp_path / 'held_out_w53.lock'
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600 & ~restrictive_umask
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_restrictive_umask_fixture_restores_the_umask_and_tmp_path(tmp_path, restrictive_umask):
    assert tmp_path.is_dir()
    assert bench.os.umask(restrictive_umask) == restrictive_umask


# Counts, controls and the lag-band polytope


@pytest.mark.parametrize('seed', (*bench.DEV_SEEDS, 101))
def test_mock_counts_satisfy_the_polytope(seed, fake_seeds):
    for rate in (0.0, 0.25, 0.6, 1.0):
        bench._validate_counts(_mock_counts(seed, rate), seed, EPISODES)


def test_untrained_rejects_a_single_bad_band(monkeypatch):
    counts = _mock_counts(22, 0.25, deep=0.5)
    monkeypatch.setattr(bench, '_recall', lambda *args: counts)
    with pytest.raises(ValidationError, match='45%'):
        bench._control(None, 22, ARMS[0], EPISODES)
    with pytest.raises(ValidationError, match='untrained control'):
        bench._validate_counts(counts, 22, EPISODES, control=True)


@pytest.mark.parametrize('defect', ('missing', 'duplicate', 'threshold', 'forged-max', 'no-key-blind'))
def test_control_evidence_requires_every_cell(defect):
    payload = _controls()
    if defect == 'missing':
        payload['rows'].pop()
    elif defect == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    elif defect == 'threshold':
        payload['rows'][-1]['untrained'] = _mock_counts(33, 0.25, in_window=0.5)
    elif defect == 'forged-max':
        payload['max_rate'] = 0.1
    else:
        payload.pop('key_blind')
    with pytest.raises(ValidationError, match='18|duplicate|untrained|control'):
        bench._control_cells(payload)


def test_control_evidence_accepts_a_complete_artifact():
    assert len(bench._control_cells(_controls())) == 18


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
        'status': 'complete', 'mode': 'dev', 'freeze': None, 'arm': bench.PURE, 'seed': 11,
        'params': 15213, 'backbone_params': 2572, 'bank': {'capacity': 0, 'used': 0},
        'reader': {'kind': 'none'}, 'counts': counts, 'untrained': deepcopy(counts),
        'prose': {'bytes': 64, 'nll_nats': 100.0},
        'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': 0, 'recurrent_peak_bytes': 384},
        'train_seconds': 3.0, 'wall_seconds': 5.0, 'last_loss': 2.0,
        'baselines': {'bytes': 64, 'unigram_nll_nats': 130, 'bigram_nll_nats': 110, 'ubits': 130 / math.log(2)},
    }


@pytest.mark.parametrize('field,value,reason', (
    ('params', 15_235, 'parameter counts'), ('backbone_params', 10**400, 'parameter counts'),
    ('params', True, 'parameter counts'), ('params', 15213.0, 'parameter counts'),
    ('seconds', 5e-324, 'streaming counts'), ('bytes', 10**400, 'prose totals'),
    ('bytes', 0, 'prose totals'), ('bytes', 10**6 + 1, 'baseline bytes|prose totals'), ('bytes', True, 'prose totals'),
    ('seconds', 0, 'streaming counts'), ('seconds', float('inf'), 'streaming counts'),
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


@pytest.mark.parametrize('seconds', (1e-3, 1.0, 80000.0))
def test_validate_row_accepts_normal_durations(seconds):
    row = _row()
    row['stream']['seconds'] = seconds
    row['wall_seconds'] = row['train_seconds'] + seconds + 1
    bench._validate_row(row, bench.SETTINGS, mode='dev', freeze=None, expected_bytes=64)


@pytest.mark.parametrize('arm,used,valid', [
    (bench.INPLACE, 1, True), (bench.INPLACE, 16, True), (bench.INPLACE, 0, False), (bench.INPLACE, 17, False),
    (bench.S8, 8, True), (bench.S8, 7, False), (bench.S16, 16, True), (bench.S16_BAL, 15, False),
])
def test_bank_usage_follows_each_readers_capacity(arm, used, valid):
    row = _row()
    row.update(arm=arm, params=bench.REGISTERED_COUNTS[arm][0], backbone_params=bench.REGISTERED_COUNTS[arm][1],
               reader={'kind': bench.READER_KINDS[arm]}, bank={'capacity': CAPACITY[arm], 'used': used})
    row['stream'].update(zip(('attention_peak_bytes', 'recurrent_peak_bytes'), bench._state_budget(arm), strict=True))
    if valid:
        bench._validate_row(row, bench.SETTINGS, mode='dev', freeze=None, expected_bytes=64)
    else:
        with pytest.raises(ValidationError, match='bank slot counts'):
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


def test_unreadable_journal_raises_journal_error(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'missing.jsonl')
    with pytest.raises(bench.JournalError, match='cannot read the held-out journal'):
        bench._read_journal_file()


@pytest.mark.parametrize('decoder_input', (b'{"x":' + b'[' * 2000 + b']' * 2000 + b'}\n',
                                           b'{"x":' + b'[' * 100_000 + b']' * 100_000 + b'}\n',
                                           b'{"x":' + b'9' * 4500 + b'}\n', b'{"x": NaN}\n', b'{"x": 1e999}\n'))
@pytest.mark.parametrize('reader', ('lock', 'artifact'))
def test_other_evidence_readers_wrap_malformed_json(monkeypatch, tmp_path, decoder_input, reader):
    root = tmp_path / 'held'
    root.mkdir(mode=0o700)
    lock = root / 'held_out_w53.lock'
    monkeypatch.setattr(bench, 'ROOT', root)
    monkeypatch.setattr(bench, 'LOCK', lock)
    path = lock if reader == 'lock' else tmp_path / 'evidence.json'
    path.write_bytes(decoder_input)
    path.chmod(0o600)
    with pytest.raises(bench.JournalError, match='execution lock|evidence artifact'):
        if reader == 'lock':
            bench.recover_freeze()
        else:
            bench._read_artifact(str(path))


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w53.lock')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.recover_freeze()['freeze'] == FREEZE
    pin = bench.recover_freeze()
    pin[field] = 'A' * width
    bench.LOCK.write_bytes(bench._json(pin))
    with pytest.raises(bench.JournalError, match='invalid execution lock'):
        bench.recover_freeze()


@pytest.mark.parametrize('freeze,controls,dev', [('A' * 40, 'a' * 64, 'b' * 64),
                                                  (FREEZE, 'A' * 64, 'b' * 64),
                                                  (FREEZE, 'a' * 64, 'B' * 64)])
def test_build_payload_rejects_noncanonical_hashes(freeze, controls, dev):
    with pytest.raises(ValidationError, match='payload (freeze|SHA-256)'):
        bench._build_payload('held_out', freeze, 2, bench.HELDOUT_SEEDS, bench.SETTINGS,
                             1.0, [], {}, {}, b'{}\n', {}, {}, (), 0, controls, dev)


@pytest.mark.parametrize('wall,valid', ((2400, True), (2400.0, True), (2270.6090550999998, True),
                                         (sys.float_info.min, True), (5e-324, False), (0, False),
                                         (2400.0000001, False), (2401, False), (86400, False),
                                         (float('nan'), False), (float('inf'), False), (True, False)))
def test_wall_cap_is_the_registered_twenty_four_hundred_seconds(wall, valid):
    assert bench.MAX_WALL_SECONDS == 2400 and bench._bounded_wall(wall) is valid


@pytest.mark.parametrize('wall', (0, -1.0, 5e-324, 2400.0000001, 2401, 86400, 86401, 10**400,
                                  float('nan'), float('inf'), True, None, '1000'))
@pytest.mark.parametrize('mode', ('dev', 'held_out'))
def test_build_payload_enforces_the_wall_cap(mode, wall):
    held_out = mode == 'held_out'
    args = (mode, FREEZE if held_out else None, 2, bench.HELDOUT_SEEDS, bench.SETTINGS, wall, [], {}, {},
            b'{}\n' if held_out else None, {}, {}, (), 0, 'a' * 64, 'b' * 64 if held_out else None)
    with pytest.raises(ValidationError, match='payload wall_seconds'):
        bench._build_payload(*args)


def _git_fault(*args):
    raise ValidationError('git rev-list failed: unknown revision')


@pytest.mark.parametrize('git,match', [(_git_fault, 'git rev-list failed'),
                                       (lambda *args: f'{FREEZE} {"d" * 40}', 'direct child')],
                         ids=('nonexistent-freeze', 'wrong-parent'))
def test_evidence_audit_reports_freeze_commit_defects_as_journal_error(monkeypatch, git, match):
    monkeypatch.setattr(bench, 'recover_freeze', lambda: {'freeze': FREEZE})
    monkeypatch.setattr(bench, '_git', git)
    with pytest.raises(ValidationError, match=match) as plain:
        bench.audit_journal()
    assert type(plain.value) is ValidationError
    with pytest.raises(bench.JournalError, match=match):
        bench.audit_journal(evidence=True)


@pytest.mark.parametrize('error', (KeyError('x'), TypeError('x'), AttributeError('x'), IndexError('x'),
                                   ZeroDivisionError('x'), OverflowError('x'), ValueError('x'), RecursionError('x'),
                                   UnicodeError('x'), OSError(errno.EIO, 'x')))
def test_audit_converts_stray_faults_into_journal_error(monkeypatch, error):
    def fault(**kwargs):
        raise error

    monkeypatch.setattr(bench, '_audit_journal', fault)
    with pytest.raises(bench.JournalError, match='journal audit failed'):
        bench.audit_journal()


def test_audit_keeps_validation_errors():
    def invalid(**kwargs):
        raise ValidationError('specific defect')

    original = bench._audit_journal
    bench._audit_journal = invalid
    try:
        with pytest.raises(ValidationError, match='specific defect'):
            bench.audit_journal()
    finally:
        bench._audit_journal = original


# Mock end-to-end protocol


class InlinePool:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, function, job):
        future = Future()
        future.set_result(function(job))
        return future


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path, fake_seeds):
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w53.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}

    def read_prose(split, *, freeze=None, audit=False):
        if split == 'held_out':
            assert bench.recover_freeze()['freeze'] == freeze == FREEZE
        return documents[split]

    def mock_cell(job):
        seed, arm, settings, _, corpus, control = job
        model = ByteModel(arm)
        attn, recurrent = bench._state_budget(arm)
        capacity = CAPACITY[arm]
        size = sum(len(record.encode()) for record in corpus)
        return {'seed': seed, 'arm': arm, 'params': parameter_count(model),
                'backbone_params': parameter_count(model, backbone_only=True),
                'counts': _mock_counts(seed, 0.6 if seed in bench.DEV_SEEDS else 0.5 + (seed % 7) / 100),
                'untrained': control if control is not None else _mock_counts(seed),
                'prose': {'nll_nats': 2.0 * size, 'bytes': size},
                'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn,
                           'recurrent_peak_bytes': recurrent},
                'bank': {'capacity': capacity, 'used': capacity}, 'reader': {'kind': bench.READER_KINDS[arm]},
                'last_loss': 1.0, 'train_seconds': 65.0, 'wall_seconds': 70.0}

    monkeypatch.setattr(bench, '_read_prose', read_prose)
    monkeypatch.setattr(bench, '_verify_heldout_baseline', lambda baseline: None)
    monkeypatch.setattr(bench, '_run_arm', mock_cell)
    monkeypatch.setattr(bench, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(bench, 'verify_freeze', lambda freeze: None)
    monkeypatch.setattr(bench, 'verify_freeze_commit', lambda freeze: None)
    monkeypatch.setattr(bench.os, 'nice', lambda delta: 10)
    clock = itertools.chain((0.0, 1000.0, 2000.0, 4000.0), itertools.repeat(5000.0))
    monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter=lambda: next(clock)))
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 2, str(dev), controls=str(controls))
    assert result['dev_gates']['finite_pass'] and result['dev_gates']['budget_pass']
    assert len(result['rows']) == 18 and result['dev_gates']['predicted_held_out_seconds'] == 1680
    dev_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    cells = bench._control_cells(_controls())
    pins = f'Controls LF SHA-256 `{control_sha}`\nDev LF SHA-256 `{dev_sha}`'
    monkeypatch.setattr(bench, '_git', lambda *args: pins)
    kwargs = dict(controls=str(controls), dev_artifact=str(dev), lock=str(bench.LOCK), freeze=FREEZE)
    root.mkdir(mode=0o770)
    root.chmod(0o770)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.run('held_out', 2, str(bench.OUTPUT), **kwargs)
    assert not bench.LOCK.exists()
    root.chmod(0o700)
    with pytest.raises(ValidationError, match='freeze pins'):
        bench.run('held_out', 2, str(bench.OUTPUT), **{**kwargs, 'dev_artifact': str(controls)})
    assert not bench.LOCK.exists()
    with pytest.raises(ValidationError, match='requires --workers 2'):
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    too_slow = json.loads(bench._json(result))
    for row in too_slow['rows']:
        row['wall_seconds'] *= 3
    too_slow['dev_gates'] = bench.dev_gates(too_slow['rows'], too_slow['summary'], too_slow['baselines'])
    assert too_slow['dev_gates']['finite_pass'] and not too_slow['dev_gates']['budget_pass']
    with pytest.raises(ValidationError, match='runtime budget'):
        bench._verify_dev_evidence(too_slow, cells, control_sha, bench.SETTINGS)
    forged = json.loads(bench._json(result))
    forged['dev_gates']['predicted_held_out_seconds'] = 1.0
    with pytest.raises(ValidationError, match='recomputed summary and gates'):
        bench._verify_dev_evidence(forged, cells, control_sha, bench.SETTINGS)
    assert not bench.LOCK.exists()

    result = bench.run('held_out', 2, str(bench.OUTPUT), **kwargs)
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 48 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 96
    assert len(result['summary']['families']['prose']) == 12
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True)
    launcher = runpy.run_path(str(bench.REPO / LAUNCHER))
    assert bench._json(launcher['independent_summary'](ordered)) == bench._json(published['summary'])
    audit = launcher['_audit_exact_payload']
    audit()
    changed_output = deepcopy(published)
    changed_output['summary']['arms'][ARMS[0]]['prose_bpb'] += 1
    bench.OUTPUT.write_bytes(bench._json(changed_output))
    with pytest.raises(ValidationError, match='payload differs'):
        bench.audit_journal(evidence=True)
    bench.OUTPUT.write_bytes(bench._json(published))
    with pytest.raises(FileExistsError):
        bench.run('held_out', 2, str(bench.OUTPUT), **kwargs)
    with pytest.raises(FileExistsError):
        bench.acquire_lock(bench.LOCK, FREEZE, control_sha, dev_sha)
    forged = deepcopy(journal)
    forged[0]['freeze'] = 'b' * 40
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(ValidationError, match='freeze'):
        bench.audit_journal()
    forged = deepcopy(journal)
    forged[0]['stream']['attention_peak_bytes'] += 1
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(ValidationError, match='state byte counts'):
        bench.audit_journal()
    for offset, message in ((0.0, 'invalid journal parameter'), (1, 'invalid journal parameter')):
        forged = deepcopy(journal)
        for field in ('params', 'backbone_params'):
            forged[0][field] += offset
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
        with pytest.raises(ValidationError, match=message):
            bench.audit_journal()
    forged = deepcopy(journal)
    forged[0]['counts']['mid']['total'] += 1
    forged[0]['counts']['mid']['rate'] = forged[0]['counts']['mid']['correct'] / forged[0]['counts']['mid']['total']
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(ValidationError, match='recall counts'):
        bench.audit_journal()
    for field, value in (
        ('wall_seconds', -1), ('wall_seconds', 0), ('wall_seconds', False), ('wall_seconds', 5e-324),
        ('wall_seconds', 1), ('wall_seconds', 10**400), ('wall_seconds', 1e308 * 10 if False else 86401),
        ('wall_seconds', 2400.0000001), ('wall_seconds', 2401), ('wall_seconds', 86400),
        ('scoring_prose_records', metadata['run_metadata']['scoring_prose_records'] + 1),
        ('scoring_prose_sha256', '0' * 64), ('training_prose_sha256', '1' * 64),
        ('scoring_documents', {}), ('training_documents', {}),
        ('overlapping_scoring_records_excluded', 7),
    ):
        forged_metadata = deepcopy(metadata)
        forged_metadata['run_metadata'][field] = value
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal, forged_metadata]))
        with pytest.raises(ValidationError, match='wall_seconds|corpus SHAs|journal'):
            bench.audit_journal()
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal[:-1], metadata]))
    with pytest.raises(ValidationError, match='missing or duplicating'):
        bench.audit_journal()

    def audit_defect(rows, trailer, match):
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*rows, trailer]))
        with pytest.raises(ValidationError, match=match) as plain:
            bench.audit_journal()
        assert type(plain.value) is ValidationError
        with pytest.raises(bench.JournalError, match=match) as strict:
            bench.audit_journal(evidence=True)
        assert type(strict.value.__cause__) is ValidationError

    def forged_rows(mutate):
        rows = deepcopy(journal)
        mutate(rows[0])
        return rows

    def forged_trailer(**changes):
        trailer = deepcopy(metadata)
        trailer['run_metadata'].update(changes)
        return trailer

    audit_defect(journal[:-1], metadata, 'missing or duplicating')
    audit_defect(forged_rows(lambda row: row.update(freeze='b' * 40)), metadata, 'freeze')
    audit_defect(forged_rows(lambda row: row['stream'].update(attention_peak_bytes=row['stream']['attention_peak_bytes'] + 1)),
                 metadata, 'state byte counts')
    audit_defect(forged_rows(lambda row: row.update(params=row['params'] + 1)), metadata, 'invalid journal parameter')
    audit_defect(forged_rows(lambda row: row['counts']['mid'].update(total=row['counts']['mid']['total'] + 1,
                                                                    rate=row['counts']['mid']['correct']
                                                                    / (row['counts']['mid']['total'] + 1))),
                 metadata, 'recall counts')
    audit_defect(forged_rows(lambda row: row['prose'].update(bytes=row['prose']['bytes'] + 1)),
                 metadata, 'prose totals')
    audit_defect(forged_rows(lambda row: row.update(train_seconds=86401.0)), metadata, 'loss or timing')
    audit_defect(forged_rows(lambda row: row['stream'].update(seconds=sys.float_info.min)),
                 metadata, 'streaming throughput')
    audit_defect(journal, forged_trailer(scoring_prose_sha256='0' * 64), 'corpus SHAs')
    audit_defect(journal, forged_trailer(training_prose_sha256='1' * 64), 'corpus SHAs')
    for wall in (2400.0000001, 2401, 86400, 86401):
        audit_defect(journal, forged_trailer(wall_seconds=wall), 'wall_seconds')
    # A lock that pins another freeze disagrees with every complete 48-cell journal row.
    pin = bench.recover_freeze()
    bench.LOCK.write_bytes(bench._json({**pin, 'freeze': 'b' * 40}))
    audit_defect(journal, metadata, 'freeze')
    bench.LOCK.write_bytes(bench._json(pin))
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal, metadata]))
    assert bench.audit_journal(evidence=True)[1] == published


@pytest.mark.parametrize('wall', (float('nan'), float('inf'), -1.0, 0.0, False, True, None, '1000',
                                  2400.0000001, 2401, 2401.0, 86400.0, 86401, 10**400))
def test_terminal_wall_seconds_must_be_positive_finite_and_bounded(monkeypatch, wall):
    rows = [{'wall_seconds': 70.0}] * 48
    metadata = {'wall_seconds': wall, 'training_prose_sha256': 'a' * 64, 'scoring_prose_sha256': 'b' * 64}
    with pytest.raises(ValidationError, match='wall_seconds'):
        bench._verify_run_manifest(metadata, rows, {}, FREEZE)


def test_audit_requires_the_freeze_to_pin_the_locked_digests(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, '_git', lambda *args: 'no pins here')
    with pytest.raises(ValidationError, match='does not pin the locked evidence digests'):
        bench._verify_prereg_pins(FREEZE, {'controls_sha256': 'a' * 64, 'dev_sha256': 'b' * 64})
    monkeypatch.setattr(bench, '_git', lambda *args: 'Controls LF SHA-256 `%s`\nDev LF SHA-256 `%s`' % ('a' * 64, 'b' * 64))
    bench._verify_prereg_pins(FREEZE, {'controls_sha256': 'a' * 64, 'dev_sha256': 'b' * 64})


def test_launcher_rejects_wrong_workers_and_unregistered_modes():
    launcher = runpy.run_path(str(bench.REPO / LAUNCHER))
    for argv in (['--mode', 'stability', '--workers', '2'], ['--mode', 'controls', '--out', '/x', '--workers', '3'],
                 ['--mode', 'dev', '--out', '/x', '--workers', '2', '--updates', '1126'],
                 ['--mode', 'held-out', '--out', '/x', '--workers', '2', '--updates', '5']):
        with pytest.raises(SystemExit):
            launcher['main'](argv)
