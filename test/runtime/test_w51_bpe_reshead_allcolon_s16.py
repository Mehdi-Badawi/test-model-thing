"""Protocol and model regression tests for Wave 51."""

from concurrent.futures import Future
from copy import deepcopy
from collections import Counter
import errno
import functools
import hashlib
import inspect
import json
import math
import os
import random
import runpy
import sys

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model import w51_bpe_reshead_allcolon_s16 as model_module
from tmt.model.w51_bpe_reshead_allcolon_s16 import (
    ARMS, BANK_ARMS, DIM, MERGES, PLAN, SOFT_ARMS, STOP, VOCAB,
    TokenModel, gates_from_counts, hadamard_anchors, non_backbone_count, parameter_count, parameter_gates,
    slots_of, training_loss,
)
from tmt.runtime import w51_bpe_reshead_allcolon_s16 as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
PURE_UNTIED, HARD_S8, SOFT_S8, SOFT_S16, SOFT_FULL, SOFT_RESHEAD = ARMS


def fake_merges():
    """A valid, deterministic merge list that never touches a reserved byte."""
    pairs = [(a, b) for a in range(97, 123) for b in range(97, 123)]
    pairs += [(a, 128) for a in range(129, 129 + MERGES)]
    return tuple(pairs[:MERGES])


@functools.lru_cache(maxsize=1)
def real_tokenizer():
    return bench.Tokenizer(bench.fit_bpe(bench._paragraphs(bench._read_prose('train'))))


def perturb(model, sigma):
    params = tree_flatten(model.trainable_parameters())
    model.update(tree_unflatten([(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]))


@pytest.fixture
def umask(request, tmp_path):
    # tmp_path is created before the restrictive mask applies, so an unprivileged user can still create it.
    previous = os.umask(request.param)
    yield request.param
    os.umask(previous)


# Model contracts --------------------------------------------------------------------------

# Registered parity gates. Future-token influence is exactly 0.0 in every dtype. On Host R WSL1 CPU the float64
# streaming and sequence logits are bit-identical, so that gate is exactly 0.0. Float32 is bounded by a tolerance
# because 0.995-retention recurrences amplify one-ulp differences across 177 steps.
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
    seq, *_ = bench.episode(random.Random(89), 128, 2, True)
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
    report = bench.parity_report(arms=(SOFT_RESHEAD, HARD_S8), length=24)
    assert set(report) == {SOFT_RESHEAD, HARD_S8}
    for entry in report.values():
        assert set(entry) == {'float32_init', 'float32_noise', 'float64_init', 'float64_noise', 'future_influence'}
        assert entry['future_influence'] == 0.0
        assert entry['float64_noise'] == 0.0 and entry['float64_init'] == 0.0
        assert entry['float32_init'] < 1e-5 and entry['float32_noise'] < 1e-4


def test_backbone_and_total_parameter_gates():
    models = list(map(TokenModel, ARMS))
    gates = parameter_gates(models)
    assert gates['untied_total_spread'] <= 0.02
    assert gates['s16_bank_backbone_spread'] == 0.0 == gates['full_vs_reshead_backbone_spread']
    # S16 widens the key space from 10 to 16, so the S8 and S16 backbones differ and the report discloses it.
    assert gates['soft_s8_vs_s16_backbone_spread'] > 0.02
    assert 0.44 <= gates['reshead_vs_untied_total_reduction'] <= 0.47
    # Tying saves about 14k to 15k head parameters at V = 1025.
    assert 13_000 <= gates['head_params_saved_reshead'] <= gates['head_params_saved_full'] <= 16_000
    backbones = [parameter_count(model, backbone_only=True) for model in models]
    totals = [parameter_count(model) for model in models]
    assert backbones[3] == backbones[4] == backbones[5] and backbones[2] < backbones[3]
    assert totals[4] < totals[5] < totals[3]
    for arm, total, backbone in zip(ARMS, totals, backbones, strict=True):
        assert total - backbone == non_backbone_count(arm)


@pytest.mark.parametrize('totals, backbones, message', [
    ([100, 100, 100, 103, 100, 100], [100] * 6, 'untied total'),
    ([100] * 6, [100, 100, 100, 100, 100, 103], 'S16 backbone'),
])
def test_parameter_gates_reject_each_registered_budget_breach(totals, backbones, message):
    with pytest.raises(ValidationError, match=message):
        gates_from_counts(totals, backbones)
    with pytest.raises(ValidationError, match='six parameter counts'):
        gates_from_counts([1, 2, 3], [1, 2, 3])
    with pytest.raises(ValidationError, match='positive'):
        gates_from_counts([0] + [100] * 5, [100] * 6)


def test_registered_plan_is_the_declared_six_arm_design():
    assert ARMS == ('pure_gdn_untied', 'gdn_hard_kv_s8_untied', 'gdn_soft_kv_s8_untied',
                    'gdn_soft_kv_s16_untied', 'gdn_soft_kv_s16_tied_full', 'gdn_soft_kv_s16_tied_reshead')
    assert [slots_of(arm) for arm in ARMS] == [0, 8, 8, 16, 16, 16]
    assert [PLAN[arm][3] for arm in ARMS] == [0, 10, 10, 16, 16, 16]
    assert [PLAN[arm][4] for arm in ARMS] == ['untied', 'untied', 'untied', 'untied', 'full', 'reshead']
    assert BANK_ARMS == ARMS[1:] and SOFT_ARMS == ARMS[2:]
    assert [len(TokenModel(arm).blocks) for arm in ARMS] == [2, 1, 1, 1, 1, 1]


def test_head_modes_tie_the_output_matrix():
    names = {arm: dict(tree_flatten(TokenModel(arm).trainable_parameters())) for arm in ARMS}
    for arm in ARMS[:4]:
        assert 'head.weight' in names[arm] and 'head.bias' in names[arm]
    for arm in (SOFT_FULL, SOFT_RESHEAD):
        assert not any(name.startswith('head.') for name in names[arm])
    assert not {'bias', 'res_u', 'res_v', 'gain'} & set(names[SOFT_FULL])
    assert {'bias', 'gain', 'res_u', 'res_v'} <= set(names[SOFT_RESHEAD])
    mx.random.seed(3)
    hidden = mx.random.normal((5, DIM))
    full = TokenModel(SOFT_FULL)
    assert mx.max(mx.abs(full.decode(hidden) - hidden @ full.embedding.weight.T)).item() < 1e-5


def test_reshead_matches_the_registered_formula():
    mx.random.seed(9)
    model = TokenModel(SOFT_RESHEAD)
    model.res_v = 0.3 * mx.random.normal(model.res_v.shape)
    model.gain = 1.0 + 0.2 * mx.random.normal(model.gain.shape)
    model.bias = 0.1 * mx.random.normal(model.bias.shape)
    hidden = mx.random.normal((6, DIM))
    rms = hidden * mx.rsqrt(mx.mean(hidden * hidden, axis=-1, keepdims=True) + model_module.NORM_EPS)
    adapted = rms * model.gain + (hidden @ model.res_u) @ model.res_v
    expected = adapted @ model.embedding.weight.T + model.bias
    assert mx.max(mx.abs(model.decode(hidden) - expected)).item() < 1e-5
    assert model.res_u.shape == (DIM, model_module.RESHEAD_RANK) == tuple(reversed(model.res_v.shape))


def test_reshead_is_the_tied_full_head_at_initialisation():
    mx.random.seed(5)
    reshead = TokenModel(SOFT_RESHEAD)
    full = TokenModel(SOFT_FULL)
    full.embedding.weight = reshead.embedding.weight
    assert mx.all(reshead.res_v == 0).item() and mx.all(reshead.bias == 0).item() and mx.all(reshead.gain == 1).item()
    # The trunk's final LayerNorm output has unit RMS, so the head's RMS rescaling is an identity there.
    hidden = nn.LayerNorm(DIM)(mx.random.normal((9, DIM)))
    assert mx.max(mx.abs(reshead.decode(hidden) - full.decode(hidden))).item() < 1e-4


def test_reshead_zero_adapter_gets_gradient_through_v_first_and_embedding_is_not_scaled():
    mx.random.seed(8)
    reshead, full = TokenModel(SOFT_RESHEAD), TokenModel(SOFT_FULL)
    full.embedding.weight = reshead.embedding.weight
    hidden = nn.LayerNorm(DIM)(mx.random.normal((7, DIM)))
    probe = mx.random.normal((7, VOCAB))
    grad_r = nn.value_and_grad(reshead, lambda m: mx.sum(m.decode(hidden) * probe))(reshead)[1]
    grad_f = nn.value_and_grad(full, lambda m: mx.sum(m.decode(hidden) * probe))(full)[1]
    assert mx.max(mx.abs(grad_r['res_u'])).item() == 0.0 and mx.max(mx.abs(grad_r['res_v'])).item() > 0
    ratio = mx.sum(mx.abs(grad_r['embedding']['weight'])) / mx.sum(mx.abs(grad_f['embedding']['weight']))
    assert ratio.item() == pytest.approx(1.0, abs=1e-3)


def test_every_arm_uses_only_common_losses():
    parameters = list(inspect.signature(training_loss).parameters)
    assert parameters == ['model', 'recall', 'targets', 'prose', 'choices']
    recall, *_ = bench.episode(random.Random(17), 48, 1, True)
    recall, labels, choices = mx.array([recall]), mx.array([1]), mx.array(list(bench.VALUES))
    prose = mx.array([[STOP, 300, 301, 302, 303, 304]])
    for arm in ARMS:
        mx.random.seed(44)
        model = TokenModel(arm)
        expected = model_module.QUERY_WEIGHT * nn.losses.cross_entropy(
            model(recall)[:, -1, choices], labels, reduction='mean')
        expected += model_module.PROSE_WEIGHT * nn.losses.cross_entropy(
            model(prose[:, :-1]), prose[:, 1:], reduction='mean', label_smoothing=model_module.PROSE_SMOOTHING)
        assert training_loss(model, recall, labels, prose, choices).item() == pytest.approx(expected.item(), rel=1e-4)
    assert all('teacher' not in name and 'label' not in name for arm in ARMS
               for name, _ in tree_flatten(TokenModel(arm).parameters()))


@pytest.mark.parametrize('arm', BANK_ARMS)
def test_bank_loss_backpropagates_into_write_and_address_projections(arm):
    mx.random.seed(11)
    model = TokenModel(arm)
    recall, *_ = bench.episode(random.Random(21), 128, 2, True)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([2]), mx.array([[STOP, 300, 301, 302, 303]]),
        mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    for field in ('q', 'k', 'k_prev', 'v', 'sal_cur', 'sal_prev'):
        gradient = gradients['attention'][field]['weight']
        assert mx.all(mx.isfinite(gradient)).item()
        assert mx.max(mx.abs(gradient)).item() > 0 or arm == HARD_S8
    if arm in SOFT_ARMS:
        assert abs(gradients['attention']['log_temperature'].item()) > 0
    assert gradients['attention']['out']['weight'].shape == (DIM, PLAN[arm][3])


@pytest.mark.parametrize('slots, key_dim', [(8, 10), (16, 16)])
def test_hadamard_anchors_are_orthonormal_parameter_free_and_the_temperature_is_learned(slots, key_dim):
    anchors = hadamard_anchors(slots, key_dim)
    assert anchors.shape == (slots, key_dim)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(slots))).item() < 1e-6
    assert mx.all(anchors[:, slots:] == 0).item()
    arm = SOFT_S8 if slots == 8 else SOFT_S16
    attention = TokenModel(arm).attention
    assert attention._anchors.shape == (slots, key_dim)
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)
    assert TokenModel(PURE_UNTIED).attention is None
    assert 'log_temperature' not in dict(tree_flatten(TokenModel(HARD_S8).attention.trainable_parameters()))


def test_hadamard_anchor_shape_is_validated():
    for slots, key_dim in ((12, 16), (16, 10), (0, 4)):
        with pytest.raises(ValidationError, match='Hadamard'):
            hadamard_anchors(slots, key_dim)


def test_s16_changes_capacity_and_anchor_dimension_together():
    # Disclosed confound: S16 doubles the slots AND widens the anchor key space, so its projections grow.
    s8, s16 = TokenModel(SOFT_S8), TokenModel(SOFT_S16)
    assert (s8.attention.slots, s8.attention.key_dim) == (8, 10) and (s16.attention.slots, s16.attention.key_dim) == (16, 16)
    assert parameter_count(s16, backbone_only=True) - parameter_count(s8, backbone_only=True) == 420


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(TokenModel(arm), [300 + index % 500 for index in range(300)])
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == slots_of(arm)


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, [1, 2, 3])


# BPE tokenizer ----------------------------------------------------------------------------

def test_bpe_has_registered_vocabulary_and_reserves_probe_symbols():
    tokenizer = real_tokenizer()
    assert VOCAB == 1025 == len(tokenizer.pieces) == 257 + len(tokenizer.merges) and STOP == 256
    assert bench.verify_reserved_tokens(tokenizer)
    assert bench.RESERVED == set(b'ABCDEFGH') | set(b'WXYZ') | set(b':?')
    assert all(bench.RESERVED.isdisjoint(piece) for piece in tokenizer.pieces[257:])
    assert len(tokenizer.merges) == len(set(tokenizer.merges)) == MERGES
    assert tokenizer.sha256() == bench.Tokenizer(bench.fit_bpe(bench._paragraphs(bench._read_prose('train')))).sha256()


@pytest.mark.parametrize('lag', (16, 48, 80, 128))
@pytest.mark.parametrize('overwrite', (False, True))
def test_every_probe_symbol_is_one_token_through_bpe(lag, overwrite):
    tokenizer = real_tokenizer()
    rng = random.Random(lag + overwrite)
    for answer in range(4):
        tokens, supports, address, *_ = bench.episode(rng, lag, answer, overwrite)
        raw = bytes(tokens)
        encoded = tokenizer.encode(raw)
        assert tokenizer.decode(encoded) == raw
        for value in bench.RESERVED:
            assert encoded.count(value) == raw.count(value)
        assert encoded[-1] == tokens[-1] and encoded[-2] == bench.QUERY_MARKER
        # The scored answer is one token that exists in the four-way choice set.
        assert tokens[supports[address]] == bench.VALUES[answer]


def test_bpe_is_lossless_on_arbitrary_bytes_and_reserves_the_stop_token():
    tokenizer = real_tokenizer()
    rng = random.Random(5)
    for _ in range(50):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 90)))
        encoded = tokenizer.encode(data)
        assert tokenizer.decode(encoded) == data and STOP not in encoded and max(encoded) < VOCAB
    assert tokenizer.encode(b'') == []
    tokens = bench._record_tokens(tokenizer, 'Unit test record.')
    assert tokens[0] == STOP and tokenizer.decode(tokens) == b'Unit test record.\n'


def test_bpe_fit_sees_training_prose_only(monkeypatch):
    train = bench._paragraphs(bench._read_prose('train'))
    assert bench.fit_bpe(train) == bench.fit_bpe(train)
    with pytest.raises(ValidationError, match='supports only'):
        bench.fit_bpe(['too short to learn merges from.'])
    with pytest.raises(ValidationError, match='768 merges'):
        bench.Tokenizer(real_tokenizer().merges[:-1])
    # Fitting never reads another split. Any other read would fail this guard.
    monkeypatch.setattr(bench, '_git', lambda *args: pytest.fail('fit read a document'))
    assert bench.fit_bpe(train)[:2] == real_tokenizer().merges[:2]


def test_bpe_excludes_dev_and_held_out_text_by_construction():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    base = bench.fit_bpe(bench._paragraphs(train))
    assert bench.fit_bpe(bench._paragraphs(train)) == base
    with_dev = bench.fit_bpe((*bench._paragraphs(train), *bench._paragraphs(dev)))
    assert with_dev != base, 'adding dev text must change the fit, so the registered fit excludes it'
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())


# Episodes and evaluation ------------------------------------------------------------------

@pytest.mark.parametrize('lag', (12, 16, 20, 40, 48, 56, 72, 80, 88, 120, 128, 136))
@pytest.mark.parametrize('overwrite', (False, True))
def test_episode_all_colon_overload_and_revision_semantics(lag, overwrite):
    rng = random.Random(lag)
    for answer in range(4):
        tokens, supports, address, latest, stale = bench.episode(rng, lag, answer, overwrite)
        query = tokens[-1]
        assert len(tokens) == 177 and tokens[-2] == bench.QUERY_MARKER and query in bench.KEYS
        # Twelve identical K:V bindings: eight current and four revised, competing for eight slots.
        assert len(supports) == 12 == len(set(supports)) and len(latest) == 8 and set(latest) <= set(supports)
        bound = {pos for pos in range(2, len(tokens) - 2)
                 if tokens[pos - 2] in bench.KEYS and tokens[pos - 1] == bench.BINDING_MARKER
                 and tokens[pos] in bench.VALUES}
        assert bound == set(supports)
        assert {tokens[pos - 2] for pos in supports} == set(bench.KEYS)
        assert sum(byte in bench.VALUES for byte in tokens) - len(bound) == bench.NOISE_BYTES == 12
        assert len(bound) > model_module.PLAN[HARD_S8][2] and len(supports) == 12
        # Zero role cue: one delimiter byte for every binding, and no semicolon anywhere.
        assert tokens.count(ord(':')) == 12 and tokens.count(ord(';')) == 0
        multiplicity = Counter(tokens[pos - 2] for pos in supports)
        assert sorted(multiplicity.values()) == [1] * 4 + [2] * 4
        assert supports[address] == len(tokens) - 1 - lag and tokens[supports[address]] == bench.VALUES[answer]
        assert supports[address] in latest
        earlier = sorted(set(supports) - set(latest))
        assert len(earlier) == 4
        for pos in earlier:
            current = next(i for i in latest if tokens[i - 2] == tokens[pos - 2])
            assert pos < current and tokens[current] != tokens[pos]
        query_stale = [bench.VALUES.index(tokens[pos]) for pos in earlier if tokens[pos - 2] == query]
        assert query_stale == ([stale] if overwrite else []) and (stale >= 0) == overwrite


def test_episode_has_no_role_cue_and_every_key_is_symmetric():
    draws = 4096
    queried, revised = Counter(), Counter()
    for seed in range(draws):
        tokens, supports, _, latest, _ = bench.episode(random.Random(seed), 80, seed % 4, bool(seed % 2))
        assert b';' not in bytes(tokens)
        queried[tokens[-1]] += 1
        revised.update(tokens[pos - 2] for pos in supports if pos not in latest)
    for letter in bench.KEYS:
        assert abs(queried[letter] / draws - 1 / 8) < 0.02
        assert abs(revised[letter] / draws - 0.5) < 0.04
    assert not hasattr(bench, 'DECOY_MARKER') and not hasattr(bench, 'TARGET_MARKER')


def test_all_colon_protocol_gives_no_arm_any_auxiliary_signal():
    assert bench.BINDING_MARKER == ord(':') and ord(';') not in bench.RESERVED and ord(';') not in bench.FILLER
    assert ord(':') not in bench.FILLER
    assert 'role' not in inspect.signature(training_loss).parameters
    assert not any('label' in name or 'teacher' in name for name in inspect.signature(training_loss).parameters)
    assert all('teacher' not in name for arm in ARMS for name, _ in tree_flatten(TokenModel(arm).parameters()))


def test_eval_balances_keys_answers_and_revisions_so_chance_is_one_quarter():
    for lag, tokens, labels, stale in bench._evaluation_batches(11, 128):
        assert len(tokens) == 128
        assert all(mx.sum((labels == value) & ((stale >= 0) == revised)).item() == 16
                   for value in range(4) for revised in (False, True))
        assert mx.sum(stale >= 0).item() == 64 == 128 // 2
        queried = Counter(tokens[:, -1].tolist())
        assert queried == {key: 16 for key in bench.KEYS}
        # A constant guesser scores exactly one quarter on every lag.
        assert all(mx.mean((labels == value).astype(mx.float32)).item() == 0.25 for value in range(4))


def test_eval_episodes_do_not_depend_on_the_arm():
    first = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9961001, 128)]
    again = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9961001, 128)]
    assert first == again
    assert mx.all(bench._evaluation_batches(1, 128).__next__()[1] < 256).item()


# Prose, baselines and splits --------------------------------------------------------------

def test_baselines_and_model_scores_cover_identical_raw_bytes():
    tokenizer = real_tokenizer()
    records = ('First small record about bytes.', 'Second record, with punctuation; and more.')
    tokens, sizes = bench._scoring_inputs(tokenizer, records)
    assert sizes == [len(record.encode()) + 1 for record in records]
    for record, sequence in zip(records, tokens, strict=True):
        assert sequence[0] == STOP and tokenizer.decode(sequence) == record.encode() + b'\n'
    baseline = bench._baseline_prose(records, records)
    assert baseline['bytes'] == sum(sizes)
    mx.random.seed(2)
    model = TokenModel(SOFT_S16)
    scored = bench._prose(model, tokens, sizes)
    assert scored['bytes'] == baseline['bytes']
    manual = sum(float(nn.losses.cross_entropy(model(mx.array([t[:-1]])), mx.array([t[1:]]), reduction='sum').item())
                 for t in tokens)
    assert scored['nll_nats'] == pytest.approx(manual, rel=1e-6)


def test_byte_baselines_match_a_hand_computation():
    baseline = bench._baseline_prose(('ab',), ('ab',))
    # Training data a, b, LF. Contexts are boundary, a and b. Add-0.5 over 256 symbols.
    total = 3 + 128.0
    unigram = 2 * math.log(total / 1.5) + math.log(total / 1.5)
    context_total = 1 + 128.0
    bigram = 3 * math.log(context_total / 1.5)
    assert baseline['bytes'] == 3
    assert baseline['unigram_nll_nats'] == pytest.approx(unigram)
    assert baseline['bigram_nll_nats'] == pytest.approx(bigram)


def test_real_corpus_is_document_and_paragraph_disjoint():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    bench._check_disjoint(dev, train)
    assert all(records for records in (*train.values(), *dev.values()))
    assert len(bench.PROSE_SOURCES['held_out']) == 2
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())
    baseline = bench._baseline_prose(bench._paragraphs(train), bench._paragraphs(dev))
    assert 0 < baseline['bigram_nll_nats'] < baseline['unigram_nll_nats']
    assert baseline['bytes'] == sum(len(p.encode()) + 1 for p in bench._paragraphs(dev))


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


def test_freeze_files_are_the_five_registered_additions():
    assert len(bench.FREEZE_FILES) == 5 and bench.REPORT not in bench.FREEZE_FILES
    assert bench.BASE == '3c28e2cd7ab53fa3931715945b63bc4e272bfb97'
    assert len(bench.HELDOUT_SEEDS) == 8 and bench.DF == 7 and bench.HELDOUT_WORKERS == 2
    assert bench.HELDOUT_SEEDS == (9961001, 9961012, 9961023, 9961034, 9961045, 9961056, 9961067, 9961078)
    assert set(bench.DEV_SEEDS).isdisjoint(bench.HELDOUT_SEEDS) and bench.DEV_SEEDS == (11, 22, 33)
    assert bench.HELDOUT_CELLS == len(bench.HELDOUT_SEEDS) * len(ARMS) == 48 and bench.HELDOUT_SECONDS == 2400


def test_git_discovery_uses_path(monkeypatch):
    monkeypatch.setattr(bench.shutil, 'which', lambda name: None)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        bench._git('status')


def test_preregistration_discloses_the_design_and_cites_waves_48_and_49():
    text = (bench.REPO / bench.PREREG).read_text(encoding='utf-8')
    assert 'Wave 48' in text and 'Wave 49' in text and 'zero-role-cue' in text
    assert 'no arm receives an auxiliary' in text.lower() and 'semicolon' in text.lower()
    assert 'anchor dimensionality' in text and 'Calibration log' in text
    for arm in ARMS:
        assert f'`{arm}`' in text
    for seed in bench.HELDOUT_SEEDS:
        assert str(seed) in text
    for pin in ('Controls LF SHA-256', 'Dev LF SHA-256'):
        assert pin in text


# Filesystem, lock and journal safety ------------------------------------------------------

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
        bench.ensure_root(tmp_path)
    tmp_path.chmod(0o700)
    monkeypatch.setattr(bench.os, 'geteuid', lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(ValidationError, match='effective user'):
        bench.ensure_root(tmp_path)


@pytest.mark.parametrize('umask', (0o000, 0o022, 0o027, 0o077, 0o177, 0o277), indirect=True)
def test_root_and_private_files_are_pinned_whatever_the_umask(umask, tmp_path):
    root = tmp_path / 'held'
    bench.ensure_root(root, create=True)
    assert bench.stat.S_IMODE(root.stat().st_mode) == 0o700
    lock = root / 'held_out_w51.lock'
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600
    fd = bench._exclusive(root / 'journal')
    os.close(fd)
    assert bench.stat.S_IMODE((root / 'journal').stat().st_mode) == 0o600
    output, staged = bench.preflight_output(str(root / 'out.json'))
    bench.publish(output, staged, b'{}\n')
    assert bench.stat.S_IMODE(output.stat().st_mode) == 0o600 and not staged.exists()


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


@pytest.mark.parametrize('name', ('.w40tmp.x', '.w45tmp.x', '.w46tmp.x', '.w51tmp.x'))
def test_preflight_rejects_reserved_temporary_names(tmp_path, name):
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
    lock = tmp_path / 'held_out_w51.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w51.lock'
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
    lock = tmp_path / 'held_out_w51.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def test_the_lock_lives_under_the_registered_private_root():
    assert str(bench.ROOT) == '/var/tmp/tmt-w51-d41-i48-d52-bpe-reshead-allcolon-s16'
    assert bench.LOCK.parent == bench.ROOT and bench.LOCK.name == 'held_out_w51.lock'


@pytest.mark.parametrize('mode', (0o644, 0o640, 0o400, 0o666))
def test_recover_freeze_requires_a_private_lock(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w51.lock')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.recover_freeze()['pid'] == os.getpid()
    bench.LOCK.chmod(mode)
    with pytest.raises(ValidationError, match='mode 0600'):
        bench.recover_freeze()


def test_recover_freeze_rejects_a_foreign_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w51.lock')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    real = bench.os.geteuid()
    monkeypatch.setattr(bench.os, 'geteuid', lambda: real)
    assert bench.recover_freeze()['freeze'] == FREEZE
    monkeypatch.setattr(bench.os, 'geteuid', lambda: real + 1)
    with pytest.raises(ValidationError, match='effective user'):
        bench.recover_freeze()


# Controls, gates and the full mock run ----------------------------------------------------

def _mock_counts(right):
    width = bench.SETTINGS.per_lag
    counts = {str(lag): bench._count(right, width) for lag in bench.LAGS}
    counts.update({name: bench._count(hit, 2 * width) for name, hit in
                   zip(bench.OVERWRITE_METRICS, (2 * right, width // 2, max(width, 2 * right)), strict=True)})
    return counts


def test_untrained_rejects_a_single_bad_lag(monkeypatch):
    counts = _mock_counts(32)
    counts['128'] = bench._count(58, 128)
    monkeypatch.setattr(bench, '_recall', lambda *args: counts)
    with pytest.raises(ValidationError, match='45%'):
        bench._control(None, 22, ARMS[0], 128)
    with pytest.raises(ValidationError, match='untrained control'):
        bench._validate_counts(counts, 128, control=True)


def test_real_untrained_controls_are_below_forty_five_percent_for_every_arm():
    for arm in ARMS:
        mx.random.seed(11)
        counts = bench._control(TokenModel(arm), 11, arm, bench.SETTINGS.per_lag)
        assert all(counts[str(lag)]['rate'] < bench.MAX_CONTROL_RECALL for lag in bench.LAGS)


def _controls():
    rows = [{'mode': mode, 'seed': seed, 'arm': arm, 'untrained': _mock_counts(32)}
            for mode, seeds in (('dev', bench.DEV_SEEDS), ('held_out', bench.HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    return {'rows': rows, 'max_rate': 0.25}


@pytest.mark.parametrize('defect', ('missing', 'duplicate', 'threshold'))
def test_control_evidence_requires_every_cell(defect):
    payload = _controls()
    assert len(payload['rows']) == 66
    if defect == 'missing':
        payload['rows'].pop()
    elif defect == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    else:
        payload['rows'][-1]['untrained']['16'] = bench._count(58, 128)
    with pytest.raises(ValidationError, match='66|duplicate|untrained'):
        bench._control_cells(payload)


BASELINE = {'bytes': 100, 'unigram_nll_nats': 500 * math.log(2), 'bigram_nll_nats': 400 * math.log(2)}


def _dev_rows(wall=60.0, hits=96, bpb=3.5, untrained=32):
    rows = []
    for seed in bench.DEV_SEEDS:
        for arm in ARMS:
            rows.append({'arm': arm, 'seed': seed, 'counts': _mock_counts(hits), 'untrained': _mock_counts(untrained),
                         'prose': {'bytes': 100, 'nll_nats': bpb * 100 * math.log(2)}, 'wall_seconds': wall})
    return rows


def test_dev_gates_pass_a_clean_calibration():
    gates = bench.dev_gates(_dev_rows(), {}, BASELINE)
    assert gates['recall_pass'] and gates['collapse_free'] and gates['mean_pass'] and gates['prose_pass']
    assert gates['control_pass'] and gates['budget_pass'] and gates['untrained_max'] == 0.25
    assert gates['predicted_held_out_seconds'] == pytest.approx(48 * 60.0 / 2)


@pytest.mark.parametrize('arm', bench.GATED_ARMS)
@pytest.mark.parametrize('seed', bench.DEV_SEEDS)
def test_one_dev_collapse_in_a_gated_arm_fails_the_recall_gate(arm, seed):
    rows = _dev_rows()
    cell = next(row for row in rows if row['arm'] == arm and row['seed'] == seed)
    for lag in bench.GATE_LAGS:
        cell['counts'][str(lag)] = bench._count(51, 128)
    gates = bench.dev_gates(rows, {}, BASELINE)
    assert not gates['collapse_free'] and not gates['recall_pass']
    for lag in bench.GATE_LAGS:
        cell['counts'][str(lag)] = bench._count(52, 128)
    assert bench.dev_gates(rows, {}, BASELINE)['collapse_free']


@pytest.mark.parametrize('hits, passes', [(84, True), (83, False)])
def test_dev_mean_recall_gate_is_sixty_five_percent(hits, passes):
    # 84/128 = 65.625% and 83/128 = 64.84% in every gated cell, with no collapse.
    rows = _dev_rows()
    for row in rows:
        if row['arm'] in bench.GATED_ARMS:
            row['counts'] = _mock_counts(hits)
    gates = bench.dev_gates(rows, {}, BASELINE)
    assert gates['collapse_free'] and gates['mean_pass'] is passes and gates['recall_pass'] is passes


@pytest.mark.parametrize('arm', (PURE_UNTIED, HARD_S8, SOFT_S8, SOFT_FULL))
def test_ungated_arms_do_not_gate_recall(arm):
    rows = _dev_rows()
    for row in rows:
        if row['arm'] == arm:
            row['counts'] = _mock_counts(32)
    assert bench.dev_gates(rows, {}, BASELINE)['recall_pass']


@pytest.mark.parametrize('bpb, passes', [(3.5, True), (4.3, True), (4.325, False), (4.0, True), (4.05, False)])
def test_dev_prose_gate_needs_unigram_margin_and_bigram_win_in_every_cell(bpb, passes):
    rows = _dev_rows()
    rows[7]['prose']['nll_nats'] = bpb * 100 * math.log(2)
    assert bench.dev_gates(rows, {}, BASELINE)['prose_pass'] == (passes and bpb < 4.0)


def test_dev_control_gate_is_forty_five_percent():
    assert bench.dev_gates(_dev_rows(untrained=57), {}, BASELINE)['control_pass']
    gates = bench.dev_gates(_dev_rows(untrained=58), {}, BASELINE)
    assert not gates['control_pass'] and gates['untrained_max'] == pytest.approx(58 / 128)


@pytest.mark.parametrize('wall, passes', [(100.0, True), (100.1, False), (30.0, True)])
def test_dev_budget_is_the_forty_eight_cell_two_worker_projection(wall, passes):
    gates = bench.dev_gates(_dev_rows(wall=wall), {}, BASELINE)
    assert gates['budget_pass'] is passes
    assert gates['predicted_held_out_seconds'] == pytest.approx(48 * wall / 2)


def test_schedule_follows_registered_order_assignment():
    walls = dict.fromkeys(ARMS, 60.0)
    walls[SOFT_RESHEAD] = 150.0
    assert bench.schedule_seconds(walls) >= (8 * 150.0 + 40 * 60.0) / 2
    assert bench.schedule_seconds(dict.fromkeys(ARMS, 3.0)) == pytest.approx(72.0)


def test_dev_gates_require_every_seed_and_arm():
    rows = _dev_rows()
    with pytest.raises(ValidationError, match='seeds 11, 22 and 33'):
        bench.dev_gates(rows[:-1], {}, BASELINE)
    rows[0]['seed'] = 44
    with pytest.raises(ValidationError, match='seeds 11, 22 and 33'):
        bench.dev_gates(rows, {}, BASELINE)


def test_contrasts_registered_for_both_questions():
    assert len(bench.CONTRASTS) == len(set(bench.CONTRASTS)) == 9
    assert all(left != right and {left, right} <= set(ARMS) for left, right in bench.CONTRASTS)
    for pair in ((SOFT_S16, HARD_S8), (SOFT_S16, SOFT_S8), (SOFT_RESHEAD, SOFT_S16), (SOFT_RESHEAD, SOFT_FULL)):
        assert pair in bench.CONTRASTS
    assert len(bench.FAMILIES['recall']) * len(bench.CONTRASTS) == 72 and len(bench.FAMILIES['prose']) * 9 == 9


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path):
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w51.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}
    for split, mock_documents in documents.items():
        monkeypatch.setitem(bench.PROSE_SOURCES, split, tuple(mock_documents))
    reads = []
    fits = []

    def read_prose(split, *, freeze=None):
        reads.append((split, bench.LOCK.exists()))
        if split == 'held_out':
            assert bench.recover_freeze()['freeze'] == freeze == FREEZE
        return documents[split]

    def fit(records):
        fits.append(tuple(records))
        return fake_merges()

    def mock_cell(job):
        seed, arm, settings, merges, _, corpus, control = job
        assert merges == fake_merges()
        model = TokenModel(arm)
        attn, recurrent = bench._state_budget(arm)
        capacity = slots_of(arm)
        size = sum(len(record.encode()) + 1 for record in corpus)
        return {'seed': seed, 'arm': arm, 'params': parameter_count(model),
                'backbone_params': parameter_count(model, backbone_only=True),
                'counts': _mock_counts(96 if seed in bench.DEV_SEEDS else 64 + seed % 7), 'untrained': control,
                'prose': {'nll_nats': 2.0 * size, 'bytes': size},
                'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn,
                           'recurrent_peak_bytes': recurrent},
                'bank': {'capacity': capacity, 'used': capacity},
                'reader': {'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
                'last_loss': 1.0, 'train_seconds': 50.0, 'wall_seconds': 60.0}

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

    monkeypatch.setattr(bench, '_read_prose', read_prose)
    monkeypatch.setattr(bench, 'fit_bpe', fit)
    monkeypatch.setattr(bench, '_run_arm', mock_cell)
    monkeypatch.setattr(bench, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(bench, 'verify_freeze', lambda freeze: None)
    # The mock corpus and the fake freeze are not the pinned Git evidence. Dedicated tests cover those checks.
    monkeypatch.setattr(bench, 'verify_freeze_commit', lambda *args: None)
    monkeypatch.setattr(bench, '_verify_pinned_corpus', lambda *args: None)
    monkeypatch.setattr(bench.os, 'nice', lambda delta: 10)
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 2, str(dev), controls=str(controls))
    gates = result['dev_gates']
    assert gates['recall_pass'] and gates['prose_pass'] and gates['control_pass'] and gates['budget_pass']
    assert len(result['rows']) == 18 and list(result['seeds']) == [11, 22, 33]
    # The tokenizer is fit from the training records only, before the dev split is scored.
    assert fits == [tuple(bench._paragraphs(documents['train']))] and reads == [('train', False), ('dev', False)]
    dev_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    monkeypatch.setattr(bench, '_git', lambda *args: f'Controls LF SHA-256 `{control_sha}`\nDev LF SHA-256 `{dev_sha}`')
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
    with pytest.raises(ValidationError, match='workers must be between'):
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    too_slow = json.loads(bench._json(result))
    for row in too_slow['rows']:
        row['wall_seconds'] *= 2
    too_slow['dev_gates'] = bench.dev_gates(too_slow['rows'], too_slow['summary'], too_slow['baselines'])
    assert too_slow['dev_gates']['recall_pass'] and too_slow['dev_gates']['prose_pass']
    assert not too_slow['dev_gates']['budget_pass']
    cells = bench._control_cells(_controls())
    with pytest.raises(ValidationError, match='runtime budget'):
        bench._verify_dev_evidence(too_slow, cells, control_sha, bench.SETTINGS)
    assert not bench.LOCK.exists()

    reads.clear()
    fits.clear()
    result = bench.run('held_out', 2, str(bench.OUTPUT), **kwargs)
    # Training and dev prose are read, and the tokenizer fit, before the lock exists. Held-out is read after it.
    assert reads == [('train', False), ('dev', False), ('held_out', True)]
    assert fits == [tuple(bench._paragraphs(documents['train']))]
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 48 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 72
    assert len(result['summary']['families']['prose']) == 9
    assert all(test['df'] == 7 and test['n'] == 8 for test in result['summary']['families']['recall'])
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True, verify_published=False)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w51_bpe_reshead_allcolon_s16.py'))
    assert bench._json(launcher['independent_summary'](ordered)) == bench._json(published['summary'])
    audit = launcher['_audit_exact_payload']
    monkeypatch.setitem(audit.__globals__, 'audit_journal',
                        functools.partial(bench.audit_journal, verify_published=False))
    monkeypatch.setitem(audit.__globals__, 'JOURNAL', bench.JOURNAL)
    monkeypatch.setitem(audit.__globals__, 'OUTPUT', bench.OUTPUT)
    audit()
    changed_output = deepcopy(published)
    changed_output['summary']['arms'][ARMS[0]]['prose_bpb'] += 1
    bench.OUTPUT.write_bytes(bench._json(changed_output))
    with pytest.raises(ValidationError, match='payload differs'):
        bench.audit_journal(evidence=True, verify_published=False)
    bench.OUTPUT.write_bytes(bench._json(published))
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: tuple(reversed(fake_merges())))
    with pytest.raises(ValidationError, match='training-prose refit'):
        bench.audit_journal(evidence=True, verify_published=False)
    monkeypatch.setattr(bench, 'fit_bpe', fit)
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
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal[:-1], metadata]))
    with pytest.raises(ValidationError, match='missing or duplicating'):
        bench.audit_journal()


# Strict journal and evidence validation ---------------------------------------------------

@pytest.mark.parametrize('raw', (b'{"x": 1, "x": 2}\n', b'{"x":NaN}\n', b'{}', b'\xff\n', b'[]\n',
                                 b'{"x":Infinity}\n', b'{"x":-Infinity}\n', b'\n\n', b''))
def test_malformed_journal_is_rejected(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('depth', (5_000, 100_000, 1_000_000))
@pytest.mark.parametrize('shape', ('array', 'object'))
def test_deeply_nested_json_is_a_journal_error_not_a_recursion_error(shape, depth):
    nested = b'[' * depth + b']' * depth if shape == 'array' else b'{"a":' * depth + b'1' + b'}' * depth
    with pytest.raises(bench.JournalError):
        bench.read_journal(nested + b'\n')


@pytest.mark.parametrize('artifact', ('controls', 'dev'))
def test_deeply_nested_evidence_artifacts_are_rejected(tmp_path, artifact):
    path = tmp_path / f'{artifact}.json'
    path.write_bytes(b'[' * 200_000 + b']' * 200_000 + b'\n')
    with pytest.raises(bench.JournalError, match='evidence'):
        bench._read_artifact(str(path))


def test_deeply_nested_lock_and_payload_are_journal_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w51.lock')
    monkeypatch.setattr(bench, 'OUTPUT', tmp_path / 'held_out.json')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    bench.LOCK.write_bytes(b'[' * 150_000 + b']' * 150_000)
    with pytest.raises(bench.JournalError, match='execution lock'):
        bench.recover_freeze()
    bench.OUTPUT.write_bytes(b'{"a":' * 150_000 + b'1' + b'}' * 150_000)
    bench.OUTPUT.chmod(0o600)
    with pytest.raises(bench.JournalError, match='payload'):
        bench._loads(bench.OUTPUT.read_bytes(), 'cannot read the held-out payload')


@pytest.mark.parametrize('value', (10 ** 308, 10 ** 309, 10 ** 400, -10 ** 400, 2 ** 5000))
def test_overflowing_integers_are_not_numeric(value):
    # 10**308 is a finite float, so _numeric admits it, but no registered field can be that large.
    assert not bench._bounded(value, -1, bench.MAX_SECONDS)
    assert bench._numeric(value) == (abs(value) == 10 ** 308)


@pytest.mark.parametrize('huge', (10 ** 308, 10 ** 400))
@pytest.mark.parametrize('path', (
    ('prose', 'nll_nats'), ('stream', 'seconds'), ('last_loss',), ('train_seconds',), ('wall_seconds',),
    ('baselines', 'unigram_nll_nats'), ('baselines', 'bigram_nll_nats'), ('baselines', 'ubits'),
))
def test_overflow_integers_in_any_numeric_journal_field_are_validation_errors(huge, path):
    row = _mock_row(ARMS[1], 9961001)
    target = row
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = huge
    with pytest.raises(ValidationError):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    # The same value survives canonical JSON, so the rejection comes from validation, not from the parser.
    assert bench.read_journal(bench._json(row))[0][path[0]] is not None


BYTES = 3374


def _mock_row(arm, seed):
    model = TokenModel(arm)
    attn, recurrent = bench._state_budget(arm)
    capacity = slots_of(arm)
    return {
        'status': 'complete', 'mode': 'held_out', 'freeze': FREEZE, 'arm': arm, 'seed': seed,
        'params': parameter_count(model), 'backbone_params': parameter_count(model, backbone_only=True),
        'bank': {'capacity': capacity, 'used': capacity}, 'reader': {'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
        'counts': _mock_counts(80), 'untrained': _mock_counts(32), 'prose': {'bytes': BYTES, 'nll_nats': 2.0 * BYTES},
        'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn, 'recurrent_peak_bytes': recurrent},
        'train_seconds': 50.0, 'wall_seconds': 60.0, 'last_loss': 1.0,
        'baselines': {'bytes': BYTES, 'unigram_nll_nats': 5.0 * BYTES, 'bigram_nll_nats': 4.0 * BYTES,
                      'ubits': 5.0 * BYTES / math.log(2)},
    }


def test_a_well_formed_mock_row_validates():
    for arm in ARMS:
        row = _mock_row(arm, 9961001)
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('arm', ARMS)
def test_parameter_counts_must_match_the_registered_architecture(arm):
    row = _mock_row(arm, 9961001)
    other = ARMS[(ARMS.index(arm) + 1) % len(ARMS)]
    for params, backbone in (bench.registered_counts()[other], (row['params'] + 1, row['backbone_params'] + 1),
                             (row['params'], row['backbone_params'] + 1)):
        forged = deepcopy(row)
        forged['params'], forged['backbone_params'] = params, backbone
        with pytest.raises(ValidationError, match='invalid journal parameter counts'):
            bench._validate_row(forged, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    assert bench.registered_counts()[arm] == (row['params'], row['backbone_params'])


@pytest.mark.parametrize('field, value', [
    ('correct', -1), ('correct', 129), ('correct', True), ('correct', 3.0), ('total', 127), ('total', 0),
    ('total', 10 ** 400), ('rate', 10 ** 400), ('rate', float('nan')), ('rate', 0.5), ('rate', True),
])
def test_recall_counts_have_strict_bounds_and_types(field, value):
    record = bench._count(40, 128)
    record[field] = value
    assert not bench._valid_rate(record, 128)
    assert bench._valid_rate(bench._count(40, 128), 128)


def test_recall_count_records_reject_extra_or_missing_fields():
    record = bench._count(40, 128)
    assert not bench._valid_rate({**record, 'extra': 1}, 128)
    assert not bench._valid_rate({key: value for key, value in record.items() if key != 'rate'}, 128)
    assert not bench._valid_rate([40, 128], 128)


@pytest.mark.parametrize('mutation, message', [
    (lambda c: c.pop('128'), 'recall counts'),
    (lambda c: c.update(extra=bench._count(1, 2)), 'recall counts'),
    (lambda c: c.update(overwrite_latest=bench._count(10, 513)), 'recall counts'),
    (lambda c: c.update(overwrite_stale=bench._count(250, 256), overwrite_latest=bench._count(10, 256)), 'inconsistent overwrite'),
    (lambda c: c.update(overwrite_pair=bench._count(0, 256), overwrite_latest=bench._count(100, 256)), 'inconsistent overwrite'),
])
def test_overwrite_and_lag_count_bounds(mutation, message):
    counts = _mock_counts(40)
    mutation(counts)
    with pytest.raises(ValidationError, match=message):
        bench._validate_counts(counts, 128)


@pytest.mark.parametrize('field, value', [
    ('tokens', 255), ('tokens', 257), ('attention_peak_bytes', -1), ('recurrent_peak_bytes', 10 ** 400),
    ('seconds', 0), ('seconds', -1.0), ('seconds', 1e9), ('seconds', float('inf')),
])
def test_stream_fields_have_strict_bounds(field, value):
    row = _mock_row(ARMS[1], 9961001)
    row['stream'][field] = value
    with pytest.raises(ValidationError, match='streaming|state byte|loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field, value', [('capacity', 0), ('capacity', 16), ('used', 0), ('used', 7), ('used', True)])
def test_bank_slot_counts_must_equal_the_arm_capacity(field, value):
    row = _mock_row(ARMS[2], 9961001)
    row['bank'][field] = value
    with pytest.raises(ValidationError, match='bank slot counts'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field, value, message', [
    ('status', 'partial', 'status, mode or freeze'), ('mode', 'dev', 'status, mode or freeze'),
    ('freeze', 'b' * 40, 'status, mode or freeze'), ('arm', 'other', 'seed or arm'), ('seed', 1.5, 'seed or arm'),
    ('seed', True, 'seed or arm'), ('reader', {'kind': 'none', 'head': 'untied'}, 'reader kind'),
])
def test_row_identity_fields_are_strict(field, value, message):
    row = _mock_row(ARMS[2], 9961001)
    row[field] = value
    with pytest.raises(ValidationError, match=message):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


def test_row_schema_rejects_extra_and_missing_keys():
    row = _mock_row(ARMS[0], 9961001)
    with pytest.raises(ValidationError, match='row schema'):
        bench._validate_row({**row, 'extra': 1}, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    row.pop('last_loss')
    with pytest.raises(ValidationError, match='row schema'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


def test_wall_time_must_cover_training_and_streaming():
    row = _mock_row(ARMS[0], 9961001)
    row['wall_seconds'] = 40.0
    with pytest.raises(ValidationError, match='loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w51.lock')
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


def test_unreadable_journal_raises_journal_error(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'missing.jsonl')
    with pytest.raises(bench.JournalError, match='cannot read the held-out journal'):
        bench._read_journal_file()


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf'), 20])
def test_prose_baseline_rejects_invalid_unigram_bit_total(bad):
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline({'bytes': 7, 'unigram_nll_nats': 12, 'bigram_nll_nats': 11, 'ubits': bad})


# Calibrated training choices ---------------------------------------------------------------

@pytest.mark.parametrize('arm', (PURE_UNTIED, SOFT_S16))
def test_untied_head_starts_as_an_embedding_copy_and_trains_separately(arm):
    mx.random.seed(33)
    model = TokenModel(arm)
    assert mx.max(mx.abs(model.head.weight - model.embedding.weight)).item() == 0.0
    assert model.head.weight.shape == (VOCAB, DIM) and model.head.bias.shape == (VOCAB,)
    hidden = mx.random.normal((3, DIM))
    gradients = nn.value_and_grad(model, lambda m: mx.sum(m.decode(hidden)))(model)[1]
    assert mx.max(mx.abs(gradients['head']['weight'])).item() > 0
    assert mx.max(mx.abs(gradients['embedding']['weight'])).item() == 0.0
    model.head.weight = model.head.weight + 1.0
    assert mx.max(mx.abs(model.head.weight - model.embedding.weight)).item() == pytest.approx(1.0)


def test_registered_training_weights():
    assert model_module.QUERY_WEIGHT == 3.0 and model_module.PROSE_WEIGHT == 2.5
    assert model_module.PROSE_SMOOTHING == 0.1 and bench.SETTINGS.updates == 900
    assert bench.SETTINGS.learning_rate == 0.005 and bench.SETTINGS.recall_batch == 8
    assert bench.SETTINGS.prose_batch == 12 and bench.SETTINGS.per_lag == 128


def test_existing_root_is_never_repaired_by_create(tmp_path):
    root = tmp_path / 'held'
    root.mkdir(mode=0o770)
    root.chmod(0o770)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(root, create=True)
    assert bench.stat.S_IMODE(root.stat().st_mode) == 0o770
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValidationError, match='non-symlink'):
        bench.ensure_root(alias, create=True)


# Added Wave 51 validators ------------------------------------------------------------------

def _counts_with(latest, per_lag_hits):
    counts = {str(lag): bench._count(hits, 128) for lag, hits in zip(bench.LAGS, per_lag_hits, strict=True)}
    counts.update({'overwrite_latest': bench._count(latest, 256), 'overwrite_stale': bench._count(0, 256),
                   'overwrite_pair': bench._count(latest, 256)})
    return counts


@pytest.mark.parametrize('latest, hits, valid', [
    (128, (64, 64, 64, 64), True),     # every hit on a revised probe, 64 per lag
    (0, (64, 64, 64, 64), True),       # every hit on an unrevised probe
    (40, (10, 10, 10, 10), True), (41, (10, 10, 10, 10), False),
    (256, (128, 128, 128, 128), True), (255, (128, 128, 128, 128), False),
    (0, (128, 128, 128, 128), False),  # 64 hits per lag must be revised: at least 256 revised hits in total
    (256, (64, 64, 64, 0), False),     # more revised hits than total hits
])
def test_revised_probe_hits_obey_the_per_lag_polytope(latest, hits, valid):
    counts = _counts_with(latest, hits)
    if valid:
        bench._validate_counts(counts, 128)
    else:
        with pytest.raises(ValidationError, match='inconsistent|revised-probe'):
            bench._validate_counts(counts, 128)


@pytest.mark.parametrize('value', (5e-324, 1e-310, sys.float_info.min / 2, 0.0, -1.0, 1e9, float('inf'), 10 ** 400, True))
def test_timing_rejects_subnormal_zero_negative_and_overflowing_values(value):
    assert not bench._timing(value)
    row = _mock_row(ARMS[1], 9961001)
    row['stream']['seconds'] = value
    with pytest.raises(ValidationError, match='streaming|loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field', ('train_seconds', 'wall_seconds'))
def test_row_timings_reject_subnormal_values(field):
    row = _mock_row(ARMS[1], 9961001)
    row[field] = 5e-324
    with pytest.raises(ValidationError, match='loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    assert bench._timing(sys.float_info.min) and bench._timing(1.0)


def _metadata(baseline_bytes=BYTES):
    docs = lambda paths: {path: {'records': 5, 'bytes': 100, 'sha256': 'c' * 64} for path in paths}  # noqa: E731
    records = 10
    return {
        'training_prose_sha256': 'd' * 64, 'scoring_prose_sha256': 'e' * 64, 'scoring_prose_records': records,
        'overlapping_scoring_records_excluded': 1, 'wall_seconds': 12.5,
        'training_documents': docs(bench.PROSE_SOURCES['train']), 'scoring_documents': docs(bench.PROSE_SOURCES['held_out']),
        'bpe': {'vocab': VOCAB, 'merges': MERGES, 'merges_sha256': 'f' * 64,
                'fit_documents': sorted(bench.PROSE_SOURCES['train']), 'scoring_tokens': 100, 'scoring_bytes': 2 * 100 + records},
    }, {'bytes': 2 * 100 + records}


def test_well_formed_run_metadata_validates():
    metadata, baseline = _metadata()
    bench._validate_metadata(metadata, baseline)


@pytest.mark.parametrize('mutate', [
    lambda m: m.update(training_prose_sha256='D' * 64), lambda m: m.update(scoring_prose_sha256='e' * 63),
    lambda m: m.update(scoring_prose_records=11), lambda m: m.update(scoring_prose_records=True),
    lambda m: m.update(overlapping_scoring_records_excluded=-1), lambda m: m.update(wall_seconds=5e-324),
    lambda m: m['training_documents'].pop(bench.PROSE_SOURCES['train'][0]),
    lambda m: m['scoring_documents'].update({'docs/extra.md': {'records': 1, 'bytes': 1, 'sha256': 'a' * 64}}),
    lambda m: m['scoring_documents'][bench.PROSE_SOURCES['held_out'][0]].update(sha256='G' * 64),
    lambda m: m['scoring_documents'][bench.PROSE_SOURCES['held_out'][0]].update(bytes=10 ** 400),
    lambda m: m['scoring_documents'][bench.PROSE_SOURCES['held_out'][0]].update(records=0),
    lambda m: m['scoring_documents'][bench.PROSE_SOURCES['held_out'][0]].update(extra=1),
    lambda m: m['bpe'].update(vocab=1024), lambda m: m['bpe'].update(vocab=1025.0), lambda m: m['bpe'].update(merges=767),
    lambda m: m['bpe'].update(merges_sha256='f' * 65), lambda m: m['bpe'].update(fit_documents=['docs/other.md']),
    lambda m: m['bpe'].update(scoring_tokens=0), lambda m: m['bpe'].update(scoring_tokens=10 ** 6),
    lambda m: m['bpe'].update(scoring_bytes=3), lambda m: m['bpe'].update(extra=1), lambda m: m.__setitem__('bpe', []),
])
def test_run_metadata_rejects_each_corpus_manifest_and_bpe_defect(mutate):
    metadata, baseline = _metadata()
    mutate(metadata)
    with pytest.raises(ValidationError):
        bench._validate_metadata(metadata, baseline)


def test_summary_reports_collapse_counts_and_sample_sd():
    rows = []
    for index, seed in enumerate(bench.HELDOUT_SEEDS):
        for arm in ARMS:
            row = _mock_row(arm, seed)
            row['counts'] = _mock_counts(96 if index % 2 else 30)
            rows.append(row)
    summary = bench.summarize(rows, bench.HELDOUT_SEEDS, bench.SETTINGS, held_out=True, expected_bytes=BYTES, freeze=FREEZE)
    for arm in ARMS:
        assert summary['arms'][arm]['collapses'] == 4
        values = [96 / 128] * 4 + [30 / 128] * 4
        mean = sum(values) / 8
        assert summary['arms'][arm]['beyond_window_sd'] == pytest.approx(
            math.sqrt(sum((value - mean) ** 2 for value in values) / 7))
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w51_bpe_reshead_allcolon_s16.py'))
    rebuilt = launcher['independent_summary'](sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm']))))
    assert bench._json(rebuilt) == bench._json(summary)
    decided = launcher['decisions'](rebuilt, rows[0]['baselines'])
    assert set(decided) == {'q1_barrier_break', 'q1_checks', 'q1_pass', 'q2_prose_upper90_vs_full',
                            'q2_noninferior_prose', 'q2_collapse_rate', 'q2_improves_recall', 'q2_checks',
                            'q2_pass', 'barrier_arms'}
    assert decided['q2_collapse_rate'] == 0.5 and decided['q1_barrier_break'] is False
    assert decided['q2_pass'] is False


def test_private_artifact_directory_and_exclusive_lock(tmp_path):
    root = tmp_path / 'held'
    bench.ensure_root(root, create=True)
    assert bench.stat.S_IMODE(root.stat().st_mode) == 0o700
    lock = root / 'held_out_w51.lock'
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


# Audit evidence, pinned corpus and the exception contract --------------------------------

def _pinned_metadata():
    manifest = lambda pinned: {path: {'records': count, 'bytes': size, 'sha256': digest}  # noqa: E731
                               for path, (count, size, digest) in pinned.items()}
    return {
        'training_prose_sha256': bench.PINNED_TRAINING_SHA256, 'scoring_prose_sha256': bench.PINNED_SCORING_SHA256,
        'scoring_prose_records': 11, 'overlapping_scoring_records_excluded': 1, 'wall_seconds': 2314.56,
        'training_documents': manifest(bench.PINNED_TRAINING_DOCUMENTS),
        'scoring_documents': manifest(bench.PINNED_SCORING_DOCUMENTS),
        'bpe': {'vocab': VOCAB, 'merges': MERGES, 'merges_sha256': bench.PINNED_MERGES_SHA256,
                'fit_documents': sorted(bench.PROSE_SOURCES['train']), 'scoring_tokens': 1463, 'scoring_bytes': 3374},
    }, dict(bench.PINNED_BASELINES)


def test_pinned_corpus_matches_the_registered_numbers():
    metadata, baseline = _pinned_metadata()
    bench._validate_metadata(metadata, baseline)
    bench._verify_pinned_corpus(metadata, baseline)
    assert bench.PINNED_SCORING_BYTES == 3374 and bench.PINNED_SCORING_TARGETS == 1463
    assert bench.PINNED_SEQUENCE_TOKENS == 1463 + 11 == 1474


@pytest.mark.parametrize('mutate', [
    lambda m, b: m.update(scoring_prose_sha256='0' * 64),
    lambda m, b: m.update(training_prose_sha256='0' * 64),
    lambda m, b: m['scoring_documents'][bench.PROSE_SOURCES['held_out'][0]].update(sha256='0' * 64),
    lambda m, b: m['training_documents'][bench.PROSE_SOURCES['train'][0]].update(records=3),
    lambda m, b: m.update(overlapping_scoring_records_excluded=0),
    lambda m, b: m['bpe'].update(scoring_tokens=1462),
    lambda m, b: m['bpe'].update(merges_sha256='0' * 64),
    lambda m, b: b.update(unigram_nll_nats=b['unigram_nll_nats'] + 1.0),
    lambda m, b: m.update(wall_seconds=2400.5),
    lambda m, b: m.update(wall_seconds=0.0),
])
def test_pinned_corpus_rejects_every_deviation(mutate):
    metadata, baseline = _pinned_metadata()
    mutate(metadata, baseline)
    with pytest.raises(bench.JournalError):
        bench._verify_pinned_corpus(metadata, baseline)


def test_wall_cap_is_inclusive_at_the_registered_limit():
    metadata, baseline = _pinned_metadata()
    metadata['wall_seconds'] = bench.HELDOUT_SECONDS
    bench._verify_pinned_corpus(metadata, baseline)


def test_real_bpe_refit_has_the_registered_vocabulary_and_digest():
    tokenizer = real_tokenizer()
    assert len(tokenizer.merges) == 768 and len(tokenizer.pieces) == 1025
    assert tokenizer.sha256() == bench.PINNED_MERGES_SHA256


def _freeze_answers(freeze=FREEZE, controls='c' * 64, dev='d' * 64):
    prereg = f'Controls LF SHA-256 `{controls}`\nDev LF SHA-256 `{dev}`'
    return {
        'cat-file': '', 'rev-list': f'{freeze} {bench.BASE}',
        'diff': '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES),
        'show': prereg, 'merge-base': '',
    }, prereg


@pytest.mark.parametrize('defect, message', [
    (None, None), ('missing', 'cannot be verified'), ('parent', 'direct child'), ('extra', 'five registered'),
    ('not_ancestor', 'cannot be verified'), ('prereg_changed', 'differs from the freeze'),
    ('controls', 'lock evidence digests'), ('format', 'full SHA'),
])
def test_verify_freeze_commit_reads_git(monkeypatch, defect, message):
    answers, prereg = _freeze_answers()
    if defect == 'parent':
        answers['rev-list'] = f'{FREEZE} {"b" * 40}'
    if defect == 'extra':
        answers['diff'] += '\nM\tREADME.md'

    def fake_git(command, *args):
        if defect in ('missing', 'not_ancestor') and command == ('cat-file' if defect == 'missing' else 'merge-base'):
            raise ValidationError(f'git {command} failed: bad object')
        if command == 'show' and defect == 'prereg_changed' and args[0].startswith('HEAD:'):
            return prereg + ' edited'
        return answers[command]

    monkeypatch.setattr(bench, '_git', fake_git)
    controls = 'e' * 64 if defect == 'controls' else 'c' * 64
    freeze = 'a' if defect == 'format' else FREEZE
    if message is None:
        bench.verify_freeze_commit(freeze, controls, 'd' * 64)
    else:
        with pytest.raises(bench.JournalError, match=message):
            bench.verify_freeze_commit(freeze, controls, 'd' * 64)


def test_real_freeze_commit_verifies_in_git_when_present():
    freeze = 'df4d45b1cd9f2f9af64191e60e3fed079302fa99'
    if (bench.subprocess.run(['git', 'cat-file', '-e', f'{freeze}^{{commit}}'], cwd=bench.REPO,
                             capture_output=True).returncode
            or bench.subprocess.run(['git', 'merge-base', '--is-ancestor', freeze, 'HEAD'], cwd=bench.REPO,
                                    capture_output=True).returncode):
        pytest.skip('freeze commit is not in this branch history')
    prereg = bench._git('show', f'{freeze}:{bench.PREREG}')
    bench.verify_freeze_commit(freeze, '17bffdce8aa2b881e30052ee2e7b2ed07a4d1c9f1fd0aa10687515ce8f474ade',
                               prereg.split('Dev LF SHA-256 `')[1].split('`')[0])


def _mock_journal(tmp_path, monkeypatch):
    """A lock and a journal whose only defect is whatever the caller then mutates."""
    root = tmp_path / 'held'
    for name, path in {'ROOT': root, 'LOCK': root / 'held_out_w51.lock', 'OUTPUT': root / 'held_out.json',
                       'JOURNAL': root / 'held_out.rows.jsonl'}.items():
        monkeypatch.setattr(bench, name, path)
    bench.ensure_root(root, create=True)
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    rows = [{**_mock_row(arm, seed)} for seed in bench.HELDOUT_SEEDS for arm in ARMS]
    metadata, _ = _metadata()
    metadata.update(baselines=rows[0]['baselines'], mode='held_out', freeze=FREEZE, workers=bench.HELDOUT_WORKERS,
                    seeds=list(bench.HELDOUT_SEEDS), settings=json.loads(bench._json(bench.asdict(bench.SETTINGS))),
                    controls_sha256='a' * 64, dev_sha256='b' * 64)
    size = rows[0]['baselines']['bytes']
    records = metadata['scoring_prose_records'] = 2 * 5
    metadata['scoring_documents'] = {path: {'records': 5, 'bytes': (size - records) // 2, 'sha256': 'c' * 64}
                                     for path in bench.PROSE_SOURCES['held_out']}
    metadata['bpe']['scoring_bytes'] = size
    return rows, metadata


def _write_journal(rows, metadata):
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*rows, {'run_metadata': metadata}]))
    bench.JOURNAL.chmod(0o600)


@pytest.mark.parametrize('mutate', [
    lambda m, rows: m.pop('bpe'),
    lambda m, rows: m.__setitem__('bpe', {}),
    lambda m, rows: m['bpe'].pop('merges_sha256'),
    lambda m, rows: m.__setitem__('bpe', []),
    lambda m, rows: m.update(freeze='b' * 40),
    lambda m, rows: [row.update(freeze='b' * 40) for row in rows],
    lambda m, rows: m.__setitem__('baselines', {}),
    lambda m, rows: rows[0]['baselines'].update(bytes=10 ** 400),
    lambda m, rows: [row['baselines'].update(bytes=10 ** 400) for row in rows],
    lambda m, rows: rows[0]['prose'].update(bytes=10 ** 400),
    lambda m, rows: rows[0]['stream'].update(seconds=2.3e-308),
])
def test_evidence_audit_raises_journal_error_for_every_defect(monkeypatch, tmp_path, mutate):
    rows, metadata = _mock_journal(tmp_path, monkeypatch)
    mutate(metadata, rows)
    _write_journal(rows, metadata)
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True, verify_published=False)


def test_evidence_audit_rejects_a_nonexistent_freeze_in_git(monkeypatch, tmp_path):
    rows, metadata = _mock_journal(tmp_path, monkeypatch)
    _write_journal(rows, metadata)
    # Bounded by the real repository: 'a' * 40 is not a commit, so Git itself refuses it.
    with pytest.raises(bench.JournalError, match='cannot be verified'):
        bench.audit_journal(evidence=True, verify_published=False)


def test_non_evidence_audit_keeps_its_validation_error_contract(monkeypatch, tmp_path):
    rows, metadata = _mock_journal(tmp_path, monkeypatch)
    rows[0]['freeze'] = 'b' * 40
    _write_journal(rows, metadata)
    with pytest.raises(ValidationError, match='freeze') as caught:
        bench.audit_journal()
    assert not isinstance(caught.value, bench.JournalError)


@pytest.mark.parametrize('path', (('bytes',), ('unigram_nll_nats',)))
def test_baseline_arithmetic_is_range_checked_before_it_overflows(path):
    baseline = {'bytes': 10 ** 400, 'unigram_nll_nats': 5.0, 'bigram_nll_nats': 4.0, 'ubits': 5.0 / math.log(2)}
    if path[0] != 'bytes':
        baseline = {**baseline, 'bytes': BYTES, path[0]: 1e6}
    with pytest.raises(ValidationError, match='baselines'):
        bench._validate_baseline(baseline)


@pytest.mark.parametrize('expected', (10 ** 400, 10 ** 6 + 1, 0, True))
def test_expected_bytes_are_range_checked_before_arithmetic(expected):
    row = _mock_row(ARMS[1], 9961001)
    with pytest.raises(ValidationError, match='expected prose byte count'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=expected)
    with pytest.raises(ValidationError, match='expected prose byte count'):
        bench.summarize([row], bench.HELDOUT_SEEDS, bench.SETTINGS, held_out=True, expected_bytes=expected, freeze=FREEZE)


def test_stream_durations_must_give_finite_throughput():
    row = _mock_row(ARMS[1], 9961001)
    row['stream']['seconds'] = 2.3e-308
    row['wall_seconds'] = 60.0
    with pytest.raises(ValidationError, match='streaming'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    rows = [_mock_row(arm, seed) for seed in bench.HELDOUT_SEEDS for arm in ARMS]
    summary = bench.summarize(rows, bench.HELDOUT_SEEDS, bench.SETTINGS, held_out=True, expected_bytes=BYTES, freeze=FREEZE)
    assert all(math.isfinite(arm['stream_tok_s']) for arm in summary['arms'].values())


# Registered decision rules ----------------------------------------------------------------

LAUNCHER = str(bench.REPO / 'scripts/run_w51_bpe_reshead_allcolon_s16.py')
SYNTHETIC_BASELINES = {'bytes': 1000, 'unigram_nll_nats': 6000 * math.log(2), 'bigram_nll_nats': 5000 * math.log(2),
                       'ubits': 6000.0}


def _decision_summary(overrides=None):
    """A synthetic summary in which every registered Q1 and Q2 criterion passes."""
    arms = {arm: {'beyond_window': 0.3, 'overwrite_stale': 0.25, 'prose_bpb': 5.0, 'collapses': 0} for arm in ARMS}
    arms[SOFT_S16].update(beyond_window=0.8, overwrite_stale=0.05, prose_bpb=4.0)
    arms[SOFT_S8].update(beyond_window=0.6, overwrite_stale=0.10)
    arms[SOFT_RESHEAD].update(beyond_window=0.8, collapses=1)
    entries = []
    for left, right in bench.CONTRASTS:
        entries.append({'arm': left, 'baseline': right, 'metric': 'beyond_window', 'mean_diff': 0.1, 'p_holm': 0.01,
                        'df': 7, 'se_diff': 0.01})
        entries.append({'arm': left, 'baseline': right, 'metric': 'prose_bpb', 'mean_diff': -0.1, 'p_holm': 0.5,
                        'df': 7, 'se_diff': 0.01})
    summary = {'arms': arms, 'families': {'recall': entries, 'prose': []}}
    for key, value in (overrides or {}).items():
        if len(key) == 2:
            arms[key[0]][key[1]] = value
        else:
            for entry in entries:
                if (entry["arm"], entry["baseline"], entry["metric"]) == key:
                    entry.update(value)
                    entry.update(value)
    return summary


def _decide(summary, baselines=SYNTHETIC_BASELINES):
    return runpy.run_path(LAUNCHER)['decisions'](summary, baselines)


def test_synthetic_summary_passes_every_registered_criterion():
    decided = _decide(_decision_summary())
    assert decided['q1_pass'] is True and decided['q2_pass'] is True and decided['q1_barrier_break'] is True
    assert all(decided['q1_checks'].values()) and all(decided['q2_checks'].values())


@pytest.mark.parametrize('overrides, failed', [
    ({(SOFT_S16, 'beyond_window'): 0.59}, 'recall_at_least_60'),
    ({(SOFT_S16, HARD_S8, 'beyond_window'): {'p_holm': 0.05}}, 'beats_hard_s8_holm'),
    ({(SOFT_S16, SOFT_S8, 'beyond_window'): {'mean_diff': -0.1}}, 'beats_soft_s8_holm'),
    ({(SOFT_S16, 'overwrite_stale'): 0.25}, 'stale4_below_hard_s8'),
    ({(SOFT_S16, 'overwrite_stale'): 0.10}, 'stale4_below_soft_s8'),
    ({(SOFT_S16, 'prose_bpb'): 5.6}, 'prose_unigram_gain_at_least_0_50'),
    ({(SOFT_S16, 'prose_bpb'): 5.9}, 'prose_unigram_gain_at_least_0_50'),
])
def test_q1_fails_when_any_single_registered_criterion_fails(overrides, failed):
    decided = _decide(_decision_summary(overrides))
    assert decided['q1_checks'][failed] is False
    assert decided['q1_pass'] is False and decided['q1_barrier_break'] is False
    assert [name for name, ok in decided['q1_checks'].items() if not ok][0] == failed


def test_q1_prose_must_strictly_beat_the_bigram():
    tight = {**SYNTHETIC_BASELINES, 'bigram_nll_nats': 4.0 * 1000 * math.log(2)}
    decided = _decide(_decision_summary(), tight)
    assert decided['q1_checks']['prose_beats_bigram'] is False and decided['q1_pass'] is False
    assert _decide(_decision_summary(), None)['q1_pass'] is False


@pytest.mark.parametrize('overrides, failed', [
    ({(SOFT_RESHEAD, SOFT_S16, 'beyond_window'): {'mean_diff': -0.0501}}, 'recall_preserved_vs_s16_untied'),
    ({(SOFT_RESHEAD, SOFT_FULL, 'beyond_window'): {'mean_diff': -0.0501}}, 'recall_preserved_vs_tied_full'),
    ({(SOFT_RESHEAD, SOFT_FULL, 'prose_bpb'): {'mean_diff': 0.2}}, 'prose_noninferior_vs_tied_full'),
    ({(SOFT_RESHEAD, 'collapses'): 4}, 'seed_stability'),
])
def test_q2_fails_when_any_single_registered_criterion_fails(overrides, failed):
    decided = _decide(_decision_summary(overrides))
    assert decided['q2_checks'][failed] is False and decided['q2_pass'] is False


def test_q2_preservation_margin_is_inclusive_and_collapses_are_capped_at_three_of_eight():
    summary = _decision_summary({(SOFT_RESHEAD, SOFT_S16, 'beyond_window'): {'mean_diff': -0.05},
                                   (SOFT_RESHEAD, 'collapses'): 3})
    assert _decide(summary)['q2_pass'] is True


def test_the_real_w51_summary_still_fails_q1_and_passes_q2():
    try:
        published = json.loads(bench.OUTPUT.read_bytes())
    except (OSError, ValueError):
        pytest.skip('the locked held-out payload is not readable here')
    decided = _decide(published['summary'], published['baselines'])
    assert decided['q1_pass'] is False and decided['q2_pass'] is True
    assert decided['q1_checks']['recall_at_least_60'] is True and decided['q1_checks']['beats_hard_s8_holm'] is False
    assert decided['q1_checks']['beats_soft_s8_holm'] is False and decided['q1_checks']['stale4_below_soft_s8'] is False
    assert decided['barrier_arms'] == [SOFT_S8, SOFT_S16, SOFT_FULL, SOFT_RESHEAD]


def test_phase_probe_recovers_every_answer_from_the_positional_grid():
    """W51 inherits Wave 48's positional grid, so the colon phase plus at most two bindings reveals the answer."""
    assert set(bench.KEYS).isdisjoint(bench.VALUES)
    for lag in bench.LAGS:
        for index in range(1000):
            rng = random.Random(1000 * lag + index)
            answer = rng.randrange(4)
            tokens, *_ = bench.episode(rng, lag, answer, bool(index % 2))
            queried = tokens[bench.QUERY]
            colon = next(position for position, token in enumerate(tokens) if token == bench.BINDING_MARKER
                         and tokens[position - 1] in bench.KEYS and tokens[position + 1] in bench.VALUES)
            anchors = sorted((anchor for anchor in (bench.QUERY - other for other in bench.LAGS)
                              if (anchor - 1) % bench.SUPPORT_STRIDE == colon % bench.SUPPORT_STRIDE), reverse=True)
            assert len(anchors) <= 2
            guess = next(tokens[anchor] for anchor in anchors if tokens[anchor - 2] == queried)
            assert guess == bench.VALUES[answer]


# Missing artifacts and published-digest authentication ------------------------------------

def test_evidence_audit_of_a_missing_root_raises_journal_error(monkeypatch, tmp_path):
    root = tmp_path / 'absent'
    for name, path in {'ROOT': root, 'LOCK': root / 'held_out_w51.lock', 'OUTPUT': root / 'held_out.json',
                       'JOURNAL': root / 'held_out.rows.jsonl'}.items():
        monkeypatch.setattr(bench, name, path)
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True)
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True, verify_published=False)
    with pytest.raises(bench.JournalError):
        bench.recover_freeze()


def test_evidence_audit_of_a_missing_lock_raises_journal_error(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w51.lock')
    monkeypatch.setattr(bench, 'OUTPUT', tmp_path / 'held_out.json')
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'held_out.rows.jsonl')
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True)


def test_published_digests_are_the_ones_in_the_committed_report():
    report = (bench.REPO / bench.REPORT).read_text(encoding='utf-8')
    assert bench.PINNED_JOURNAL_SHA256 == '2081121681dbd3554db18516d1840a53426aaf7e1e38d4382c61153835ac239c'
    assert bench.PINNED_PAYLOAD_SHA256 == 'ab5fe47fd8810e9b3648c6a2b92d1b5a7e4bee3e901f8355000b5fa3771341c7'
    assert f'`{bench.PINNED_JOURNAL_SHA256}`' in report and f'`{bench.PINNED_PAYLOAD_SHA256}`' in report


def test_published_digest_check_needs_both_bytes_and_the_report(monkeypatch):
    raw, payload = b'journal\n', b'payload\n'
    journal_digest, payload_digest = hashlib.sha256(raw).hexdigest(), hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(bench, 'PINNED_JOURNAL_SHA256', journal_digest)
    monkeypatch.setattr(bench, 'PINNED_PAYLOAD_SHA256', payload_digest)
    monkeypatch.setattr(bench, '_git', lambda *args: f'`{journal_digest}` and `{payload_digest}`')
    bench._verify_published_digests(raw, payload)
    with pytest.raises(bench.JournalError, match='journal SHA-256'):
        bench._verify_published_digests(raw + b'x', payload)
    with pytest.raises(bench.JournalError, match='payload SHA-256'):
        bench._verify_published_digests(raw, payload + b'x')
    monkeypatch.setattr(bench, '_git', lambda *args: f'`{journal_digest}` only')
    with pytest.raises(bench.JournalError, match='missing from the committed report'):
        bench._verify_published_digests(raw, payload)

    def unreadable(*args):
        raise ValidationError('git show failed')

    monkeypatch.setattr(bench, '_git', unreadable)
    with pytest.raises(bench.JournalError, match='committed report cannot be read'):
        bench._verify_published_digests(raw, payload)


def _stub_evidence_checks(monkeypatch, metadata):
    """Skip Git and corpus checks and make the synthetic metadata's BPE digest match a stubbed training refit."""
    monkeypatch.setattr(bench, 'verify_freeze_commit', lambda *args: None)
    monkeypatch.setattr(bench, '_verify_pinned_corpus', lambda *args: None)
    monkeypatch.setattr(bench, '_read_prose', lambda split, **kwargs: {'doc.md': ('Alpha.',)})
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: fake_merges())
    metadata['bpe']['merges_sha256'] = bench.Tokenizer(fake_merges()).sha256()


def test_default_evidence_audit_rejects_a_self_consistent_synthetic_journal(monkeypatch, tmp_path):
    rows, metadata = _mock_journal(tmp_path, monkeypatch)
    _stub_evidence_checks(monkeypatch, metadata)
    # Mutate a journal row, then publish a fully self-consistent 48-row payload: matching journal digest and a
    # recomputed summary. Only the pinned digests can tell it from the real run.
    rows[0]['prose']['nll_nats'] += 100.0
    _write_journal(rows, metadata)
    raw = bench.JOURNAL.read_bytes()
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    assert len(ordered) == 48
    summary = bench.audit_journal()
    payload = bench._json(dict({**metadata}, rows=ordered, summary=summary, journal_sha256=hashlib.sha256(raw).hexdigest()))
    bench.OUTPUT.write_bytes(payload)
    bench.OUTPUT.chmod(0o600)
    with pytest.raises(bench.JournalError, match='journal SHA-256'):
        bench.audit_journal(evidence=True)
    monkeypatch.setattr(bench, 'PINNED_JOURNAL_SHA256', hashlib.sha256(raw).hexdigest())
    with pytest.raises(bench.JournalError, match='payload SHA-256'):
        bench.audit_journal(evidence=True)
    with pytest.raises(bench.JournalError, match='payload SHA-256'):
        bench.audit_journal(evidence=True, verify_published=True)
    # Without the published-digest check the same forgery is accepted and returned as one snapshot.
    accepted_rows, accepted = bench.audit_journal(evidence=True, verify_published=False)
    assert accepted_rows == ordered and len(accepted_rows) == 48
    assert bench._json(accepted) == payload
    assert accepted['journal_sha256'] == hashlib.sha256(raw).hexdigest()
    assert accepted['rows'][0]['prose']['nll_nats'] == ordered[0]['prose']['nll_nats']


def test_exact_payload_audit_never_reopens_the_journal_or_payload(monkeypatch, tmp_path, capsys):
    rows, metadata = _mock_journal(tmp_path, monkeypatch)
    _stub_evidence_checks(monkeypatch, metadata)
    _write_journal(rows, metadata)
    raw = bench.JOURNAL.read_bytes()
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    payload = bench._json(dict({**metadata}, rows=ordered, summary=bench.audit_journal(),
                               journal_sha256=hashlib.sha256(raw).hexdigest()))
    bench.OUTPUT.write_bytes(payload)
    bench.OUTPUT.chmod(0o600)
    snapshot = bench.audit_journal(evidence=True, verify_published=False)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w51_bpe_reshead_allcolon_s16.py'))
    audit = launcher['_audit_exact_payload']
    calls = []

    def swapping_audit(*, evidence=False):
        calls.append(evidence)
        # Replace the journal and payload on disk right after the authenticated snapshot is taken.
        bench.JOURNAL.unlink(missing_ok=True)
        bench.OUTPUT.write_bytes(b'{"swapped": true}\n')
        return snapshot

    class Forbidden:
        def read_bytes(self):
            raise AssertionError('the audit reopened a file from disk after audit_journal returned')

        read_text = open = read_bytes

    monkeypatch.setitem(audit.__globals__, 'audit_journal', swapping_audit)
    monkeypatch.setitem(audit.__globals__, 'JOURNAL', Forbidden())
    monkeypatch.setitem(audit.__globals__, 'OUTPUT', Forbidden())
    audit()
    assert calls == [True] and not bench.JOURNAL.exists()
    printed = capsys.readouterr().out
    assert f'Byte-for-byte reconstruction SHA-256 {hashlib.sha256(payload).hexdigest()}' in printed
    assert hashlib.sha256(b'{"swapped": true}\n').hexdigest() not in printed
    calls.clear()
    launcher['main'](['--mode', 'audit'])
    assert calls == [True]
