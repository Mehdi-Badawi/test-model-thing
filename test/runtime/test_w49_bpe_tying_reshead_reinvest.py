"""Protocol and model regression tests for Wave 49."""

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
import subprocess

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model import w49_bpe_tying_reshead_reinvest as model_module
from tmt.model.w49_bpe_tying_reshead_reinvest import (
    ARMS, BANK_ARMS, BLOCK_PLAN, DIM, KEY_DIM, MERGES, SLOTS, STOP, VOCAB,
    TokenModel, gates_from_counts, non_backbone_count, parameter_count, parameter_gates, training_loss,
)
from tmt.runtime import w49_bpe_tying_reshead_reinvest as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
PURE_UNTIED, SOFT_UNTIED, SOFT_FULL, SOFT_DECOUPLED, SOFT_RESHEAD, SOFT_STAB = ARMS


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
    # Depending on tmp_path makes pytest create the accessible 0700 parent before the umask applies. Under
    # 0177 or 0277 a parent created afterwards is 0600 or 0500 and an unprivileged mkdir inside it fails.
    assert bench.stat.S_IMODE(tmp_path.stat().st_mode) & 0o700 == 0o700
    previous = os.umask(request.param)
    yield request.param
    os.umask(previous)


# Model contracts --------------------------------------------------------------------------

# Registered parity gate: streaming and sequence logits differ by less than 1e-5 in float64, which removes
# rounding and so proves both paths compute the same function. Float32 is reported beside it and bounded
# loosely, because 0.995-retention recurrences amplify one-ulp differences across 177 steps.
PARITY = {(mx.float32, 0.0): 1e-5, (mx.float64, 0.0): 1e-5, (mx.float64, 0.5): 1e-5, (mx.float32, 0.5): 1e-3}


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
    assert mx.max(mx.abs(mx.stack(logits) - expected)).item() < PARITY[dtype, sigma]


def test_parity_report_covers_every_arm_dtype_and_noise_level():
    report = bench.parity_report(arms=(SOFT_RESHEAD,), length=24)
    assert set(report) == {SOFT_RESHEAD}
    assert set(report[SOFT_RESHEAD]) == {'float32_init', 'float32_noise', 'float64_init', 'float64_noise', 'future_influence'}
    assert report[SOFT_RESHEAD]['future_influence'] == 0.0
    assert report[SOFT_RESHEAD]['float64_noise'] < 1e-5 and report[SOFT_RESHEAD]['float64_init'] < 1e-5


def test_backbone_and_total_parameter_gates():
    models = list(map(TokenModel, ARMS))
    gates = parameter_gates(models)
    assert gates['matched_backbone_spread'] <= 0.02
    assert gates['untied_vs_stab_total_spread'] <= 0.02
    assert gates['untied_vs_pure_total_spread'] <= 0.02
    assert gates['decoupled_vs_reshead_total_spread'] <= 0.02
    assert gates['full_vs_reshead_backbone_spread'] == 0.0
    # Tying saves about 14k to 15k head parameters at V = 1025.
    assert 13_000 <= gates['head_params_saved_reshead'] <= gates['head_params_saved_full'] <= 16_000
    assert 13_000 <= gates['head_params_saved_decoupled'] <= gates['head_params_saved_full']
    backbones = [parameter_count(model, backbone_only=True) for model in models]
    totals = [parameter_count(model) for model in models]
    assert len({backbones[1], backbones[2], backbones[3], backbones[4]}) == 1 and backbones[5] > 5 * backbones[1]
    assert totals[2] < totals[3] <= totals[4] < totals[1]
    for arm, total, backbone in zip(ARMS, totals, backbones, strict=True):
        assert total - backbone == non_backbone_count(arm)


@pytest.mark.parametrize('totals, message', [
    ([100] * 4 + [103, 100], 'matched backbone'),
    ([100, 100, 100, 100, 100, 103], 'stabilised total'),
    ([103, 100, 100, 100, 100, 100], 'pure total'),
    ([100, 100, 100, 100, 103, 100], 'reshead total'),
])
def test_parameter_gates_reject_each_registered_budget_breach(totals, message):
    backbones = [100] * 6
    if message == 'matched backbone':
        backbones = totals
    with pytest.raises(ValidationError, match=message):
        gates_from_counts(totals, backbones)
    with pytest.raises(ValidationError, match='six parameter counts'):
        gates_from_counts([1, 2, 3], [1, 2, 3])
    with pytest.raises(ValidationError, match='positive'):
        gates_from_counts([0] + [100] * 5, [100] * 6)


def test_head_modes_tie_the_output_matrix_and_decouple_its_gradient(monkeypatch):
    names = {arm: dict(tree_flatten(TokenModel(arm).trainable_parameters())) for arm in ARMS}
    assert 'head.weight' in names[SOFT_UNTIED] and 'head.weight' in names[PURE_UNTIED]
    for arm in (SOFT_FULL, SOFT_DECOUPLED, SOFT_RESHEAD, SOFT_STAB):
        assert not any(name.startswith('head.') for name in names[arm])
    assert not {'bias', 'proj_a', 'proj_b', 'res_u', 'res_v', 'gain'} & set(names[SOFT_FULL])
    assert {'bias', 'proj_a', 'proj_b'} <= set(names[SOFT_DECOUPLED])
    for arm in (SOFT_RESHEAD, SOFT_STAB):
        assert {'bias', 'gain', 'res_u', 'res_v'} <= set(names[arm]) and not {'proj_a', 'proj_b'} & set(names[arm])
    head_names = {'bias', 'gain', 'res_u', 'res_v', 'norm.weight', 'norm.bias', 'embedding.weight'}
    assert head_names <= set(names[SOFT_STAB]) and head_names <= set(names[SOFT_RESHEAD])
    mx.random.seed(3)
    hidden = mx.random.normal((5, DIM))
    full = TokenModel(SOFT_FULL)
    assert mx.max(mx.abs(full.decode(hidden) - hidden @ full.embedding.weight.T)).item() < 1e-5
    decoupled = TokenModel(SOFT_DECOUPLED)
    residual = hidden + (hidden @ decoupled.proj_a) @ decoupled.proj_b
    expected = residual @ decoupled.embedding.weight.T + decoupled.bias
    assert mx.max(mx.abs(decoupled.decode(hidden) - expected)).item() < 1e-5
    # The forward value ignores alpha, and the head's gradient into the shared embedding scales by alpha.
    gradients = {}
    for alpha in (1.0, model_module.HEAD_ALPHA):
        monkeypatch.setattr(model_module, 'HEAD_ALPHA', alpha)
        value, grad = nn.value_and_grad(decoupled, lambda m: mx.sum(m.decode(hidden)))(decoupled)
        gradients[alpha] = (value.item(), grad['embedding']['weight'])
    assert gradients[1.0][0] == pytest.approx(gradients[model_module.HEAD_ALPHA][0], rel=1e-6)
    ratio = mx.sum(mx.abs(gradients[model_module.HEAD_ALPHA][1])) / mx.sum(mx.abs(gradients[1.0][1]))
    assert ratio.item() == pytest.approx(model_module.HEAD_ALPHA, rel=1e-4)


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


@pytest.mark.parametrize('arm', BANK_ARMS)
def test_soft_loss_backpropagates_into_write_and_address_projections(arm):
    mx.random.seed(11)
    model = TokenModel(arm)
    if arm == SOFT_STAB:
        # Zero-initialised branches silence upstream gradients at step zero. Perturb so every path is live.
        perturb(model, 0.2)
    recall, *_ = bench.episode(random.Random(21), 128, 2, True)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([2]), mx.array([[STOP, 300, 301, 302, 303]]),
        mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    for field in ('q', 'k', 'k_prev', 'v', 'sal_cur', 'sal_prev'):
        gradient = gradients['attention'][field]['weight']
        assert mx.all(mx.isfinite(gradient)).item()
        assert mx.max(mx.abs(gradient)).item() > 0
    assert abs(gradients['attention']['log_temperature'].item()) > 0


def test_anchors_are_fixed_orthonormal_and_temperature_is_learned():
    attention = TokenModel(SOFT_UNTIED).attention
    anchors = attention._anchors
    assert anchors.shape == (SLOTS, KEY_DIM)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(SLOTS))).item() < 1e-6
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)
    assert TokenModel(PURE_UNTIED).attention is None


def test_stabilised_backbone_is_deeper_and_wider_than_matched():
    depth, rank, hidden = BLOCK_PLAN[SOFT_STAB]
    base_depth, base_rank, base_hidden = BLOCK_PLAN[SOFT_UNTIED]
    assert depth > base_depth and hidden is not None and hidden > DIM and base_hidden is None
    assert depth >= 2 and BLOCK_PLAN[SOFT_RESHEAD] == BLOCK_PLAN[SOFT_UNTIED]
    model = TokenModel(SOFT_STAB)
    assert len(model.blocks) == depth and model.attention is not None
    assert model_module.STABILISED == {SOFT_STAB}


def test_stabilised_blocks_start_as_scaled_identities_with_rms_norm():
    mx.random.seed(2)
    model = TokenModel(SOFT_STAB)
    depth = len(model.blocks)
    for block in model.blocks:
        assert isinstance(block, model_module.StableGDN)
        assert mx.all(block.out_proj.weight == 0).item() and mx.all(block.ffn_out.weight == 0).item()
        assert block.residual_scale() == pytest.approx(1.0 / math.sqrt(depth))
        assert isinstance(block.norm, nn.RMSNorm) and isinstance(block.ffn_norm, nn.RMSNorm)
    x = mx.random.normal((1, 9, DIM))
    out = x
    for index, block in enumerate(model.blocks):
        out = block.sequence(out, out if index else x)
    assert mx.max(mx.abs(out - x)).item() == 0.0
    for arm in ARMS[:-1]:
        for block in TokenModel(arm).blocks:
            assert not isinstance(block, model_module.StableGDN) and block.residual_scale() == 1.0
            assert isinstance(block.norm, nn.LayerNorm)


def test_stabilised_residual_scaling_changes_the_branch_not_the_state():
    mx.random.seed(4)
    model = TokenModel(SOFT_STAB)
    perturb(model, 0.3)
    block = model.blocks[0]
    x = mx.random.normal((1, 12, DIM))
    full = block.sequence(x, x)
    original = block._scale
    block._scale = 0.0
    identity = block.sequence(x, x)
    block._scale = original
    assert mx.max(mx.abs(identity - x)).item() == 0.0 and mx.max(mx.abs(full - x)).item() > 0
    assert mx.max(mx.abs(block.sequence(x, x) - full)).item() == 0.0


def test_stabilised_zero_branches_train_through_their_output_projections_first():
    mx.random.seed(6)
    model = TokenModel(SOFT_STAB)
    recall, *_ = bench.episode(random.Random(5), 48, 1, False)
    _, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([1]), mx.array([[STOP, 300, 301, 302, 303]]), mx.array(list(bench.VALUES)))
    for block in gradients['blocks']:
        assert mx.max(mx.abs(block['out_proj']['weight'])).item() > 0
        assert mx.max(mx.abs(block['ffn_out']['weight'])).item() > 0
        assert mx.max(mx.abs(block['q_proj']['weight'])).item() == 0.0


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(TokenModel(arm), [300 + index % 500 for index in range(300)])
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == (SLOTS if arm in BANK_ARMS else 0)


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, [1, 2, 3])


# BPE tokenizer ----------------------------------------------------------------------------

def test_bpe_has_registered_vocabulary_and_reserves_probe_symbols():
    tokenizer = real_tokenizer()
    assert VOCAB == 1025 == len(tokenizer.pieces) == 257 + len(tokenizer.merges) and STOP == 256
    assert bench.verify_reserved_tokens(tokenizer)
    assert bench.RESERVED == set(b'ABCDEFGHIJKLMNOP') | set(b'WXYZ') | set(b':;?')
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
def test_episode_overload_and_revision_semantics(lag, overwrite):
    rng = random.Random(lag)
    for answer in range(4):
        tokens, supports, address, latest, stale = bench.episode(rng, lag, answer, overwrite)
        query = tokens[-1]
        assert len(tokens) == 177 and tokens[-2] == bench.QUERY_MARKER and query in bench.KEYS
        assert len(supports) == 18 and len(set(supports)) == 18
        assert len(latest) == 4 and set(latest) <= set(supports)
        bound = {pos for pos in range(2, len(tokens) - 2)
                 if tokens[pos - 2] in bench.KEYS and tokens[pos - 1] in (bench.TARGET_MARKER, bench.DECOY_MARKER)
                 and tokens[pos] in bench.VALUES}
        assert bound == set(supports)
        assert {tokens[pos - 2] for pos in supports} == set(bench.KEYS)
        assert sum(byte in bench.VALUES for byte in tokens) - len(bound) == 12
        assert len(bound) + 12 == 30 > SLOTS
        targets = [pos for pos in supports if tokens[pos - 1] == bench.TARGET_MARKER]
        decoys = [pos for pos in supports if tokens[pos - 1] == bench.DECOY_MARKER]
        assert len(targets) == 6 and len(decoys) == 12
        multiplicity = Counter(tokens[pos - 2] for pos in targets)
        assert sorted(multiplicity.values()) == [1, 1, 2, 2]
        assert set(multiplicity).isdisjoint(tokens[pos - 2] for pos in decoys)
        assert supports[address] == len(tokens) - 1 - lag
        assert tokens[supports[address]] == bench.VALUES[answer]
        earlier = sorted(set(targets) - set(latest))
        assert len(earlier) == 2 and max(earlier) < min(latest)
        for pos in earlier:
            current = next(i for i in latest if tokens[i - 2] == tokens[pos - 2])
            assert tokens[current] != tokens[pos]
        query_stale = [bench.VALUES.index(tokens[pos]) for pos in earlier if tokens[pos - 2] == query]
        assert query_stale == ([stale] if overwrite else []) and (stale >= 0) == overwrite


def test_target_and_decoy_roles_are_symmetric_over_a_to_p():
    draws = 8192
    targets = Counter()
    decoys = Counter()
    for seed in range(draws):
        tokens, supports, _, latest, _ = bench.episode(random.Random(seed), 80, seed % 4, bool(seed % 2))
        targets.update(tokens[pos - 2] for pos in latest)
        decoys.update(tokens[pos - 2] for pos in supports if tokens[pos - 1] == bench.DECOY_MARKER)
    for letter in bench.KEYS:
        assert targets[letter] + decoys[letter] == draws
        assert abs(targets[letter] / draws - 0.25) < 0.02
        assert abs(decoys[letter] / draws - 0.75) < 0.02


def test_delimiter_role_cue_adds_no_auxiliary_loss_label_or_teacher():
    # The ':' versus ';' delimiter marks a binding's role for every arm. It is a disclosed, unmeasured input cue
    # that acts alongside the repeated-key structure. This checks the two markers and that no loss term, argument
    # or tensor carries the role to any arm. It does not prove the delimiter is the only cue.
    assert bench.TARGET_MARKER == ord(':') and bench.DECOY_MARKER == ord(';')
    assert 'role' not in inspect.signature(training_loss).parameters
    assert not any('label' in name or 'teacher' in name for name in inspect.signature(training_loss).parameters)
    assert all('teacher' not in name for arm in ARMS for name, _ in tree_flatten(TokenModel(arm).parameters()))


def test_eval_balances_answers_and_revisions_so_chance_is_one_quarter():
    for _, tokens, labels, stale in bench._evaluation_batches(11, 128):
        assert len(tokens) == 128
        assert all(mx.sum((labels == value) & ((stale >= 0) == revised)).item() == 16
                   for value in range(4) for revised in (False, True))
        # A constant guesser scores exactly one quarter on every lag.
        assert all(mx.mean((labels == value).astype(mx.float32)).item() == 0.25 for value in range(4))


def test_eval_episodes_do_not_depend_on_the_arm():
    first = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9921001, 128)]
    again = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9921001, 128)]
    assert first == again
    assert mx.all(bench._evaluation_batches(1, 8).__next__()[1] < 256).item()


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
    model = TokenModel(SOFT_UNTIED)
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
    assert len(bench.PROSE_SOURCES['held_out']) >= 2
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
    assert bench.BASE == '5b68ae13602e2ac337f71461ed7f3b8e40486727'
    assert len(bench.HELDOUT_SEEDS) == 10 and bench.DF == 9 and bench.HELDOUT_WORKERS == 3
    assert bench.HELDOUT_SEEDS == (9921001, 9921012, 9921023, 9921034, 9921045,
                                   9921056, 9921067, 9921078, 9921089, 9921100)
    assert set(bench.DEV_SEEDS).isdisjoint(bench.HELDOUT_SEEDS) and bench.DEV_SEEDS == (11, 22, 33)
    assert bench.HELDOUT_CELLS == len(bench.HELDOUT_SEEDS) * len(ARMS) == 60


def test_git_discovery_uses_path(monkeypatch):
    monkeypatch.setattr(bench.shutil, 'which', lambda name: None)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        bench._git('status')


def test_preregistration_discloses_the_delimiter_cue_and_cites_wave_48():
    text = (bench.REPO / bench.PREREG).read_text(encoding='utf-8')
    assert 'Wave 48' in text and 'matched-delimiter control' in text
    assert '`:`' in text and '`;`' in text and 'role cue' in text
    assert 'zero auxiliary' in text.lower() or 'no arm receives an auxiliary' in text.lower()
    for arm in ARMS:
        assert f'`{arm}`' in text
    for seed in bench.HELDOUT_SEEDS:
        assert str(seed) in text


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
    lock = root / 'held_out_w49.lock'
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


@pytest.mark.parametrize('name', ('.w40tmp.x', '.w45tmp.x', '.w46tmp.x', '.w49tmp.x'))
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
    lock = tmp_path / 'held_out_w49.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w49.lock'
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
    lock = tmp_path / 'held_out_w49.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def test_the_lock_lives_under_the_registered_private_root():
    assert str(bench.ROOT) == '/var/tmp/tmt-w49-d41-i48-d52-bpe-tying-reshead-reinvest'
    assert bench.LOCK.parent == bench.ROOT and bench.LOCK.name == 'held_out_w49.lock'


@pytest.mark.parametrize('mode', (0o644, 0o640, 0o400, 0o666))
def test_recover_freeze_requires_a_private_lock(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w49.lock')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.recover_freeze()['pid'] == os.getpid()
    bench.LOCK.chmod(mode)
    with pytest.raises(ValidationError, match='mode 0600'):
        bench.recover_freeze()


def test_recover_freeze_rejects_a_foreign_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w49.lock')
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
    assert len(payload['rows']) == 78
    if defect == 'missing':
        payload['rows'].pop()
    elif defect == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    else:
        payload['rows'][-1]['untrained']['16'] = bench._count(58, 128)
    with pytest.raises(ValidationError, match='78|duplicate|untrained'):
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
    assert gates['recall_pass'] and gates['collapse_free'] and gates['prose_pass'] and gates['control_pass']
    assert gates['budget_pass'] and gates['untrained_max'] == 0.25
    assert gates['predicted_held_out_seconds'] == pytest.approx(60 * 60.0 / 3)


@pytest.mark.parametrize('arm', (SOFT_UNTIED, SOFT_RESHEAD, SOFT_STAB))
@pytest.mark.parametrize('seed', bench.DEV_SEEDS)
def test_one_dev_collapse_in_a_gated_arm_fails_the_recall_gate(arm, seed):
    rows = _dev_rows()
    cell = next(row for row in rows if row['arm'] == arm and row['seed'] == seed)
    for lag in bench.GATE_LAGS:
        cell['counts'][str(lag)] = bench._count(89, 128)
    assert not bench.dev_gates(rows, {}, BASELINE)['recall_pass']
    for lag in bench.GATE_LAGS:
        cell['counts'][str(lag)] = bench._count(90, 128)
    assert bench.dev_gates(rows, {}, BASELINE)['recall_pass']


@pytest.mark.parametrize('arm', (PURE_UNTIED, SOFT_FULL, SOFT_DECOUPLED))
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


def test_dev_control_gate_is_thirty_seven_and_a_half_percent():
    assert bench.dev_gates(_dev_rows(untrained=48), {}, BASELINE)['control_pass']
    gates = bench.dev_gates(_dev_rows(untrained=49), {}, BASELINE)
    assert not gates['control_pass'] and gates['untrained_max'] == pytest.approx(49 / 128)


@pytest.mark.parametrize('wall, passes', [(90.0, True), (90.1, False), (30.0, True)])
def test_dev_budget_is_the_sixty_cell_three_worker_projection(wall, passes):
    gates = bench.dev_gates(_dev_rows(wall=wall), {}, BASELINE)
    assert gates['budget_pass'] is passes
    assert gates['predicted_held_out_seconds'] == pytest.approx(60 * wall / 3)


def test_schedule_follows_longest_arm_first_assignment():
    walls = dict.fromkeys(ARMS, 60.0)
    walls[SOFT_STAB] = 150.0
    assert bench.schedule_seconds(walls) >= (10 * 150.0 + 50 * 60.0) / 3
    assert bench.schedule_seconds(dict.fromkeys(ARMS, 3.0)) == pytest.approx(60.0)


def test_dev_gates_require_every_seed_and_arm():
    rows = _dev_rows()
    with pytest.raises(ValidationError, match='seeds 11, 22 and 33'):
        bench.dev_gates(rows[:-1], {}, BASELINE)
    rows[0]['seed'] = 44
    with pytest.raises(ValidationError, match='seeds 11, 22 and 33'):
        bench.dev_gates(rows, {}, BASELINE)


def test_contrasts_registered_for_both_questions():
    assert len(bench.CONTRASTS) == len(set(bench.CONTRASTS)) == 10
    assert all(left != right and {left, right} <= set(ARMS) for left, right in bench.CONTRASTS)
    assert (SOFT_RESHEAD, SOFT_DECOUPLED) in bench.CONTRASTS and (SOFT_RESHEAD, SOFT_FULL) in bench.CONTRASTS
    assert (SOFT_STAB, SOFT_UNTIED) in bench.CONTRASTS and (SOFT_STAB, SOFT_RESHEAD) in bench.CONTRASTS
    assert len(bench.FAMILIES['recall']) * len(bench.CONTRASTS) == 80 and len(bench.FAMILIES['prose']) * 10 == 10


def _mock_run(monkeypatch, tmp_path):
    """Run the mocked dev and held-out passes. Return the state the audit assertions need."""
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w49.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}
    reads = []
    fits = []

    def read_prose(split, *, freeze=None, audit=False):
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
        capacity = SLOTS if arm in BANK_ARMS else 0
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
    monkeypatch.setattr(bench, 'verify_freeze_commit', lambda freeze: None)
    monkeypatch.setattr(bench.os, 'nice', lambda delta: 10)
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 3, str(dev), controls=str(controls))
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
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    assert not bench.LOCK.exists()
    root.chmod(0o700)
    with pytest.raises(ValidationError, match='freeze pins'):
        bench.run('held_out', 3, str(bench.OUTPUT), **{**kwargs, 'dev_artifact': str(controls)})
    assert not bench.LOCK.exists()
    with pytest.raises(ValidationError, match='workers must be between'):
        bench.run('held_out', 4, str(bench.OUTPUT), **kwargs)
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
    result = bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    # Training and dev prose are read, and the tokenizer fit, before the lock exists. Held-out is read after it.
    assert reads == [('train', False), ('dev', False), ('held_out', True)]
    assert fits == [tuple(bench._paragraphs(documents['train']))]
    return result, fit, kwargs, control_sha, dev_sha


def test_lock_only_wrong_parent_freeze_on_a_full_journal_is_a_journal_error(monkeypatch, tmp_path):
    _mock_run(monkeypatch, tmp_path)
    rows = bench.read_journal(bench.JOURNAL.read_bytes())[:-1]
    assert len(rows) == 60 and {row['freeze'] for row in rows} == {FREEZE}
    wrong = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=bench.REPO, capture_output=True,
                           encoding='utf-8', check=True).stdout.strip()
    assert bench._sha(wrong) and wrong != FREEZE
    pin = bench.recover_freeze()
    bench.LOCK.write_bytes(bench._json({**pin, 'freeze': wrong}))
    bench.LOCK.chmod(0o600)
    monkeypatch.setattr(bench, 'verify_freeze_commit', REAL_VERIFY_FREEZE_COMMIT)
    with pytest.raises(bench.JournalError):
        bench.audit_journal(evidence=True)
    # The same row-level mismatch stays a plain ValidationError without evidence.
    with pytest.raises(ValidationError, match='status, mode or freeze') as caught:
        bench.audit_journal()
    assert not isinstance(caught.value, bench.JournalError)


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path):
    result, fit, kwargs, control_sha, dev_sha = _mock_run(monkeypatch, tmp_path)
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 60 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 80
    assert len(result['summary']['families']['prose']) == 10
    assert all(test['df'] == 9 and test['n'] == 10 for test in result['summary']['families']['recall'])
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w49_bpe_tying_reshead_reinvest.py'))
    assert bench._json(launcher['independent_summary'](ordered)) == bench._json(published['summary'])
    audit = launcher['_audit_exact_payload']
    monkeypatch.setitem(audit.__globals__, 'JOURNAL', bench.JOURNAL)
    monkeypatch.setitem(audit.__globals__, 'OUTPUT', bench.OUTPUT)
    audit()
    changed_output = deepcopy(published)
    changed_output['summary']['arms'][ARMS[0]]['prose_bpb'] += 1
    bench.OUTPUT.write_bytes(bench._json(changed_output))
    with pytest.raises(ValidationError, match='payload differs'):
        bench.audit_journal(evidence=True)
    bench.OUTPUT.write_bytes(bench._json(published))
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: tuple(reversed(fake_merges())))
    with pytest.raises(ValidationError, match='training-prose refit'):
        bench.audit_journal(evidence=True)
    monkeypatch.setattr(bench, 'fit_bpe', fit)
    with pytest.raises(FileExistsError):
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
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
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w49.lock')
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
    row = _mock_row(ARMS[1], 9921001)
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
    capacity = SLOTS if arm in BANK_ARMS else 0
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
        row = _mock_row(arm, 9921001)
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('arm', ARMS)
def test_parameter_counts_must_match_the_registered_architecture(arm):
    row = _mock_row(arm, 9921001)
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
    row = _mock_row(ARMS[1], 9921001)
    row['stream'][field] = value
    with pytest.raises(ValidationError, match='streaming|state byte|loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field, value', [('capacity', 0), ('capacity', 9), ('used', 0), ('used', 7), ('used', True)])
def test_bank_slot_counts_must_equal_the_arm_capacity(field, value):
    row = _mock_row(ARMS[2], 9921001)
    row['bank'][field] = value
    with pytest.raises(ValidationError, match='bank slot counts'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field, value, message', [
    ('status', 'partial', 'status, mode or freeze'), ('mode', 'dev', 'status, mode or freeze'),
    ('freeze', 'b' * 40, 'status, mode or freeze'), ('arm', 'other', 'seed or arm'), ('seed', 1.5, 'seed or arm'),
    ('seed', True, 'seed or arm'), ('reader', {'kind': 'none', 'head': 'untied'}, 'reader kind'),
])
def test_row_identity_fields_are_strict(field, value, message):
    row = _mock_row(ARMS[2], 9921001)
    row[field] = value
    with pytest.raises(ValidationError, match=message):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


def test_row_schema_rejects_extra_and_missing_keys():
    row = _mock_row(ARMS[0], 9921001)
    with pytest.raises(ValidationError, match='row schema'):
        bench._validate_row({**row, 'extra': 1}, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)
    row.pop('last_loss')
    with pytest.raises(ValidationError, match='row schema'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


def test_wall_time_must_cover_training_and_streaming():
    row = _mock_row(ARMS[0], 9921001)
    row['wall_seconds'] = 40.0
    with pytest.raises(ValidationError, match='loss or timing'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w49.lock')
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
        bench._build_payload('held_out', freeze, 3, bench.HELDOUT_SEEDS, bench.SETTINGS,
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

@pytest.mark.parametrize('arm', (PURE_UNTIED, SOFT_UNTIED))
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
    assert bench.SETTINGS.learning_rate == 0.003 and bench.SETTINGS.recall_batch == 8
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


# Post-audit validators: count polytope, pre-arithmetic numerics and strict evidence recomputation ------

def _lag_counts(hits, latest, stale=0):
    """Recall counts with the given per-lag hit counts and pooled revised (latest) hits."""
    width = bench.SETTINGS.per_lag
    hits = [hits] * len(bench.LAGS) if isinstance(hits, int) else hits
    counts = {str(lag): bench._count(hit, width) for lag, hit in zip(bench.LAGS, hits, strict=True)}
    counts.update({name: bench._count(value, 2 * width)
                   for name, value in zip(bench.OVERWRITE_METRICS, (latest, stale, latest), strict=True)})
    return counts


@pytest.mark.parametrize('hits, latest', [
    (0, 0), (64, 0), (64, 256), (128, 256), (100, 144), (100, 256), (96, 128), (32, 128),
    ([128, 0, 0, 0], 64), ([128, 128, 0, 0], 128), ([64, 64, 64, 64], 100),
])
def test_revised_hits_inside_the_per_lag_count_polytope_are_accepted(hits, latest):
    bench._validate_counts(_lag_counts(hits, latest), 128)


@pytest.mark.parametrize('hits, latest', [
    (0, 160), (0, 1),            # revised hits with no lag hit at all
    (128, 0), (128, 255),        # perfect lag recall needs all 256 revised probes right
    (100, 143), (32, 129), (96, 127),
    ([128, 0, 0, 0], 63), ([128, 0, 0, 0], 65), ([0, 0, 0, 128], 128),
])
def test_revised_hits_outside_the_per_lag_count_polytope_are_rejected(hits, latest):
    with pytest.raises(ValidationError, match='revised hits disagree'):
        bench._validate_counts(_lag_counts(hits, latest), 128)


def test_stale_hits_cannot_exceed_wrong_answers():
    # Every lag is right 120/128, so 32 answers are wrong in total and at most 32 can be stale.
    bench._validate_counts(_lag_counts(120, 224, stale=32), 128)
    with pytest.raises(ValidationError, match='inconsistent overwrite'):
        bench._validate_counts(_lag_counts(120, 224, stale=33), 128)


@pytest.mark.parametrize('seconds, valid', [
    (1.0, True), (1e-3, True), (1e-5, True), (1e-305, True), (1e-306, False),
    (bench.sys.float_info.min, False), (1e-310, False), (5e-324, False), (0, False), (0.0, False), (-1.0, False),
    (True, False), (False, False), (float('nan'), False), (float('inf'), False), (10 ** 400, False), (1e9, False),
])
def test_stream_seconds_must_be_normal_with_finite_throughput(seconds, valid):
    assert bench._valid_stream_seconds(seconds) is valid


@pytest.mark.parametrize('seconds', (5e-324, 1e-310, bench.sys.float_info.min, 1e-306))
def test_subnormal_or_overflowing_stream_durations_are_validation_errors(seconds):
    row = _mock_row(ARMS[1], 9921001)
    row['stream']['seconds'] = seconds
    with pytest.raises(ValidationError, match='streaming'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('size', (10 ** 400, 2 ** 5000, 10 ** 7, 0, -1, True, 3374.0))
def test_oversized_or_mistyped_byte_counts_are_rejected_before_any_arithmetic(size):
    baseline = {'bytes': size, 'unigram_nll_nats': 12.0, 'bigram_nll_nats': 11.0, 'ubits': 12.0 / math.log(2)}
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline(baseline)
    row = _mock_row(ARMS[1], 9921001)
    row['baselines']['bytes'] = row['prose']['bytes'] = size
    with pytest.raises(ValidationError):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=size)
    with pytest.raises(ValidationError, match='expected prose byte count'):
        bench.summarize([], bench.HELDOUT_SEEDS, bench.SETTINGS, held_out=True, expected_bytes=size, freeze=FREEZE)


def test_row_bytes_must_match_the_registered_corpus_count():
    row = _mock_row(ARMS[1], 9921001)
    with pytest.raises(ValidationError, match='baseline bytes'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES + 1)
    row['prose']['bytes'] = BYTES + 1
    with pytest.raises(ValidationError, match='prose totals'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


@pytest.mark.parametrize('nats, valid', [
    (0.0, False), (-1.0, False), (999_999.0, True), (1_000_000, False), (1_000_000.0, False), (1e9, False),
    (float('nan'), False), (float('inf'), False), (10 ** 400, False), (True, False),
])
def test_baseline_nats_are_bounded_absolutely_before_division(nats, valid):
    # With 100,000 bytes the per-byte bound is 6.4 million nats, so only the absolute 1,000,000 bound can bind.
    assert bench._valid_nll(nats, 100_000, positive=True) is valid
    baseline = {'bytes': 100_000, 'unigram_nll_nats': nats, 'bigram_nll_nats': 11.0, 'ubits': 12.0}
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline(baseline)


@pytest.mark.parametrize('nats', (1_000_000.0, 1e9, 10 ** 400, float('nan')))
def test_prose_nats_are_bounded_absolutely(nats):
    row = _mock_row(ARMS[1], 9921001)
    row['prose']['nll_nats'] = nats
    with pytest.raises(ValidationError, match='prose totals'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=BYTES)


def _mock_evidence(monkeypatch):
    """Registered inputs from small synthetic documents, with the journal metadata the real run would write."""
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',) for i in range(2)}
                 for split in ('train', 'dev', 'held_out')}
    pins = f"Controls LF SHA-256 `{'a' * 64}`\nDev LF SHA-256 `{'b' * 64}`"
    monkeypatch.setattr(bench, '_read_prose', lambda split, *, freeze=None, audit=False: documents[split])
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: fake_merges())
    monkeypatch.setattr(bench, 'verify_freeze_commit', lambda freeze: None)
    monkeypatch.setattr(bench, '_git', lambda *args: pins)
    train, dev = documents['train'], documents['dev']
    corpus, excluded = bench._heldout_prose(FREEZE, train, dev, audit=True)
    training_records, scoring_records = map(bench._paragraphs, (train, corpus))
    baseline = bench._baseline_prose(training_records, scoring_records)
    bpe = bench._bpe_info(bench.Tokenizer(fake_merges()), train, scoring_records)
    result = bench._build_payload('held_out', FREEZE, 3, bench.HELDOUT_SEEDS, bench.SETTINGS, 1.0, [], {}, baseline,
                                  b'{}\n', train, corpus, scoring_records, excluded, 'a' * 64, 'b' * 64, bpe)
    metadata = {key: value for key, value in result.items() if key not in ('rows', 'summary', 'journal_sha256')}
    pin = {'freeze': FREEZE, 'pid': 1, 'seeds': list(bench.HELDOUT_SEEDS),
           'controls_sha256': 'a' * 64, 'dev_sha256': 'b' * 64}
    return json.loads(bench._json(metadata)), pin, json.loads(bench._json(baseline))


def _check_evidence(metadata, pin, baseline):
    bench._validate_run_metadata(metadata, baseline)
    bench._verify_evidence_inputs(metadata, pin, baseline)


def test_evidence_recomputation_accepts_the_registered_inputs(monkeypatch):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    _check_evidence(metadata, pin, baseline)
    assert metadata['bpe']['vocab'] == 1025 and metadata['bpe']['merges'] == 768
    assert metadata['bpe']['scoring_bytes'] == baseline['bytes']


def _set(path, value):
    def mutate(metadata):
        target = metadata
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


@pytest.mark.parametrize('mutate, message', [
    (_set(('training_prose_sha256',), 'c' * 64), 'corpus digests differ'),
    (_set(('scoring_prose_sha256',), 'c' * 64), 'corpus digests differ'),
    (_set(('training_prose_sha256',), 'C' * 64), 'corpus or evidence digests'),
    (_set(('scoring_prose_sha256',), 'c' * 63), 'corpus or evidence digests'),
    (_set(('controls_sha256',), 'x' * 64), 'corpus or evidence digests'),
    (_set(('overlapping_scoring_records_excluded',), 1), 'exclusion counts differ'),
    (_set(('overlapping_scoring_records_excluded',), -1), 'record or exclusion counts'),
    (_set(('overlapping_scoring_records_excluded',), True), 'record or exclusion counts'),
    (_set(('scoring_prose_records',), 3), 'document manifests'),
    (_set(('scoring_prose_records',), 0), 'record or exclusion counts'),
    (_set(('scoring_documents', 'docs/held_out-0.md', 'sha256'), 'c' * 64), 'document manifests differ'),
    (_set(('scoring_documents', 'docs/held_out-0.md', 'bytes'), 10 ** 400), 'document manifests'),
    (_set(('training_documents', 'docs/train-1.md', 'bytes'), 1), 'document manifests differ'),
    (_set(('training_documents',), {}), 'document manifests'),
    (_set(('bpe', 'scoring_tokens'), 1), 'BPE metadata differs'),
    (_set(('bpe', 'scoring_tokens'), True), 'BPE metadata'),
    (_set(('bpe', 'scoring_bytes'), 1), 'BPE metadata'),
    (_set(('bpe', 'merges_sha256'), 'd' * 64), 'BPE metadata differs'),
    (_set(('bpe', 'vocab'), 1024), 'BPE metadata'),
    (_set(('bpe', 'merges'), 767), 'BPE metadata'),
    (_set(('bpe', 'fit_documents'), ['docs/train-1.md', 'docs/train-0.md']), 'BPE metadata'),
    (_set(('bpe', 'fit_documents'), ['docs/train-0.md']), 'BPE metadata differs'),
])
def test_forged_run_metadata_is_rejected_against_independent_recomputation(monkeypatch, mutate, message):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    mutate(metadata)
    with pytest.raises(bench.JournalError, match=message):
        _check_evidence(metadata, pin, baseline)


@pytest.mark.parametrize('bpe', ({}, None, [], 'bpe', {'vocab': 1025}, {'vocab': 1025, 'merges': 768, 'extra': 1}))
def test_missing_or_partial_bpe_metadata_is_a_journal_error_not_a_key_error(monkeypatch, bpe):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    metadata['bpe'] = bpe
    with pytest.raises(bench.JournalError, match='BPE metadata'):
        _check_evidence(metadata, pin, baseline)


REAL_VERIFY_FREEZE_COMMIT = bench.verify_freeze_commit


def _mock_audit(monkeypatch, tmp_path):
    """Drive audit_journal(evidence=True) end to end from synthetic evidence and a canonical published payload."""
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    published = tmp_path / 'held_out.json'
    published.write_bytes(bench._json({}))
    monkeypatch.setattr(bench, 'OUTPUT', published)
    monkeypatch.setattr(bench, '_lstat_scan', lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, 'recover_freeze', lambda: pin)
    monkeypatch.setattr(bench, '_read_journal_file', lambda: b'')
    monkeypatch.setattr(bench, 'summarize', lambda *args, **kwargs: {})
    rows = [{'baselines': baseline, 'seed': bench.HELDOUT_SEEDS[0], 'arm': ARMS[0]}]
    monkeypatch.setattr(bench, 'read_journal', lambda raw: (*rows, {'run_metadata': metadata}))
    return metadata, pin


def test_the_mocked_audit_reaches_the_evidence_comparison(monkeypatch, tmp_path):
    _mock_audit(monkeypatch, tmp_path)
    with pytest.raises(bench.JournalError, match='payload differs'):
        bench.audit_journal(evidence=True)


def test_audit_with_evidence_rejects_a_terminal_record_that_omits_bpe(monkeypatch, tmp_path):
    metadata, _ = _mock_audit(monkeypatch, tmp_path)
    del metadata['bpe']
    with pytest.raises(bench.JournalError, match='run metadata'):
        bench.audit_journal(evidence=True)
    with pytest.raises(bench.JournalError, match='BPE metadata'):
        bench._validate_run_metadata(metadata, {'bytes': 1})


@pytest.mark.parametrize('defect, answer', [
    ('nonexistent', None), ('wrong parent', f'{FREEZE} {"c" * 40}'), ('orphan', FREEZE),
])
def test_audit_with_evidence_rejects_a_nonexistent_or_wrong_parent_freeze(monkeypatch, tmp_path, defect, answer):
    _mock_audit(monkeypatch, tmp_path)
    monkeypatch.setattr(bench, 'verify_freeze_commit', REAL_VERIFY_FREEZE_COMMIT)

    def git(command, *args):
        if answer is None:
            raise ValidationError('git rev-list failed: bad object')
        return answer
    monkeypatch.setattr(bench, '_git', git)
    with pytest.raises(bench.JournalError, match='freeze'):
        bench.audit_journal(evidence=True)


def test_audit_with_evidence_rejects_a_terminal_freeze_that_differs_from_the_lock(monkeypatch, tmp_path):
    metadata, pin = _mock_audit(monkeypatch, tmp_path)
    metadata['freeze'] = 'b' * 40
    assert metadata['freeze'] != pin['freeze']
    with pytest.raises(bench.JournalError, match='differs from pinned run'):
        bench.audit_journal(evidence=True)


@pytest.mark.parametrize('wall', (0, 0.0, -1.0, False, True, float('nan'), float('inf'), 1e9, 10 ** 400, None, '1.0'))
def test_terminal_wall_seconds_must_be_positive_finite_and_bounded(monkeypatch, wall):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    metadata['wall_seconds'] = wall
    with pytest.raises(bench.JournalError, match='wall seconds'):
        _check_evidence(metadata, pin, baseline)


@pytest.mark.parametrize('field, factor', [('unigram_nll_nats', 1.01), ('bigram_nll_nats', 0.99), ('ubits', 1.01)])
def test_forged_baselines_differ_from_a_training_only_recomputation(monkeypatch, field, factor):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    forged = {**baseline, field: baseline[field] * factor}
    forged['ubits'] = forged['unigram_nll_nats'] / math.log(2) if field != 'ubits' else forged['ubits']
    with pytest.raises(bench.JournalError, match='baselines differ'):
        bench._verify_evidence_inputs(metadata, pin, forged)


def test_baseline_bytes_must_match_the_registered_documents(monkeypatch):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    with pytest.raises(bench.JournalError, match='baselines differ'):
        bench._verify_evidence_inputs(metadata, pin, {**baseline, 'bytes': baseline['bytes'] + 1})


def test_preregistration_must_pin_the_lock_evidence_digests(monkeypatch):
    metadata, pin, baseline = _mock_evidence(monkeypatch)
    monkeypatch.setattr(bench, '_git', lambda *args: f"Controls LF SHA-256 `{'a' * 64}`\nDev LF SHA-256 `{'c' * 64}`")
    with pytest.raises(bench.JournalError, match='does not pin'):
        bench._verify_evidence_inputs(metadata, pin, baseline)


def test_evidence_reads_the_consumed_held_out_blobs_from_another_process(monkeypatch):
    # A read-only audit runs in a different process from the one that owned the lock.
    monkeypatch.setattr(bench, 'recover_freeze', lambda: {'freeze': FREEZE, 'pid': bench.os.getpid() + 1})
    monkeypatch.setattr(bench, '_git', lambda *args: 'Heldout paragraph one that is long enough to count here. ' * 2)
    with pytest.raises(ValidationError, match='requires the acquired'):
        bench._read_prose('held_out', freeze=FREEZE)
    with pytest.raises(ValidationError, match='requires the acquired'):
        bench._read_prose('held_out', freeze='b' * 40, audit=True)
    assert bench._read_prose('held_out', freeze=FREEZE, audit=True)


@pytest.mark.parametrize('defect, message', [
    (None, None), ('format', 'full SHA'), ('missing', 'git rev-list failed'), ('parent', 'real direct child'),
    ('forged parent', 'real direct child'), ('extra', 'five registered additions'),
])
def test_verify_freeze_commit_rejects_a_nonexistent_or_forged_freeze(monkeypatch, defect, message):
    answers = {'rev-list': f'{FREEZE} {bench.BASE}', 'diff': '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES)}
    calls = []
    if defect == 'parent':
        answers['rev-list'] = FREEZE
    if defect == 'forged parent':
        answers['rev-list'] = f'{FREEZE} {"c" * 40}'
    if defect == 'extra':
        answers['diff'] += '\nM\tREADME.md'

    def git(command, *args):
        calls.append((command, *args))
        if defect == 'missing' and command == 'rev-list':
            raise ValidationError('git rev-list failed: bad object')
        return answers[command]

    monkeypatch.setattr(bench, '_git', git)
    if message is None:
        bench.verify_freeze_commit(FREEZE)
        # It names the supplied commit, never HEAD, and never needs a clean checkout.
        assert all('HEAD' not in call and call[0] != 'status' for call in calls)
    else:
        with pytest.raises(ValidationError, match=message):
            bench.verify_freeze_commit('a' if defect == 'format' else FREEZE)


@pytest.mark.parametrize('error', (OverflowError('big'), ValueError('bad'), KeyError('bpe'), TypeError('x'),
                                   ZeroDivisionError('zero')))
def test_arithmetic_and_structure_faults_never_escape_the_audit(monkeypatch, error):
    def fail(evidence):
        raise error
    monkeypatch.setattr(bench, '_audit_journal', fail)
    with pytest.raises(bench.JournalError, match='malformed'):
        bench.audit_journal()
    monkeypatch.setattr(bench, '_audit_journal', lambda evidence: (_ for _ in ()).throw(ValidationError('specific')))
    with pytest.raises(ValidationError, match='specific') as caught:
        bench.audit_journal(evidence=True)
    assert not isinstance(caught.value, bench.JournalError)
