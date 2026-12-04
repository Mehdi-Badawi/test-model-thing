"""Wave 61 causal math, factorial design, label-free objectives, split discipline and publication regressions."""

import builtins
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import runpy
import stat
import subprocess
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import pytest

from tmt.model import w56_bpe_reshead_zero_pos_cue_symmetry as w56
from tmt.model.w61_cosine_sparse_balance import (
    ARMS, BALANCE_ARMS, COSINE, COSINE_ARMS, ORACLE, PRIMARY, PURE, REF, SOFT_ARMS, SPARSE, TokenModel,
    arm_config, slot_balance, training_loss,
)
from tmt.runtime import w61_cosine_sparse_balance as wave
from tmt.util.validation import ValidationError


def _max_abs(left, right):
    return mx.max(mx.abs(left - right)).item() if left.size else 0.0


def _runner():
    return runpy.run_path(str(wave.REPO / 'scripts/run_w61_cosine_sparse_balance.py'))


def _trace(model, tokens):
    hidden, trace = model.features(tokens, diagnostics=True)
    result = dict(trace, logits=model.decode(hidden))
    if trace['memory_hidden'].size:
        result['memory_logits'] = model.memory_logits(trace['memory_hidden'])
    return result


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('dtype', [mx.float32, mx.float64], ids=['f32', 'f64'])
@pytest.mark.parametrize('sigma', [0.0, 0.5], ids=['init', 'noise'])
def test_future_influence_and_stream_equivalence(arm, dtype, sigma):
    mx.random.seed(59)
    model = TokenModel(arm)
    if sigma:
        model.update(tree_unflatten([
            (name, param + sigma * mx.random.normal(param.shape))
            for name, param in tree_flatten(model.trainable_parameters())
        ]))
    model.set_dtype(dtype)
    sample, supports, *_ = wave.episode(random.Random(59), 1, True, queried=ord('A'))
    occupied = {index for end in supports for index in range(end - 2, end + 2)}
    for index in [i for i in range(30) if i not in occupied][:4]:
        sample[index] = 300 + index
    tokens = mx.array(sample)
    reference = _trace(model, tokens[None])
    assert ('memory_logits' in reference) == (arm != PURE)
    for cut in (1, 24, 64, 104, 142, 158):
        changed = mx.concatenate([tokens[:cut], (tokens[cut:] + 71) % wave.VOCAB])
        observed = _trace(model, changed[None])
        for name, value in reference.items():
            assert _max_abs(value[:, :cut], observed[name][:, :cut]) == 0.0, name
    state = model.initial_state()
    streamed = {name: [] for name in reference}
    for token in tokens:
        logits, state, trace = model.step(token, state, diagnostics=True)
        extra = {'memory_logits': model.memory_logits(trace['memory_hidden'])} if 'memory_logits' in reference else {}
        for name, value in dict(trace, logits=logits, **extra).items():
            streamed[name].append(value)
    errors = {}
    for name, expected in reference.items():
        sequential = mx.stack(streamed[name])
        errors[name] = _max_abs(sequential, expected[0])
        if dtype == mx.float32 and sigma:
            # The noisy logits span more than one order of magnitude.
            scale = 1 + mx.abs(expected[0])
            assert _max_abs(sequential / scale, expected[0] / scale) <= 5e-5, errors
        else:
            assert errors[name] <= (1e-5 if dtype == mx.float32 else 1e-12), errors
    print(f'{arm}/{dtype}/{sigma}: future=0.0, streaming={errors}')


def _parameters(arm):
    mx.random.seed(59)
    return dict(tree_flatten(TokenModel(arm).trainable_parameters()))


def test_soft_kv_arms_share_identical_initialization_and_budgets():
    reference = _parameters(REF)
    for arm in SOFT_ARMS:
        other = _parameters(arm)
        extra = set(other) - set(reference)
        assert extra == ({'attention.log_inverse_temperature'} if arm in COSINE_ARMS else set()), arm
        assert set(reference) <= set(other)
        assert all(_max_abs(value, other[name]) == 0 for name, value in reference.items()), arm
        if arm in COSINE_ARMS:
            assert other['attention.log_inverse_temperature'].item() == pytest.approx(math.log(math.expm1(4.0)))
            assert nn.softplus(other['attention.log_inverse_temperature']).item() == pytest.approx(4.0)
    counts = {arm: wave._model_counts(arm) for arm in ARMS}
    assert counts[PURE] == (31087, 1334) and counts[ORACLE] == (16988, 1459)
    assert [counts[arm] for arm in SOFT_ARMS] == [(16988, 1459), (16989, 1460), (16988, 1459), (16989, 1460)]
    assert [wave._state_budget(arm)[0] for arm in ARMS] == [0, 1528, 1528, 1528, 1528, 1536]
    assert wave.gates_from_counts([counts[arm][0] for arm in ARMS], [counts[arm][1] for arm in ARMS])
    with pytest.raises(ValidationError, match='invalid registered total parameter counts'):
        wave.gates_from_counts([31087, 16988, 16988, 16988, 16989, 16988], [1334, 1459, 1460, 1459, 1460, 1459])
    assert ARMS == ('pure_gdn_untied', 'reshead_soft_kv_s16_w60_ref', 'reshead_soft_kv_s16_cosine_read',
                    'reshead_soft_kv_s16_sparse_balance', 'reshead_soft_kv_s16_cosine_sparse_balance',
                    'sup_inplace_s16_reshead')


def _batch(seed=59):
    rng = random.Random(seed)
    targets = [rng.randrange(4) for _ in range(3)]
    recall = mx.array([wave.episode(rng, target, bool(index % 2), tokens_only=True)
                       for index, target in enumerate(targets)])
    prose = mx.array([[rng.randrange(wave.VOCAB) for _ in range(9)] for _ in range(3)])
    return recall, mx.array(targets), prose, mx.array(list(wave.VALUES))


def _noisy(arm):
    mx.random.seed(59)
    model = TokenModel(arm)
    model.update(tree_unflatten([(name, param + 0.3 * mx.random.normal(param.shape))
                                 for name, param in tree_flatten(model.trainable_parameters())]))
    return model


def test_objectives_are_exactly_additive_label_free_terms():
    recall, targets, prose, choices = _batch()
    baseline = w56.training_loss(_noisy(REF), recall, targets, prose, choices).item()
    model = _noisy(REF)
    _, memory = model.features(recall, bottleneck=True)
    terminal = nn.losses.cross_entropy(model.decode(memory[:, -1])[:, choices], targets, reduction='mean')
    recall_only = baseline + 1.0 * w56.QUERY_WEIGHT * terminal.item()
    assert training_loss(_noisy(REF), recall, targets, prose, choices).item() == pytest.approx(recall_only, abs=1e-5)
    assert training_loss(_noisy(REF), recall, targets, prose, choices, memory_weight=0.0).item() == baseline
    for arm in (COSINE, SPARSE, PRIMARY):
        model = _noisy(arm)
        _, memory = model.features(recall, bottleneck=True)
        terminal = nn.losses.cross_entropy(model.decode(memory[:, -1])[:, choices], targets, reduction='mean')
        base = (training_loss(_noisy(arm), recall, targets, prose, choices, balance_weight=0.0).item()
                if arm in BALANCE_ARMS else training_loss(_noisy(arm), recall, targets, prose, choices).item())
        extra = 0.7 * slot_balance(_noisy(arm), recall).item() if arm in BALANCE_ARMS else 0.0
        total = training_loss(_noisy(arm), recall, targets, prose, choices, balance_weight=0.7 if extra else None)
        if arm in BALANCE_ARMS:
            assert total.item() == pytest.approx(base + extra, abs=1e-5)
        assert terminal.item() > 0
    for arm in (PURE, ORACLE):
        assert training_loss(_noisy(arm), recall, targets, prose, choices).item() == (
            w56.training_loss(_noisy(arm), recall, targets, prose, choices).item())
    for arm in (REF, COSINE):
        with pytest.raises(ValidationError, match='only the balance arms'):
            training_loss(_noisy(arm), recall, targets, prose, choices, balance_weight=0.5)


def test_prose_never_enters_the_bottleneck_or_the_balance(monkeypatch):
    recall, targets, prose, choices = _batch()
    calls, balances = [], []
    memory_logits = TokenModel.memory_logits

    def observe(self, hidden):
        calls.append(hidden.shape)
        return memory_logits(self, hidden)

    monkeypatch.setattr(TokenModel, 'memory_logits', observe)
    monkeypatch.setattr(wave.TokenModel, 'memory_logits', observe)
    inner = slot_balance

    def observe_balance(model, tokens):
        balances.append(tokens.shape)
        return inner(model, tokens)

    monkeypatch.setattr(sys.modules[training_loss.__module__], 'slot_balance', observe_balance)
    for arm in SOFT_ARMS:
        calls.clear()
        balances.clear()
        training_loss(_noisy(arm), recall, targets, prose, choices)
        assert calls == [(3, w56.DIM)]
        assert balances == ([tuple(recall.shape)] if arm in BALANCE_ARMS else [])
    for forbidden in ('KEYS', 'VALUES', 'FILLER', 'BINDING', 'TERMINATOR', 'COLON', 'ord(', 'supports',
                      'teacher[', 'where(', 'mask'):
        assert forbidden not in inspect.getsource(training_loss), forbidden
        assert forbidden not in inspect.getsource(slot_balance), forbidden


def test_slot_balance_is_zero_when_uniform_and_maximal_when_collapsed():
    model = _noisy(PRIMARY)
    tokens = _batch()[0]
    value = slot_balance(model, tokens).item()
    assert 0.0 <= value <= w56.SLOTS - 1 + 1e-5
    attention = model.attention
    for load, expected in ((mx.full((w56.SLOTS,), 1 / w56.SLOTS), 0.0), (mx.eye(w56.SLOTS)[3], w56.SLOTS - 1.0)):
        monkey = mx.sum(mx.square(load)) * w56.SLOTS - 1.0
        assert monkey.item() == pytest.approx(expected, abs=1e-6)
    gradients = dict(tree_flatten(nn.value_and_grad(model, lambda m: slot_balance(m, tokens))(model)[1]))
    assert mx.any(gradients['attention.k.weight']).item() and mx.any(gradients['attention.sal_cur.weight']).item()
    assert mx.any(gradients['attention.log_temperature']).item()
    assert not any(mx.any(value).item() for name, value in gradients.items() if name.startswith('blocks.'))
    assert attention._gate_offset == arm_config(PRIMARY)['gate_offset']


def test_factor_arms_differ_only_by_registered_constants():
    assert arm_config(REF) == {'cosine': False, 'gate_offset': -1.2, 'lambda_bal': 0.0, 'lambda_mem': 1.0}
    assert arm_config(COSINE) == {'cosine': True, 'gate_offset': -1.2, 'lambda_bal': 0.0, 'lambda_mem': 1.0}
    for arm, cosine in ((SPARSE, False), (PRIMARY, True)):
        config = arm_config(arm)
        assert config == {'cosine': cosine, 'gate_offset': wave.B_GATE, 'lambda_bal': wave.LAMBDA_BAL,
                          'lambda_mem': 1.0}
    assert (wave.B_GATE, wave.LAMBDA_BAL) in wave.CALIBRATION_GRID
    assert arm_config(PRIMARY, (-3.0, 1.0))['gate_offset'] == -3.0
    assert arm_config(REF, (-3.0, 1.0))['gate_offset'] == -1.2
    assert arm_config(ORACLE)['lambda_mem'] == 0.0 and arm_config(PURE)['lambda_bal'] == 0.0
    tokens = _batch()[0]
    mx.random.seed(59)
    reference = TokenModel(REF)
    for arm in (SPARSE, PRIMARY):
        mx.random.seed(59)
        model = TokenModel(arm, factor_b=(-3.0, 1.0))
        assert model.attention._gate_offset == -3.0
        assert _max_abs(reference.features(tokens), model.features(tokens)) > 0


def test_cosine_read_is_scale_invariant_and_sharpens_with_learnable_temperature():
    mx.random.seed(59)
    model = TokenModel(COSINE)
    attention = model.attention
    bank = mx.random.normal((2, w56.SLOTS, w56.KEY_DIM + wave.SLOT_VALUE_DIM + 1))
    bank = mx.concatenate([bank[..., :-1], mx.abs(bank[..., -1:]) + 0.5], axis=-1)
    query = mx.random.normal((2, w56.KEY_DIM))
    query = query / mx.sqrt(mx.sum(mx.square(query), axis=-1, keepdims=True))
    first = attention.read(query, bank)
    # Stored keys are renormalized after mass division, so their scale cannot sharpen or flatten the read.
    rescaled = mx.concatenate([bank[..., :w56.KEY_DIM] * 2.0, bank[..., w56.KEY_DIM:]], axis=-1)
    assert _max_abs(first, attention.read(query, rescaled)) <= 1e-5
    gradients = dict(tree_flatten(nn.value_and_grad(model, lambda m: mx.sum(m.attention.read(query, bank)))(model)[1]))
    assert mx.any(gradients['attention.log_inverse_temperature']).item()
    mx.random.seed(59)
    plain = TokenModel(REF).attention
    assert _max_abs(plain.read(query, bank), plain.read(query, rescaled)) > 1e-3
    _, key, _, _ = attention.project(model.embedding(_batch()[0]), mx.zeros((3, 159, w56.DIM)), mx.zeros((3, 159, w56.DIM)))
    assert abs(mx.mean(mx.sqrt(mx.sum(mx.square(key), axis=-1))).item() - 1.0) <= 1e-5


def test_memory_bottleneck_bypasses_the_hidden_state_shortcut():
    recall, targets, prose, choices = _batch()
    model = _noisy(PRIMARY)
    hidden, memory = model.features(recall, bottleneck=True)
    other = _noisy(PRIMARY)
    other.update(tree_unflatten([
        (name, param + 0.5 * mx.random.normal(param.shape) if name.startswith('blocks.') else param)
        for name, param in tree_flatten(other.trainable_parameters())
    ]))
    other_hidden, other_memory = other.features(recall, bottleneck=True)
    assert _max_abs(hidden, other_hidden) > 1e-3
    assert _max_abs(memory, other_memory) == 0.0

    def memory_only(module):
        logits = module.memory_logits(module.features(recall, bottleneck=True)[1][:, -1])[:, choices]
        return nn.losses.cross_entropy(logits, targets, reduction='mean')

    gradients = dict(tree_flatten(nn.value_and_grad(model, memory_only)(model)[1]))
    assert all(not mx.any(value).item() for name, value in gradients.items() if name.startswith('blocks.'))
    assert any(mx.any(value).item() for name, value in gradients.items() if name.startswith('attention.'))
    assert mx.any(gradients['embedding.weight']).item()


@pytest.mark.parametrize('arm', SOFT_ARMS)
def test_new_objectives_train_every_registered_tensor_class(arm):
    recall, targets, prose, choices = _batch()
    model = _noisy(arm)
    value, gradients = nn.value_and_grad(model, training_loss)(model, recall, targets, prose, choices)
    assert math.isfinite(value.item())
    flat = dict(tree_flatten(gradients))
    assert any(mx.any(grad).item() for name, grad in flat.items() if name.startswith('blocks.'))
    assert any(mx.any(grad).item() for name, grad in flat.items() if name.startswith('attention.'))


def test_exchangeable_quartets_and_disjoint_seed_partitions():
    all_seeds = (*wave.DEV_SEEDS, *wave.CONTROL_SEEDS, *wave.KEY_BLIND_SEEDS, *wave.HELDOUT_SEEDS)
    assert len(set(all_seeds)) == len(all_seeds) == 16
    assert wave.HELDOUT_SEEDS == (9999001, 9999012, 9999023, 9999034, 9999045, 9999056, 9999067, 9999078)
    assert wave.DEV_SEEDS == (8887001, 8887012, 8887023)
    assert wave.CONTROL_SEEDS == (8887101, 8887112, 8887123) and wave.KEY_BLIND_SEEDS == (8887201, 8887212)
    assert not set(wave.FILLER).intersection(wave.KEYS + wave.VALUES + b':')
    assert wave.VOCAB == 1025
    rng = random.Random(59)
    for _ in range(32):
        query = rng.choice(wave.KEYS)
        tokens, ends, address, latest, stale = wave.episode(rng, 0, True, queried=query)
        assert len(tokens) == 159 and tokens[-2:] == [query, ord(':')]
        assert len(ends) == 12 and len(latest) == 8
        assert all(right - left >= 4 for left, right in zip(ends, ends[1:]))
        for end in ends:
            key, colon, value, period = tokens[end - 2:end + 2]
            assert key in wave.KEYS and colon == ord(':') and value in wave.VALUES and period == ord('.')
            assert 16 <= wave.QUERY - end <= 156
        assert ends[address] in latest and tokens[ends[address]] == wave.VALUES[0]
        assert stale in (1, 2, 3)
    assert wave.SETTINGS.updates in range(1200, 1601, 100) and wave.SETTINGS.learning_rate == 0.005
    assert wave.SETTINGS.betas == (0.9, 0.999) and wave.SETTINGS.epsilon == 1e-8
    assert wave.SETTINGS.bias_correction is False
    assert all(wave._state_budget(arm)[0] <= 1536 for arm in ARMS)


def test_registered_contrasts_and_family_sizes():
    pairwise = [(PRIMARY, REF), (PRIMARY, PURE), (COSINE, REF), (SPARSE, REF), (PRIMARY, COSINE),
                (PRIMARY, SPARSE), (REF, PURE), (ORACLE, PRIMARY), (ORACLE, REF)]
    assert [(left, right) for left, right, _ in wave.CONTRASTS[:9]] == pairwise
    assert [(left, right) for left, right, terms in wave.CONTRASTS[:9]] == [
        (terms[0][0], terms[1][0]) for _, _, terms in wave.CONTRASTS[:9]]
    assert [name for name, _, _ in wave.CONTRASTS[9:]] == [
        'cosine_main_effect', 'sparse_balance_main_effect', 'cosine_by_sparse_balance_interaction']
    assert len(wave.FAMILIES['recall']) == 8 and len(wave.CONTRASTS) * len(wave.FAMILIES['recall']) == 96
    assert wave.FAMILIES['prose'] == ('prose_bpb',) and len(wave.CONTRASTS) == 12


def test_factorial_effects_match_the_registered_cell_algebra():
    a0b0, a1b0, a0b1, a1b1 = 0.30, 0.45, 0.35, 0.80
    cell = {REF: a0b0, COSINE: a1b0, SPARSE: a0b1, PRIMARY: a1b1, PURE: 0.0, ORACLE: 0.0}
    by_name = {name: terms for name, _, terms in wave.CONTRASTS}
    value = lambda arm: cell[arm]
    assert wave.contrast_value(by_name['cosine_main_effect'], value) == pytest.approx(((a1b0 + a1b1) - (a0b0 + a0b1)) / 2)
    assert wave.contrast_value(by_name['sparse_balance_main_effect'], value) == pytest.approx(
        ((a0b1 + a1b1) - (a0b0 + a1b0)) / 2)
    assert wave.contrast_value(by_name['cosine_by_sparse_balance_interaction'], value) == pytest.approx(
        (a1b1 - a0b1) - (a1b0 - a0b0))
    assert wave.contrast_value(((PRIMARY, 1.0), (REF, -1.0)), value) == a1b1 - a0b0
    for name in ('cosine_main_effect', 'sparse_balance_main_effect', 'cosine_by_sparse_balance_interaction'):
        assert sum(weight for _, weight in by_name[name]) == 0.0
    # Additive cells have no interaction, and a pure main effect has no other main effect.
    additive = {REF: 0.1, COSINE: 0.3, SPARSE: 0.2, PRIMARY: 0.4}
    assert wave.contrast_value(by_name['cosine_by_sparse_balance_interaction'], additive.get) == pytest.approx(0.0)
    assert wave.contrast_value(by_name['sparse_balance_main_effect'], additive.get) == pytest.approx(0.1)


def test_projection_schedules_all_forty_eight_cells():
    rows = [{'seed': seed, 'arm': arm, 'wall_seconds': 10.0, 'train_seconds': 6.0}
            for seed in wave.DEV_SEEDS for arm in ARMS]
    assert wave.project_wall(rows, wave.PROBE_UPDATES * 2) == 384.0
    assert list(wave.HORIZONS) == [1200, 1300, 1400, 1500, 1600]
    with pytest.raises(ValidationError, match='all six arms'):
        wave.project_wall(rows[:-1], 1200)


def test_only_soft_kv_arms_use_the_lag_curriculum():
    schedule = wave.REGISTERED_CURRICULUM
    assert schedule == (64, 88, 156)
    for arm in ARMS:
        caps = tuple(wave.training_cap(arm, i, 1200, schedule) for i in (0, 299, 300, 659, 660, 1199))
        expected = (schedule[0],) * 2 + (schedule[1],) * 2 + (156,) * 2 if arm in SOFT_ARMS else (156,) * 6
        assert caps == expected
    rng = random.Random(42)
    for cap in schedule:
        for _ in range(20):
            _, ends, *_ = wave.episode(rng, 0, True, cap=cap)
            assert len(ends) == wave.BINDINGS and all(16 <= wave.QUERY - end <= cap for end in ends)
            assert all(right - left >= 4 for left, right in zip(ends, ends[1:]))
    with pytest.raises(ValidationError, match='invalid binding lag cap'):
        wave.episode(rng, 0, True, cap=40)


def test_registered_decisions_require_every_clause():
    names = (*wave.FAMILIES['recall'], 'prose_bpb')

    def entry(arm, baseline, metric, mean, holm, se=0.01):
        return {'arm': arm, 'baseline': baseline, 'metric': metric, 'mean_diff': mean, 'p_holm': holm,
                'df': 7, 'se_diff': se}

    def decisions(recall_mean, collapsed, holm=0.01, prose=-0.1):
        paired = [entry(PRIMARY, base, 'beyond_window', recall_mean, holm) for base in (PURE, REF)]
        paired += [entry(PRIMARY, base, 'prose_bpb', prose, 1.0) for base in (PURE, REF)]
        paired.append(entry(ORACLE, PRIMARY, 'beyond_window', 0.3, 0.01))
        arms = {PRIMARY: {'beyond_window': 0.7 if recall_mean > 0 else 0.3}}
        rows = [{'arm': PRIMARY, 'counts': {'beyond_window': {'correct': 10 if index < collapsed else 90, 'total': 100}}}
                for index in range(8)]
        return wave.registered_decisions(rows, arms, {'recall': paired[:2] + paired[4:], 'prose': paired[2:4]})

    assert names and decisions(0.4, 2)['primary_pass']
    assert not decisions(0.4, 3)['primary_pass']
    assert not decisions(0.4, 2, holm=0.2)['primary_pass']
    assert not decisions(0.4, 2, prose=0.2)['primary_pass']
    assert not decisions(-0.1, 0)['primary_pass']


def _artifact_paths(monkeypatch, root):
    monkeypatch.setattr(wave, 'ROOT', root)
    for field, name in [('LOCK', 'lock'), ('JOURNAL', 'journal.jsonl'), ('OUTPUT', 'held-out.json')]:
        monkeypatch.setattr(wave, field, root / name)


@pytest.fixture
def artifact_workspace():
    with tempfile.TemporaryDirectory(prefix='wave60-artifacts-') as temporary:
        workspace = Path(temporary)
        workspace.chmod(0o700)
        yield workspace


def test_recover_freeze_wraps_missing_root_and_malformed_lock(monkeypatch, artifact_workspace):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    with pytest.raises(wave.JournalError, match='execution lock'):
        wave.recover_freeze()
    with pytest.raises(wave.JournalError):
        wave.audit_journal(evidence=True)
    wave.ensure_root(root, create=True)
    with pytest.raises(wave.JournalError, match='execution lock'):
        wave.recover_freeze()
    wave.LOCK.write_bytes(b'{"pid":')
    wave.LOCK.chmod(0o600)
    with pytest.raises(wave.JournalError, match='execution lock'):
        wave.recover_freeze()
    wave.LOCK.write_bytes(wave._json(None))
    with pytest.raises(wave.JournalError, match='invalid execution lock'):
        wave.recover_freeze()


def test_exclusive_artifacts_repair_owner_bits_under_umask(monkeypatch, artifact_workspace):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    wave.ensure_root(root, create=True)
    freeze, control, dev = 'a' * 40, 'b' * 64, 'c' * 64
    wave.acquire_lock(wave.LOCK, freeze, control, dev)
    assert wave.recover_freeze()['freeze'] == freeze
    assert stat.S_IMODE(wave.ROOT.stat().st_mode) == 0o700
    assert stat.S_IMODE(wave.LOCK.stat().st_mode) == 0o600
    wave.write_json_excl(wave.OUTPUT, {'ready': True})
    assert stat.S_IMODE(wave.OUTPUT.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        wave.write_json_excl(wave.OUTPUT, {'ready': False})
    assert wave.OUTPUT.read_bytes() == wave._json({'ready': True})


class FalseyBoolProxy:
    __class__ = bool

    def __bool__(self):
        return False


@pytest.mark.parametrize('bad', [None, 0, 1, 'yes', FalseyBoolProxy()])
def test_verify_published_must_be_an_explicit_bool(bad):
    if type(bad) is FalseyBoolProxy:
        assert isinstance(bad, bool) and not bad
    with pytest.raises(TypeError, match='verify_published'):
        wave.audit_journal(evidence=True, verify_published=bad)
    with pytest.raises(TypeError, match='verify_published'):
        wave._audit_journal(evidence=True, verify_published=bad)
    with pytest.raises(TypeError, match='verify_published'):
        _runner()['_audit_exact_payload'](verify_published=bad)


def test_frozen_selection_rejects_drift_and_never_opens_calibration(monkeypatch):
    freeze, controls, calibration = 'a' * 40, 'b' * 64, 'c' * 64
    selection = {'updates': wave.MAX_UPDATES, 'b_gate': wave.B_GATE, 'lambda_bal': wave.LAMBDA_BAL,
                 'curriculum': wave.REGISTERED_CURRICULUM, 'projection': 1900.0}

    def prereg(*args):
        assert args == ('show', f'{freeze}:{wave.PREREG}')
        record = wave._json(selection).decode().strip()
        return (f'Controls LF SHA-256 `{controls}`\nCalibration LF SHA-256 `{calibration}`\n'
                f'Frozen selection `{record}`')

    def forbid(*args, **kwargs):
        pytest.fail('frozen selection opened a calibration artifact')

    monkeypatch.setattr(wave, '_git', prereg)
    monkeypatch.setattr(wave, '_read_artifact', forbid)
    monkeypatch.setattr(wave, '_verify_registered_controls', lambda _: None)
    assert wave._prereg_selection(freeze, controls, {}) == (calibration, 1900.0)
    for field, drift in (('curriculum', (68, 88, 156)), ('b_gate', -9.0), ('lambda_bal', 7.0), ('updates', 1100)):
        drifted = dict(selection, **{field: drift})
        selection_copy = selection.copy()
        selection.update(drifted)
        with pytest.raises(ValidationError, match='frozen constants differ'):
            wave._prereg_selection(freeze, controls, {})
        selection.clear()
        selection.update(selection_copy)


def test_default_audit_rejects_rehashed_evidence(monkeypatch, artifact_workspace):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    wave.ensure_root(root, create=True)
    freeze, control, dev, head = 'a' * 40, 'b' * 64, 'c' * 64, 'd' * 40
    wave.acquire_lock(wave.LOCK, freeze, control, dev)
    arm, seed = ARMS[0], 59
    monkeypatch.setattr(wave, 'MAX_JOURNAL_ROWS', 2)
    for name in ('verify_freeze_commit', '_validate_baseline',
                 '_verify_run_manifest'):
        monkeypatch.setattr(wave, name, lambda *args: None)
    monkeypatch.setattr(wave, '_prereg_selection', lambda *args: (dev, 20.0))
    monkeypatch.setattr(wave, 'summarize', lambda *args, **kwargs: {})
    baseline = {'bytes': 10}
    metadata = dict.fromkeys((
        'training_prose_sha256', 'scoring_prose_sha256', 'scoring_prose_records',
        'overlapping_scoring_records_excluded', 'training_documents', 'scoring_documents', 'bpe',
        'registered_controls', 'projected_wall_seconds',
    ))
    metadata.update(mode='held_out', freeze=freeze, workers=2, seeds=wave.HELDOUT_SEEDS,
                    settings=wave.asdict(wave.SETTINGS), wall_seconds=5.0, baselines=baseline,
                    controls_sha256=control, calibration_sha256=dev, factor_b=list(wave.REGISTERED_FACTOR_B),
                    projected_wall_seconds=20.0, curriculum=list(wave.REGISTERED_CURRICULUM))

    def write_pair(cell_wall):
        row = {'seed': seed, 'arm': arm, 'wall_seconds': cell_wall, 'baselines': baseline}
        journal = wave._json(row) + wave._json({'run_metadata': metadata})
        journal_sha = hashlib.sha256(journal).hexdigest()
        payload = wave._json(dict(metadata, rows=[row], summary={}, journal_sha256=journal_sha))
        for path, data in ((wave.JOURNAL, journal), (wave.OUTPUT, payload)):
            path.write_bytes(data)
            path.chmod(0o600)
        return journal_sha, hashlib.sha256(payload).hexdigest()

    journal_pin, payload_pin = write_pair(1.0)
    git = {
        ('rev-parse', 'HEAD'): head,
        ('rev-list', '--parents', '-n', '1', head): f'{head} {freeze}',
        ('diff', '--name-status', '--no-renames', freeze, head): f'A\t{wave.REPORT}',
        ('merge-base', '--is-ancestor', freeze, head): '',
        ('diff', '--name-only', freeze, head, '--', *wave.FREEZE_FILES): '',
        ('show', f'{head}:{wave.REPORT}'): f'- journal_sha256 `{journal_pin}`\n- payload_sha256 `{payload_pin}`',
    }
    monkeypatch.setattr(wave, '_git', lambda *args: git[args])
    read_private = wave._read_private
    reads = []

    def capture(path, limit):
        assert path not in reads, 'audit reopened evidence after reading its snapshot'
        reads.append(path)
        return read_private(path, limit)

    with monkeypatch.context() as patch:
        patch.setattr(wave, '_read_private', capture)
        assert wave.audit_journal(evidence=True)[1]['journal_sha256'] == journal_pin
    assert reads == [wave.LOCK, wave.JOURNAL, wave.OUTPUT]
    spoofed, _ = write_pair(2.0)
    with pytest.raises(wave.JournalError, match='published journal_sha256'):
        wave.audit_journal(evidence=True)
    assert wave.audit_journal(evidence=True, verify_published=False)[1]['journal_sha256'] == spoofed

    report_key = ('show', f'{head}:{wave.REPORT}')
    git[report_key] = git[report_key].replace(journal_pin, spoofed)
    with pytest.raises(wave.JournalError, match='published payload_sha256'):
        wave.audit_journal(evidence=True)

    git[report_key] = '- journal_sha256 `' + spoofed + '`'
    with pytest.raises(wave.JournalError, match='published payload_sha256'):
        wave.audit_journal(evidence=True)

    git[('rev-parse', 'HEAD')] = freeze
    git[('rev-list', '--parents', '-n', '1', freeze)] = f'{freeze} {wave.BASE}'
    with pytest.raises(wave.JournalError, match='report-only commit'):
        wave.audit_journal(evidence=True)


def _synthetic_rows(seeds):
    names = (*wave.FAMILIES['recall'],)
    rows = []
    for seed in seeds:
        for index, arm in enumerate(ARMS):
            hits = seed % 7 + index
            counts = {name: wave._count(hits, 64) for name in names}
            counts['beyond_window'] = wave._count(3 * hits, 192)
            total, backbone = wave._model_counts(arm)
            rows.append(dict(seed=seed, arm=arm, counts=counts, untrained=counts, params=total,
                             backbone_params=backbone, prose={'bytes': 128, 'nll_nats': 100 + (seed % 5) * index},
                             stream={'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': 1,
                                     'recurrent_peak_bytes': 1}))
    return rows


def test_exact_payload_reconstruction_uses_only_audit_snapshot(monkeypatch):
    exact = _runner()['_audit_exact_payload']
    seeds = tuple(range(1, 9))
    monkeypatch.setitem(exact.__globals__, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(wave, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(wave, '_validate_row', lambda *args, **kwargs: None)
    rows = _synthetic_rows(seeds)
    summary = wave.summarize(rows, seeds, wave.SETTINGS, held_out=True, expected_bytes=128, freeze='a' * 40)
    published = {'rows': rows, 'summary': summary}

    def forbid(*args, **kwargs):
        pytest.fail('audit reconstruction reopened an input')

    with monkeypatch.context() as patch:
        def snapshot(*, evidence, verify_published):
            assert evidence is True and verify_published is True
            for module, method in ((Path, 'open'), (builtins, 'open'), (os, 'open'), (subprocess, 'run'),
                                   (wave, '_git'), (wave, '_read_journal_file')):
                patch.setattr(module, method, forbid)
            return rows, published

        patch.setitem(exact.__globals__, 'audit_journal', snapshot)
        exact()
        exact(verify_published=True)


def test_independent_student_t_and_holm_match_runtime_to_1e_12():
    runner = _runner()
    tail, quadrature = runner['_incomplete_beta_t_tail'], runner['_quadrature_t_tail']
    rng = random.Random(59)
    statistics = [0.0, 1e-9, 0.3, 1.0, 2.364624251592785, 5.0, 12.5, 60.0, -3.1, -0.25]
    statistics += [rng.uniform(-9, 9) for _ in range(40)]
    for value in statistics:
        reference = wave.student_t_tail(value, 7)
        assert abs(tail(value, 7) - reference) <= 1e-12, value
        assert abs(quadrature(value, 7) - reference) <= 1e-12, value
    # The 95% critical value has a two-sided tail of exactly 0.05.
    assert abs(tail(wave.student_t_critical(0.05, 7), 7) - 0.05) <= 1e-12
    assert tail('inf', 7) == 0.0
    entries = [{'p_raw': p, 'df': 7, 'se_diff': 0.1, 'mean_diff': 0.2}
               for p in (0.001, 0.2, 0.04, 0.5, 0.0004)]
    adjusted = runner['_audit_holm'](entries)
    reference = wave.holm_bonferroni([dict(entry, t_stat=0.0) for entry in entries], alpha=wave.ALPHA)
    ours = sorted((item['p_raw'], item['p_holm']) for item in adjusted)
    theirs = sorted((item['p_raw'], item['p_holm']) for item in reference)
    assert all(abs(left[1] - right[1]) <= 1e-12 for left, right in zip(ours, theirs, strict=True))


@pytest.mark.parametrize('clock, error, trailer_written', [
    ((0.0, 0.0, 2400.0 + 1e-6), 'invalid payload wall_seconds', False),
    ((0.0, 0.0, 2399.9, 2400.0 + 1e-6), 'run exceeded its wall cap', False),
    ((0.0, 0.0, 2399.9, 2400.0, 2400.0 + 1e-6), 'before output publication', True),
    ((0.0, 0.0, 2399.9, 2400.0, 2400.0, 2400.0 + 1e-6), 'after output publication', True),
])
def test_over_cap_run_cannot_leave_trailer_or_publish(monkeypatch, artifact_workspace, clock, error, trailer_written):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    wave.ensure_root(root, create=True)
    archive = artifact_workspace / 'archive'
    archive.mkdir(mode=0o700)
    archive.chmod(0o700)
    controls = archive / 'controls.json'
    monkeypatch.setattr(wave, 'CONTROLS', controls)
    monkeypatch.setattr(wave.os, 'nice', lambda _: 10)
    freeze = 'a' * 40
    write_json = wave.write_json_excl
    journal_parts = []
    write_all = wave._write_all

    def capture(fd, data):
        journal_parts.append(data)
        write_all(fd, data)

    def publish(path, result, *, temporary):
        assert error == 'after output publication'
        write_json(path, result, temporary=temporary)
        assert path.is_file()

    class EmptyPool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    overrides = {
        '_read_artifact': lambda _: ({'key_blind': {}, 'cutoff_control': {}}, 'b' * 64),
        '_control_cells': lambda _: {},
        'verify_freeze': lambda _: None,
        '_prereg_selection': lambda *args: ('c' * 64, 20.0),
        '_read_prose': lambda split: dict.fromkeys(range(8), ()) if split == 'train' else {},
        '_heldout_prose': lambda *args: ({'a': (), 'b': ()}, 0),
        'Tokenizer': lambda _: type('Tokenizer', (), {'merges': ()})(),
        'fit_bpe': lambda _: (),
        'verify_reserved_tokens': lambda _: None,
        '_baseline_prose': lambda *args: {'bytes': 10},
        '_bpe_info': lambda *args: {},
        '_verify_heldout_corpus': lambda *args: None,
        'acquire_lock': lambda *args: None,
        'ProcessPoolExecutor': EmptyPool,
        'as_completed': lambda *args, **kwargs: (),
        'read_journal': lambda _: [],
        'summarize': lambda *args, **kwargs: {},
        '_write_all': capture,
        'write_json_excl': publish,
        'HELDOUT_SEEDS': (),
    }
    for name, value in overrides.items():
        monkeypatch.setattr(wave, name, value)
    ticks = iter(clock)
    monkeypatch.setattr(wave.time, 'perf_counter', lambda: next(ticks))
    with pytest.raises(ValidationError, match=error):
        wave.run_benchmark('held_out', 2, str(wave.OUTPUT), controls=str(controls),
                           freeze=freeze, lock=str(wave.LOCK))
    assert bool(journal_parts) == trailer_written
    assert wave.JOURNAL.read_bytes() == b''
    assert not wave.OUTPUT.exists()


def _fake_calibration(monkeypatch, artifact_workspace, recall, bpb=300.0):
    monkeypatch.setattr(wave.os, 'nice', lambda _: 10)
    published = {}
    for name, value in {
        '_read_prose': lambda split: {},
        '_check_disjoint': lambda *args: None,
        '_paragraphs': lambda _: [],
        'Tokenizer': lambda _: type('Tokenizer', (), {'merges': ()})(),
        'fit_bpe': lambda _: (),
        'verify_reserved_tokens': lambda _: None,
        'write_json_excl': lambda output, payload, **kwargs: published.update(payload),
    }.items():
        monkeypatch.setattr(wave, name, value)

    def fake_arm(job):
        seed, arm, settings, _, _, _, _, factor_b, schedule = job
        assert seed in wave.DEV_SEEDS and schedule == wave.REGISTERED_CURRICULUM
        assert settings.updates in (wave.PROBE_UPDATES, wave.CALIBRATION_UPDATES)
        assert arm == PRIMARY or settings.updates == wave.PROBE_UPDATES
        config = arm_config(arm, factor_b)
        counts = {'beyond_window': wave._count(recall(config), 200)}
        return {'seed': seed, 'arm': arm, 'config': config, 'counts': counts,
                'prose': {'bytes': 100, 'nll_nats': bpb(config) if callable(bpb) else bpb}, 'last_loss': 1.0,
                'wall_seconds': 1.0, 'train_seconds': 0.5}

    class SequentialPool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, jobs):
            return [function(job) for job in jobs]

    monkeypatch.setattr(wave, '_run_arm', fake_arm)
    monkeypatch.setattr(wave, 'ProcessPoolExecutor', SequentialPool)
    best = wave.run_calibration(2, str(artifact_workspace / 'calibration.json'))
    return best, published


def test_calibration_records_every_cell_and_selects_by_dev_recall(monkeypatch, artifact_workspace):
    best, published = _fake_calibration(
        monkeypatch, artifact_workspace,
        lambda config: 120 + (60 if (config['gate_offset'], config['lambda_bal']) == (-3.0, 0.25) else 0))
    assert (best['selected']['b_gate'], best['selected']['lambda_bal']) == (-3.0, 0.25)
    assert len(published['timing']) == 18 and len(published['search']) == 12 and len(published['table']) == 4
    assert [(row['b_gate'], row['lambda_bal']) for row in published['table']] == list(wave.CALIBRATION_GRID)
    assert published['horizon'] == 1600 and published['calibration_updates'] == 900
    assert list(published['projections']) == ['1200', '1300', '1400', '1500', '1600']
    assert {row['arm'] for row in published['search']} == {PRIMARY}
    with pytest.raises(ValidationError, match='--workers 2'):
        wave.run_calibration(1, str(artifact_workspace / 'other.json'))


def test_calibration_breaks_recall_ties_by_prose_then_grid_order(monkeypatch, artifact_workspace):
    best, _ = _fake_calibration(
        monkeypatch, artifact_workspace, lambda config: 150,
        lambda config: 300.0 - (5.0 if config['gate_offset'] == -3.0 else 0.0))
    assert (best['selected']['b_gate'], best['selected']['lambda_bal']) == (-3.0, 0.25)
    best, _ = _fake_calibration(monkeypatch, artifact_workspace, lambda config: 150)
    assert (best['selected']['b_gate'], best['selected']['lambda_bal']) == wave.CALIBRATION_GRID[0]


@pytest.mark.parametrize('name', [
    'docs/w61-d41-d49-i48-d52-cosine-sparse-balance-prereg.md', 'scripts/run_w61_cosine_sparse_balance.py',
    'src/tmt/model/w61_cosine_sparse_balance.py', 'src/tmt/runtime/w61_cosine_sparse_balance.py',
    'test/runtime/test_w61_cosine_sparse_balance.py', 'docs/w61-d41-d49-i48-d52-cosine-sparse-balance.md',
])
def test_registered_files_are_lf_bom_free_and_world_readable(name):
    path = wave.REPO / name
    assert name in (*wave.FREEZE_FILES, wave.REPORT)
    if not path.exists():
        pytest.skip('report-only file is added after the freeze')
    data = path.read_bytes()
    assert b'\r' not in data and not data.startswith(b'\xef\xbb\xbf') and data.endswith(b'\n')
    # The nobody checks need every registered file readable, whatever umask created the checkout.
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    listing = subprocess.run(['git', 'ls-files', '-s', '--', name], cwd=wave.REPO, capture_output=True,
                             encoding='utf-8')
    if listing.returncode == 0 and listing.stdout:
        assert listing.stdout.startswith('100644 ')
