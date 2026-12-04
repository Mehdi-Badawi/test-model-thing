"""Wave 60 causal math, label-free objectives, split discipline and publication regressions."""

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
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import pytest

from tmt.model import w56_bpe_reshead_zero_pos_cue_symmetry as w56
from tmt.model.w60_decoupled_mem_bottleneck_curriculum import (
    ARMS, BASELINE, MEM_DECOUPLED, MEM_FULL, ORACLE, PRIMARY, PURE, SOFT_ARMS, TokenModel, training_loss,
)
from tmt.runtime import w60_decoupled_mem_bottleneck_curriculum as wave
from tmt.util.validation import ValidationError


def _max_abs(left, right):
    return mx.max(mx.abs(left - right)).item() if left.size else 0.0


def _runner():
    return runpy.run_path(str(wave.REPO / 'scripts/run_w60_decoupled_mem_bottleneck_curriculum.py'))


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
    reference = _parameters(BASELINE)
    for arm in (MEM_FULL, MEM_DECOUPLED, PRIMARY):
        other = _parameters(arm)
        assert other.keys() == reference.keys()
        assert all(_max_abs(value, other[name]) == 0 for name, value in reference.items()), arm
    counts = {arm: wave._model_counts(arm) for arm in ARMS}
    assert counts[PURE] == (31087, 1334)
    assert {counts[arm] for arm in ARMS if arm != PURE} == {(16988, 1459)}
    assert [wave._state_budget(arm)[0] for arm in ARMS] == [0, 1528, 1528, 1528, 1528, 1536]
    assert wave.gates_from_counts([counts[arm][0] for arm in ARMS], [counts[arm][1] for arm in ARMS])
    with pytest.raises(ValidationError, match='invalid registered total parameter counts'):
        wave.gates_from_counts([31087, 16988, 16988, 16988, 16989, 16988], [1334] + [1459] * 5)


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
    weight = 0.4
    losses = {arm: training_loss(_noisy(arm), recall, targets, prose, choices, memory_weight=weight)
              for arm in SOFT_ARMS}
    baseline = losses[BASELINE].item()
    assert baseline == w56.training_loss(_noisy(BASELINE), recall, targets, prose, choices).item()
    model = _noisy(PRIMARY)
    _, memory = model.features(recall, bottleneck=True)
    _, prose_memory = model.features(prose[:, :-1], bottleneck=True)
    terminal = nn.losses.cross_entropy(model.decode(memory[:, -1])[:, choices], targets, reduction='mean')
    prose_term = nn.losses.cross_entropy(model.decode(prose_memory), prose[:, 1:], reduction='mean',
                                         label_smoothing=w56.PROSE_SMOOTHING)
    recall_only = baseline + weight * w56.QUERY_WEIGHT * terminal.item()
    assert losses[MEM_DECOUPLED].item() == pytest.approx(recall_only, abs=1e-5)
    assert losses[PRIMARY].item() == losses[MEM_DECOUPLED].item()
    assert losses[MEM_FULL].item() == pytest.approx(recall_only + weight * w56.PROSE_WEIGHT * prose_term.item(), abs=1e-5)
    for arm in SOFT_ARMS:
        assert training_loss(_noisy(arm), recall, targets, prose, choices, memory_weight=0.0).item() == baseline
    for arm in (PURE, ORACLE):
        assert training_loss(_noisy(arm), recall, targets, prose, choices).item() == (
            w56.training_loss(_noisy(arm), recall, targets, prose, choices).item())


def test_decoupled_prose_never_enters_the_bottleneck(monkeypatch):
    recall, targets, prose, choices = _batch()
    calls = []
    memory_logits = TokenModel.memory_logits

    def observe(self, hidden):
        calls.append(hidden.shape)
        return memory_logits(self, hidden)

    monkeypatch.setattr(TokenModel, 'memory_logits', observe)
    for arm in (MEM_DECOUPLED, PRIMARY):
        calls.clear()
        training_loss(_noisy(arm), recall, targets, prose, choices)
        assert calls == [(3, w56.DIM)]
    calls.clear()
    training_loss(_noisy(MEM_FULL), recall, targets, prose, choices)
    assert calls == [(3, w56.DIM), (3, 8, w56.DIM)]
    source = inspect.getsource(training_loss)
    for forbidden in ('KEYS', 'VALUES', 'FILLER', 'BINDING', 'TERMINATOR', 'COLON', 'ord(', 'supports',
                      'teacher[', 'where(', 'mask'):
        assert forbidden not in source, forbidden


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


@pytest.mark.parametrize('arm', [MEM_FULL, MEM_DECOUPLED, PRIMARY])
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
    assert wave.HELDOUT_SEEDS == (9998001, 9998012, 9998023, 9998034, 9998045, 9998056, 9998067, 9998078)
    assert wave.DEV_SEEDS == (8886001, 8886012, 8886023)
    assert wave.CONTROL_SEEDS == (8886101, 8886112, 8886123) and wave.KEY_BLIND_SEEDS == (8886201, 8886212)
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
    assert wave.SETTINGS.updates in range(1200, 1801, 100) and wave.SETTINGS.learning_rate == 0.005
    assert wave.SETTINGS.betas == (0.9, 0.999) and wave.SETTINGS.epsilon == 1e-8
    assert wave.SETTINGS.bias_correction is False
    assert all(wave._state_budget(arm)[0] <= 1536 for arm in ARMS)


def test_registered_contrasts_and_family_sizes():
    assert wave.CONTRASTS == (
        (MEM_FULL, BASELINE), (MEM_DECOUPLED, MEM_FULL), (PRIMARY, MEM_DECOUPLED), (PRIMARY, MEM_FULL), (PRIMARY, BASELINE),
        (PRIMARY, PURE), (BASELINE, PURE), (ORACLE, PRIMARY), (ORACLE, BASELINE),
    )
    assert len(wave.FAMILIES['recall']) == 8 and len(wave.CONTRASTS) * len(wave.FAMILIES['recall']) == 72
    assert wave.FAMILIES['prose'] == ('prose_bpb',)
    assert ARMS == ('pure_gdn_untied', 'reshead_soft_kv_s16_baseline', 'reshead_soft_kv_s16_mem_full',
                    'reshead_soft_kv_s16_mem_decoupled', 'reshead_soft_kv_s16_mem_decoupled_curr',
                    'sup_inplace_s16_reshead')


def test_projection_schedules_all_forty_eight_cells():
    rows = [{'seed': seed, 'arm': arm, 'wall_seconds': 10.0, 'train_seconds': 6.0}
            for seed in wave.DEV_SEEDS for arm in ARMS]
    assert wave.project_wall(rows, wave.PROBE_UPDATES * 2) == 384.0
    with pytest.raises(ValidationError, match='all six arms'):
        wave.project_wall(rows[:-1], 1200)


@pytest.mark.parametrize('schedule', wave.CURRICULUM_GRID)
def test_only_primary_uses_the_lag_curriculum(schedule):
    for arm in ARMS:
        caps = tuple(wave.training_cap(arm, i, 1200, schedule) for i in (0, 299, 300, 659, 660, 1199))
        expected = (schedule[0],) * 2 + (schedule[1],) * 2 + (156,) * 2 if arm == PRIMARY else (156,) * 6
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
        paired = [entry(PRIMARY, base, 'beyond_window', recall_mean, holm) for base in (PURE, BASELINE)]
        paired += [entry(PRIMARY, base, 'prose_bpb', prose, 1.0) for base in (PURE, BASELINE)]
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
    selection = {'updates': wave.MAX_UPDATES, 'weights': wave.REGISTERED_WEIGHTS,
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
    selection['curriculum'] = (68, 88, 156)
    with pytest.raises(ValidationError, match='frozen constants differ'):
        wave._prereg_selection(freeze, controls, {})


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
                    controls_sha256=control, calibration_sha256=dev, weights=list(wave.REGISTERED_WEIGHTS),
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


def test_calibration_records_every_cell_and_selects_by_dev_recall(monkeypatch, artifact_workspace):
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
        seed, arm, settings, _, _, _, _, weights, schedule = job
        assert seed in wave.DEV_SEEDS
        assert settings.updates == wave.PROBE_UPDATES or arm == PRIMARY
        hits = 120 + (60 if weights == (0.5,) and schedule == wave.CURRICULUM_GRID[1] else 0)
        counts = {'beyond_window': wave._count(hits, 200)}
        return {'seed': seed, 'arm': arm, 'weights': list(weights), 'counts': counts,
                'prose': {'bytes': 100, 'nll_nats': 300.0}, 'last_loss': 1.0, 'wall_seconds': 1.0, 'train_seconds': 0.5}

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
    assert best['selected']['weight'] == 0.5
    assert best['selected']['curriculum'] == list(wave.CURRICULUM_GRID[1])
    assert len(published['timing']) == len(published['search']) == 18 and len(published['table']) == 6
    assert published['horizon'] == 1800
    with pytest.raises(ValidationError, match='--workers 2'):
        wave.run_calibration(1, str(artifact_workspace / 'other.json'))
