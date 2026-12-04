"""Wave 58 causal math, split discipline and publication regressions."""

import builtins
import hashlib
import os
from pathlib import Path
import random
import runpy
import stat
import subprocess
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
import pytest

from tmt.model.w58_causal_shifted_delta_fwm import ARMS, DELTA_ARMS, SAME, SHIFTED, TokenModel
from tmt.runtime import w58_causal_shifted_delta_fwm as wave
from tmt.util.validation import ValidationError


def _max_abs(left, right):
    return mx.max(mx.abs(left - right)).item() if left.size else 0.0


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('dtype', [mx.float32, mx.float64], ids=['f32', 'f64'])
@pytest.mark.parametrize('sigma', [0.0, 0.5], ids=['init', 'noise'])
def test_future_influence_and_stream_equivalence(arm, dtype, sigma):
    mx.random.seed(58)
    model = TokenModel(arm)
    if sigma:
        model.update(tree_unflatten([
            (name, param + sigma * mx.random.normal(param.shape))
            for name, param in tree_flatten(model.trainable_parameters())
        ]))
    model.set_dtype(dtype)
    sample, supports, *_ = wave.episode(random.Random(58), 1, True, queried=ord('A'))
    occupied = {index for end in supports for index in range(end - 2, end + 2)}
    for index in [i for i in range(30) if i not in occupied][:4]:
        sample[index] = 300 + index
    tokens = mx.array(sample)
    hidden, trace = model.features(tokens[None], diagnostics=True)
    reference = dict(trace, logits=model.decode(hidden))
    for cut in (1, 24, 64, 104, 142, 158):
        changed = mx.concatenate([tokens[:cut], (tokens[cut:] + 71) % wave.VOCAB])
        hidden, trace = model.features(changed[None], diagnostics=True)
        observed = dict(trace, logits=model.decode(hidden))
        for name, value in reference.items():
            assert _max_abs(value[:, :cut], observed[name][:, :cut]) == 0.0, name
    state = model.initial_state()
    streamed = {name: [] for name in reference}
    for token in tokens:
        logits, state, trace = model.step(token, state, diagnostics=True)
        for name, value in dict(trace, logits=logits).items():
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


@pytest.mark.parametrize('arm', DELTA_ARMS)
def test_delta_step_old_value_decay_and_prefix_key(arm):
    attention = TokenModel(arm).attention
    hidden = mx.random.normal((1, 6, wave.DIM))
    sequence, beta, reads = attention.sequence(hidden)
    assert beta[0, 0].item() == 0
    assert not mx.any(sequence[0, 0]).item()
    state = attention.initial_state()
    for index, token in enumerate(hidden[0]):
        memory, previous, started = state
        key, query, value, gate = attention.project(token, previous, started)
        if arm != SAME and index:
            _, previous_query, _, _ = attention.project(previous, previous, mx.array(True))
            assert _max_abs(key, previous_query) == 0
        assert 0.98 <= attention.gamma().item() <= 1
        target = attention.gamma() * memory + gate * (value - memory @ key)[:, None] * key[None, :]
        state, _, read = attention.step(token, state)
        assert _max_abs(target, state[0]) < 1e-6
        assert _max_abs(target, sequence[0, index]) < 1e-6
        assert _max_abs(target @ query, reads[0, index]) < 1e-6


@pytest.mark.parametrize('arm', DELTA_ARMS)
def test_stream_accounts_for_delta_matrix_state(arm):
    stream = wave._stream(TokenModel(arm), [ord('a')] * wave.STREAM_TOKENS)
    associative, recurrent = wave._state_budget(arm)
    assert stream['attention_peak_bytes'] == associative == 569
    assert stream['recurrent_peak_bytes'] == recurrent
    assert stream['bank_slots_used'] == 0


def test_fixed_schedule_delta_arms_share_initial_weights():
    def parameters(arm):
        mx.random.seed(58)
        return dict(tree_flatten(TokenModel(arm).trainable_parameters()))

    same, shifted = parameters(SAME), parameters(SHIFTED)
    assert same.keys() - shifted.keys() == {'attention.q.weight'}
    assert all(_max_abs(param, same[name]) == 0 for name, param in shifted.items())


def test_exchangeable_quartets_and_disjoint_seed_partitions():
    all_seeds = (*wave.DEV_SEEDS, *wave.CONTROL_SEEDS, *wave.KEY_BLIND_SEEDS, *wave.HELDOUT_SEEDS)
    assert len(set(all_seeds)) == len(all_seeds)
    assert not set(wave.FILLER).intersection(wave.KEYS + wave.VALUES + b':')
    assert wave.VOCAB == 1025
    rng = random.Random(58)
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
    assert [wave.lag_cap(wave.PRIMARY, n) for n in (0, 200, 450, 700)] == [72, 72, 114, 156]
    assert all(wave.lag_cap(arm, 0) == 156 for arm in ARMS if arm != wave.PRIMARY)
    assert all(wave._state_budget(arm)[0] <= 1536 for arm in ARMS)


def _artifact_paths(monkeypatch, root):
    monkeypatch.setattr(wave, 'ROOT', root)
    for field, name in [('LOCK', 'lock'), ('JOURNAL', 'journal.jsonl'), ('OUTPUT', 'held-out.json')]:
        monkeypatch.setattr(wave, field, root / name)


def test_recover_freeze_wraps_missing_root_and_malformed_lock(monkeypatch, artifact_workspace):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    with pytest.raises(wave.JournalError, match='execution lock'):
        wave.recover_freeze()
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


@pytest.fixture
def artifact_workspace():
    with tempfile.TemporaryDirectory(prefix='wave58-artifacts-') as temporary:
        workspace = Path(temporary)
        workspace.chmod(0o700)
        yield workspace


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


def test_default_audit_rejects_rehashed_evidence(monkeypatch, artifact_workspace):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    wave.ensure_root(root, create=True)
    freeze, control, dev, head = 'a' * 40, 'b' * 64, 'c' * 64, 'd' * 40
    wave.acquire_lock(wave.LOCK, freeze, control, dev)
    arm, seed = ARMS[0], 58
    monkeypatch.setattr(wave, 'MAX_JOURNAL_ROWS', 2)
    for name in ('verify_freeze_commit', '_verify_prereg_pins', '_validate_baseline',
                 '_verify_run_manifest', '_verify_archived_dev'):
        monkeypatch.setattr(wave, name, lambda *args: None)
    monkeypatch.setattr(wave, 'summarize', lambda *args, **kwargs: {})
    baseline = {'bytes': 10}
    metadata = dict.fromkeys((
        'training_prose_sha256', 'scoring_prose_sha256', 'scoring_prose_records',
        'overlapping_scoring_records_excluded', 'training_documents', 'scoring_documents', 'bpe',
        'registered_controls', 'projected_wall_seconds',
    ))
    metadata.update(mode='held_out', freeze=freeze, workers=2, seeds=wave.HELDOUT_SEEDS,
                    settings=wave.asdict(wave.SETTINGS), wall_seconds=5.0, baselines=baseline,
                    controls_sha256=control, dev_sha256=dev)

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
    assert wave.audit_journal(evidence=True)[1]['journal_sha256'] == journal_pin
    spoofed, _ = write_pair(2.0)
    with pytest.raises(wave.JournalError, match='published journal_sha256'):
        wave.audit_journal(evidence=True)
    assert wave.audit_journal(evidence=True, verify_published=False)[1]['journal_sha256'] == spoofed

    report_key = ('show', f'{head}:{wave.REPORT}')
    git[report_key] = git[report_key].replace(journal_pin, spoofed)
    with pytest.raises(wave.JournalError, match='published payload_sha256'):
        wave.audit_journal(evidence=True)

    git[('rev-parse', 'HEAD')] = freeze
    git[('rev-list', '--parents', '-n', '1', freeze)] = f'{freeze} {wave.BASE}'
    with pytest.raises(wave.JournalError, match='report-only commit'):
        wave.audit_journal(evidence=True)


def test_exact_payload_reconstruction_uses_only_audit_snapshot(monkeypatch):
    runner = runpy.run_path(str(wave.REPO / 'scripts/run_w58_causal_shifted_delta_fwm.py'))
    exact = runner['_audit_exact_payload']
    seeds = tuple(range(1, 9))
    monkeypatch.setitem(exact.__globals__, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(wave, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(wave, '_validate_row', lambda *args, **kwargs: None)
    names = (*wave.FAMILIES['recall'],)
    rows = []
    for seed in seeds:
        for index, arm in enumerate(ARMS):
            hits = seed + index
            counts = {name: wave._count(hits, 64) for name in names}
            counts['beyond_window'] = wave._count(3 * hits, 192)
            total, backbone = wave._model_counts(arm)
            rows.append(dict(seed=seed, arm=arm, counts=counts, untrained=counts, params=total,
                             backbone_params=backbone, prose={'bytes': 128, 'nll_nats': 100 + seed * index},
                             stream={'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': 1,
                                     'recurrent_peak_bytes': 1}))
    summary = wave.summarize(rows, seeds, wave.SETTINGS, held_out=True, expected_bytes=128, freeze='a' * 40)
    published = {'rows': rows, 'summary': summary}

    def forbid(*args, **kwargs):
        pytest.fail('audit reconstruction reopened an input')

    with monkeypatch.context() as patch:
        def snapshot(*, evidence, verify_published):
            assert evidence and verify_published
            for module, method in ((Path, 'open'), (builtins, 'open'), (os, 'open'), (subprocess, 'run'),
                                   (wave, '_git'), (wave, '_read_journal_file')):
                patch.setattr(module, method, forbid)
            return rows, published

        patch.setitem(exact.__globals__, 'audit_journal', snapshot)
        exact()


@pytest.mark.parametrize('clock, error, trailer_written', [
    ((0.0, 0.0, 2400.0 + 1e-6), 'invalid payload wall_seconds', False),
    ((0.0, 0.0, 2399.9, 2400.0 + 1e-6), 'run exceeded its wall cap', False),
    ((0.0, 0.0, 2399.9, 2400.0, 2400.0 + 1e-6), 'before output publication', True),
])
def test_over_cap_run_cannot_leave_trailer_or_publish(monkeypatch, artifact_workspace, clock, error, trailer_written):
    root = artifact_workspace / 'private'
    _artifact_paths(monkeypatch, root)
    wave.ensure_root(root, create=True)
    archive = artifact_workspace / 'archive'
    archive.mkdir(mode=0o700)
    archive.chmod(0o700)
    controls, dev = archive / 'controls.json', archive / 'dev.json'
    monkeypatch.setattr(wave, 'CONTROLS', controls)
    monkeypatch.setattr(wave, 'DEVELOPMENT', dev)
    monkeypatch.setattr(wave.os, 'nice', lambda _: 10)
    freeze = 'a' * 40
    journal_parts = []
    write_all = wave._write_all

    def capture(fd, data):
        journal_parts.append(data)
        write_all(fd, data)

    def forbid(*args, **kwargs):
        pytest.fail('run attempted terminal publication after the wall cap')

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
        '_verify_prereg_pins': lambda *args: None,
        '_verify_dev_evidence': lambda *args: {'predicted_held_out_seconds': 20},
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
        'write_json_excl': forbid,
        'HELDOUT_SEEDS': (),
    }
    for name, value in overrides.items():
        monkeypatch.setattr(wave, name, value)
    ticks = iter(clock)
    monkeypatch.setattr(wave.time, 'perf_counter', lambda: next(ticks))
    with pytest.raises(ValidationError, match=error):
        wave.run_benchmark('held_out', 2, str(wave.OUTPUT), controls=str(controls), dev_artifact=str(dev),
                           freeze=freeze, lock=str(wave.LOCK))
    assert bool(journal_parts) == trailer_written
    assert wave.JOURNAL.read_bytes() == b''
    assert not wave.OUTPUT.exists()
