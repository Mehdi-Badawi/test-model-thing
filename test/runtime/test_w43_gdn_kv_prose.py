import errno
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import subprocess
import sys

import mlx.core as mx
import pytest

from tmt.model.w43_gdn_kv_prose import ARMS, ByteModel, enforce_spread, parameter_count, training_loss
from tmt.model import w43_gdn_kv_prose as architecture
from tmt.runtime import w43_gdn_kv_prose as wave
from tmt.util.validation import ValidationError


@pytest.fixture
def cli_main():
    spec = importlib.util.spec_from_file_location('w43_cli', wave.REPO / 'scripts/run_w43_gdn_kv_prose.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.mark.parametrize('arm', ARMS)
def test_exact_future_mask_and_streaming_parity(arm):
    mx.random.seed(11)
    model = ByteModel(arm)
    tokens = mx.array(random.Random(19).choices(range(257), k=98))
    changed = (tokens + 1) % 257
    logits = model(tokens[None, :])[0]
    # Check every proper prefix, crossing the window and multiple bank chunks.
    positions = mx.arange(tokens.size)
    prefix = positions[None, :] <= positions[:, None]
    counterfactuals = mx.where(prefix, tokens[None, :], changed[None, :])
    differences = mx.where(prefix[..., None], model(counterfactuals) - logits[None, :, :], 0.0)
    assert mx.max(mx.abs(differences)).item() == 0.0

    state = model.initial_state()
    peak = 0
    for index in range(tokens.size):
        step, state = model.step(tokens[index], state)
        mx.eval(step, state)
        assert mx.max(mx.abs(step - logits[index])).item() < 1e-5
        peak = max(peak, wave._array_bytes(state[2]))
    assert peak == {
        'pure_gdn': 0, 'gdn_salience_kv': 1524, 'tmt0_swa': 2656,
        'tmt0_swa_salience_kv': 4128, 'tmt0_global_attn': 7936,
        'tmt0_linear_attn_salience_kv': 4568,
    }[arm]


@pytest.mark.parametrize('backbone_only,expected', [
    (True, (2572, 2594, 2544, 2592, 2544, 2592)),
    (False, (15213, 15235, 15185, 15233, 15185, 15233)),
])
def test_actual_parameter_spread(backbone_only, expected):
    counts = tuple(parameter_count(ByteModel(arm), backbone_only=backbone_only) for arm in ARMS)
    assert counts == expected
    assert (max(counts) - min(counts)) / min(counts) <= 0.02
    assert enforce_spread(counts) <= 0.02
    assert enforce_spread([100] * 5 + [102]) == 0.02
    with pytest.raises(ValidationError, match='2.00%'):
        enforce_spread([100] * 5 + [103])


def test_preregistration_matches_registered_constants():
    prereg = (wave.REPO / wave.PREREG).read_text(encoding='utf-8')
    names = ('HELDOUT_SEEDS', 'DEV_SEEDS', 'LAGS', 'TRAIN_JITTER', 'QUERY', 'SUPPORT_STRIDE',
             'GATE_LAGS', 'MIN_TRAINED_RECALL', 'MAX_CONTROL_RECALL', 'MIN_PROSE_GAIN',
             'RATE_TOLERANCE', 'STREAM_BYTES', 'ALPHA', 'SMOOTHING')
    model_names = ('DIM', 'EMBEDDING_SCALE', 'PREVIOUS_WEIGHT', 'GDN_RANK', 'SPREAD', 'WINDOW', 'KEY_DIM',
                   'SLOTS', 'BANK_CHUNK', 'QUERY_WEIGHT', 'PROSE_WEIGHT', 'ADDRESS_WEIGHT', 'SALIENCE_WEIGHT',
                   'MAX_PARAM_SPREAD')
    for module, constants in ((wave, names), (architecture, model_names)):
        for name in constants:
            value = getattr(module, name)
            literal = '1e-9' if name == 'RATE_TOLERANCE' else str(value)
            assert f'`{name} = {literal}`' in prereg
    settings = wave.SETTINGS
    assert (f'{settings.updates} Adam updates with learning rate {settings.learning_rate}, '
            f'betas {settings.betas}, epsilon 1e-8, and bias correction off') in prereg
    assert settings.epsilon == 1e-8 and not settings.bias_correction
    assert f'{settings.recall_batch} recall episodes and {settings.prose_batch} prose excerpts' in prereg
    assert f'{settings.prose_window + 1}-byte excerpt' in prereg
    assert f'{settings.per_lag} probes per lag and seed' in prereg
    assert f'batches of {wave.RECALL_EVAL_BATCH}' in prereg
    assert f'[{wave.HELDOUT_SECONDS[0]}, {wave.HELDOUT_SECONDS[1]}]' in prereg
    for i, (arm, baseline) in enumerate(wave.CONTRASTS, start=1):
        assert f'{i}. `{arm}` − `{baseline}`' in prereg


@pytest.mark.parametrize('lag,jitter', tuple(zip(wave.LAGS, wave.TRAIN_JITTER, strict=True)))
def test_random_binding_and_exact_target_span(lag, jitter):
    rng = random.Random(11)
    seen = set()
    for span in (lag - jitter, lag, lag + jitter):
        for target in range(len(wave.VALUES)):
            for _ in range(8):
                tokens, supports, queried = wave.episode(rng, span, target)
                assert len(tokens) == wave.QUERY + 1
                assert all(1 <= slot < wave.QUERY - 1 for slot in supports)
                assert {tokens[slot] for slot in supports} == set(wave.VALUES)
                assert {tokens[slot - 1] for slot in supports} == set(wave.KEYS)
                assert supports[queried] == wave.QUERY - span
                assert tokens[supports[queried]] == wave.VALUES[target]
                assert tokens[supports[queried] - 1] == tokens[-1]
                assert tokens[-2] == wave.QUERY_MARKER
                seen.add((tokens[-1], queried))
    assert len(seen) == 16


@pytest.mark.parametrize('arm', ARMS)
def test_objective_has_finite_gradients(arm):
    import mlx.nn as nn

    mx.random.seed(11)
    model = ByteModel(arm)
    rng = random.Random(11)
    recall, supports, address_targets = zip(*(wave.episode(rng, lag, i)
                                               for i, lag in enumerate(wave.LAGS)), strict=True)
    prose = mx.array([list(b'The station opened early for the morning train.\n')] * 4)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array(recall), mx.arange(4), prose, mx.array(list(wave.VALUES)),
        mx.array(supports), mx.array(address_targets),
    )
    assert mx.isfinite(loss).item()
    if arm.endswith('_salience_kv'):
        assert mx.max(mx.abs(gradients['attention']['sal_cur']['weight'])).item() > 0
    if arm != 'pure_gdn':
        assert mx.max(mx.abs(gradients['attention']['k_prev']['weight'])).item() > 0


@pytest.mark.parametrize('surrogate', ['\ud800', '\udc80', '\udcff', '\udfff'], ids=['d800', 'dc80', 'dcff', 'dfff'])
@pytest.mark.parametrize('argument', ['out', 'lock'])
def test_surrogates_rejected_in_cli_and_raw_preflight(surrogate, argument, monkeypatch, forbid_call,
                                                      cli_main, capsys, tmp_path):
    raw = f'/var/tmp/artifact{surrogate}.json'
    monkeypatch.setattr(wave.os, 'fsencode', forbid_call)
    with pytest.raises(ValidationError, match='path contains a UTF-16 surrogate'):
        (wave.preflight_output if argument == 'out' else wave.resolve_pinned_lock)(raw)
    if argument == 'out':
        args = ['--mode', 'dev', '--workers', '1', '--out', raw]
    else:
        # Skip path probing of the separate valid output to isolate the lock path check.
        monkeypatch.setattr(wave, 'preflight_output', lambda _: (wave.OUTPUT, tmp_path / 'stage'))
        args = ['--mode', 'held_out', '--workers', '4', '--out', str(wave.OUTPUT), '--lock', raw]
    with pytest.raises(SystemExit) as exc:
        cli_main(args)
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert 'error: path contains a UTF-16 surrogate' in stderr
    assert 'Traceback' not in stderr


@pytest.mark.parametrize('escaped', [b'\x80', b'\xff'])
def test_cli_rejects_actual_surrogateescaped_argv(escaped):
    proc = subprocess.run(
        [os.fsencode(sys.executable), os.fsencode(wave.REPO / 'scripts/run_w43_gdn_kv_prose.py'),
         b'--mode', b'dev', b'--workers', b'1', b'--out', b'/var/tmp/' + escaped],
        capture_output=True,
    )
    assert proc.returncode == 2
    assert b'error: path contains a UTF-16 surrogate' in proc.stderr
    assert b'Traceback' not in proc.stderr


@pytest.mark.parametrize('raw', ['/', '.'])
def test_leafless_every_entry(raw, monkeypatch, forbid_call, cli_main, capsys):
    monkeypatch.setattr(Path, 'with_name', forbid_call)
    for call in (lambda: wave.preflight_output(raw), lambda: wave.write_json_excl(raw, {}),
                 lambda: wave.publish(raw, '/stage', b'{}'), lambda: wave.resolve_pinned_lock(raw)):
        with pytest.raises(ValidationError, match='must name a file'):
            call()
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--out', raw, '--workers', '4', '--lock', '/already-held'])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert 'error: path must name a file' in stderr
    assert 'Traceback' not in stderr


def test_raw_path_length_precedes_normalization(monkeypatch, forbid_call):
    monkeypatch.setattr(wave, 'Path', forbid_call)
    with pytest.raises(ValidationError, match='raw path exceeds 4095'):
        wave.preflight_output('/' * 4094 + 'é.json')


def test_sibling_byte_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(wave, '_PATH_MAX', len(os.fsencode(tmp_path / 'a')))
    with pytest.raises(ValidationError, match='artifact path exceeds'):
        wave.preflight_output(str(tmp_path / 'a'), nonce='0' * 16)


def test_resolved_byte_budget(tmp_path, monkeypatch):
    raw = str(tmp_path / 'result.json')
    monkeypatch.setattr(Path, 'resolve', lambda _: Path('/' + 'é' * 2048))
    with pytest.raises(ValidationError, match='resolved path exceeds 4095'):
        wave.preflight_output(raw)


@pytest.mark.parametrize('name', ['.w40tmp', '.w43tmp', '.w43tmp.0123456789abcdef'])
def test_existing_reserved_destination_is_checked(tmp_path, name):
    output = tmp_path / name
    output.write_bytes(b'existing')
    with pytest.raises(FileExistsError, match='artifact already exists'):
        wave.write_json_excl(output, {'new': True})
    assert output.read_bytes() == b'existing'


def test_exclusive_stage_collision_does_not_remove_owner(tmp_path):
    output, stage = wave.preflight_output(str(tmp_path / 'result.json'))
    stage.write_bytes(b'other owner')
    with pytest.raises(FileExistsError):
        wave.write_json_excl(output, {'new': True}, temporary=stage)
    assert stage.read_bytes() == b'other owner'
    assert not output.exists()


def test_directory_fsync_eio_propagates(tmp_path, monkeypatch):
    output, stage = wave.preflight_output(str(tmp_path / 'result.json'))
    real_fsync = wave.os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, 'directory sync failed')
        real_fsync(fd)

    monkeypatch.setattr(wave.os, 'fsync', fail_directory)
    with pytest.raises(OSError, match='directory sync failed') as exc:
        wave.write_json_excl(output, {'ok': True}, temporary=stage)
    assert exc.value.errno == errno.EIO
    assert json.loads(output.read_bytes()) == {'ok': True}
    assert not stage.exists()


def test_exclusive_lock_and_unlocked_prose(monkeypatch, forbid_call, tmp_path):
    lock = tmp_path / 'held_out_w43.lock'
    monkeypatch.setattr(wave, 'LOCK', lock)
    monkeypatch.setattr(wave, '_git', forbid_call)
    wave.acquire_lock(lock, 'first')
    with pytest.raises(FileExistsError):
        wave.acquire_lock(lock, 'second')
    assert json.loads(lock.read_bytes())['freeze'] == 'first'
    with pytest.raises(ValidationError, match='requires the acquired freeze lock'):
        wave._heldout_prose(lock, 'second', (), ())


def test_heldout_prose_filters_shared_sentences_after_lock(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w43.lock'
    monkeypatch.setattr(wave, 'LOCK', lock)
    wave.acquire_lock(lock, FREEZE)
    fresh = 'The held-out paragraph contains a distinct sentence. ' * 6
    monkeypatch.setattr(wave, '_read_prose', lambda _: ('Training sentence. Different sentence.', fresh))
    assert wave._heldout_prose(lock, FREEZE, ('Training sentence.',), ()) == ((fresh,), 1)


def test_dev_cannot_open_heldout_prose(monkeypatch, forbid_call, tmp_path):
    monkeypatch.setattr(wave, 'ROOT', tmp_path)
    monkeypatch.setattr(wave, 'OUTPUT', tmp_path / 'held_out.json')
    monkeypatch.setattr(wave, '_heldout_prose', forbid_call)
    with pytest.raises(ValidationError, match='reserved for the held-out run'):
        wave.run('dev', 4, str(wave.OUTPUT))


def test_integer_counts_and_float32_compatible_rates():
    exact = 2 / 12
    f32 = struct.unpack('!f', struct.pack('!f', exact))[0]
    row = {'correct': 2, 'total': 12}
    assert abs(f32 - exact) > wave.RATE_TOLERANCE
    assert wave._valid_rate(dict(row, rate=exact), 12)
    assert wave._valid_rate(dict(row, rate=f32), 12)
    assert not wave._valid_rate(dict(row, rate=f32 + 1e-10), 12)
    assert not wave._valid_rate(dict(row, rate=exact + 1.1e-9), 12)
    assert not wave._valid_rate(dict(row, correct=2.0, rate=exact), 12)
    assert not wave._valid_rate(dict(row, total=12.0, rate=exact), 12)
    assert not wave._valid_rate(dict(row, correct=True, rate=1/12), 12)
    assert not wave._valid_rate(dict(row, rate=True), 12)
    assert not wave._valid_rate(dict(row, rate=float('nan')), 12)


FREEZE = 'a' * 40


def make_row(seed, arm, *, mode='held_out', freeze=FREEZE, scored_bytes=100):
    index = ARMS.index(arm)
    seed_index = wave.HELDOUT_SEEDS.index(seed) if mode == 'held_out' else 0
    hits = 32 + (seed_index + 1) * index
    capacity = architecture.SLOTS if arm.endswith('_salience_kv') else 0
    return {
        'seed': seed, 'arm': arm, 'params': 100, 'backbone_params': 50, 'mode': mode,
        'freeze': freeze, 'status': 'complete', 'wall_seconds': 100,
        'counts': {str(lag): {'correct': hits, 'total': 128, 'rate': hits / 128} for lag in wave.LAGS},
        'untrained': {str(lag): {'correct': 32, 'total': 128, 'rate': 0.25} for lag in wave.LAGS},
        'prose': {'bytes': scored_bytes, 'nll_nats': 600 + index * (seed_index + 1)},
        'stream': {'tokens': 256, 'seconds': 1 + index, 'attention_peak_bytes': index,
                   'recurrent_peak_bytes': 12},
        'bank': {'capacity': capacity, 'used': capacity}, 'reader': {'kind': wave.READER_KINDS[arm]},
        'baselines': {'bytes': scored_bytes, 'unigram_nll_nats': 400, 'bigram_nll_nats': 350},
    }


def test_journal_rederives_estimates_and_registers_holm_families():
    rows = [make_row(seed, arm) for seed in wave.HELDOUT_SEEDS for arm in ARMS]
    options = dict(held_out=True, expected_bytes=100, freeze=FREEZE)
    summary = wave.summarize(rows, wave.HELDOUT_SEEDS, wave.SETTINGS, **options)
    assert summary['arms']['pure_gdn']['recall@16'] == 0.25
    assert summary['arms']['pure_gdn']['stream_tok_s'] == 256
    assert len(summary['families']['recall']) == 40
    assert len(summary['families']['prose']) == 10
    assert {(row['arm'], row['baseline']) for row in summary['families']['prose']} == set(wave.CONTRASTS)
    first = summary['families']['recall'][0]
    assert first['df'] == 7
    assert first['per_seed_diffs'] == [-2 * i / 128 for i in range(1, 9)]
    assert first['mean_diff'] == -9 / 128
    assert first['sd_diff'] == pytest.approx(2 * math.sqrt(6) / 128)
    assert first['t_stat'] == pytest.approx(-3 * math.sqrt(3))
    assert first['p_raw'] == pytest.approx(0.0012583202338, abs=1e-12)
    assert first['p_holm'] == pytest.approx(first['p_raw'] * 40)
    rows[0]['counts']['16']['rate'] = 0.375
    with pytest.raises(ValidationError, match='journal recall counts or rate'):
        wave.summarize(rows, wave.HELDOUT_SEEDS, wave.SETTINGS, **options)


@pytest.mark.parametrize('key,value,diagnostic', [
    ('bank', None, 'journal bank must be an object'),
    ('bank', [], 'journal bank must be an object'),
    ('reader', None, 'journal reader must be an object'),
    ('reader', 'bank', 'journal reader must be an object'),
    ('params', None, 'invalid journal parameter counts'),
    ('status', 'pending', 'invalid journal status'),
    ('mode', 'dev', 'invalid journal mode'),
    ('freeze', 'bad', 'invalid journal freeze'),
    ('bank', {'capacity': 0, 'used': 1}, 'invalid journal bank slot counts'),
    ('stream', {'tokens': 256.0, 'seconds': 1}, 'invalid journal streaming counts'),
])
def test_malformed_journal_exits_cleanly(key, value, diagnostic, tmp_path, cli_main, capsys):
    row = make_row(wave.HELDOUT_SEEDS[0], ARMS[0])
    if key == 'params':
        del row[key]
    else:
        row[key] = value
    journal = tmp_path / 'rows.jsonl'
    journal.write_bytes(wave._json(row))
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'audit', '--freeze', FREEZE, '--journal', str(journal)])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.splitlines()[-1] == f'run_w43_gdn_kv_prose.py: error: {diagnostic}'
    assert 'Traceback' not in stderr


@pytest.mark.parametrize('arm,expected', tuple(zip(ARMS, (0, 1524, 2656, 4128, 20576, 4568), strict=True)))
def test_stream_reports_peak_bytes(arm, expected):
    result = wave._stream(ByteModel(arm), ('The stream crosses the window and the bank boundary. ' * 6,))
    assert result['tokens'] == 256
    assert result['attention_peak_bytes'] == expected
    assert result['bank_slots_used'] == (architecture.SLOTS if arm.endswith('_salience_kv') else 0)
    assert result['recurrent_peak_bytes'] == {'pure_gdn': 384, 'gdn_salience_kv': 240}.get(arm, 288)


def test_smoothed_baselines_fit_only_training_records():
    baseline = wave._baseline_prose(('ab', 'aa'), ('az',))
    assert baseline['bytes'] == 2
    assert baseline['unigram_nll_nats'] == pytest.approx(math.log(134 / 0.5) + math.log(134 / 2.5))
    assert baseline['bigram_nll_nats'] == pytest.approx(math.log(131 / 0.5) + math.log(128 / 0.5))


@pytest.mark.parametrize('case,diagnostic', [
    ('sha', 'freeze must be a full SHA'),
    ('parent', 'HEAD must be the supplied direct child of the pinned base'),
    ('diff', 'freeze must contain exactly the five registered additions'),
    ('dirty', 'freeze checkout must be clean'),
    ('clean', None),
])
def test_verify_freeze(case, diagnostic, monkeypatch):
    results = {
        'rev-list': f'{FREEZE} {wave.BASE}' if case != 'parent' else FREEZE,
        'diff': '\n'.join(f'A\t{path}' for path in wave.FREEZE_FILES) if case != 'diff' else 'M\tREADME.md',
        'status': '' if case != 'dirty' else ' M README.md',
    }
    monkeypatch.setattr(wave, '_git', lambda cmd, *_: results[cmd])
    if diagnostic:
        with pytest.raises(ValidationError, match=diagnostic):
            wave.verify_freeze('bad' if case == 'sha' else FREEZE)
    else:
        wave.verify_freeze(FREEZE)


@pytest.mark.parametrize('case', ['success', 'missing', 'failure'])
def test_git_discovery(case, monkeypatch, forbid_call):
    def which(name):
        assert name == 'git'
        return None if case == 'missing' else '/test/bin/git'

    def invoke(args, **kwargs):
        assert args == ['/test/bin/git', 'show', 'blob']
        assert kwargs == {'cwd': wave.REPO, 'capture_output': True, 'encoding': 'utf-8'}
        return subprocess.CompletedProcess(args, int(case == 'failure'), ' result\n', ' failure\n')

    monkeypatch.setattr(wave.shutil, 'which', which)
    monkeypatch.setattr(wave.subprocess, 'run', forbid_call if case == 'missing' else invoke)
    if case == 'success':
        assert wave._git('show', 'blob') == 'result'
    else:
        diagnostic = 'git executable unavailable' if case == 'missing' else 'git show failed: failure'
        with pytest.raises(ValidationError, match=diagnostic):
            wave._git('show', 'blob')


@pytest.mark.parametrize('case', ['missing', 'safe', 'write', 'foreign', 'symlink', 'file'])
def test_artifact_root_security(case, tmp_path, monkeypatch):
    root = tmp_path / 'root'
    if case == 'file':
        root.touch()
    elif case == 'symlink':
        root.symlink_to(tmp_path, target_is_directory=True)
    elif case != 'missing':
        root.mkdir(mode=0o755)
        root.chmod(0o755)
        if case == 'write':
            root.chmod(0o775)
        if case == 'foreign':
            monkeypatch.setattr(wave.os, 'geteuid', lambda: root.stat().st_uid + 1)
    if case in ('missing', 'safe'):
        wave.ensure_root(root)
        assert stat.S_IMODE(root.stat().st_mode) == (0o700 if case == 'missing' else 0o755)
    else:
        with pytest.raises(ValidationError, match='artifact root must be a non-symlink directory'):
            wave.ensure_root(root)


def test_cli_rejects_insecure_root_before_freeze_or_lock(tmp_path, monkeypatch, forbid_call, cli_main, capsys):
    root = tmp_path / 'root'
    root.mkdir()
    root.chmod(0o722)
    output, lock = root / 'held_out.json', root / 'held_out_w43.lock'
    monkeypatch.setattr(wave, 'ROOT', root)
    monkeypatch.setattr(wave, 'OUTPUT', output)
    monkeypatch.setattr(wave, 'LOCK', lock)
    monkeypatch.setattr(wave, 'verify_freeze', forbid_call)
    monkeypatch.setattr(wave, 'acquire_lock', forbid_call)
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--workers', '4', '--out', str(output), '--lock', str(lock)])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.splitlines()[-1] == (
        'run_w43_gdn_kv_prose.py: error: artifact root must be a non-symlink directory '
        'owned by the effective user and not group/world writable'
    )
    assert 'Traceback' not in stderr


def test_unlink_error_does_not_mask_publication_failure(tmp_path, monkeypatch):
    output, stage = wave.preflight_output(str(tmp_path / 'result.json'))

    def cannot_link(*_):
        raise OSError(errno.EIO, 'link failed')

    def cannot_unlink(*_):
        raise OSError(errno.EACCES, 'unlink failed')

    monkeypatch.setattr(wave.os, 'link', cannot_link)
    monkeypatch.setattr(Path, 'unlink', cannot_unlink)
    with pytest.raises(OSError, match='link failed'):
        wave.publish(output, stage, b'{}')
    assert stage.exists() and not output.exists()


def test_mocked_run_uses_dev_only(tmp_path, monkeypatch, forbid_call):
    from concurrent.futures import Future

    seen = []

    def prose(split):
        seen.append(split)
        return ('One training paragraph.',) if split == 'train' else ('A separate dev paragraph.',)

    class Pool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 4 and mp_context.get_start_method() == 'spawn'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def submit(self, fn, job):
            assert fn is wave._run_arm
            seed, arm, settings, train, dev = job
            assert seed == 11 and settings == wave.SETTINGS
            assert train == ('One training paragraph.',) and dev == ('A separate dev paragraph.',)
            future = Future()
            future.set_result(make_row(seed, arm, mode='dev', freeze=None, scored_bytes=len(dev[0])))
            return future

    monkeypatch.setattr(wave, '_read_prose', prose)
    monkeypatch.setattr(wave, '_heldout_prose', forbid_call)
    monkeypatch.setattr(wave, 'acquire_lock', forbid_call)
    monkeypatch.setattr(wave, 'ProcessPoolExecutor', Pool)
    output = tmp_path / 'dev.json'
    result = wave.run('dev', 4, str(output))
    assert seen == ['train', 'dev']
    assert json.loads(output.read_bytes()) == json.loads(wave._json(result))
    assert len(result['rows']) == 6 and result['journal_sha256'] is None
