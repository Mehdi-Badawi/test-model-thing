from concurrent.futures import Future
from dataclasses import replace
import errno
import hashlib
import importlib.util
import json
import math
import os
import stat
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import pytest

import tmt.model.w41_swa_alternatives as model
import tmt.runtime.w41_swa_alternatives as run
from tmt.util.validation import ValidationError


@pytest.mark.parametrize('arm', model.ARMS)
def test_causal_future_token_invariance(arm):
    mx.random.seed(11)
    byte_model = model.ByteModel(arm)
    tokens = mx.random.randint(0, 257, (2, 136))
    for cut in (16, 32, 65, 129):
        changed = mx.concatenate([tokens[:, :cut], (tokens[:, cut:] + 13) % 257], axis=1)
        left = byte_model(tokens)[:, :cut]
        right = byte_model(changed)[:, :cut]
        assert mx.max(mx.abs(left - right)).item() == 0.0


@pytest.mark.parametrize('arm', model.ARMS)
def test_streaming_matches_batch(arm):
    mx.random.seed(11)
    byte_model = model.ByteModel(arm)
    tokens = mx.random.randint(0, 257, (96,))
    batch = byte_model(tokens[None, :])[0]
    state = byte_model.initial_state()
    for t in range(tokens.size):
        logits, state = byte_model.step(tokens[t], state)
        mx.eval(state)
        assert mx.max(mx.abs(logits - batch[t])).item() < 1e-5
    if byte_model.attention is not None:
        keys, values = state[2][1]
        expected = tokens.size if arm == 'tmt0_global_attn' else model.WINDOW
        assert keys.shape == values.shape == (expected, model.KEY_DIM)


@pytest.mark.parametrize(('arm', 'attention_bytes'), [
    ('tmt0_swa', 2656),
    ('tmt0_global_attn', 20576),
    ('tmt0_swa_salience_kv', 4128),
    ('tmt0_linear_attn_salience_kv', 4568),
])
def test_stream_measures_peak_state_bytes(arm, attention_bytes):
    mx.random.seed(11)
    result = run._stream(model.ByteModel(arm), 'dev')
    assert result['tokens'] == 256
    assert result['seconds'] > 0
    assert result['attention_peak_bytes'] == attention_bytes
    assert result['recurrent_peak_bytes'] == 288


def test_actual_parameter_budget_and_exact_boundary():
    mx.random.seed(11)
    models = [model.ByteModel(arm) for arm in model.ARMS]
    for backbone_only in (False, True):
        counts = [model.parameter_count(m, backbone_only=backbone_only) for m in models]
        assert model.enforce_spread(counts) <= 0.02
    assert model.enforce_spread([10000] * 5 + [10200]) == 0.02
    with pytest.raises(ValidationError, match='exceeds 2.00%'):
        model.enforce_spread([10000] * 5 + [10201])


def test_training_loss_matches_registered_objective():
    prereg = (run.REPO / run.PREREG).read_text(encoding='utf-8')
    assert model.LOSS_DESCRIPTION in prereg
    mx.random.seed(11)
    byte_model = model.ByteModel('tmt0_swa')
    recall = mx.array([[50, 60, 70], [75, 85, 95]])
    targets = mx.array([0, 3])
    prose = mx.array([[9, 19, 29, 39]])
    choices = mx.array(list(run.VALUES))
    selected = byte_model(recall)[:, -1, choices]
    query_ce = -mx.mean(nn.log_softmax(selected, axis=-1)[mx.arange(2), targets])
    full = nn.log_softmax(byte_model(prose[:, :-1]), axis=-1)
    prose_ce = -mx.mean(full[0, mx.arange(3), prose[0, 1:]])
    assert model.training_loss(byte_model, recall, targets, prose, choices).item() == pytest.approx(
        (query_ce + prose_ce).item(), abs=2e-6,
    )


def test_prose_partitions_and_dev_uses_only_train_and_dev(monkeypatch):
    partitions = [set(sentences) for sentences in run.PROSE.values()]
    assert sum(map(len, partitions)) == len(set.union(*partitions))

    class DevProse(dict):
        def __getitem__(self, split):
            assert split != 'held_out'
            return super().__getitem__(split)

    monkeypatch.setattr(run, 'PROSE', DevProse(run.PROSE))
    result = run._run_arm((11, 'pure_tmt0', 'dev', replace(run.SETTINGS, updates=1)))
    assert result['prose']['bytes'] == sum(map(len, run.PROSE['dev']))
    assert set(result['untrained']) == set(map(str, run.LAGS))


def test_recall_lags_and_balanced_answers():
    for lag, tokens, answers in run._evaluation_batches(11, 16):
        assert sorted(answers.tolist()) == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
        for row, answer in zip(tokens.tolist(), answers.tolist(), strict=True):
            value = run.QUERY - int(lag)
            assert row[value] == run.VALUES[answer] and row[value - 1] == row[-1]
            assert sorted(byte for byte in row[:-1] if byte in run.KEYS) == list(run.KEYS)
            assert sorted(byte for byte in row[:-1] if byte in run.VALUES) == list(run.VALUES)


@pytest.fixture
def cli_main():
    module = importlib.util.spec_from_file_location('w41_runner', run.REPO / 'scripts/run_w41_swa_alternatives.py')
    script = importlib.util.module_from_spec(module)
    module.loader.exec_module(script)
    return script.main


@pytest.mark.parametrize('surrogate', ['\ud800', '\udc80', '\udcff', '\udfff'], ids=['D800', 'DC80', 'DCFF', 'DFFF'])
def test_reject_surrogates_before_filesystem(tmp_path, monkeypatch, forbid_call, cli_main, surrogate):
    monkeypatch.setattr(run, '_lstat_scan', forbid_call)
    bad = f'{tmp_path}/wave{surrogate}.json'
    with pytest.raises(ValidationError, match='UTF-16 surrogate'):
        run.preflight_output(bad)
    with pytest.raises(ValidationError, match='UTF-16 surrogate'):
        run.resolve_pinned_lock(str(run.LOCK) + surrogate)
    for out, lock in ((bad, str(run.LOCK)), (str(run.OUTPUT), str(run.LOCK) + surrogate)):
        if out == str(run.OUTPUT):
            # Valid output preflight precedes raw lock validation.
            monkeypatch.setattr(run, '_lstat_scan', lambda *_args, **_kwargs: None)
            monkeypatch.setattr(run, 'verify_freeze', forbid_call)
        with pytest.raises(SystemExit) as error:
            cli_main(['--mode', 'held_out', '--workers', '4', '--out', out, '--lock', lock])
        assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_cli_rejects_surrogate_escaped_byte_in_process_argv():
    result = subprocess.run(
        [os.fsencode(sys.executable), b'scripts/run_w41_swa_alternatives.py', b'--mode', b'dev',
         b'--workers', b'1', b'--out', b'/var/tmp/\xff.json'], cwd=run.REPO, capture_output=True,
    )
    assert result.returncode == 2 and b'UTF-16 surrogate' in result.stderr


@pytest.mark.parametrize('raw', ['/', '.', '/tmp/.', '/tmp/x/..', '/tmp/x/', 'relative.json'])
def test_reject_leafless_or_noncanonical_path(raw):
    with pytest.raises(ValidationError, match='name a file'):
        run.preflight_output(raw)


def test_utf8_path_budgets_precede_path_normalization(monkeypatch, forbid_call):
    monkeypatch.setattr(run, 'Path', forbid_call)
    with pytest.raises(ValidationError, match='4095 UTF-8 bytes'):
        run.preflight_output('/' * 4096 + 'a')
    with pytest.raises(ValidationError, match='255 UTF-8 bytes'):
        run.preflight_output('/tmp/' + 'é' * 128)


def test_fixed_sibling_and_existing_reserved_destination(tmp_path):
    nonce = 'bead' * 4
    destination = tmp_path / ('d' * 255)
    output, temporary = run.preflight_output(str(destination), nonce=nonce)
    assert output == destination and temporary == tmp_path / f'.w41tmp.{nonce}'
    temporary.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        run.preflight_output(str(temporary))
    with pytest.raises(FileExistsError):
        run.preflight_output(str(destination), nonce=nonce)
    assert temporary.read_bytes() == b'existing'


def test_preflight_checks_sibling_total_length_before_filesystem(monkeypatch, forbid_call):
    monkeypatch.setattr(run, '_lstat_scan', forbid_call)
    directory = '/' + '/'.join(['a' * 255] * 15 + ['b' * 251])
    assert len(directory + '/x') <= 4095
    with pytest.raises(ValidationError, match='4095 UTF-8 bytes'):
        run.preflight_output(directory + '/x')


def test_lstat_rejects_broken_symlink_and_symlink_ancestor(tmp_path, monkeypatch):
    link = tmp_path / 'link'
    link.symlink_to(tmp_path / 'elsewhere')
    with pytest.raises(ValidationError, match='symlink'):
        run.preflight_output(str(link))
    with pytest.raises(ValidationError, match='symlink'):
        run.preflight_output(str(link / 'child'))
    monkeypatch.setattr(run, 'LOCK', link / 'lock')
    with pytest.raises(ValidationError, match='symlink'):
        run.resolve_pinned_lock(str(run.LOCK))


def test_publish_exclusive_temp_collision_preserves_other_owner(tmp_path):
    output, temporary = run.preflight_output(str(tmp_path / 'result.json'))
    temporary.write_bytes(b'other writer')
    with pytest.raises(FileExistsError):
        run.publish(output, temporary, b'replacement')
    assert not output.exists()
    assert temporary.read_bytes() == b'other writer'


def test_publish_loops_short_writes_and_keeps_existing_destination(tmp_path, monkeypatch):
    write = os.write
    monkeypatch.setattr(os, 'write', lambda fd, data: write(fd, data[:3]))
    output, temporary = run.preflight_output(str(tmp_path / 'result.json'))
    run.publish(output, temporary, b'whole payload\n')
    assert output.read_bytes() == b'whole payload\n' and not temporary.exists()
    with pytest.raises(FileExistsError):
        run.publish(output, temporary, b'new payload\n')
    assert output.read_bytes() == b'whole payload\n' and not temporary.exists()


@pytest.mark.parametrize('destination_exists', [False, True], ids=['linked', 'link-failed'])
def test_publish_cleanup_error_preserves_link_outcome(tmp_path, monkeypatch, destination_exists):
    output, temporary = run.preflight_output(str(tmp_path / 'result.json'))
    if destination_exists:
        output.write_bytes(b'other writer')

    def fail_unlink(path):
        assert path == temporary
        raise PermissionError('cannot unlink temporary')

    monkeypatch.setattr(type(temporary), 'unlink', fail_unlink)
    if destination_exists:
        with pytest.raises(FileExistsError):
            run.publish(output, temporary, b'payload')
        assert output.read_bytes() == b'other writer'
    else:
        with pytest.raises(PermissionError, match='cannot unlink temporary'):
            run.publish(output, temporary, b'payload')
        assert output.read_bytes() == b'payload'


@pytest.mark.parametrize('error', [errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS, errno.EIO])
def test_directory_fsync_propagates_io_error_only_after_link(monkeypatch, tmp_path, error):
    output, temporary = run.preflight_output(str(tmp_path / 'result.json'))
    sync = os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(error, os.strerror(error))
        sync(fd)

    monkeypatch.setattr(os, 'fsync', fail_directory)
    if error == errno.EIO:
        with pytest.raises(OSError) as failure:
            run.publish(output, temporary, b'durable data\n')
        assert failure.value.errno == errno.EIO
    else:
        run.publish(output, temporary, b'durable data\n')
    assert output.read_bytes() == b'durable data\n' and not temporary.exists()


def test_second_held_out_lock_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / 'held_out_w41.lock'
    monkeypatch.setattr(run, 'LOCK', path)
    lock = run.resolve_pinned_lock(str(path))
    run.acquire_lock(lock, 'first')
    with pytest.raises(FileExistsError):
        run.acquire_lock(run.resolve_pinned_lock(str(path)), 'second')
    assert json.loads(path.read_bytes())['freeze'] == 'first'


@pytest.mark.parametrize(('freeze', 'head', 'changes', 'status', 'error'), [
    ('a' * 40, None, None, '', None),
    ('a' * 39, None, None, '', 'full SHA'),
    ('a' * 40, 'b' * 40, None, '', 'direct child'),
    ('a' * 40, None, 'A\textra.py', '', 'exactly the five registered additions'),
    ('a' * 40, None, None, '?? extra.py', 'checkout must be clean'),
], ids=['clean', 'short-sha', 'wrong-parentage', 'wrong-files', 'dirty'])
def test_verify_freeze(monkeypatch, freeze, head, changes, status, error):
    responses = {
        ('rev-list', '--parents', '-n', '1', 'HEAD'): head or f'{freeze} {run.BASE}',
        ('diff', '--name-status', '--no-renames', run.BASE, freeze): (
            changes or '\n'.join(f'A\t{name}' for name in run.FREEZE_FILES)
        ),
        ('status', '--porcelain', '--untracked-files=all'): status,
    }
    calls = []

    def git(*args):
        calls.append(args)
        return responses[args]

    monkeypatch.setattr(run, '_git', git)
    if error is None:
        run.verify_freeze(freeze)
    else:
        with pytest.raises(ValidationError, match=error):
            run.verify_freeze(freeze)
    checked = 0 if len(freeze) != 40 else 1 if head else 2 if changes else 3
    assert calls == list(responses)[:checked]


@pytest.mark.parametrize(('gitdir', 'executables', 'lookups', 'selected'), [
    (None, {'git': '/usr/bin/git'}, ['git'], '/usr/bin/git'),
    ('C:/repo/.git/worktrees/w41', {'git.exe': '/mnt/c/Git With Spaces/git.exe'},
     ['git.exe'], '/mnt/c/Git With Spaces/git.exe'),
    ('C:/repo/.git/worktrees/w41', {'git': '/usr/bin/git'}, ['git.exe', 'git'], '/usr/bin/git'),
], ids=['native', 'windows-worktree', 'fallback'])
def test_git_resolves_executable(tmp_path, monkeypatch, gitdir, executables, lookups, selected):
    if gitdir:
        (tmp_path / '.git').write_text(f'gitdir: {gitdir}\n', encoding='utf-8')
    else:
        (tmp_path / '.git').mkdir()
    monkeypatch.setattr(run, 'REPO', tmp_path)
    checked = []

    def which(name):
        checked.append(name)
        return executables.get(name)

    def execute(args, *, cwd, capture_output, text):
        assert args == [selected, 'rev-parse', 'HEAD']
        assert cwd == tmp_path and capture_output and text
        return subprocess.CompletedProcess(args, 0, stdout='abc123\n', stderr='')

    monkeypatch.setattr(run.shutil, 'which', which)
    monkeypatch.setattr(run.subprocess, 'run', execute)
    assert run._git('rev-parse', 'HEAD') == 'abc123'
    assert checked == lookups


def test_git_reports_failed_command(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'REPO', tmp_path)
    monkeypatch.setattr(run.shutil, 'which', lambda name: f'/usr/bin/{name}')
    monkeypatch.setattr(run.subprocess, 'run', lambda args, **kwargs: subprocess.CompletedProcess(
        args, 128, stdout='', stderr='  broken gitdir\n',
    ))
    with pytest.raises(ValidationError, match='git status failed: broken gitdir'):
        run._git('status')


def test_git_requires_executable(tmp_path, monkeypatch, forbid_call):
    monkeypatch.setattr(run, 'REPO', tmp_path)
    monkeypatch.setattr(run.shutil, 'which', lambda name: None)
    monkeypatch.setattr(run.subprocess, 'run', forbid_call)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        run._git('status')


def _synthetic_row(seed, arm, size):
    return {
        'seed': seed, 'arm': arm, 'params': 200, 'backbone_params': 100,
        'counts': {str(lag): {'correct': 1 + (arm != 'pure_tmt0'), 'total': 4} for lag in run.LAGS},
        'prose': {'nll_nats': size * math.log(2), 'bytes': size},
        'stream': {'tokens': run.STREAM_BYTES, 'seconds': 2.0, 'attention_peak_bytes': 4, 'recurrent_peak_bytes': 8},
    }


def test_run_journals_mocked_cells_and_publishes_summary(tmp_path, monkeypatch, forbid_call):
    seeds = (101, 202)
    freeze = 'a' * 40
    settings = replace(run.SETTINGS, updates=1, per_lag=4)
    root = tmp_path / 'run'
    output, lock, journal = (root / name for name in ('held_out.json', 'lock', 'rows.jsonl'))
    monkeypatch.setattr(run, 'ROOT', root)
    monkeypatch.setattr(run, 'OUTPUT', output)
    monkeypatch.setattr(run, 'LOCK', lock)
    monkeypatch.setattr(run, 'JOURNAL', journal)
    monkeypatch.setattr(run, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(run, 'SETTINGS', settings)
    monkeypatch.setattr(run, 'PROSE', {'held_out': ('synthetic.',)})
    monkeypatch.setattr(run, 'ByteModel', lambda arm: arm)
    monkeypatch.setattr(run, 'parameter_count', lambda arm, backbone_only=False: 100 if backbone_only else 200)
    monkeypatch.setattr(run, '_run_arm', forbid_call)
    monkeypatch.setattr(run, 'as_completed', reversed)
    verified, submitted = [], []

    def verify(candidate):
        assert not lock.exists() and not journal.exists()
        verified.append(candidate)

    class InlinePool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 4 and mp_context.get_start_method() == 'spawn'
            assert verified == [freeze] and lock.is_file() and journal.is_file()

        def __enter__(self):
            return self

        def __exit__(self, *_exception):
            pass

        def submit(self, worker, job):
            assert worker is forbid_call
            seed, arm, mode, job_settings = job
            assert mode == 'held_out' and job_settings == settings
            submitted.append((seed, arm))
            future = Future()
            future.set_result({**_synthetic_row(seed, arm, len('synthetic.')), 'wall_seconds': 1.0})
            return future

    monkeypatch.setattr(run, 'verify_freeze', verify)
    monkeypatch.setattr(run, 'ProcessPoolExecutor', InlinePool)
    result = run.run('held_out', 4, str(output), lock=str(lock), freeze=freeze, settings=settings)

    expected = [(seed, arm) for seed in seeds for arm in model.ARMS]
    assert submitted == expected
    journal_bytes = journal.read_bytes()
    journal_rows = [json.loads(line) for line in journal_bytes.splitlines()]
    assert [(row['seed'], row['arm']) for row in journal_rows] == expected[::-1]
    assert result['rows'] == journal_rows[::-1]
    assert result['journal_sha256'] == hashlib.sha256(journal_bytes).hexdigest()
    assert output.read_bytes() == run._json(result)
    assert result['summary']['arms']['pure_tmt0']['recall@16'] == 0.25


def test_summary_rederives_metrics_and_limits_holm_families():
    settings = replace(run.SETTINGS, per_lag=4)
    size = sum(len(line.encode('utf-8')) for line in run.PROSE['held_out'])
    rows = [{
        **_synthetic_row(seed, arm, size),
        'recall@16': 1.0, 'prose_bpb': 999,
    } for seed in run.HELDOUT_SEEDS for arm in model.ARMS]
    result = run.summarize(rows[::-1], run.HELDOUT_SEEDS, settings, held_out=True)
    assert result['arms']['pure_tmt0']['recall@16'] == 0.25
    assert result['arms']['pure_tmt0']['prose_bpb'] == 1
    assert result['arms']['pure_tmt0']['stream_tok_s'] == run.STREAM_BYTES / 2
    for family, metrics in {'recall': ('recall@16', 'recall@48', 'recall@80', 'recall@128'), 'prose': ('prose_bpb',)}.items():
        tests = result['families'][family]
        assert len(tests) == len(metrics) * 5
        assert all(row['df'] == 7 for row in tests)
        assert {(row['arm'], row['metric']) for row in tests} == {
            (arm, metric) for arm in model.ARMS if arm != 'tmt0_swa' for metric in metrics
        }
    exact = result['families']['recall'][0]
    assert exact['t_stat'] == '-inf' and exact['p_holm'] == 0
    assert b'"-inf"' in run._json(result)
    with pytest.raises(ValueError, match='Out of range float values'):
        run._json({'t': math.inf})
    with pytest.raises(ValidationError, match='duplicating'):
        run.summarize(rows + rows[:1], run.HELDOUT_SEEDS, settings, held_out=True)


def test_summary_paired_t_with_nonzero_seed_variance(monkeypatch):
    seeds = tuple(range(101, 109))
    monkeypatch.setattr(run, 'HELDOUT_SEEDS', seeds)
    monkeypatch.setattr(run, 'PROSE', {'held_out': ('synthetic.',)})
    settings = replace(run.SETTINGS, per_lag=4)
    rows = [_synthetic_row(seed, arm, len('synthetic.')) for seed in seeds for arm in model.ARMS]
    for row in rows:
        anchor_correct = 1 + row['seed'] % 2
        row['counts']['16']['correct'] = anchor_correct + (
            row['arm'] == 'tmt0_global_attn' and anchor_correct == 1
        )

    result = run.summarize(rows[::-1], seeds, settings, held_out=True)
    contrast = next(row for row in result['families']['recall']
                    if (row['arm'], row['metric']) == ('tmt0_global_attn', 'recall@16'))
    assert contrast['per_seed_diffs'] == [0.0, 0.25] * 4
    assert contrast['df'] == 7
    assert contrast['mean_diff'] == 0.125
    assert contrast['t_stat'] == pytest.approx(math.sqrt(7))
    assert contrast['p_raw'] == pytest.approx(0.03314550026)
    # Three zero-p contrasts at the other lags precede this one in the 20-test family.
    assert contrast['p_holm'] == pytest.approx(17 * 0.03314550026)


@pytest.mark.parametrize('tokens', [True, 1.0], ids=['bool', 'float'])
def test_summary_requires_integer_stream_tokens(monkeypatch, tokens):
    monkeypatch.setattr(run, 'STREAM_BYTES', 1)
    monkeypatch.setattr(run, 'PROSE', {'dev': ('synthetic.',)})
    settings = replace(run.SETTINGS, per_lag=4)
    rows = [_synthetic_row(11, arm, len('synthetic.')) for arm in model.ARMS]
    rows[0]['stream']['tokens'] = tokens
    with pytest.raises(ValidationError, match='invalid journal streaming counts'):
        run.summarize(rows, (11,), settings, held_out=False)
