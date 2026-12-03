from __future__ import annotations

import errno
import json
import math
import os
import stat
from pathlib import Path

import pytest

import tmt.runtime.w39_bpe_long_horizon as w39
from tmt.model.w39_bpe_long_horizon import (
    ARMS,
    CHECKPOINTS,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    arm_config,
    estimated_shares,
    learn_bpe_merges,
    verify_seed_cohorts,
)
from tmt.util.validation import ValidationError

PREREG = Path(__file__).resolve().parents[2] / 'docs' / 'w39-d41-bpe-long-horizon-tying-prereg.md'


def test_heldout_cohort_matches_prereg():
    verify_seed_cohorts()
    assert len(HELDOUT_SEEDS) == 8
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    text = PREREG.read_text(encoding = 'utf-8')
    assert f'HELDOUT_SEEDS = {HELDOUT_SEEDS}' in text
    for seed in HELDOUT_SEEDS:
        assert str(seed) in text


def test_snapshot_rejects_subclassed_container_and_bool():
    class Marks(tuple):
        pass

    with pytest.raises(ValidationError, match = 'plain list or tuple'):
        w39.snapshot_ints(Marks((11, 22)))
    with pytest.raises(ValidationError, match = 'plain int'):
        w39.snapshot_ints((True,))


def test_plain_path_rejects_subclasses():
    class Named(type(Path())):
        pass

    with pytest.raises(ValidationError, match = 'plain str or Path'):
        w39.plain_path(Named('x'))


def test_walk_rejects_dotdot_after_missing_component(tmp_path, monkeypatch):
    calls: list[str] = []
    real = os.lstat

    def spy(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(os, 'lstat', spy)
    target = tmp_path / 'missing' / '..' / 'leaf.json'
    with pytest.raises(ValidationError, match = r"'\.\.' component"):
        w39.walk_path(str(target))
    assert len(calls) >= 3


def test_walk_rejects_symlink_and_dangling(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(real, target_is_directory = True)
    with pytest.raises(ValidationError, match = 'symlink component'):
        w39.walk_path(str(link / 'out.json'))
    dangling = tmp_path / 'gone'
    dangling.symlink_to(tmp_path / 'absent')
    with pytest.raises(ValidationError, match = 'symlink component'):
        w39.walk_path(str(dangling))


def test_walk_rejects_eloop_and_enametoolong(tmp_path):
    loop = tmp_path / 'loop'
    loop.symlink_to(loop)
    with pytest.raises(ValidationError, match = 'ELOOP'):
        w39.walk_path(str(loop / 'leaf.json'))
    part = 'b' * 200
    long_path = str(tmp_path)
    for _ in range(40):
        long_path += '/' + part
    with pytest.raises(ValidationError, match = 'ENAMETOOLONG'):
        w39.walk_path(long_path)


def test_walk_rejects_enotdir_long_component_and_empty_basename(tmp_path):
    handle = tmp_path / 'file'
    handle.write_text('x', encoding = 'utf-8')
    with pytest.raises(ValidationError, match = 'ENOTDIR'):
        w39.walk_path(str(handle / 'child.json'))
    with pytest.raises(ValidationError, match = '255'):
        w39.walk_path(str(tmp_path / ('a' * 256)))
    with pytest.raises(ValidationError, match = 'empty basename'):
        w39.walk_path(str(tmp_path) + '/')


def test_lock_overlap_creates_nothing(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    out = root / 'nested' / 'held_out.json'
    lock = root / 'nested'
    with pytest.raises(ValidationError, match = 'lock overlaps output'):
        w39.assert_lock_disjoint(str(out), str(lock))
    assert not root.exists()


def test_cli_dotdot_exits_2_without_creating(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    code = w39.main(['--mode', 'dev', '--out', str(root / '..' / 'no.json'), '--workers', '1'])
    assert code == 2
    assert not root.exists()
    assert not (tmp_path / 'no.json').exists()


@pytest.mark.parametrize(('suffix', 'message'), [
    ('\ud800', 'surrogate'), ('\udc80', 'surrogate'),
    ('\udcff', 'surrogate'), ('\udfff', 'surrogate'),
    ('/', 'empty basename'), ('.', 'empty basename'),
    ('dir\\leaf', 'backslash'), ('é' * 128, '255'),
], ids = ['high-surrogate', 'escaped-80', 'escaped-ff', 'low-surrogate',
          'root', 'dot', 'backslash', 'component-bytes'])
def test_invalid_paths_exit_before_any_creation(tmp_path, monkeypatch, capsys, forbid_call, suffix, message):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    monkeypatch.setattr(w39, '_artifact_dir', forbid_call)
    monkeypatch.setattr(w39, 'acquire_lock', forbid_call)
    monkeypatch.setattr(w39, 'run_cohort', forbid_call)
    invalid = suffix if suffix in ('/', '.') else f'{root}/{suffix}'

    for resolve in (w39.reject_unsafe_out_path, w39.resolve_pinned_lock):
        with pytest.raises(ValidationError, match = message):
            resolve(invalid)
    for out, lock in ((invalid, root / 'once.lock'), (root / 'out.json', invalid)):
        assert w39.main(['--mode', 'held-out', '--out', str(out), '--pinned-lock', str(lock)]) == 2
        stderr = capsys.readouterr().err
        assert message in stderr
        assert 'Traceback' not in stderr
    assert not root.exists()


def _path_of_size(prefix: str, size: int) -> str:
    remaining = size - len(prefix)
    while remaining > 255:
        prefix += '/' + 'a' * 199
        remaining -= 200
    return prefix + '/' + 'b' * (remaining - 1)


def test_path_max_allows_4095_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', tmp_path)
    # Exercise the userspace boundary independently of the test volume's limit.
    def missing(path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    monkeypatch.setattr(os, 'lstat', missing)
    dest = _path_of_size(str(tmp_path), 4095)
    assert len(dest.encode('utf-8')) == 4095
    assert w39.reject_unsafe_out_path(dest) == w39.resolve_pinned_lock(dest) == Path(dest).parts[1:]


def test_path_max_checks_raw_absolute_and_temp_before_creation(tmp_path, monkeypatch, capsys, forbid_call):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    monkeypatch.setattr(w39, '_artifact_dir', forbid_call)
    monkeypatch.setattr(w39, 'acquire_lock', forbid_call)
    monkeypatch.setattr(w39, 'run_cohort', forbid_call)

    assert w39._PATH_MAX == 4095
    absolute_over = _path_of_size(str(root), 4096)
    relative_fits = _path_of_size('art', 4095)
    temp_over = _path_of_size(str(root), 4093) + '/x'
    assert len(temp_over.encode('utf-8')) == 4095
    for invalid in (absolute_over, relative_fits, temp_over):
        with pytest.raises(ValidationError, match = 'ENAMETOOLONG.*4095'):
            w39.reject_unsafe_out_path(invalid)
        assert w39.main(['--mode', 'dev', '--out', invalid]) == 2
        stderr = capsys.readouterr().err
        assert 'ENAMETOOLONG' in stderr and 'Traceback' not in stderr

    for invalid in (absolute_over, relative_fits):
        with pytest.raises(ValidationError, match = 'ENAMETOOLONG.*4095'):
            w39.resolve_pinned_lock(invalid)
        assert w39.main(['--mode', 'held-out', '--out', str(root / 'out.json'), '--pinned-lock', invalid]) == 2
        stderr = capsys.readouterr().err
        assert 'ENAMETOOLONG' in stderr and 'Traceback' not in stderr
    assert not root.exists()


def test_artifact_root_is_created_private_and_can_be_reopened(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', root)
    assert w39._artifact_dir() == root
    assert root.stat().st_uid == os.geteuid()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert w39._artifact_dir() == root


@pytest.mark.parametrize(('mode', 'foreign_owner', 'message'), [
    (0o775, False, 'group- or world-writable'),
    (0o757, False, 'group- or world-writable'),
    (0o755, True, 'owned by the effective user'),
], ids = ['group-writable', 'world-writable', 'foreign-owner'])
def test_cli_rejects_unsafe_artifact_root(tmp_path, monkeypatch, capsys, forbid_call, mode, foreign_owner, message):
    root = tmp_path / 'art'
    root.mkdir()
    root.chmod(mode)
    if foreign_owner:
        uid = root.stat().st_uid
        monkeypatch.setattr(os, 'geteuid', lambda: uid + 1)
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', root)
    monkeypatch.setattr(w39, 'acquire_lock', forbid_call)
    monkeypatch.setattr(w39, 'run_cohort', forbid_call)
    assert w39.main([
        '--mode', 'held-out', '--out', str(root / 'out.json'), '--pinned-lock', str(root / 'once.lock'),
    ]) == 2
    assert message in capsys.readouterr().err
    assert list(root.iterdir()) == []


def test_second_held_out_lock_is_rejected(tmp_path, monkeypatch, capsys, forbid_call):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', root)
    lock = root / 'held_out_w39.lock'
    w39.acquire_lock(lock)
    original = lock.stat()
    with pytest.raises(ValidationError, match = 'path exists'):
        w39.acquire_lock(lock)

    monkeypatch.setattr(w39, 'run_cohort', forbid_call)
    assert w39.main(['--mode', 'held-out', '--out', str(root / 'out.json'), '--pinned-lock', str(lock)]) == 2
    assert 'path exists' in capsys.readouterr().err

    # Simulate a contender whose preflight passed before the first lock was created.
    monkeypatch.setattr(w39, 'resolve_pinned_lock', lambda path: path.parts)
    with pytest.raises(ValidationError, match = r'exclusive lock failed \(EEXIST\)'):
        w39.acquire_lock(lock)
    assert lock.stat().st_ino == original.st_ino
    assert lock.read_bytes() == b'w39-held-out\n'
    assert list(root.iterdir()) == [lock]


def test_publish_is_exclusive_link(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    dest = root / 'out.json'
    w39.publish_exclusive(str(dest), {'ok': 1})
    with pytest.raises(ValidationError, match = 'path exists'):
        w39.publish_exclusive(str(dest), {'ok': 2})
    assert json.loads(dest.read_text(encoding = 'utf-8'))['ok'] == 1
    assert [item.name for item in root.iterdir()] == ['out.json']
    info = os.lstat(dest)
    assert not stat.S_ISLNK(info.st_mode)


def test_publish_retries_short_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', tmp_path)
    real_write = os.write

    def short_write(fd, payload):
        return real_write(fd, payload[:3])

    monkeypatch.setattr(os, 'write', short_write)
    dest = tmp_path / 'out.json'
    document = {'text': 'a payload longer than three bytes'}
    w39.publish_exclusive(dest, document)
    assert json.loads(dest.read_bytes()) == document
    assert list(tmp_path.iterdir()) == [dest]


def test_publish_temp_collision_leaves_occupied_path(tmp_path, monkeypatch, forbid_call):
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', tmp_path)
    monkeypatch.setattr(os, 'urandom', lambda size: bytes(size))
    occupied = tmp_path / (w39.TEMP_PREFIX + '0' * 16)
    occupied.write_bytes(b'first publisher')
    with monkeypatch.context() as patch:
        patch.setattr(os, 'unlink', forbid_call)
        with pytest.raises(FileExistsError):
            w39.publish_exclusive(tmp_path / 'out.json', {'ok': 1})
    assert occupied.read_bytes() == b'first publisher'
    assert list(tmp_path.iterdir()) == [occupied]


def test_publish_removes_its_temp_if_destination_is_taken(tmp_path, monkeypatch):
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', tmp_path)
    dest = tmp_path / 'out.json'
    real_link = os.link

    def link_after_competitor(src, dst):
        dest.write_bytes(b'first publisher')
        real_link(src, dst)

    monkeypatch.setattr(os, 'link', link_after_competitor)
    with pytest.raises(ValidationError, match = r'exclusive publication failed \(EEXIST\)'):
        w39.publish_exclusive(dest, {'ok': 1})
    assert dest.read_bytes() == b'first publisher'
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize('error', [errno.EIO, errno.EINVAL], ids = ['io-error', 'unsupported'])
def test_publish_syncs_directory_after_unlink(tmp_path, monkeypatch, error):
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', tmp_path)
    dest = tmp_path / 'out.json'
    synced = []

    def fsync(fd):
        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        synced.append(is_dir)
        if is_dir:
            assert list(tmp_path.iterdir()) == [dest]
            raise OSError(error, os.strerror(error))
        assert not dest.exists()

    monkeypatch.setattr(os, 'fsync', fsync)
    if error == errno.EIO:
        with pytest.raises(OSError) as exc_info:
            w39.publish_exclusive(dest, {'ok': 1})
        assert exc_info.value.errno == errno.EIO
    else:
        w39.publish_exclusive(dest, {'ok': 1})
    assert synced == [False, True]
    assert json.loads(dest.read_bytes()) == {'ok': 1}


def test_publish_rejects_nonfinite(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    with pytest.raises(ValidationError, match = 'non-finite'):
        w39.publish_exclusive(str(root / 'bad.json'), {'x': float('nan')})
    assert list(root.iterdir()) == []


def _journal_rows(cohort: str) -> list[dict]:
    seeds = HELDOUT_SEEDS if cohort == 'held_out' else DEV_SEEDS
    rows = []
    for seed in seeds:
        for arm_index, arm in enumerate(ARMS):
            for step_index, step in enumerate(CHECKPOINTS):
                base = 2.0 + 0.01 * arm_index - 0.0001 * step
                rows.append({
                    'seed': seed,
                    'arm': arm,
                    'checkpoint': step,
                    'bpb': base + seed * 0.0,
                    'distinct1': 0.4,
                    'distinct2': 0.3,
                    'distinct3': 0.2,
                    'rep4': 0.1,
                    'balance': 1.0,
                    'syntax': 0.0,
                    'train_tok_s': 100.0,
                    'eval_tok_s': 50.0,
                    'param_count': 1000 + arm_index,
                    'embed_params': 400,
                    'head_params': 0 if arm == 'tied_full' else 10,
                    'block_params': 600,
                    'embed_share': 0.4,
                    'block_share': 0.6,
                    'embedding_side_share': 0.4 if arm == 'tied_full' else 0.5,
                    'train_loss': 1.5,
                })
    return rows


def test_journal_ratio_tolerance(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    document = w39.build_document('held_out', _journal_rows('held_out'))
    assert document['summary']['df'] == 7
    w39.validate_journal(document)
    broken = json.loads(json.dumps(document))
    broken['summary']['arms']['tied_full']['delta_vs_untied']['slope'] += 1e-6
    with pytest.raises(ValidationError, match = 'ratio mismatch'):
        w39.validate_journal(broken)
    journal = root / 'journal.json'
    journal.write_text(json.dumps(broken), encoding = 'utf-8')
    code = w39.main([
        '--publish-from-journal', str(journal),
        '--out', str(root / 'published.json'),
    ])
    assert code == 2
    assert not (root / 'published.json').exists()


def test_metric_definitions():
    assert w39.distinct_n((1, 1, 1), 1) == pytest.approx(1 / 3)
    assert w39.repetition4((1, 2, 3, 4, 1, 2, 3, 4)) == pytest.approx(0.2)
    assert w39.delimiter_balance(b'Ada (saw)') == pytest.approx(1.0)
    assert w39.delimiter_balance(b')') == pytest.approx(0.0)
    assert w39.syntactic_validity(b'Ada saw the box in the lab.') == 1.0
    assert w39.syntactic_validity(b'Ada saw the') == 0.0


@pytest.mark.parametrize(('arm', 'total', 'head', 'percent'), [
    ('untied', 49169, 14945, '60.17%'),
    ('tied_full', 34224, 0, '42.78%'),
    ('tied_decoupled_lowrank_scale', 34913, 689, '43.91%'),
    ('partial_vocab_tied', 40368, 6144, '51.49%'),
])
def test_parameter_shares_match_report(arm, total, head, percent):
    shares = estimated_shares(arm, learn_bpe_merges())
    assert (shares['total'], shares['embed'], shares['head'], shares['block']) == (total, 14640, head, 19584)
    assert shares['embedding_side_share'] == (14640 + head) / total
    assert f"{shares['embedding_side_share']:.2%}" == percent
    assert shares['block_share'] == 19584 / total


@pytest.mark.parametrize('arm', ARMS)
def test_gradient_audit_counts_full_matrices(arm):
    merges = learn_bpe_merges()
    shares = estimated_shares(arm, merges)
    audit = w39.audit_embedding_grad(arm, DEV_SEEDS[0], merges)
    assert audit == {
        'arm': arm,
        'embed_shape': (shares['vocab'], arm_config(arm)['dim']),
        'full_matrices': 2 if arm == 'untied' else 1,
        'param_count': shares['total'],
    }


@pytest.mark.parametrize('arm', ARMS)
def test_future_token_does_not_change_earlier_logits(arm):
    import mlx.core as mx
    from tmt.model.hybrid import build_stack_model
    from tmt.runtime.i48_benchmark import forward_batched_logits

    model = build_stack_model(arm_config(arm), model_seed = DEV_SEEDS[0], merges = list(learn_bpe_merges()))
    tokens = mx.array([[65, 257, 66, 67], [65, 257, 66, 68]], dtype = mx.int32)
    logits = forward_batched_logits(model, tokens)
    max_diff = mx.max(mx.abs(logits[0, :-1] - logits[1, :-1])).item()
    assert max_diff == 0.0
    assert mx.max(mx.abs(logits[0, -1] - logits[1, -1])).item() > 0.0


def test_measure_arm_smoke(monkeypatch):
    monkeypatch.setattr(w39, 'EVAL_DOCS', 2)
    monkeypatch.setattr(w39, 'ROLLOUT_NEW', 2)
    arm, seed = 'tied_full', DEV_SEEDS[0]
    merges = learn_bpe_merges()
    shares = estimated_shares(arm, merges)
    row, = w39.measure_arm(arm, seed, merges, steps = 1)
    assert set(row) == set(w39.ROW_FIELDS)
    assert (row['arm'], row['seed'], row['checkpoint']) == (arm, seed, 1)
    assert row['param_count'] == shares['total']
    assert row['embedding_side_share'] == shares['embedding_side_share']
    for name in ('bpb', 'train_loss', 'train_tok_s', 'eval_tok_s'):
        assert math.isfinite(row[name]) and row[name] > 0
    for name in ('distinct1', 'distinct2', 'distinct3', 'rep4', 'balance', 'syntax'):
        assert 0.0 <= row[name] <= 1.0
