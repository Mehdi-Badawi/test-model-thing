from __future__ import annotations

import errno
import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import pytest

from tmt.runtime import span_starvation as wave25
from tmt.runtime import w36_d49_hard_span_kv_starvation as wave
from tmt.util.validation import ValidationError


class ListSubclass(list):
    pass


class TupleSubclass(tuple):
    pass


@pytest.fixture
def lock(monkeypatch, tmp_path):
    path = tmp_path.resolve() / 'canonical' / 'once.lock'
    monkeypatch.setattr(wave, 'LOCK_PATH', path)
    return path


@pytest.fixture
def launcher():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('w36_launcher', root / wave.FROZEN_FILES[2])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_heldout(monkeypatch):
    monkeypatch.setattr(wave, 'match_models', lambda: {arm: (10, 100) for arm in wave.ARMS})
    monkeypatch.setattr(wave, 'frozen_digests', lambda root: {})
    monkeypatch.setattr(wave, '_run_schedule', lambda *args: [])


@pytest.mark.parametrize(
    'mode,seeds,cells,match',
    [
        ('dev', ListSubclass([11]), [('tmt0', 11)], 'seeds must be a plain'),
        ('dev', TupleSubclass((11,)), [('tmt0', 11)], 'seeds must be a plain'),
        ('dev', iter([11]), [('tmt0', 11)], 'seeds must be a plain'),
        ('dev', (), [('tmt0', 11)], 'nonempty integers'),
        ('dev', ('11',), [('tmt0', 11)], 'nonempty integers'),
        ('dev', (True,), [('tmt0', 11)], 'nonempty integers'),
        ('dev', (11, 11), [('tmt0', 11)], 'duplicate seeds'),
        ('dev', (735001,), [('tmt0', 735001)], 'frozen dev cohort'),
        ('dev', (44,), [('tmt0', 44)], 'frozen dev cohort'),
        ('other', (11,), [('tmt0', 11)], 'mode must be'),
        ('held_out', wave.HELDOUT_SEEDS[::-1], (), 'ordered frozen cohort'),
        ('held_out', wave.HELDOUT_SEEDS[:-1], (), 'ordered frozen cohort'),
        ('held_out', wave.HELDOUT_SEEDS, (('tmt0', wave.HELDOUT_SEEDS[0]),), 'complete ordered'),
        ('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS)[::-1], 'complete ordered'),
        ('dev', (11,), ListSubclass([('tmt0', 11)]), 'cell_pairs must be a plain'),
        ('dev', (11,), TupleSubclass((('tmt0', 11),)), 'cell_pairs must be a plain'),
        ('dev', (11,), iter([('tmt0', 11)]), 'cell_pairs must be a plain'),
        ('dev', (11,), (), 'cell_pairs must be nonempty'),
        ('dev', (11,), [ListSubclass(['tmt0', 11])], 'each cell pair must be a plain'),
        ('dev', (11,), [TupleSubclass(('tmt0', 11))], 'each cell pair must be a plain'),
        ('dev', (11,), ['tmt0'], 'each cell pair must be a plain'),
        ('dev', (11,), [('tmt0',)], 'must contain an arm and seed'),
        ('dev', (11,), [('nope', 11)], 'unknown cell arm'),
        ('dev', (11,), [('tmt0', '11')], 'seed must be in the mode cohort'),
        ('dev', (11,), [('tmt0', 22)], 'seed must be in the mode cohort'),
        ('dev', (11,), [('tmt0', 11), ('tmt0', 11)], 'duplicate cell pairs'),
    ],
)
def test_rejects_bad_schedule_before_lock(mode, seeds, cells, match, lock, tmp_path, forbid_call, monkeypatch):
    monkeypatch.setattr(wave, '_acquire_lock', forbid_call)
    monkeypatch.setattr(wave, 'match_models', forbid_call)
    with pytest.raises(ValidationError, match = match):
        wave.run(mode, seeds, cells, tmp_path / 'out.json', lock)
    assert not lock.parent.exists()


def test_materialized_schedule_survives_mutation_at_lock(lock, tmp_path, monkeypatch, fake_heldout):
    seeds = list(wave.HELDOUT_SEEDS)
    cells = [list(pair) for pair in wave.schedule(wave.HELDOUT_SEEDS)]
    acquire = wave._acquire_lock

    def mutate(canonical, payload):
        assert canonical == lock
        seeds[:] = [11]
        cells[0][:] = ['tmt0', 11]
        cells.clear()
        acquire(canonical, payload)

    def inspect(frozen_seeds, frozen_cells, workers, specs):
        assert type(frozen_seeds) is tuple
        assert frozen_seeds == wave.HELDOUT_SEEDS
        assert type(frozen_cells) is tuple
        assert all(type(pair) is tuple for pair in frozen_cells)
        assert frozen_cells == wave.schedule(wave.HELDOUT_SEEDS)
        assert workers == 4
        return []

    monkeypatch.setattr(wave, '_acquire_lock', mutate)
    monkeypatch.setattr(wave, '_run_schedule', inspect)
    with monkeypatch.context() as relative:
        relative.chdir(tmp_path.resolve())
        result = wave.run('held_out', seeds, cells, 'out.json', 'canonical/once.lock', freeze_sha = 'a' * 40)
    assert json.loads(lock.read_text())['cells'][0] == ['tmt0', wave.HELDOUT_SEEDS[0]]
    assert result['seeds'] == wave.HELDOUT_SEEDS


def test_resolves_exact_lock_path(lock, tmp_path, monkeypatch):
    assert wave.resolve_pinned_lock(lock) == lock
    monkeypatch.chdir(tmp_path.resolve())
    assert wave.resolve_pinned_lock(Path('canonical/once.lock')) == lock
    with pytest.raises(ValidationError, match = 'may not contain'):
        wave.resolve_pinned_lock(lock.parent / 'missing' / '..' / lock.name)
    with pytest.raises(ValidationError, match = 'lock path must be'):
        wave.resolve_pinned_lock(lock.with_name('wrong.lock'))


@pytest.mark.parametrize('kind', ['parent', 'dangling_parent', 'leaf', 'dangling_leaf', 'loop'])
def test_lock_rejects_symlink_prefix(lock, tmp_path, kind):
    target = tmp_path / 'real'
    if kind in ('parent', 'leaf'):
        target.mkdir() if kind == 'parent' else target.touch()
    if kind in ('parent', 'dangling_parent'):
        lock.parent.symlink_to(target, target_is_directory = True)
    else:
        lock.parent.mkdir()
        lock.symlink_to(lock if kind == 'loop' else target)
    with pytest.raises(ValidationError, match = 'contains symlink'):
        wave.resolve_pinned_lock(lock)


@pytest.mark.parametrize('error', [errno.ELOOP, errno.EACCES, errno.ENOTDIR])
def test_lstat_checks_raw_prefixes_and_fails_closed(lock, tmp_path, monkeypatch, error):
    seen = []
    lstat = wave.os.lstat

    def fail(path, *args, **kwargs):
        seen.append(Path(path))
        if Path(path) == lock.parent:
            raise OSError(error, 'injected prefix error')
        return lstat(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(wave.os, 'lstat', fail)
        with pytest.raises(ValidationError, match = 'cannot validate lock path'):
            wave.resolve_pinned_lock(lock)
    expected = list(reversed(lock.parents))
    assert seen == expected


@pytest.mark.parametrize('style', ['lexical', 'dangling'])
@pytest.mark.parametrize('relation', ['equal', 'ancestor', 'descendant'])
def test_output_overlap_rejected_in_library_and_cli(lock, tmp_path, launcher, monkeypatch, forbid_call, style, relation):
    target = {'equal': lock, 'ancestor': lock.parent, 'descendant': lock / 'out.json'}[relation]
    output = target
    if style == 'dangling':
        output = tmp_path / 'alias'
        output.symlink_to(target)
    monkeypatch.setattr(wave, '_acquire_lock', forbid_call)
    monkeypatch.setattr(wave, 'match_models', forbid_call)
    with pytest.raises(ValidationError, match = 'overlaps held-out lock'):
        wave.run('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS), output, lock, freeze_sha = 'a' * 40)
    with pytest.raises(SystemExit) as error:
        launcher.main(['held_out', str(output), '--lock', str(lock), '--freeze-sha', 'a' * 40])
    assert error.value.code == 2
    assert not lock.parent.exists()


def test_cli_rejects_invalid_lock_as_usage_error(lock, tmp_path, launcher, capsys):
    with pytest.raises(SystemExit) as error:
        launcher.main(['held_out', str(tmp_path / 'out.json'), '--lock', str(lock.parent / '..' / 'alias')])
    assert error.value.code == 2
    assert 'lock path may not contain' in capsys.readouterr().err
    assert not lock.parent.exists()


def test_output_follows_dangling_symlink_in_parent(lock, tmp_path):
    alias = tmp_path / 'redirect'
    alias.symlink_to(lock, target_is_directory = True)
    with pytest.raises(ValidationError, match = 'overlaps held-out lock'):
        wave.reject_out_path_overlapping_lock(alias / 'missing' / 'out.json', lock)


def test_lock_creation_is_exclusive(lock, monkeypatch):
    import os

    real_open = os.open
    opened = []

    def inspect(path, flags, mode):
        opened.append((path, flags))
        return real_open(path, flags, mode)

    monkeypatch.setattr(wave.os, 'open', inspect)
    wave._acquire_lock(lock, {'sample': []})
    assert opened == [(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)]
    assert json.loads(lock.read_text()) == {'sample': []}


@pytest.mark.parametrize('workers,freeze_sha', [(3, 'a' * 40), (True, 'a' * 40), (0, 'a' * 40), (4, None), (4, 'a' * 39)])
def test_heldout_requires_frozen_execution_settings(lock, tmp_path, monkeypatch, forbid_call, workers, freeze_sha):
    monkeypatch.setattr(wave, 'match_models', forbid_call)
    with pytest.raises(ValidationError, match = 'workers|freeze SHA'):
        wave.run('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS), tmp_path / 'out', lock,
                 workers = workers, freeze_sha = freeze_sha)
    assert not lock.parent.exists()


def test_existing_output_cannot_claim_or_overwrite(lock, tmp_path, monkeypatch, forbid_call):
    out = tmp_path / 'out'
    out.write_text('evidence')
    monkeypatch.setattr(wave, '_acquire_lock', forbid_call)
    with pytest.raises(ValidationError, match = 'output already exists'):
        wave.run('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS), out, lock, freeze_sha = 'a' * 40)
    assert out.read_text() == 'evidence'
    assert not lock.parent.exists()


def test_failure_still_consumes_the_single_attempt(lock, tmp_path, fake_heldout, monkeypatch):
    def fail(*args):
        raise RuntimeError('worker crashed')

    monkeypatch.setattr(wave, '_run_schedule', fail)
    config = ('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS))
    with pytest.raises(RuntimeError, match = 'worker crashed'):
        wave.run(*config, tmp_path / 'attempt1.json', lock, freeze_sha = 'a' * 40)
    original_lock = lock.read_bytes()
    with pytest.raises(ValidationError, match = 'single-attempt held-out lock already exists'):
        wave.run(*config, tmp_path / 'attempt2.json', lock, freeze_sha = 'a' * 40)
    assert lock.read_bytes() == original_lock
    assert not list(tmp_path.glob('attempt*.json'))


def test_output_redirected_during_run_cannot_replace_lock(lock, tmp_path, fake_heldout, monkeypatch):
    original = tmp_path / 'destination'
    original.mkdir()
    out = original / lock.name

    def redirect(*args):
        original.rename(tmp_path / 'old-destination')
        original.symlink_to(lock.parent, target_is_directory = True)
        return []

    monkeypatch.setattr(wave, '_run_schedule', redirect)
    with pytest.raises(ValidationError, match = 'overlaps held-out lock'):
        wave.run('held_out', wave.HELDOUT_SEEDS, wave.schedule(wave.HELDOUT_SEEDS), out, lock, freeze_sha = 'a' * 40)
    assert json.loads(lock.read_text())['seeds'] == list(wave.HELDOUT_SEEDS)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_strict_json_before_publication(tmp_path, bad, monkeypatch, forbid_call):
    out = tmp_path / 'out.json'
    monkeypatch.setattr(wave, 'write_atomic_text', forbid_call)
    with pytest.raises(ValueError, match = 'Out of range float'):
        wave.write_result(out, {'bad': bad})
    assert not list(tmp_path.iterdir())


def test_output_published_by_atomic_rename(tmp_path, monkeypatch):
    out = tmp_path / 'out.json'
    replace = wave.os.replace

    def verify(staged, destination):
        assert staged.parent == destination.parent
        assert staged != out and destination == out
        assert not out.exists()
        assert json.loads(staged.read_text()) == {'valid': [1, 2]}
        replace(staged, destination)

    monkeypatch.setattr(wave.os, 'replace', verify)
    wave.write_result(out, {'valid': [1, 2]})
    assert list(tmp_path.iterdir()) == [out]
    with pytest.raises(ValidationError, match = 'output already exists'):
        wave.write_result(out, {'valid': []})
    assert json.loads(out.read_text()) == {'valid': [1, 2]}


def test_model_matching():
    specs = wave.match_models()
    assert tuple(specs) == wave.ARMS
    assert wave25.parameter_spread(specs) <= 0.02
    for arm, (dim, count) in specs.items():
        assert wave.build_model(arm, dim, wave.DEV_SEEDS[1]).count() == count


@pytest.mark.parametrize('arm', wave.ARMS)
def test_batched_matches_block_forward_and_selective_reset(arm):
    model = wave.build_model(arm, 16, wave.DEV_SEEDS[0])
    tokens = mx.array([[3, 7, 11, 12, 1, 160], [8, 9, 20, 24, 1, 163]])
    if arm == wave.SALIENCE:
        # Exercise the salience bank as well as the sliding window.
        tokens = mx.tile(tokens, (1, 6))
    actual, local, read = wave.forward(model, tokens)
    step = wave25.make_step(model)
    states = wave25.zero_states(model, tokens.shape[0])
    expected = []
    for index in range(tokens.shape[1]):
        states_before = states
        x, states, norms = step(tokens[:, index], states)
        expected.append(model.decoder.decode(x))
    assert mx.allclose(actual, mx.stack(expected, axis = 1), atol = 1e-5).item()
    if arm == wave.TITANS:
        assert mx.allclose(mx.linalg.norm(local[:, -1], axis = -1), norms[0], atol = 1e-6).item()
        assert mx.allclose(mx.linalg.norm(read[:, -1], axis = -1), norms[1], atol = 1e-6).item()
        reset_fields = wave25.zero_fields(states_before, ('titans_M', 'titans_S'))
        reset_x, _, _ = step(tokens[:, -1], reset_fields)
        reset = wave.forward(model, tokens, query_only = True, reset_titans = True)[0][:, -1]
        assert mx.allclose(reset, model.decoder.decode(reset_x), atol = 1e-5).item()
        assert not mx.allclose(reset, actual[:, -1]).item()
    else:
        assert mx.all(read == 0).item()


def test_paired_t_and_holm_on_eight_synthetic_pairs():
    rows = []
    seeds = tuple(range(8))
    for seed in seeds:
        for arm in wave.ARMS:
            value = (10 + seed) / 100 if arm != 'gdn@1.0' else (20 + 2 * seed) / 100
            rows.append({
                'arm': arm, 'seed': seed, 'spans': {'32': {'live': value, 'titans_gap': 0.0, 'all_state_gap': value}},
                'prose': {'bpb': 8.0}, 'ood': {'bpb': 8.0},
            })
    paired = wave.summarize(rows, seeds)['paired']
    primary = paired['live']['gdn@1.0 vs tmt0']
    assert primary['df'] == 7
    assert primary['mean'] == pytest.approx(0.135)
    assert primary['t'] == pytest.approx(15.588457268)
    assert (primary['lo'], primary['hi']) == pytest.approx((0.114521, 0.155479), abs = 1e-6)
    assert primary['p_holm'] == pytest.approx(7 * primary['p'])
    assert tuple(paired['titans_gap']) == (f'{wave.TITANS} live vs reset',)
