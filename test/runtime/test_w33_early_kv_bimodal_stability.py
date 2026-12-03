"""Wave 33 post-audit (H2 / M1) closures: lock/out-path overlap, exact-container snapshots, `..` / symlink locks.

Never runs the held-out benchmark: every test either rejects before the lock or stubs lock + dispatch.
"""

from __future__ import annotations

import errno
import importlib.util
import os
from pathlib import Path

import pytest

import tmt.runtime.w33_early_kv_stability as w33
import tmt.util.validation as validation


def _load_script():
    spec = importlib.util.spec_from_file_location(
        'run_w33_early_kv_stability_bimodal',
        Path(__file__).resolve().parents[2] / 'scripts' / 'run_w33_early_kv_stability.py',
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Reached(Exception):
    pass


def _canonical_in(tmp_path: Path, monkeypatch) -> Path:
    canon_dir = tmp_path / 'canon'
    canon_dir.mkdir(exist_ok = True)
    canon = canon_dir / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    monkeypatch.setattr(w33, 'DEFAULT_HELDOUT_LOCK', canon)
    return canon


def _kwargs(canon: Path, **overrides):
    kwargs = dict(
        mode = 'held_out',
        seeds = w33.HELDOUT_SEEDS,
        hp = w33.W33Hyperparams(),
        cell_pairs = w33.FOCUSED_CELL_PAIRS,
        workers = 1,
        lock_path = canon,
        out_path = canon.parent.parent / 'held_out.json',
        verbose = False,
    )
    kwargs.update(overrides)
    return kwargs


def _forbid_lock(monkeypatch) -> None:
    def _must_not_lock(*a, **k):  # pragma: no cover
        raise AssertionError('lock acquisition reached despite a failing guard')

    monkeypatch.setattr(w33, 'acquire_heldout_lock', _must_not_lock)


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob('*'))


# ---------------------------------------------------------------------------
# H2(a): out_path must not equal / sit inside / contain the lock path
# ---------------------------------------------------------------------------


def _overlap_outs(canon: Path, tmp_path: Path) -> dict[str, Path]:
    link = tmp_path / 'link_to_canon_dir'
    os.symlink(str(canon.parent), str(link))
    return {
        'out_equals_lock': canon,
        'out_inside_lock': canon / 'out.json',
        'lock_inside_out_parent_dir': canon.parent,
        'lock_inside_out_grandparent': canon.parent.parent,
        'out_dotdot_to_lock': canon.parent / 'sub' / '..' / canon.name,
        'out_symlinked_parent_equals_lock': link / canon.name,
        'out_relative_equals_lock': Path(os.path.relpath(canon)),
    }


@pytest.mark.parametrize(
    'name',
    [
        'out_equals_lock', 'out_inside_lock', 'lock_inside_out_parent_dir', 'lock_inside_out_grandparent',
        'out_dotdot_to_lock', 'out_symlinked_parent_equals_lock', 'out_relative_equals_lock',
    ],
)
def test_out_path_overlapping_lock_rejected_before_lock_acquisition(tmp_path: Path, monkeypatch, name: str):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = _overlap_outs(canon, tmp_path)[name]
    before = _tree(tmp_path)
    _forbid_lock(monkeypatch)

    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    assert not canon.exists()
    assert _tree(tmp_path) == before  # no lock, no temp file, nothing created


def test_non_overlapping_out_path_is_accepted_by_overlap_check(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    w33.reject_out_path_overlapping_lock(None, canon)
    w33.reject_out_path_overlapping_lock(tmp_path / 'held_out.json', canon)
    w33.reject_out_path_overlapping_lock(canon.parent / 'sibling.json', canon)
    w33.reject_out_path_overlapping_lock(tmp_path / f'{canon.name}.json', canon)  # shares a name prefix only


@pytest.mark.parametrize(
    'name', ['out_equals_lock', 'out_inside_lock', 'lock_inside_out_parent_dir', 'out_dotdot_to_lock'],
)
def test_cli_out_path_overlapping_lock_exits_2_before_lock(tmp_path: Path, monkeypatch, capsys, name: str):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = _overlap_outs(canon, tmp_path)[name]
    mod = _load_script()
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w33.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'reject_out_path_overlapping_lock', w33.reject_out_path_overlapping_lock)
    monkeypatch.setattr(mod, 'run_benchmark', lambda **k: pytest.fail('benchmark must not run'))
    before = _tree(tmp_path)

    rc = mod.main(['held_out', str(out), '--lock', str(canon)])
    assert rc == 2
    captured = capsys.readouterr()
    assert 'Traceback' not in captured.err and 'output path' in captured.err
    assert _tree(tmp_path) == before and not canon.exists()


# ---------------------------------------------------------------------------
# H2(b): exact tuple/list only; immutable tuple snapshots are what flows downstream
# ---------------------------------------------------------------------------


class _TupleSub(tuple):
    pass


class _ListSub(list):
    pass


class _DropAfterFirstIter(list):
    """Stateful list: iterates fully once, then silently drops its last item (a TOCTOU attempt)."""

    _used = False

    def __iter__(self):
        items = list.__iter__(self)
        if self._used:
            return iter(list(items)[:-1])
        self._used = True
        return items


@pytest.mark.parametrize(
    'name',
    [
        'seeds_tuple_sub', 'seeds_list_sub', 'seeds_stateful', 'pairs_tuple_sub', 'pairs_list_sub',
        'pairs_stateful', 'pair_tuple_sub', 'pair_list_sub',
    ],
)
def test_container_subclasses_rejected_before_lock(tmp_path: Path, monkeypatch, name: str):
    canon = _canonical_in(tmp_path, monkeypatch)
    pairs = w33.FOCUSED_CELL_PAIRS
    overrides = {
        'seeds_tuple_sub': {'seeds': _TupleSub(w33.HELDOUT_SEEDS)},
        'seeds_list_sub': {'seeds': _ListSub(w33.HELDOUT_SEEDS)},
        'seeds_stateful': {'seeds': _DropAfterFirstIter(w33.HELDOUT_SEEDS)},
        'pairs_tuple_sub': {'cell_pairs': _TupleSub(pairs)},
        'pairs_list_sub': {'cell_pairs': _ListSub(pairs)},
        'pairs_stateful': {'cell_pairs': _DropAfterFirstIter(pairs)},
        'pair_tuple_sub': {'cell_pairs': (_TupleSub(pairs[0]),) + tuple(pairs[1:])},
        'pair_list_sub': {'cell_pairs': (_ListSub(pairs[0]),) + tuple(pairs[1:])},
    }[name]
    _forbid_lock(monkeypatch)
    before = _tree(tmp_path)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, **overrides))
    assert _tree(tmp_path) == before and not canon.exists()


def test_guard_returns_immutable_tuple_snapshots(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    seeds_in = list(w33.HELDOUT_SEEDS)
    pairs_in = [list(p) for p in w33.FOCUSED_CELL_PAIRS]
    lock, seeds_out, pairs_out, _out = w33._guard_heldout_call(
        w33.W33Hyperparams(), seeds_in, pairs_in, 1, canon, tmp_path / 'o.json'
    )
    assert lock == canon
    assert type(seeds_out) is tuple and seeds_out == w33.HELDOUT_SEEDS
    assert type(pairs_out) is tuple and pairs_out == w33.FOCUSED_CELL_PAIRS
    assert all(type(p) is tuple for p in pairs_out)

    seeds_in.clear()
    pairs_in[0][0] = 'mutated'
    pairs_in.pop()
    assert seeds_out == w33.HELDOUT_SEEDS and pairs_out == w33.FOCUSED_CELL_PAIRS

    # `seeds=None` is materialized to the frozen tuple.
    _, s_none, _, _ = w33._guard_heldout_call(None, None, w33.FOCUSED_CELL_PAIRS, 1, canon, None)
    assert s_none is w33.HELDOUT_SEEDS


def test_run_benchmark_dispatches_materialized_tuples_even_if_caller_mutates_inputs(
    tmp_path: Path, monkeypatch,
):
    canon = _canonical_in(tmp_path, monkeypatch)
    seeds_in = list(w33.HELDOUT_SEEDS)
    pairs_in = [list(p) for p in w33.FOCUSED_CELL_PAIRS]
    seen: dict[str, object] = {}

    def _fake_acquire(lock_path, *, seeds):
        seen['lock_seeds'] = seeds
        # Caller-side mutation AFTER validation, at the last moment before dispatch.
        seeds_in.clear()
        pairs_in.clear()
        return Path(lock_path)

    def _fake_worker(job):
        return {'job': job}

    def _fake_summarize(runs, checked_seeds, backbones, regimes, hp):
        seen.update(runs = runs, checked_seeds = checked_seeds, backbones = backbones, regimes = regimes)
        raise _Reached

    monkeypatch.setattr(w33, 'acquire_heldout_lock', _fake_acquire)
    monkeypatch.setattr(w33, '_cell_worker', _fake_worker)
    monkeypatch.setattr(w33, 'summarize_results', _fake_summarize)
    with pytest.raises(_Reached):
        w33.run_benchmark(**_kwargs(canon, seeds = seeds_in, cell_pairs = pairs_in))

    assert type(seen['lock_seeds']) is tuple and seen['lock_seeds'] == w33.HELDOUT_SEEDS
    assert type(seen['checked_seeds']) is tuple and seen['checked_seeds'] == w33.HELDOUT_SEEDS
    runs = seen['runs']
    assert len(runs) == len(w33.HELDOUT_SEEDS) * len(w33.FOCUSED_CELL_PAIRS)
    dispatched = [(r['job'][0], r['job'][1], r['job'][2]) for r in runs]
    assert dispatched == [(s, b, r) for s in w33.HELDOUT_SEEDS for b, r in w33.FOCUSED_CELL_PAIRS]


# ---------------------------------------------------------------------------
# M1: `..` components and symlink cycles are always rejected before lock/dispatch
# ---------------------------------------------------------------------------


def _bad_lock_paths(canon: Path, tmp_path: Path) -> dict[str, Path]:
    a, b = canon.parent / 'a', canon.parent / 'b'
    os.symlink(str(b), str(a))  # a -> b -> a cycle, inside the canonical lock dir
    os.symlink(str(a), str(b))
    (canon.parent / 'real_sub').mkdir()
    real_link = tmp_path / 'real_link'
    os.symlink(str(canon.parent), str(real_link))  # benign (non-cyclic) symlinked parent
    return {
        'cycle_dotdot': a / '..' / canon.name,
        'cycle_bare': a,
        'cycle_through': a / canon.name,
        'plain_dotdot': canon.parent / 'real_sub' / '..' / canon.name,
        'dotdot_noop_leading': canon.parent / '..' / canon.parent.name / canon.name,
        'relative_dotdot': Path('..') / canon.parent.name / canon.name,
        'symlinked_parent': real_link / canon.name,
    }


@pytest.mark.parametrize(
    'name',
    [
        'cycle_dotdot', 'cycle_bare', 'cycle_through', 'plain_dotdot', 'dotdot_noop_leading',
        'relative_dotdot', 'symlinked_parent',
    ],
)
def test_dotdot_and_symlink_locks_rejected_before_lock_and_dispatch(tmp_path: Path, monkeypatch, name: str):
    canon = _canonical_in(tmp_path, monkeypatch)
    bad = _bad_lock_paths(canon, tmp_path)[name]
    _forbid_lock(monkeypatch)
    monkeypatch.setattr(w33, '_cell_worker', lambda job: pytest.fail('dispatch reached'))
    before = _tree(tmp_path)

    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(bad)
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(str(bad))
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, lock_path = bad))
    assert not canon.exists() and _tree(tmp_path) == before

    mod = _load_script()
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w33.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', lambda **k: pytest.fail('benchmark must not run'))
    out = tmp_path / 'held_out.json'
    assert mod.main(['held_out', str(out), '--lock', str(bad)]) == 2
    assert not out.exists() and not canon.exists() and _tree(tmp_path) == before


def test_symlinked_canonical_lock_file_itself_is_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    target = tmp_path / 'elsewhere.lock'
    os.symlink(str(target), str(canon))  # dangling symlink AT the canonical name
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(canon)


def test_lstat_eloop_is_a_clean_rejection_not_a_resolve_fallthrough(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    real_lstat = os.lstat
    target = str(canon)

    def _eloop(path, *a, **k):
        if str(path) == target:
            raise OSError(errno.ELOOP, 'Too many levels of symbolic links')
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, 'lstat', _eloop)
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(canon)


def test_canonical_lock_without_dotdot_or_symlink_still_accepted(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    assert w33.resolve_pinned_lock(canon) == canon  # not yet created
    canon.write_text('x', encoding = 'utf-8')
    assert w33.resolve_pinned_lock(str(canon)) == canon  # existing regular file


# ---------------------------------------------------------------------------
# H2 (re-audit 2): raw out_path validated before the lock (`..`, existing/dangling entries, ENOTDIR/ELOOP)
# ---------------------------------------------------------------------------


def _wire_cli(mod, monkeypatch) -> None:
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w33.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'reject_out_path_overlapping_lock', w33.reject_out_path_overlapping_lock)
    monkeypatch.setattr(mod, 'run_benchmark', lambda **k: pytest.fail('benchmark must not run'))


def test_out_dotdot_after_lock_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    canon = _canonical_in(tmp_path, monkeypatch)
    # abspath/realpath reduce this to a sibling of the lock, but the raw path would ENOTDIR once the lock exists.
    out = canon / '..' / 'output.json'
    _forbid_lock(monkeypatch)
    before = _tree(tmp_path)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    mod = _load_script()
    _wire_cli(mod, monkeypatch)
    assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err and 'error:' in err
    assert _tree(tmp_path) == before and not canon.exists()


def test_out_existing_dangling_symlink_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = tmp_path / 'output.json'
    os.symlink(str(tmp_path / 'elsewhere.json'), str(out))  # dangling: exists() is False, lexists() is True
    assert not out.exists() and os.path.lexists(out)
    _forbid_lock(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    mod = _load_script()
    _wire_cli(mod, monkeypatch)
    assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert os.path.islink(out) and not (tmp_path / 'elsewhere.json').exists() and not canon.exists()


def test_out_existing_regular_file_and_symlink_component_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    existing = tmp_path / 'already.json'
    existing.write_text('{}')
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(existing, canon)
    real = tmp_path / 'real_dir'
    real.mkdir()
    link = tmp_path / 'link_dir'
    os.symlink(str(real), str(link))
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(link / 'new.json', canon)
    assert w33.reject_out_path_overlapping_lock(real / 'new.json', canon) == real / 'new.json'


def test_out_enotdir_ancestor_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    canon = _canonical_in(tmp_path, monkeypatch)
    blocker = tmp_path / 'not_a_dir'
    blocker.write_text('x')
    out = blocker / 'sub' / 'output.json'
    _forbid_lock(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    mod = _load_script()
    _wire_cli(mod, monkeypatch)
    assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert not canon.exists()


def test_out_eloop_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    a, b = tmp_path / 'a', tmp_path / 'b'
    os.symlink(str(b), str(a))
    os.symlink(str(a), str(b))
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(a / 'out.json', canon)


def test_out_non_enoent_lstat_error_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    real_lstat = os.lstat

    def _boom(path, *a, **k):
        if str(path).endswith('boom_out.json'):
            raise OSError(errno.EACCES, 'denied')
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, 'lstat', _boom)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(tmp_path / 'boom_out.json', canon)


def test_resolve_pinned_lock_enotdir_ancestor_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    blocker = tmp_path / 'not_a_dir'
    blocker.write_text('x')
    bad = blocker / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    monkeypatch.setattr(w33, 'DEFAULT_HELDOUT_LOCK', bad)  # canonical path itself sits under a non-directory
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(bad)
    mod = _load_script()
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w33.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', lambda **k: pytest.fail('benchmark must not run'))
    assert mod.main(['held_out', str(tmp_path / 'o.json'), '--lock', str(bad)]) == 2
    assert 'Traceback' not in capsys.readouterr().err


def test_nested_cell_pairs_element_types_validated_on_snapshots(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    good = [list(p) for p in w33.FOCUSED_CELL_PAIRS]
    cases = {
        'int_element': [[good[0][0], 1], *good[1:]],
        'bool_in_str_slot': [[True, good[0][1]], *good[1:]],
        'len_three': [[*good[0], 'x'], *good[1:]],
        'len_one': [[good[0][0]], *good[1:]],
        'str_pair': ['ab', *good[1:]],
    }
    _forbid_lock(monkeypatch)
    for name, pairs in cases.items():
        with pytest.raises(validation.ValidationError):
            w33._guard_heldout_call(w33.W33Hyperparams(), None, pairs, 1, canon, None)
    # Nested lists are accepted only as exact lists/tuples of two exact strs, and are copied FIRST:
    lock, _, pairs_out, _ = w33._guard_heldout_call(w33.W33Hyperparams(), None, good, 1, canon, None)
    good[0][0] = 'mutated'
    assert pairs_out == w33.FOCUSED_CELL_PAIRS and all(type(p) is tuple for p in pairs_out)


# ---------------------------------------------------------------------------
# Re-audit 3: full-prefix lstat walk (H1), single path conversion + identity container checks (M1), direct ELOOP (L1)
# ---------------------------------------------------------------------------


def test_out_overlong_leaf_under_missing_parent_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = tmp_path / 'missing_parent' / ('x' * 256 + '.json')  # ENAMETOOLONG leaf under a non-existent parent
    out_long_mid = tmp_path / ('y' * 256) / 'missing' / 'out.json'  # overlong component in the middle
    _forbid_lock(monkeypatch)
    before = _tree(tmp_path)
    for bad in (out, out_long_mid):
        with pytest.raises(validation.ValidationError):
            w33.reject_out_path_overlapping_lock(bad, canon)
        with pytest.raises(validation.ValidationError):
            w33.run_benchmark(**_kwargs(canon, out_path = bad))
        mod = _load_script()
        _wire_cli(mod, monkeypatch)
        assert mod.main(['held_out', str(bad), '--lock', str(canon)]) == 2
        assert 'Traceback' not in capsys.readouterr().err
    assert _tree(tmp_path) == before and not canon.exists()


def test_out_descendant_non_enoent_error_under_missing_parent_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = tmp_path / 'missing_parent' / 'child.json'
    real_lstat = os.lstat

    def _toolong(path, *a, **k):
        if str(path) == str(out):
            raise OSError(errno.ENAMETOOLONG, 'File name too long')
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, 'lstat', _toolong)
    _forbid_lock(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    assert not canon.exists()


def test_lock_descendant_non_enoent_error_under_missing_parent_rejected(tmp_path: Path, monkeypatch):
    canon_dir = tmp_path / 'missing_canon_dir'  # never created: every ancestor lstat below it is ENOENT
    canon = canon_dir / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    monkeypatch.setattr(w33, 'DEFAULT_HELDOUT_LOCK', canon)
    real_lstat = os.lstat

    def _toolong(path, *a, **k):
        if str(path) == str(canon):
            raise OSError(errno.ENAMETOOLONG, 'File name too long')
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, 'lstat', _toolong)
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(canon)
    assert not canon_dir.exists()


def test_write_json_excl_publishes_255_byte_basename(tmp_path: Path):
    name = 'a' * 250 + '.json'
    assert len(name.encode()) == 255
    out = tmp_path / 'sub' / name
    assert w33.write_json_excl(out, {'k': 1}) == out
    assert out.read_text(encoding = 'utf-8') == '{\n  "k": 1\n}\n'
    assert [p.name for p in out.parent.iterdir()] == [name]  # temp sibling removed, nothing stray
    with pytest.raises(validation.ValidationError):
        w33.write_json_excl(out, {'k': 2})
    assert [p.name for p in out.parent.iterdir()] == [name]


class _StatefulPath(type(Path())):
    """`Path` subclass whose `__fspath__` / `__str__` change on every call."""

    _n = 0

    def __fspath__(self):
        type(self)._n += 1
        return f'{super().__fspath__()}.{type(self)._n}'

    def __str__(self):
        return self.__fspath__()


def test_stateful_path_subclass_rejected_before_lock(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = _StatefulPath(tmp_path / 'held_out.json')
    _forbid_lock(monkeypatch)
    before = _tree(tmp_path)
    with pytest.raises(validation.ValidationError):
        w33._guard_heldout_call(w33.W33Hyperparams(), None, w33.FOCUSED_CELL_PAIRS, 1, canon, out)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    assert _tree(tmp_path) == before and not canon.exists()


def test_guard_returns_fresh_plain_validated_out_path_and_run_benchmark_writes_it(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    for out_in in (tmp_path / 'o.json', str(tmp_path / 'o.json')):
        _, _, _, out_checked = w33._guard_heldout_call(
            w33.W33Hyperparams(), None, w33.FOCUSED_CELL_PAIRS, 1, canon, out_in
        )
        assert type(out_checked) is type(Path()) and out_checked == tmp_path / 'o.json'
    for bad in (b'x.json', 3):
        with pytest.raises(validation.ValidationError):
            w33._guard_heldout_call(w33.W33Hyperparams(), None, w33.FOCUSED_CELL_PAIRS, 1, canon, bad)

    # run_benchmark must hand the guard's validated Path (not the caller's argument) to the writer.
    seen: list[Path] = []
    monkeypatch.setattr(w33, 'acquire_heldout_lock', lambda *a, **k: canon)
    monkeypatch.setattr(w33, '_cell_worker', lambda job: {})
    monkeypatch.setattr(w33, 'summarize_results', lambda *a, **k: {})
    monkeypatch.setattr(w33, 'write_json_excl', lambda p, payload: seen.append(p) or p)
    w33.run_benchmark(**_kwargs(canon, out_path = str(tmp_path / 'o.json')))
    assert len(seen) == 1 and type(seen[0]) is type(Path()) and seen[0] == tmp_path / 'o.json'


class _EqMeta(type):
    def __eq__(cls, other):  # makes `type(x) in (tuple, list)` succeed for the subclass
        return True

    __hash__ = type.__hash__


class _EqList(list, metaclass = _EqMeta):
    pass


class _EqTuple(tuple, metaclass = _EqMeta):
    pass


def test_custom_eq_metaclass_containers_rejected_by_guard(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    assert _EqList in (tuple, list)  # the old membership check would have accepted it
    good = [list(p) for p in w33.FOCUSED_CELL_PAIRS]
    cases = {
        'seeds': (_EqList(w33.HELDOUT_SEEDS), w33.FOCUSED_CELL_PAIRS),
        'seeds_tuple': (_EqTuple(w33.HELDOUT_SEEDS), w33.FOCUSED_CELL_PAIRS),
        'cell_pairs': (None, _EqList(good)),
        'cell_pairs_tuple': (None, _EqTuple(w33.FOCUSED_CELL_PAIRS)),
        'nested_pair': (None, [_EqList(good[0]), *good[1:]]),
        'nested_pair_tuple': (None, [_EqTuple(good[0]), *good[1:]]),
    }
    _forbid_lock(monkeypatch)
    for name, (seeds, pairs) in cases.items():
        with pytest.raises(validation.ValidationError):
            w33._guard_heldout_call(w33.W33Hyperparams(), seeds, pairs, 1, canon, None)
    assert not canon.exists()


def test_out_direct_injected_lstat_eloop_rejected(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    out = tmp_path / 'eloop_out.json'
    real_lstat = os.lstat

    def _eloop(path, *a, **k):
        if str(path) == str(out):
            raise OSError(errno.ELOOP, 'Too many levels of symbolic links')
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, 'lstat', _eloop)
    _forbid_lock(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w33.reject_out_path_overlapping_lock(out, canon)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**_kwargs(canon, out_path = out))
    assert not canon.exists()
