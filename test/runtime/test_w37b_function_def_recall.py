import ast
import errno
import importlib.util
import json
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tmt.model import w37b_function_ast as fast
from tmt.model.w34_multiscale_kv import MultiScaleReader
from tmt.runtime import w37b_function_def_recall as bench
from tmt.runtime.checkpoint import preserve_seed
from tmt.util.validation import ValidationError

ERRORS = (ValueError, ValidationError)


def _main():
    path = Path(bench.__file__).resolve().parents[3] / 'scripts' / 'run_w37b_function_def_recall.py'
    spec = importlib.util.spec_from_file_location('run_w37b_function_def_recall', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def _tree(path):
    return sorted(str(item) for item in Path(path).rglob('*')) if Path(path).exists() else []


# ---- safe AST evaluator ---------------------------------------------------

@pytest.mark.parametrize(('source', 'outputs'), [
    ('def A(A):return A+3', (-4, 1, 2, 3, 4, 5, 6, 8, 14)),
    ('def A(A):return A*2', (-14, -4, -2, 0, 2, 4, 6, 10, 22)),
    ('def A(A):return A-1', (-8, -3, -2, -1, 0, 1, 2, 4, 10)),
    ('def A(A):return 3+A*2', (-11, -1, 1, 3, 5, 7, 9, 13, 25)),
    ('def A(A):return -A', (7, 2, 1, 0, -1, -2, -3, -5, -11)),
    ('def A(A):return +A', (-7, -2, -1, 0, 1, 2, 3, 5, 11)),
    ('def A(A):return (A+1)*(A-1)', None),
    ('def A(A):return A*-3', (21, 6, 3, 0, -3, -6, -9, -15, -33)),
], ids=['add', 'mul', 'sub', 'precedence', 'neg', 'pos', 'product', 'unary-rhs'])
def test_whitelisted_functions_evaluate(source, outputs):
    result = fast.function_semantics(source)
    assert result is not None and result[0] == 'A'
    if outputs is not None:
        assert result[1] == outputs


@pytest.mark.parametrize('source', [
    'def A(A):return A**3', 'def A(A):return A/2', 'def A(A):return A//2', 'def A(A):return A%2',
    'def A(A):return A<<1', 'def A(A):return A&1', 'def A(A):return ~A', 'def A(A):return not A',
    'def A(A):return A+1.5', 'def A(A):return A+True', "def A(A):return A+'1'", 'def A(A):return A+None',
    'def A(A):return abs(A)', 'def A(A):return A.real', 'def A(A):return A[0]', 'def A(A):return (A,)',
    'def A(A):return lambda: A', 'def A(A):return A if A else 1', 'def A(A):return A<1',
    'def A(A):return [A]', 'def A(A):return B+1', 'def A(A):return __import__("os")',
    'def A(A):return A+1000001', 'def A(A):return 1+(2+(3+(4+(5+(6+(7+(8+(9+(10+(11+(12+(13+(14+(15+(16+(A)))))))))))))))))',
    'def A(A):\n    A=1\n    return A', 'def A(A):pass', 'def A(A):return', 'def A(A,B):return A', 'def A():return 1',
    'def A(A=1):return A', 'def A(*A):return A', 'def A(**A):return A', 'def A(A,/):return A', 'def A(*,A):return A',
    'def A(A:int):return A', 'def A(A)->int:return A', '@x\ndef A(A):return A', 'async def A(A):return A',
    'def A(A):return A\ndef B(B):return B', 'x=1', 'A+1', 'def A(A):\n def B(B):return B\n return A',
    'def A(A):return A+' + '1+' * 40 + '1',
], ids=lambda value: re.sub(r'\W+', '_', value)[:24])
def test_everything_else_is_refused(source):
    assert fast.function_semantics(source) is None


@pytest.mark.parametrize('source', [
    'def A(A):return A+', 'def A(A) return A', 'def A(A):return A+1)', '(' * 400, 'def A(A):return A\x00', b'def A(A):return A',
    None, 'x' * 600, 'def A(A):return ' + '(' * 300 + 'A' + ')' * 300,
], ids=['trailing-op', 'colon', 'paren', 'deep-open', 'nul', 'bytes', 'none', 'oversize', 'deep-nest'])
def test_invalid_sources_are_not_valid_and_never_crash(source):
    assert fast.ast_valid(source) is False
    assert fast.function_semantics(source) is None


def test_validity_and_semantics_are_distinct_judgements():
    assert fast.ast_valid('def A(A):return B+1') and fast.function_semantics('def A(A):return B+1') is None
    assert fast.ast_valid('def A(A):return A**2') and fast.function_semantics('def A(A):return A**2') is None
    assert not fast.ast_valid('def A(A):return A+')


@pytest.mark.parametrize(('left', 'right', 'same'), [
    ('def A(A):return A+3', 'def A(A):return A+3', True),
    ('def A(A):return A+3', 'def A(A):return 3+A', True),
    ('def A(A):return A*2', 'def A(A):return A+A', True),
    ('def A(A):return A-3', 'def A(A):return A+-3', True),
    ('def A(A):return A+3', 'def A(A):return A+4', False),
    ('def A(A):return A+3', 'def A(A):return A*3', False),
    ('def A(A):return A+3', 'def B(B):return B+3', False),
    ('def A(A):return A+3', 'def A(x):return x+3', True),
    ('def A(A):return A+3', 'def A(A):return A+', False),
    ('def A(A):return A+3', 'def A(A):return B+3', False),
    ('def A(A):return A**2', 'def A(A):return A**2', False),
], ids=['equal', 'commuted', 'double', 'neg-const', 'digit', 'op', 'name', 'param', 'broken', 'unbound', 'unsafe'])
def test_semantic_equivalence(left, right, same):
    assert fast.semantically_equivalent(left, right) is same


def test_candidate_text_is_never_executed(tmp_path):
    marker = tmp_path / 'pwned'
    for source in (
        f"def A(A):return open({str(marker)!r}, 'w')",
        f"def A(A):return __import__('pathlib').Path({str(marker)!r}).touch()",
        f"def A(A):return [open({str(marker)!r}, 'w')]",
    ):
        assert fast.ast_valid(source)
        assert fast.function_semantics(source) is None
    assert not marker.exists()


def test_model_source_never_calls_dynamic_execution():
    tree = ast.parse(Path(fast.__file__).read_text(encoding='utf-8'))
    banned = {'eval', 'exec', 'compile', '__import__', 'open', 'getattr', 'setattr'}
    called = {
        node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & banned
    assert not any(isinstance(node, ast.Attribute) and node.attr == 'literal_eval' for node in ast.walk(tree))
    runtime = ast.parse(Path(bench.__file__).read_text(encoding='utf-8'))
    assert not {
        node.func.id for node in ast.walk(runtime)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    } & {'eval', 'exec', 'compile', '__import__'}


def test_evaluator_bounds_magnitude_and_size():
    big = 'def A(A):return ' + '*'.join(['999999'] * 4)
    assert fast.function_semantics(big) is None
    many = 'def A(A):return ' + '+'.join(['A'] * 10)
    assert fast.function_semantics(many) is not None
    too_many = 'def A(A):return ' + '+'.join(['A'] * 40)
    assert fast.function_semantics(too_many) is None


# ---- episodes -------------------------------------------------------------

def _definition_lines(ep, key):
    text = ep.text[:ep.query - 16].decode('ascii')
    return re.findall(rf'def {key}\({key}\):return {key}([+*-][1-4])\n', text)


@pytest.mark.parametrize('cell', bench.CELLS)
@pytest.mark.parametrize('span', bench.LAGS)
@pytest.mark.parametrize('load', bench.LOADS)
def test_episodes_place_the_latest_definition_exactly_one_lag_before_the_query(load, span, cell):
    episodes = bench.make_probes(11, load, cell, span, 16)
    assert len({ep.text for ep in episodes}) == 16
    for index, ep in enumerate(episodes):
        assert ep.query - ep.value == span and span > bench.BANK.window
        assert chr(ep.text[ep.value]) == ep.body[0] and chr(ep.text[ep.value + 1]) == ep.body[1]
        assert ep.text[ep.query + 1:] == (ep.body + '\n').encode('ascii')
        assert ep.body[1] == bench.DIGITS[index % 4]
        lines = _definition_lines(ep, ep.key)
        assert lines[-1] == ep.body
        if cell == 'revised':
            assert len(lines) == 2 and lines[0] == ep.old_body != ep.body
            assert ep.text[ep.old_value:ep.old_value + 2].decode() == ep.old_body
        else:
            assert len(lines) == 1 and ep.old_value == -1 and ep.old_body == ''
        assert ep.value in ep.definitions
        assert len(ep.code) == len(ep.text)
        if load == 0.0:
            assert not any(ep.code)
        assert ep.text.isascii() and b'\0' not in ep.text


def test_code_distractors_use_helper_names_that_are_not_keys():
    seen_code = helpers = 0
    for ep in bench.make_probes(22, 0.4, 'revised', 96, 32):
        seen_code += sum(ep.code)
        assert len(set(ep.keys)) == bench.KEY_COUNT and ep.key in ep.keys
        for name in re.findall(r' def (\w)\(', ep.text.decode()):
            helpers += 1
            assert name not in ep.keys
    assert seen_code > 0 and helpers > 0


def test_generators_are_seeded_and_distinct():
    batches = list(bench.train_batches(11, replace(bench.HP, updates=3)))
    repeat = list(bench.train_batches(11, replace(bench.HP, updates=3)))
    other = list(bench.train_batches(22, replace(bench.HP, updates=3)))
    assert batches == repeat != other
    assert all(len(batch) == bench.HP.batch_mult for batch in batches)


@pytest.mark.parametrize(('cell', 'span'), [('nope', 48), ('revised', 19), ('revised', 48.0), ('unrevised', True)])
def test_episode_rejects_unregistered_arguments(cell, span):
    with pytest.raises(ValueError):
        bench.episode(random.Random(1), random.Random(2), span, cell, 0.0)


# ---- seed split and grid snapshots ----------------------------------------

def test_seed_cohorts_are_disjoint_and_exact():
    assert bench.HELDOUT_SEEDS == (9371001, 9371012, 9371023, 9371034, 9371045, 9371056, 9371067, 9371078)
    assert set(bench.DEV_SEEDS).isdisjoint(bench.HELDOUT_SEEDS) and bench.DEV_SEEDS == (11, 22, 33)
    assert bench.verify_seed_split(bench.DEV_SEEDS, 'dev') == bench.DEV_SEEDS
    assert bench.verify_seed_split(list(bench.HELDOUT_SEEDS), 'held_out') == bench.HELDOUT_SEEDS


@pytest.mark.parametrize(('seeds', 'mode'), [
    (bench.HELDOUT_SEEDS, 'dev'), (bench.DEV_SEEDS, 'held_out'), ((11, 22, 33, 9371001), 'dev'),
    (bench.HELDOUT_SEEDS[:7], 'held_out'), ((11, 11, 33), 'dev'), (set(bench.DEV_SEEDS), 'dev'),
    (iter(bench.DEV_SEEDS), 'dev'), ((11.0, 22, 33), 'dev'), ((True, 22, 33), 'dev'), ((), 'dev'),
    (bench.DEV_SEEDS, 'test'), ('abc', 'dev'), ((-1, 22, 33), 'dev'), ((2 ** 32, 22, 33), 'dev'),
    (bench.DEV_SEEDS[::-1], 'dev'),
], ids=['held-in-dev', 'dev-in-held', 'mixed', 'short', 'dup', 'set', 'iter', 'float', 'bool', 'empty', 'mode', 'str',
        'negative', 'uint32', 'order'])
def test_seed_split_rejects_everything_else(seeds, mode):
    with pytest.raises(ValidationError):
        bench.verify_seed_split(seeds, mode)


def test_retired_wave_37a_seeds_are_never_reused():
    low, high = bench.RETIRED_SEED_RANGE
    assert (low, high) == (3589001, 3589078)
    assert not any(low <= seed <= high for seed in (*bench.DEV_SEEDS, *bench.HELDOUT_SEEDS))
    for seed in (low, 3589012, high):
        for mode in ('dev', 'held_out'):
            with pytest.raises(ValidationError):
                bench.verify_seed_split((seed, *bench.DEV_SEEDS[1:]), mode)
    assert bench.RUN_ROOT != Path('/var/tmp/tmt-w37-d52-d41-function-def-ast-recall')
    assert 'w37-d52' not in bench.CANONICAL_LOCK and 'held_out_w37.lock' not in bench.CANONICAL_LOCK


GRID = dict(seeds=(11, 22), cell_pairs=(('unrevised', 0), ('revised', 1)), loads=(0.0, 0.4), lags=(48, 72))


def _grid(**changes):
    return {**GRID, **changes}


def test_snapshot_grid_copies_before_validating():
    seeds, pairs, loads, lags = [11, 22], [['unrevised', 0], ('revised', 1)], [0.0, 0.4], [48, 72]
    snapshot = bench.snapshot_grid(seeds, pairs, loads, lags)
    seeds.append('x')
    pairs[0][0] = 7
    loads.append(float('nan'))
    lags.clear()
    assert snapshot == ((11, 22), (('unrevised', 0), ('revised', 1)), (0.0, 0.4), (48, 72))
    assert all(type(item) is tuple for item in (snapshot[0], snapshot[1], snapshot[2], snapshot[3], *snapshot[1]))


class _ListSubclass(list):
    pass


class _TupleSubclass(tuple):
    pass


@pytest.mark.parametrize('changes', [
    dict(seeds={11, 22}), dict(seeds=iter((11, 22))), dict(seeds='ab'), dict(seeds=_ListSubclass([11, 22])),
    dict(seeds=_TupleSubclass((11, 22))), dict(cell_pairs=(('a', 0), 'ab')), dict(cell_pairs=(('a', 0, 1),)),
    dict(cell_pairs=(('a', 0.0),)), dict(cell_pairs=((1, 0),)), dict(cell_pairs=((None, 0),)),
    dict(cell_pairs=(('a', True),)), dict(cell_pairs=(('a', 0), ('a', 0))), dict(cell_pairs=()),
    dict(seeds=(11.0, 22)), dict(seeds=(True, 22)), dict(seeds=(11, 11)), dict(seeds=(-1, 22)),
    dict(seeds=(2 ** 32 - 1, 22)), dict(seeds=()), dict(loads=(0, 0.4)), dict(loads=(float('nan'),)),
    dict(loads=(float('inf'),)), dict(loads=(1.5,)), dict(loads=(-0.1,)), dict(loads=('0.4',)),
    dict(loads=(True,)), dict(loads=()), dict(lags=(48.0,)), dict(lags=(True,)), dict(lags=(0,)),
    dict(lags=(2 ** 20,)), dict(lags=(-5,)), dict(lags=()), dict(lags=None), dict(cell_pairs=None),
    dict(loads=0.4), dict(lags=48),
], ids=lambda value: re.sub(r'\W+', '_', repr(value))[:30])
def test_snapshot_grid_rejects_bad_containers_and_elements(changes):
    with pytest.raises(ValidationError):
        bench.snapshot_grid(**_grid(**changes))


def test_frozen_grid_is_registered_exactly():
    assert bench.LOADS == (0.0, 0.4) and bench.LAGS == (48, 72, 96) and bench.CELLS == ('unrevised', 'revised')
    assert bench.snapshot_grid(bench.HELDOUT_SEEDS, bench.CELL_PAIRS, bench.LOADS, bench.LAGS)
    assert bench.ARMS == ('base_recurrent', 'context_swa', 'summary_tree_kv', 'internal_robin_kv')
    assert all(lag > bench.BANK.window for lag in bench.LAGS)
    assert bench.BANK.window == 24 and bench.BANK.slots == 16 and bench.SWA_BUDGET == 40


# ---- path and lock guards -------------------------------------------------

def _paths(tmp_path):
    lock = tmp_path / 'locks' / 'held_out_w37b.lock'
    root = tmp_path / 'run'
    return str(lock), root


def test_pinned_lock_accepts_only_the_canonical_string(tmp_path):
    lock, _root = _paths(tmp_path)
    assert bench.resolve_pinned_lock(lock, lock) == Path(lock)
    (tmp_path / 'locks').mkdir()
    assert bench.resolve_pinned_lock(lock, lock) == Path(lock)
    assert bench.resolve_pinned_lock(bench.CANONICAL_LOCK) == Path(bench.CANONICAL_LOCK)
    assert bench.CANONICAL_LOCK == '/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall/held_out_w37b.lock'
    for text in (lock + '/', lock.replace('/locks/', '/locks/../locks/'), lock.replace('/locks/', '//locks/'),
                 'locks/held_out_w37b.lock', str(tmp_path / 'other.lock'), None, b'x', 5, '', lock + '\0'):
        with pytest.raises(ValidationError):
            bench.resolve_pinned_lock(text, lock)
    assert not (tmp_path / 'other.lock').exists()


def test_pinned_lock_rejects_symlink_prefixes_and_unreadable_components(tmp_path, monkeypatch):
    real = tmp_path / 'real'
    real.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(real)
    through = str(link / 'held_out.lock')
    with pytest.raises(ValidationError, match='symlink'):
        bench.resolve_pinned_lock(through, through)
    (real / 'file').write_text('x')
    with pytest.raises(ValidationError):
        bench.resolve_pinned_lock(str(real / 'file' / 'held_out.lock'), str(real / 'file' / 'held_out.lock'))
    loop_a, loop_b = tmp_path / 'a', tmp_path / 'b'
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValidationError):
        bench.resolve_pinned_lock(str(loop_a / 'x'), str(loop_a / 'x'))
    final = real / 'held_out.lock'
    final.symlink_to(real / 'missing')
    with pytest.raises(ValidationError, match='symlink'):
        bench.resolve_pinned_lock(str(final), str(final))
    for code in (errno.ELOOP, errno.ENOTDIR, errno.EACCES, errno.EIO):
        def broken(path, code=code):
            raise OSError(code, 'fixture')

        with monkeypatch.context() as patch:
            patch.setattr(bench.os, 'lstat', broken)
            with pytest.raises(ValidationError, match='cannot inspect'):
                bench.resolve_pinned_lock(str(tmp_path / 'x' / 'y.lock'), str(tmp_path / 'x' / 'y.lock'))


def test_out_path_accepts_a_fresh_direct_child_of_the_run_root(tmp_path):
    lock, root = _paths(tmp_path)
    out = str(root / 'held_out.json')
    before = _tree(tmp_path)
    assert bench.reject_unsafe_out_path(out, lock, root) == Path(out)
    root.mkdir()
    assert bench.reject_unsafe_out_path(out, lock, root) == Path(out)
    assert _tree(tmp_path) == sorted([*before, str(root)])


@pytest.mark.parametrize('kind', [
    'relative', 'dotdot', 'dot', 'trailing', 'double', 'nul', 'bytes', 'none', 'empty', 'elsewhere', 'nested',
    'equals_lock', 'inside_lock', 'contains_lock', 'existing_file', 'existing_dir', 'dangling', 'live_link',
    'symlink_prefix', 'enotdir', 'journal_clash',
])
def test_out_path_rejections_create_nothing(tmp_path, kind):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'held_out_w37b.lock')
    out = str(root / 'held_out.json')
    if kind == 'relative':
        out = 'held_out.json'
    elif kind == 'dotdot':
        out = str(root / '..' / 'run' / 'held_out.json')
    elif kind == 'dot':
        out = f'{root}/./held_out.json'
    elif kind == 'trailing':
        out += '/'
    elif kind == 'double':
        out = str(root) + '//held_out.json'
    elif kind == 'nul':
        out += '\0'
    elif kind == 'bytes':
        out = out.encode()
    elif kind == 'none':
        out = None
    elif kind == 'empty':
        out = ''
    elif kind == 'elsewhere':
        out = str(tmp_path / 'held_out.json')
    elif kind == 'nested':
        out = str(root / 'sub' / 'held_out.json')
    elif kind == 'equals_lock':
        out = lock
    elif kind == 'inside_lock':
        out = lock + '/held_out.json'
    elif kind == 'contains_lock':
        lock = str(root / 'sub' / 'held_out_w37b.lock')
        out = str(root / 'sub')
    elif kind == 'existing_file':
        Path(out).write_text('x')
    elif kind == 'existing_dir':
        Path(out).mkdir()
    elif kind == 'dangling':
        Path(out).symlink_to(root / 'missing')
    elif kind == 'live_link':
        (tmp_path / 'target').write_text('x')
        Path(out).symlink_to(tmp_path / 'target')
    elif kind == 'symlink_prefix':
        link = tmp_path / 'link'
        link.symlink_to(root)
        out = str(link / 'held_out.json')
    elif kind == 'enotdir':
        (root / 'file').write_text('x')
        out = str(root / 'file' / 'held_out.json')
    else:
        out = lock
    before = _tree(tmp_path)
    with pytest.raises(ValidationError):
        bench.reject_unsafe_out_path(out, lock, root)
    assert _tree(tmp_path) == before


def test_out_path_realpath_overlap_with_the_lock_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'held_out_w37b.lock')
    out = str(root / 'held_out.json')
    real = os.path.realpath
    monkeypatch.setattr(bench.os.path, 'realpath', lambda path: lock if path == out else real(path))
    with pytest.raises(ValidationError, match='overlaps'):
        bench.reject_unsafe_out_path(out, lock, root)


def test_out_path_unreadable_component_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'held_out_w37b.lock')
    for code in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
        def broken(path, code=code):
            raise OSError(code, 'fixture')

        with monkeypatch.context() as patch:
            patch.setattr(bench.os, 'lstat', broken)
            with pytest.raises(ValidationError):
                bench.reject_unsafe_out_path(str(root / 'held_out.json'), lock, root)
    assert _tree(tmp_path) == [str(root)]


def test_journal_path_is_derived_from_the_output():
    assert bench.journal_path('/x/held_out.json') == Path('/x/held_out.rows.jsonl')
    assert bench._uint32(0, 'x') == 0 and bench._uint32(2 ** 32 - 1, 'x') == 2 ** 32 - 1
    for bad in (-1, 2 ** 32, 1.0, True, '1'):
        with pytest.raises(ValidationError):
            bench._uint32(bad, 'x')


# ---- synthetic rows -------------------------------------------------------

QUALITY = {bench.RECURRENT: 0.1, bench.SWA: 0.1, bench.SUMMARY: 0.5, bench.ROBIN: 0.7}


def _probe(arm, per_cell, index, load):
    exact = min(per_cell, round(per_cell * QUALITY[arm]) + index % 3)
    probe = dict(
        n=per_cell, exact=exact, ast=max(exact, per_cell - index % 2), semantic=exact, obsolete=0,
        ubits=round((8.0 - 4.0 * QUALITY[arm] + 0.01 * index) * per_cell * bench.GENERATED * bench.MICRO), terminated=exact, generated=['+1\n'],
    )
    if arm in bench.BANK_ARMS:
        probe['bank'] = dict(
            hits=exact, hit_correct=exact if exact == per_cell else max(0, exact - 1), valid_slots=16 * per_cell, pointer_ok=exact,
            code_slots=0 if load == 0.0 else per_cell * (3 if arm == bench.SUMMARY else 1) + index % 2,
        )
    return probe


def _rows(seeds, per_cell=bench.HP.per_cell, lags=bench.LAGS):
    rows = []
    for index, seed in enumerate(seeds):
        cells = {
            str(load): {
                cell: {str(span): {arm: _probe(arm, per_cell, index, load) for arm in bench.ARMS} for span in lags}
                for cell in bench.CELLS
            }
            for load in bench.LOADS
        }
        params = bench._REGISTERED_PARAMS.copy()
        params['spread'] = bench.parameter_spread({arm: params[arm] for arm in bench.ARMS})
        rows.append(dict(seed=seed, params=params, cells=cells, seconds=0.0, losses={}, dense_dims={}))
    return rows


def test_complete_rows_pass_and_every_gap_is_refused():
    rows = _rows(bench.DEV_SEEDS, 8)
    bench._require_complete_rows(rows, bench.DEV_SEEDS, 8)

    def mutate(change):
        copy = json.loads(json.dumps(rows))
        change(copy)
        with pytest.raises(ValueError):
            bench._require_complete_rows(copy, bench.DEV_SEEDS, 8)

    mutate(lambda r: r[0]['cells']['0.4']['revised'].pop('96'))
    mutate(lambda r: r[0]['cells'].pop('0.0'))
    mutate(lambda r: r[1]['cells']['0.0'].pop('revised'))
    mutate(lambda r: r[2]['cells']['0.0']['revised']['48'].pop('internal_robin_kv'))
    mutate(lambda r: r[2]['cells']['0.0']['revised']['48'].update(extra={}))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(n=7))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(n=8.0))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(n=True))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(exact=9))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(ast=-1))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(ubits=-1))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(ubits=1.5))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(ubits='x'))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(terminated=9))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(semantic=True))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['context_swa'].update(bank={}))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['internal_robin_kv']['bank'].update(pointer_ok=9))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['internal_robin_kv']['bank'].update(hit_correct=99))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['internal_robin_kv']['bank'].update(code_slots=10 ** 9))
    mutate(lambda r: r[0]['cells']['0.0']['revised']['48']['internal_robin_kv'].pop('bank'))
    mutate(lambda r: r[1].update(params={**r[1]['params'], 'base': 1}))
    mutate(lambda r: r[0]['params'].update(spread=0.05) or [row['params'].update(spread=0.05) for row in r])
    mutate(lambda r: [row['params'].update(spread=0) for row in r])
    mutate(lambda r: r.reverse())
    mutate(lambda r: r.pop())
    mutate(lambda r: r[0].update(seed=11.0))
    mutate(lambda r: r[0].update(params=None))
    for bad in ([], None, 'x', [None], [1, 2, 3]):
        with pytest.raises(ValueError):
            bench._require_complete_rows(bad, bench.DEV_SEEDS, 8)


def test_holm_families_have_the_registered_sizes_and_directions():
    rows = _rows(bench.HELDOUT_SEEDS)
    results = bench.paired_results(rows)
    assert {name: len(items) for name, items in results.items()} == {
        'recall': 24, 'ast_valid': 24, 'semantic_equiv': 24, 'bpb': 24, 'bank_hit': 4, 'acc_given_hit': 4,
        'code_write_rate': 1,
    }
    for items in results.values():
        usable = [item for item in items if item['p_raw'] is not None]
        assert usable
        assert all(item['df'] == 7 and item['n'] == 8 for item in usable)
        adjusted = [item['p_holm'] for item in sorted(usable, key=lambda item: item['holm_rank'])]
        assert adjusted == sorted(adjusted)
        assert all(item['ci95_low'] <= item['mean_diff'] <= item['ci95_high'] for item in usable)
        assert all(item['boot_ci95_low'] <= item['boot_ci95_high'] for item in usable)
    first = next(item for item in results['recall'] if item['arm_a'] == bench.ROBIN and item['arm_b'] == bench.SUMMARY)
    assert first['mean_diff'] > 0 and first['p_holm'] < 0.05 and first['greater'] == 8
    bpb = next(item for item in results['bpb'] if item['arm_a'] == bench.ROBIN and item['arm_b'] == bench.RECURRENT)
    assert bpb['mean_diff'] < 0
    assert results['code_write_rate'][0]['ratio'] == 0.4 and results['code_write_rate'][0]['cell'] == 'pooled'
    assert results == bench.paired_results(rows)


def test_unavailable_conditional_rate_stays_in_the_family_and_ranks_last(monkeypatch):
    original = bench.seed_metric

    def metric(row, load, cell, arm, name):
        if row['seed'] == bench.HELDOUT_SEEDS[0] and (load, cell, arm, name) == (0.4, 'revised', bench.ROBIN, 'acc_given_hit'):
            return None
        return original(row, load, cell, arm, name)

    monkeypatch.setattr(bench, 'seed_metric', metric)
    results = bench.paired_results(_rows(bench.HELDOUT_SEEDS))
    missing = [item for item in results['acc_given_hit'] if item['p_raw'] is None]
    assert len(missing) == 1 and missing[0]['n'] == 7 and missing[0]['p_holm'] is None
    assert missing[0]['boot_ci95_low'] is None
    assert len(results['acc_given_hit']) == 4


def test_bootstrap_is_deterministic_and_degenerate_on_constants():
    assert bench.bootstrap_ci([0.25] * 8, 'a') == (0.25, 0.25)
    first = bench.bootstrap_ci([0.1, 0.2, 0.3, 0.0, -0.1, 0.4, 0.2, 0.1], 'a')
    assert first == bench.bootstrap_ci([0.1, 0.2, 0.3, 0.0, -0.1, 0.4, 0.2, 0.1], 'a')
    assert bench.bootstrap_ci([0.1, 0.2, 0.3, 0.0, -0.1, 0.4, 0.2, 0.1], 'b')[0] <= first[1]
    assert first[0] <= statistics_mean([0.1, 0.2, 0.3, 0.0, -0.1, 0.4, 0.2, 0.1]) <= first[1]


def statistics_mean(values):
    return sum(values) / len(values)


def test_seed_metrics_and_disclosure_match_the_counts():
    rows = _rows(bench.HELDOUT_SEEDS, 8)
    row = rows[0]
    span = row['cells']['0.4']['revised']['48'][bench.ROBIN]
    assert bench.seed_metric(row, 0.4, 'revised', bench.ROBIN, 'recall') == pytest.approx(
        statistics_mean([s[bench.ROBIN]['exact'] / 8 for s in row['cells']['0.4']['revised'].values()]))
    assert bench.seed_metric(row, 0.4, 'revised', bench.ROBIN, 'bpb') == pytest.approx(span['ubits'] / (8 * 3 * bench.MICRO))
    assert bench.seed_metric(row, 0.4, 'revised', bench.SWA, 'bank_hit') is None
    assert bench.seed_metric(row, 0.4, 'pooled', bench.SWA, 'code_write_rate') is None
    assert bench.seed_metric(row, 0.0, 'pooled', bench.ROBIN, 'code_write_rate') == 0.0
    assert bench.seed_metric(row, 0.4, 'pooled', bench.SUMMARY, 'code_write_rate') > bench.seed_metric(
        row, 0.4, 'pooled', bench.ROBIN, 'code_write_rate')
    disclosure = bench.pooled_disclosure(rows)
    assert len(disclosure) == 2 * 2 * 4 + 2 * 2
    dense = next(item for item in disclosure if item['arm'] == bench.SWA and item['cell'] == 'revised' and item['load'] == 0.4)
    assert 'hits' not in dense and dense['probes'] == 8 * 8 * 3
    decision = bench.decision_summary(bench.paired_results(rows))['robin_minus_baseline']
    assert len(decision) == 3 * 2 * 2 * 4
    assert all(item['robin_better'] in (True, False) for item in decision)


# ---- journal, publication, and the runner --------------------------------

def _write_journal(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def _patched_lock(monkeypatch, tmp_path):
    root = tmp_path / 'run'
    lock = root / 'held_out_w37b.lock'
    monkeypatch.setattr(bench, 'RUN_ROOT', root)
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    return root, lock


FREEZE = {'commit': 'c' * 40, 'lf_sha256': {name: 'd' * 64 for name in bench.FROZEN_FILES}}


def _write_lock(lock, freeze=FREEZE, seeds=bench.HELDOUT_SEEDS):
    lock.write_text(json.dumps(dict(lock=str(lock), freeze=freeze, seeds=list(seeds))), encoding='utf-8')


def _secure_root(root):
    root.mkdir(mode=0o700)
    root.chmod(0o700)


def test_publish_from_journal_rebuilds_sorted_payload_and_refuses_a_collision(tmp_path, monkeypatch, capsys):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    _secure_root(root)
    _write_lock(lock)

    def forbidden(*args, **kwargs):
        pytest.fail('journal publication used workers or the lock')

    monkeypatch.setattr(bench, 'acquire_lock', forbidden)
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor', forbidden)
    rows = _rows(bench.HELDOUT_SEEDS)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, list(reversed(rows)))
    raw = journal.read_bytes()
    out = root / 'held_out.json'
    args = ['--publish-from-journal', str(journal), '--out', str(out)]
    _main()(args)
    published = out.read_bytes()
    payload = json.loads(published)
    assert payload['status'] == 'complete' and payload['mode'] == 'held_out'
    assert payload['rows'] == json.loads(json.dumps(rows))
    assert payload['contrasts'] == json.loads(json.dumps(bench.paired_results(rows)))
    assert payload['freeze'] == FREEZE and payload['wall_sec'] is None
    assert b'NaN' not in published and b'Infinity' not in published
    with pytest.raises(SystemExit) as collision:
        _main()(args)
    assert collision.value.code == 2
    stderr = capsys.readouterr().err
    assert 'Traceback' not in stderr
    assert out.read_bytes() == published and journal.read_bytes() == raw
    assert sorted(path.name for path in root.iterdir()) == ['held_out.json', lock.name]


@pytest.mark.parametrize('kind', [
    'missing', 'empty', 'garbage', 'no_seed', 'short', 'wrong_seeds', 'dev_seeds', 'missing_span', 'wrong_n', 'duplicate',
    'bad_params', 'nan_bits', 'list_rows', 'bank_null', 'bank_list', 'bank_partial', 'bank_extra_key', 'slots_over_capacity',
    'params_missing', 'params_null', 'params_wrong_spread', 'params_zero_count', 'params_bool_count', 'no_lock',
    'lock_without_freeze', 'lock_short_commit', 'lock_other_seeds', 'lock_garbage',
])
def test_publish_from_journal_exits_two_on_invalid_or_incomplete_journals(tmp_path, monkeypatch, capsys, kind):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    _secure_root(root)
    _write_lock(lock)
    journal = tmp_path / 'recorded.rows.jsonl'
    rows = _rows(bench.HELDOUT_SEEDS, bench.HP.per_cell)
    if kind == 'empty':
        journal.write_text('')
    elif kind == 'garbage':
        journal.write_text('not json\n')
    elif kind == 'no_seed':
        _write_journal(journal, [{'params': {}}])
    elif kind == 'short':
        _write_journal(journal, rows[:7])
    elif kind == 'wrong_seeds':
        _write_journal(journal, _rows(tuple(range(8)), bench.HP.per_cell))
    elif kind == 'dev_seeds':
        _write_journal(journal, _rows(bench.DEV_SEEDS, bench.HP.per_cell))
    elif kind == 'missing_span':
        rows[3]['cells']['0.4']['revised'].pop('48')
        _write_journal(journal, rows)
    elif kind == 'wrong_n':
        rows[3]['cells']['0.4']['revised']['48'][bench.SWA]['n'] = bench.HP.per_cell - 1
        _write_journal(journal, rows)
    elif kind == 'duplicate':
        _write_journal(journal, [*rows[:7], rows[6]])
    elif kind == 'bad_params':
        rows[0]['params']['spread'] = 0.5
        _write_journal(journal, rows)
    elif kind == 'nan_bits':
        journal.write_text(''.join(json.dumps(row).replace('"ubits": ', '"ubits": NaN, "was": ', 1) + '\n' for row in rows[:1]))
    elif kind == 'list_rows':
        journal.write_text('[1, 2]\n')
    elif kind in ('bank_null', 'bank_list', 'bank_partial', 'bank_extra_key', 'slots_over_capacity'):
        bank = rows[2]['cells']['0.4']['revised']['72'][bench.ROBIN]
        if kind == 'bank_null':
            bank['bank'] = None
        elif kind == 'bank_list':
            bank['bank'] = []
        elif kind == 'bank_partial':
            bank['bank'].pop('pointer_ok')
        elif kind == 'bank_extra_key':
            bank['bank']['extra'] = 1
        else:
            bank['bank']['valid_slots'] = bench.BANK.slots * bench.HP.per_cell + 1
        _write_journal(journal, rows)
    elif kind in ('params_missing', 'params_null', 'params_wrong_spread', 'params_zero_count', 'params_bool_count'):
        for row in rows:
            if kind == 'params_missing':
                row['params'].pop('reader')
            elif kind == 'params_null':
                row['params'] = None
            elif kind == 'params_wrong_spread':
                row['params']['spread'] = 0.0001
            elif kind == 'params_zero_count':
                row['params']['base'] = 0
            else:
                row['params']['reader'] = True
        _write_journal(journal, rows)
    elif kind == 'no_lock':
        _write_journal(journal, rows)
        lock.unlink()
    elif kind == 'lock_garbage':
        _write_journal(journal, rows)
        lock.write_text('not json')
    elif kind in ('lock_without_freeze', 'lock_short_commit', 'lock_other_seeds'):
        _write_journal(journal, rows)
        if kind == 'lock_without_freeze':
            _write_lock(lock, freeze=None)
        elif kind == 'lock_short_commit':
            _write_lock(lock, freeze={**FREEZE, 'commit': 'abc'})
        else:
            _write_lock(lock, seeds=bench.DEV_SEEDS)
    out = root / 'held_out.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert not out.exists() and _tree(root) == ([] if kind == 'no_lock' else [str(lock)])


def test_held_out_payload_requires_a_freeze_identity_and_dev_payload_forbids_one():
    rows = _rows(bench.HELDOUT_SEEDS)
    for freeze in (None, {}, {'commit': ''}, 'abc'):
        with pytest.raises(ValidationError, match = 'freeze identity'):
            bench._build_payload(rows, 'held_out', bench.HELDOUT_SEEDS, bench.HP, bench.BANK, 4, freeze=freeze)
    with pytest.raises(ValidationError, match = 'no freeze'):
        bench._build_payload(
            _rows(bench.DEV_SEEDS), 'dev', bench.DEV_SEEDS, bench.HP, bench.BANK, 4, freeze=FREEZE,
        )
    payload = bench._build_payload(rows, 'held_out', bench.HELDOUT_SEEDS, bench.HP, bench.BANK, 4, freeze=FREEZE)
    assert payload['status'] == 'complete' and payload['freeze'] == FREEZE


@pytest.mark.parametrize('bank', [None, [], 'x', 3, {}, {'hits': 1}])
def test_impossible_bank_records_raise_validation_errors_not_attribute_errors(bank):
    rows = _rows(bench.DEV_SEEDS, 8)
    rows[0]['cells']['0.4']['revised']['48'][bench.SUMMARY]['bank'] = bank
    with pytest.raises(ValidationError, match = 'bank'):
        bench._require_complete_rows(rows, bench.DEV_SEEDS, 8)


def test_bank_slot_counts_are_bounded_by_capacity():
    rows = _rows(bench.DEV_SEEDS, 8)
    node = rows[1]['cells']['0.0']['unrevised']['96'][bench.ROBIN]['bank']
    node['valid_slots'] = bench.BANK.slots * 8
    bench._require_complete_rows(rows, bench.DEV_SEEDS, 8)
    node['valid_slots'] += 1
    with pytest.raises(ValidationError, match = 'capacity'):
        bench._require_complete_rows(rows, bench.DEV_SEEDS, 8)


@pytest.mark.parametrize('change', ['missing_key', 'extra_key', 'zero', 'bool', 'float', 'spread_int', 'spread_lie'])
def test_parameter_records_must_be_complete_and_self_consistent(change):
    rows = _rows(bench.DEV_SEEDS, 8)
    for row in rows:
        params = row['params']
        if change == 'missing_key':
            del params['base']
        elif change == 'extra_key':
            params['extra'] = 1
        elif change == 'zero':
            params[bench.SWA] = 0
        elif change == 'bool':
            params['reader'] = True
        elif change == 'float':
            params[bench.SUMMARY] = 37426.0
        elif change == 'spread_int':
            params['spread'] = 0
        else:
            params['spread'] = 0.0001
    with pytest.raises(ValidationError):
        bench._require_complete_rows(rows, bench.DEV_SEEDS, 8)


@pytest.mark.parametrize('key', [None, bench.SWA, 'base', 'reader'], ids=['all-10-to-308', 'swa', 'base', 'reader'])
def test_unregistered_parameter_counts_fail_validation_and_rebuild(tmp_path, key):
    counts = bench._REGISTERED_PARAMS.copy()
    if key is None:
        counts = dict.fromkeys(counts, 10 ** 308)
    else:
        counts[key] += 1
    spread = bench.parameter_spread({arm: counts[arm] for arm in bench.ARMS})
    rows = _rows(bench.HELDOUT_SEEDS)
    for row in rows:
        row['params'] = dict(counts, spread=spread)
    with pytest.raises(bench.JournalError, match='registered integers'):
        bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, bench.HP.per_cell)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, rows)
    with pytest.raises(bench.JournalError, match='registered integers'):
        bench.rebuild_from_journal(journal, FREEZE)


def test_recovery_reads_the_freeze_only_from_a_complete_lock(tmp_path):
    lock = tmp_path / 'lock'
    _write_lock(lock)
    assert bench.recover_freeze(lock) == FREEZE
    for bad in (None, {}, {'commit': 'c' * 40}, {**FREEZE, 'commit': 7}, {**FREEZE, 'extra': 1},
                {'commit': 'c' * 40, 'lf_sha256': {}}, {'commit': 'c' * 40, 'lf_sha256': {n: 1 for n in bench.FROZEN_FILES}}):
        _write_lock(lock, freeze=bad)
        with pytest.raises(ValidationError):
            bench.recover_freeze(lock)
    lock.write_text('[1]')
    with pytest.raises(ValidationError):
        bench.recover_freeze(lock)
    with pytest.raises(ValidationError):
        bench.recover_freeze(tmp_path / 'missing')


def _set(rows, seed_index, **fields):
    rows[seed_index]['cells']['0.0']['revised']['48'][bench.ROBIN].update(fields)
    return rows[seed_index]['cells']['0.0']['revised']['48'][bench.ROBIN]


def _unrevised(rows, **fields):
    node = rows[1]['cells']['0.0']['unrevised']['48'][bench.SWA]
    node.update(fields)


def _impossible_exact_hit(rows):
    _set(rows, 0, exact=0, semantic=0, hit_correct=1, hits=1)['bank'].update(hit_correct=1, hits=1)


def _impossible_semantic(rows):
    n = bench.HP.per_cell
    _set(rows, 0, exact=n, terminated=n, semantic=n - 1, ast=n)


def _impossible_ast(rows):
    _set(rows, 0, exact=2, semantic=4, ast=3)


def _impossible_unrevised_obsolete(rows):
    _unrevised(rows, obsolete=1)


def _impossible_obsolete_sum(rows):
    _set(rows, 0, exact=bench.HP.per_cell, semantic=bench.HP.per_cell, ast=bench.HP.per_cell, obsolete=1)


def _impossible_nonhit_exact(rows):
    node = _set(rows, 0, exact=bench.HP.per_cell, semantic=bench.HP.per_cell, ast=bench.HP.per_cell)
    node['bank'].update(hits=bench.HP.per_cell, hit_correct=bench.HP.per_cell - 1)


def _float_param_later_seed(rows):
    rows[3]['params'][bench.SUMMARY] = float(rows[3]['params'][bench.SUMMARY])


def _huge_ubits(rows):
    _set(rows, 2, ubits=10 ** 400)


IMPOSSIBLE = [
    _impossible_exact_hit, _impossible_semantic, _impossible_ast, _impossible_unrevised_obsolete,
    _impossible_obsolete_sum, _impossible_nonhit_exact, _float_param_later_seed, _huge_ubits,
]


@pytest.mark.parametrize('mutate', IMPOSSIBLE, ids=lambda f: f.__name__.lstrip('_'))
def test_impossible_scorer_counts_params_and_ubits_are_validation_errors(mutate):
    rows = _rows(bench.HELDOUT_SEEDS)
    bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, bench.HP.per_cell)
    mutate(rows)
    with pytest.raises(bench.JournalError):
        bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, bench.HP.per_cell)


@pytest.mark.parametrize('mutate', IMPOSSIBLE, ids=lambda f: f.__name__.lstrip('_'))
def test_cli_exits_two_cleanly_for_impossible_journal_counts(tmp_path, monkeypatch, capsys, mutate):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    _secure_root(root)
    _write_lock(lock)
    rows = _rows(bench.HELDOUT_SEEDS)
    mutate(rows)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, rows)
    out = root / 'held_out.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    stderr = capsys.readouterr().err
    assert 'Traceback' not in stderr and 'OverflowError' not in stderr and stderr.strip()
    assert not out.exists()


def test_malformed_journal_json_raises_a_journal_error(tmp_path):
    journal = tmp_path / 'j'
    journal.write_text('{not json\n')
    with pytest.raises(bench.JournalError, match = 'unreadable journal') as caught:
        bench.load_journal(journal)
    assert isinstance(caught.value, ValidationError)


BAD_FREEZES = [
    {**FREEZE, 'commit': 'g' * 40}, {**FREEZE, 'commit': 'C' * 40},
    {**FREEZE, 'lf_sha256': {**FREEZE['lf_sha256'], bench.FROZEN_FILES[0]: 'z' * 64}},
    {**FREEZE, 'lf_sha256': {**FREEZE['lf_sha256'], bench.FROZEN_FILES[1]: 'D' * 64}},
]


@pytest.mark.parametrize('freeze', BAD_FREEZES, ids = range(len(BAD_FREEZES)))
def test_non_hex_freeze_identities_are_refused_in_recovery_payload_and_cli(tmp_path, monkeypatch, capsys, freeze):
    lock = tmp_path / 'lock'
    _write_lock(lock, freeze=freeze)
    with pytest.raises(ValidationError, match = 'freeze identity'):
        bench.recover_freeze(lock)
    with pytest.raises(ValidationError, match = 'freeze identity'):
        bench._build_payload(
            _rows(bench.HELDOUT_SEEDS), 'held_out', bench.HELDOUT_SEEDS, bench.HP, bench.BANK, 4, freeze=freeze,
        )
    root, run_lock = _patched_lock(monkeypatch, tmp_path)
    _secure_root(root)
    _write_lock(run_lock, freeze=freeze)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, _rows(bench.HELDOUT_SEEDS))
    out = root / 'held_out.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err and not out.exists()


def test_cli_exits_two_cleanly_for_a_null_bank_record(tmp_path, monkeypatch, capsys):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    _secure_root(root)
    _write_lock(lock)
    rows = _rows(bench.HELDOUT_SEEDS)
    rows[4]['cells']['0.0']['unrevised']['48'][bench.ROBIN]['bank'] = None
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, rows)
    out = root / 'held_out.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    stderr = capsys.readouterr().err
    assert 'Traceback' not in stderr and 'AttributeError' not in stderr and 'bank' in stderr
    assert not out.exists()


# ---- artifact root ownership ----------------------------------------------

def test_missing_artifact_root_is_created_private(tmp_path):
    root = tmp_path / 'a' / 'root'
    bench.ensure_artifact_root(root)
    assert root.is_dir() and (root.stat().st_mode & 0o777) == 0o700
    bench.ensure_artifact_root(root)


@pytest.mark.parametrize('kind', ['group_writable', 'world_writable', 'symlink', 'file', 'foreign_owner'])
def test_existing_artifact_root_must_be_private_real_and_owned(tmp_path, monkeypatch, kind):
    root = tmp_path / 'root'
    if kind in ('group_writable', 'world_writable', 'foreign_owner'):
        root.mkdir()
        root.chmod({'group_writable': 0o770, 'world_writable': 0o707, 'foreign_owner': 0o700}[kind])
        if kind == 'foreign_owner':
            monkeypatch.setattr(os, 'geteuid', lambda: os.stat(root).st_uid + 1)
    elif kind == 'symlink':
        (tmp_path / 'real').mkdir(mode=0o700)
        root.symlink_to(tmp_path / 'real')
    else:
        root.write_text('x')
    with pytest.raises(ValidationError, match = 'artifact root'):
        bench.ensure_artifact_root(root)
    with pytest.raises(ValidationError, match = 'artifact root'):
        bench.verify_artifact_root(root)


def test_read_only_group_or_world_access_is_allowed(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    root.chmod(0o755)
    bench.ensure_artifact_root(root)


def test_publish_from_journal_refuses_an_insecure_root_with_exit_two(tmp_path, monkeypatch, capsys):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    root.mkdir()
    root.chmod(0o777)
    _write_lock(lock)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, _rows(bench.HELDOUT_SEEDS))
    out = root / 'held_out.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    stderr = capsys.readouterr().err
    assert 'Traceback' not in stderr and 'artifact root' in stderr
    assert not out.exists()


def test_runner_creates_a_private_root_and_refuses_a_loose_one(tmp_path, monkeypatch):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    monkeypatch.setattr(bench.os, 'nice', lambda _inc=0: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='x-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')

    def stop(*_args, **_kwargs):
        raise RuntimeError('stop after the root check')

    monkeypatch.setattr(bench.w31, 'exclusive_file', stop)
    with pytest.raises(RuntimeError, match = 'stop after'):
        bench.run_benchmark('dev', 1, hp=replace(bench.HP, updates=1, per_cell=4), lock=str(lock), root=root)
    assert (root.stat().st_mode & 0o777) == 0o700
    root.chmod(0o777)
    with pytest.raises(ValidationError, match = 'artifact root'):
        bench.run_benchmark('dev', 1, hp=replace(bench.HP, updates=1, per_cell=4), lock=str(lock), root=root)


def test_publication_serializes_without_nan_and_is_atomic(tmp_path):
    out = tmp_path / 'published.json'
    for bad in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError):
            bench.publish_json(out, {'bad': bad})
        assert not out.exists() and _tree(tmp_path) == []
    bench.publish_json(out, {'first': True})
    with pytest.raises(FileExistsError):
        bench.publish_json(out, {'second': True})
    assert out.read_bytes() == b'{\n  "first": true\n}\n' and _tree(tmp_path) == [str(out)]


def test_publication_loops_until_every_byte_is_written(tmp_path, monkeypatch):
    out = tmp_path / 'published.json'
    real = os.write
    sizes = []

    def trickle(fd, data):
        sizes.append(len(data))
        return real(fd, bytes(data)[:3])

    monkeypatch.setattr(bench.os, 'write', trickle)
    bench.publish_json(out, {'text': 'x' * 40})
    assert len(sizes) > 5 and json.loads(out.read_bytes()) == {'text': 'x' * 40}
    assert _tree(tmp_path) == [str(out)]


def test_staging_collision_never_unlinks_an_occupied_path(tmp_path, monkeypatch):
    out = tmp_path / 'published.json'
    monkeypatch.setattr(bench.secrets, 'token_hex', lambda _size: '0123456789abcdef')
    occupied = tmp_path / f'published.json{bench.STAGING_PREFIX}0123456789abcdef'
    occupied.write_bytes(b'someone else')
    with pytest.raises(FileExistsError):
        bench.publish_json(out, {'a': 1})
    assert occupied.read_bytes() == b'someone else' and not out.exists()
    dangling = tmp_path / f'other.json{bench.STAGING_PREFIX}0123456789abcdef'
    dangling.symlink_to(tmp_path / 'missing')
    with pytest.raises(FileExistsError):
        bench.publish_json(tmp_path / 'other.json', {'a': 1})
    assert dangling.is_symlink() and not (tmp_path / 'other.json').exists()


def test_a_failed_link_removes_only_its_own_staging_file(tmp_path):
    out = tmp_path / 'published.json'
    out.write_bytes(b'first')
    with pytest.raises(FileExistsError):
        bench.publish_json(out, {'second': True})
    assert out.read_bytes() == b'first' and _tree(tmp_path) == [str(out)]


def test_directory_fsync_propagates_eio_and_suppresses_only_unsupported_errnos(tmp_path, monkeypatch):
    real = os.fsync
    directory_fds = []
    original_open = os.open

    def tracking_open(path, flags, *args, **kwargs):
        fd = original_open(path, flags, *args, **kwargs)
        if flags & getattr(os, 'O_DIRECTORY', 0):
            directory_fds.append(fd)
        return fd

    monkeypatch.setattr(bench.os, 'open', tracking_open)
    for number, (code, raised) in enumerate(((errno.EIO, True), (errno.EDQUOT, True), (errno.ENOSPC, True), (errno.EINVAL, False),
                         (errno.ENOTSUP, False), (errno.EOPNOTSUPP, False), (errno.ENOSYS, False))):
        directory_fds.clear()
        target = tmp_path / f'out-{number}-{code}.json'

        def failing(fd, code=code):
            if fd in directory_fds:
                raise OSError(code, 'fixture')
            return real(fd)

        with monkeypatch.context() as patch:
            patch.setattr(bench.os, 'fsync', failing)
            if raised:
                with pytest.raises(OSError) as caught:
                    bench.publish_json(target, {'code': code})
                assert caught.value.errno == code
            else:
                bench.publish_json(target, {'code': code})
        assert json.loads(target.read_bytes()) == {'code': code}
        assert not [path for path in tmp_path.iterdir() if bench.STAGING_PREFIX in path.name]


def test_file_fsync_failure_leaves_nothing_published(tmp_path, monkeypatch):
    out = tmp_path / 'published.json'
    monkeypatch.setattr(bench.os, 'fsync', lambda _fd: (_ for _ in ()).throw(OSError(errno.EIO, 'fixture')))
    with pytest.raises(OSError):
        bench.publish_json(out, {'a': 1})
    assert _tree(tmp_path) == []


def test_second_held_out_lock_attempt_is_rejected_and_leaves_the_first_intact(tmp_path):
    lock = tmp_path / 'held_out_w37b.lock'
    bench.acquire_lock({'commit': 'first'}, str(lock))
    before = lock.read_bytes()
    with pytest.raises(FileExistsError):
        bench.acquire_lock({'commit': 'second'}, str(lock))
    assert lock.read_bytes() == before and json.loads(before)['freeze'] == {'commit': 'first'}
    lock.unlink()
    lock.symlink_to(tmp_path / 'missing')
    with pytest.raises(FileExistsError):
        bench.acquire_lock({'commit': 'third'}, str(lock))


# ---- Day-1 audit hardening: path length, leaf, surrogates ------------------

SURROGATES = ('\ud800', '\udc80', '\udcff', '\udfff')


def test_staging_width_is_the_registered_twenty_five_bytes():
    assert bench._PATH_MAX == 4095 and bench.NAME_MAX == 255
    assert len(bench.STAGING_PREFIX + '0' * 16) == bench.STAGING_WIDTH == 25
    assert bench.STAGING_PREFIX == '.w37btmp.'


@pytest.mark.parametrize('leaf', ['/', '.', '..', './', '/.', 'a/..'])
def test_leafless_outputs_are_rejected(tmp_path, leaf):
    root = tmp_path / 'run'
    root.mkdir()
    before = _tree(tmp_path)
    with pytest.raises(ValidationError):
        bench.reject_unsafe_out_path(leaf, str(root / 'x.lock'), root)
    assert _tree(tmp_path) == before


def test_path_length_checks_cover_the_staging_sibling_for_raw_and_absolute_forms(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'x.lock')
    width = bench.STAGING_WIDTH
    fits = root / ('a' * (bench.NAME_MAX - width - len('.json')) + '.json')
    assert len(fits.name) + width == bench.NAME_MAX
    assert bench.reject_unsafe_out_path(str(fits), lock, root) == fits
    too_long_name = root / ('a' * (bench.NAME_MAX - width - len('.json') + 1) + '.json')
    with pytest.raises(ValidationError, match='staging sibling|NAME_MAX'):
        bench.reject_unsafe_out_path(str(too_long_name), lock, root)
    with pytest.raises(ValidationError, match='NAME_MAX'):
        bench.reject_unsafe_out_path(str(root / ('b' * 256)), lock, root)
    fake_root = Path('/' + '/'.join(['d' * 200] * 21))
    exact = str(fake_root / 'x.json')
    assert len(os.fsencode(exact)) + width > bench._PATH_MAX
    with pytest.raises(ValidationError, match='staging sibling'):
        bench.reject_unsafe_out_path(exact, lock, fake_root)
    assert bench._PATH_MAX - width == 4070
    relative = 'x/' * 2100
    with pytest.raises(ValidationError):
        bench.reject_unsafe_out_path(relative, lock, root)


def test_stale_staging_siblings_are_rejected_before_anything_is_created(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'x.lock')
    out = root / 'held_out.json'
    for name in (f'held_out.json{bench.STAGING_PREFIX}' + 'f' * 16, f'held_out.json{bench.STAGING_PREFIX}abc'):
        sibling = root / name
        sibling.write_text('x')
        before = _tree(tmp_path)
        with pytest.raises(ValidationError, match='staging sibling'):
            bench.reject_unsafe_out_path(str(out), lock, root)
        assert _tree(tmp_path) == before
        sibling.unlink()
    (root / ('held_out.json' + bench.STAGING_PREFIX + 'f' * 16)).symlink_to(root / 'missing')
    with pytest.raises(ValidationError, match='staging sibling'):
        bench.reject_unsafe_out_path(str(out), lock, root)


@pytest.mark.parametrize('surrogate', SURROGATES)
def test_surrogates_are_rejected_by_both_path_helpers(tmp_path, surrogate):
    root = tmp_path / 'run'
    root.mkdir()
    lock = str(root / 'held_out_w37b.lock')
    before = _tree(tmp_path)
    with pytest.raises(ValidationError, match='surrogate'):
        bench.reject_unsafe_out_path(str(root / f'held{surrogate}.json'), lock, root)
    with pytest.raises(ValidationError, match='surrogate'):
        bench.reject_unsafe_out_path(str(root) + surrogate + '/held_out.json', lock, root)
    with pytest.raises(ValidationError, match='surrogate'):
        bench.resolve_pinned_lock(bench.CANONICAL_LOCK + surrogate)
    with pytest.raises(ValidationError, match='surrogate'):
        bench.resolve_pinned_lock(surrogate + bench.CANONICAL_LOCK)
    with pytest.raises(ValidationError, match='surrogate'):
        bench.resolve_pinned_lock(lock + surrogate, lock + surrogate)
    assert _tree(tmp_path) == before


def test_every_utf16_surrogate_is_refused_and_other_text_is_not():
    for code in (0xD800, 0xDBFF, 0xDC00, 0xDC80, 0xDCFF, 0xDFFF):
        with pytest.raises(ValidationError, match='surrogate'):
            bench._strict_bytes('a' + chr(code), 'path')
    assert bench._strict_bytes('café', 'path') == 'café'.encode('utf-8')
    assert bench._strict_bytes('퟿', 'path') == '퟿'.encode('utf-8')


@pytest.mark.parametrize('surrogate', SURROGATES)
def test_cli_exits_two_for_surrogates_and_leafless_outputs(tmp_path, monkeypatch, capsys, surrogate):
    root, lock = _cli(tmp_path, monkeypatch)
    base = ['--mode', 'held_out', '--workers', '4', '--freeze', 'abc']
    _expect_exit_two([*base, '--pinned-lock', str(lock) + surrogate, '--out', str(root / 'held_out.json')], tmp_path, capsys)
    _expect_exit_two([*base, '--pinned-lock', str(lock), '--out', str(root / f'held_out{surrogate}.json')], tmp_path, capsys)
    _expect_exit_two(
        ['--publish-from-journal', str(tmp_path / 'j'), '--out', str(root / f'x{surrogate}.json'), '--pinned-lock',
         str(lock) + surrogate], tmp_path, capsys,
    )
    for leaf in ('/', '.'):
        _expect_exit_two([*base, '--pinned-lock', str(lock), '--out', leaf], tmp_path, capsys)


def test_lock_is_exclusive_across_threads(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out_w37b.lock'

    def attempt(_):
        try:
            bench.acquire_lock({'commit': 'fixture'}, str(lock))
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(4))) == 1
    record = json.loads(lock.read_bytes())
    assert record['freeze'] == {'commit': 'fixture'} and record['seeds'] == list(bench.HELDOUT_SEEDS)
    assert record['pid'] == os.getpid() and record['lock'] == str(lock)


def test_out_of_order_completion_is_sorted_before_comparison(tmp_path):
    journal = tmp_path / 'held_out.rows.jsonl'
    completion = [{'seed': 9371078, 'done': True}, {'seed': 9371001, 'done': True}, {'seed': 9371045, 'done': True}]
    _write_journal(journal, completion)
    disk = bench.load_journal(journal)
    memory, aligned = bench.rows_match_journal(list(reversed(completion)), disk)
    assert [row['seed'] for row in disk] == [9371001, 9371045, 9371078]
    assert [row['seed'] for row in memory] == [row['seed'] for row in aligned]
    with pytest.raises(ValueError, match='disagree'):
        bench.rows_match_journal(completion[:2], disk)
    for text in ('', 'x\n', '{"a": 1}\n', '[1]\n'):
        journal.write_text(text)
        if text == '':
            assert bench.load_journal(journal) == []
        else:
            with pytest.raises(ValueError, match='unreadable'):
                bench.load_journal(journal)
    with pytest.raises(ValueError, match='unreadable'):
        bench.load_journal(tmp_path / 'absent')


def _host(monkeypatch, tmp_path):
    root, lock = _patched_lock(monkeypatch, tmp_path)
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    return root, lock


@pytest.mark.parametrize('change', [
    'updates', 'per_cell', 'slots', 'cells', 'cell_order', 'lags', 'loads', 'seed_type', 'seed_order', 'workers_float',
    'workers_bool', 'workers_three', 'dev_name', 'no_freeze', 'freeze_type', 'wrong_out', 'wrong_lock',
])
def test_invalid_frozen_settings_fail_before_any_file_exists(tmp_path, monkeypatch, change):
    root, lock = _host(monkeypatch, tmp_path)
    monkeypatch.setattr(bench, 'frozen_identity', lambda _freeze: {'commit': 'fixture'})
    workers, hp, bank, freeze, dev_name, out, lock_text = 4, bench.HP, bench.BANK, 'fixture', 'dev', None, str(lock)
    if change == 'updates':
        hp = replace(hp, updates=800.0)
    elif change == 'per_cell':
        hp = replace(hp, per_cell=4)
    elif change == 'slots':
        bank = replace(bank, slots=16.0)
    elif change == 'cells':
        monkeypatch.setattr(bench, 'CELLS', bench.CELLS[:1])
    elif change == 'cell_order':
        monkeypatch.setattr(bench, 'CELLS', bench.CELLS[::-1])
    elif change == 'lags':
        monkeypatch.setattr(bench, 'LAGS', (48, 72, 97))
    elif change == 'loads':
        monkeypatch.setattr(bench, 'LOADS', (0, 0.4))
    elif change == 'seed_type':
        monkeypatch.setattr(bench, 'HELDOUT_SEEDS', (float(bench.HELDOUT_SEEDS[0]), *bench.HELDOUT_SEEDS[1:]))
    elif change == 'seed_order':
        monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.HELDOUT_SEEDS[::-1])
    elif change.startswith('workers'):
        workers = {'workers_float': 4.0, 'workers_bool': True, 'workers_three': 3}[change]
    elif change == 'dev_name':
        dev_name = 'dev2'
    elif change == 'no_freeze':
        freeze = None
    elif change == 'freeze_type':
        freeze = 7
    elif change == 'wrong_out':
        out = str(root / 'other.json')
    else:
        lock_text = str(lock) + '2'
    out = out or str(root / 'held_out.json')
    with pytest.raises(ERRORS):
        bench.run_benchmark(
            'held_out', workers, hp=hp, bank=bank, freeze=freeze, dev_name=dev_name, lock=lock_text, out=out,
        )
    assert not root.exists()


def test_runner_refuses_other_hosts_low_priority_and_bad_dev_names(tmp_path, monkeypatch):
    root, _lock = _patched_lock(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='nice'):
        monkeypatch.setattr(bench.os, 'nice', lambda _delta: 0) or bench.run_benchmark('dev', 1)
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='laptop', release='x'))
    with pytest.raises(ValueError, match='Host R'):
        bench.run_benchmark('dev', 1)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Debian')
    with pytest.raises(ValueError, match='Host R'):
        bench.run_benchmark('dev', 1)
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    for kwargs in (dict(freeze='abc'), dict(dev_name='held'), dict(dev_name='dev/../x'), dict(dev_name='dev x')):
        with pytest.raises(ValueError):
            bench.run_benchmark('dev', 1, **kwargs)
    for workers in (0, 5, 1.0, True, None):
        with pytest.raises(ValueError):
            bench.run_benchmark('dev', workers)
    with pytest.raises(ValueError):
        bench.run_benchmark('other', 1)
    assert not root.exists()


def test_dev_run_publishes_and_the_held_out_lock_is_single_use(tmp_path, monkeypatch):
    root, lock = _host(monkeypatch, tmp_path)
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor',
                        lambda max_workers, mp_context: ThreadPoolExecutor(max_workers=max_workers))
    dev_rows = {row['seed']: row for row in _rows(bench.DEV_SEEDS, bench.HP.per_cell)}
    held_rows = {row['seed']: row for row in _rows(bench.HELDOUT_SEEDS, bench.HP.per_cell)}
    monkeypatch.setattr(bench, 'run_job', lambda seed, *_args: {**dev_rows, **held_rows}[seed])
    monkeypatch.setattr(bench, 'frozen_identity', lambda freeze: {'commit': 'a' * 40, 'lf_sha256': {n: 'b' * 64 for n in bench.FROZEN_FILES}})
    dev = bench.run_benchmark('dev', 1)
    assert dev['mode'] == 'dev' and dev['seeds'] == list(bench.DEV_SEEDS)
    assert json.loads((root / 'dev.json').read_bytes())['rows'] == json.loads(json.dumps(dev['rows']))
    assert len((root / 'dev.rows.jsonl').read_text().splitlines()) == 3 and not lock.exists()
    with pytest.raises(ERRORS, match='already exists'):
        bench.run_benchmark('dev', 1)

    payload = bench.run_benchmark(
        'held_out', 4, freeze='fixture', lock=str(lock), out=str(root / 'held_out.json'),
    )
    assert payload['status'] == 'complete' and payload['seeds'] == list(bench.HELDOUT_SEEDS)
    record = json.loads(lock.read_bytes())
    assert record['freeze'] == {'commit': 'a' * 40, 'lf_sha256': {n: 'b' * 64 for n in bench.FROZEN_FILES}}
    published = (root / 'held_out.json').read_bytes()
    assert json.loads(published)['contrasts'] == json.loads(json.dumps(payload['contrasts']))
    with pytest.raises(ERRORS, match='already exists'):
        bench.run_benchmark('held_out', 4, freeze='fixture', lock=str(lock), out=str(root / 'held_out.json'))
    assert (root / 'held_out.json').read_bytes() == published and json.loads(lock.read_bytes()) == record


def test_unowned_worker_cannot_start_a_held_out_fit(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out_w37b.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', (123,))
    monkeypatch.setattr(bench, 'train', lambda *_args, **_kwargs: pytest.fail('worker started a fit'))
    with pytest.raises(ValueError, match='outside the active'):
        bench.run_job(123, bench.HP, bench.BANK)
    with pytest.raises(ValueError, match='seed must be'):
        bench.run_job(123.0, bench.HP, bench.BANK)
    with pytest.raises(FileNotFoundError):
        bench.run_job(123, bench.HP, bench.BANK, {'commit': 'fixture'})
    bench.acquire_lock({'commit': 'fixture'}, str(lock))
    with pytest.raises(ValueError, match='requires the owning runner'):
        bench.run_job(123, bench.HP, bench.BANK, {'commit': 'fixture'})
    with pytest.raises(ValueError, match='requires the owning runner'):
        bench.run_job(123, bench.HP, bench.BANK, {'commit': 'other'})


def test_freeze_requires_committed_lf_bytes_and_clean_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.w31, 'ROOT', tmp_path)
    for name in bench.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'frozen\r\n')
    status = b''

    def git(args, *, cwd):
        assert args[0] == 'git' and cwd == tmp_path
        if args[1] == 'rev-parse':
            return (bench.BASE if args[-1] == 'HEAD^' else 'commit').encode()
        if args[1] == 'diff':
            return '\n'.join(f'A\t{name}' for name in bench.FROZEN_FILES).encode()
        if args[1] == 'show':
            return b'frozen\n'
        assert args[1] == 'status'
        return status

    monkeypatch.setattr(bench.subprocess, 'check_output', git)
    identity = bench.frozen_identity('commit')
    assert identity['lf_sha256'] == dict.fromkeys(bench.FROZEN_FILES, sha256(b'frozen\n').hexdigest())
    assert bench.BASE == 'a1f64693db246e938c40bcdb194236f4fc7c889d' and len(bench.FROZEN_FILES) == 5
    status = b' M tracked.py'
    with pytest.raises(ValueError, match='uncommitted'):
        bench.frozen_identity('commit')
    status = b''
    (tmp_path / bench.FROZEN_FILES[0]).write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='committed LF bytes differ'):
        bench.frozen_identity('commit')


# ---- command line ---------------------------------------------------------

def _cli(tmp_path, monkeypatch):
    root, lock = _host(monkeypatch, tmp_path)
    root.mkdir()
    monkeypatch.setattr(bench, 'frozen_identity', lambda _freeze: pytest.fail('freeze verified too early'))
    return root, lock


def _expect_exit_two(args, tmp_path, capsys):
    before = _tree(tmp_path)
    with pytest.raises(SystemExit) as raised:
        _main()(args)
    assert raised.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert _tree(tmp_path) == before


def test_cli_rejects_every_unsafe_held_out_invocation_without_side_effects(tmp_path, monkeypatch, capsys):
    root, lock = _cli(tmp_path, monkeypatch)
    out = root / 'held_out.json'
    good = ['--mode', 'held_out', '--workers', '4', '--freeze', 'abc', '--pinned-lock', str(lock), '--out', str(out)]
    swaps = {
        'no_lock': ['--pinned-lock', None], 'no_out': ['--out', None], 'no_freeze': ['--freeze', None],
        'other_lock': ['--pinned-lock', str(tmp_path / 'other.lock')], 'dotdot_lock': ['--pinned-lock', str(root / '..' / 'run' / lock.name)],
        'relative_out': ['--out', 'held_out.json'], 'dotdot_out': ['--out', str(root / '..' / 'run' / 'held_out.json')],
        'elsewhere_out': ['--out', str(tmp_path / 'held_out.json')], 'lock_out': ['--out', str(lock)],
        'inside_lock_out': ['--out', str(lock) + '/x'], 'grid_override': ['--updates', '1'],
        'per_cell_override': ['--per-cell', '4'], 'dev_name': ['--dev-name', 'dev'],
    }
    for name, (flag, value) in swaps.items():
        args = list(good)
        at = args.index(flag) if flag in args else None
        if value is None:
            del args[at:at + 2]
        elif at is None:
            args += [flag, value]
        else:
            args[at + 1] = value
        _expect_exit_two(args, tmp_path, capsys)
    out.write_text('x')
    _expect_exit_two(good, tmp_path, capsys)
    out.unlink()
    out.symlink_to(root / 'missing')
    _expect_exit_two(good, tmp_path, capsys)
    out.unlink()
    link = tmp_path / 'link'
    link.symlink_to(root)
    _expect_exit_two([*good[:-2], str(link / 'held_out.json')], tmp_path, capsys)
    link.unlink()
    for args in (
        [], ['--mode', 'dev', '--publish-from-journal', 'x'], ['--mode', 'bogus'], ['--workers', '4'],
        ['--mode', 'dev', '--freeze', 'abc'], ['--mode', 'dev', '--pinned-lock', str(lock)],
        ['--mode', 'dev', '--workers', '0'], ['--mode', 'dev', '--workers', '5'], ['--mode', 'dev', '--bogus'],
        ['--publish-from-journal', str(tmp_path / 'j')], ['--publish-from-journal', 'x', '--out', 'y', '--workers', '2'],
        ['--publish-from-journal', 'x', '--out', 'y', '--freeze', 'abc'],
        ['--publish-from-journal', 'x', '--out', 'y', '--updates', '1'],
    ):
        _expect_exit_two(args, tmp_path, capsys)
    assert not lock.exists()


def test_cli_reaches_the_runner_only_after_every_guard_and_exits_two_on_runner_errors(tmp_path, monkeypatch, capsys):
    root, lock = _cli(tmp_path, monkeypatch)
    seen = []

    def runner(mode, workers, **kwargs):
        seen.append((mode, workers, kwargs))
        raise ValueError('stop here')

    monkeypatch.setattr(bench, 'run_benchmark', runner)
    args = ['--mode', 'held_out', '--freeze', 'abc', '--pinned-lock', str(lock), '--out', str(root / 'held_out.json')]
    _expect_exit_two(args, tmp_path, capsys)
    (mode, workers, kwargs), = seen
    assert (mode, workers) == ('held_out', 4) and kwargs['freeze'] == 'abc' and kwargs['out'] == str(root / 'held_out.json')
    assert kwargs['hp'] == bench.HP and kwargs['bank'] == bench.BANK and kwargs['lock'] == str(lock)
    seen.clear()
    _expect_exit_two(['--mode', 'dev', '--updates', '2', '--per-cell', '4', '--workers', '2'], tmp_path, capsys)
    (_, workers, kwargs), = seen
    assert workers == 2 and kwargs['hp'] == replace(bench.HP, updates=2, per_cell=4) and kwargs['freeze'] is None


def test_script_import_does_not_execute_the_benchmark():
    assert callable(_main())


# ---- models, causal masking, and the traces --------------------------------

@pytest.fixture(scope='module')
def tiny():
    hp = replace(bench.HP, updates=2)
    models, losses, info = bench.train(11, hp, bench.BANK)
    return models, losses, info


def test_four_arms_are_parameter_matched_within_two_percent(tiny):
    _models, losses, info = tiny
    params = info['params']
    assert params[bench.SUMMARY] == params[bench.ROBIN] == params['base'] + params['reader']
    counts = [params[arm] for arm in bench.ARMS]
    assert (max(counts) - min(counts)) / min(counts) <= 0.02 and params['spread'] <= 0.02
    assert all(math.isfinite(value) for value in losses.values())
    assert set(losses) == {
        'robin_representation', 'summary_representation', 'robin_distillation', 'summary_distillation', 'base',
        bench.RECURRENT, bench.SWA,
    }
    assert info['params'][bench.RECURRENT] == tiny[0]['dense'][bench.RECURRENT].count()
    assert not hasattr(tiny[0]['writer'], 'parameters')


def test_registered_parameter_counts_match_fresh_models():
    seed = bench.DEV_SEEDS[0]
    with preserve_seed():
        base = bench.build_base(seed, bench.HP)
        vocab = base.encoder.embed.weight.shape[0]
        reader = MultiScaleReader(vocab, bench.READER_WIDTH)
        base_count = base.count()
        reader_count = bench.w34._count_params(reader)
        target = base_count + reader_count
        counts = {bench.SUMMARY: target, bench.ROBIN: target, 'base': base_count, 'reader': reader_count}
        for arm in (bench.RECURRENT, bench.SWA):
            dim = bench.match_dense(arm, target, bench.HP)
            counts[arm] = bench.build_stack_model(bench.dense_config(arm, dim, bench.HP), model_seed=seed).count()
    assert bench._REGISTERED_PARAMS == counts


def test_reader_masks_every_slot_inside_the_local_window():
    reader = MultiScaleReader(257, 16)
    rarity = mx.ones(257)
    tokens = mx.array([[(7 * i) % 200 + 1 for i in range(60)]])
    positions = mx.array([[50]])
    base = mx.zeros((1, 1, 257))
    window = 24

    def read(slots, valid):
        return reader(base, tokens, positions, mx.array([[slots]]), mx.array([[valid]]), rarity, window=window)

    inside = [27, 28, 40, 50, 55]          # position - window = 26, so every slot above it is masked
    none = read([0] * 5, [False] * 5)
    assert mx.allclose(read(inside, [True] * 5), none).item()
    edge = read([26], [True])
    assert not mx.allclose(edge, none).item()
    assert mx.allclose(read([26, 27, 50], [True, True, True]), edge).item()
    with pytest.raises(ValueError):
        reader(base, tokens, positions, mx.array([[[26]]]), mx.array([[[True]]]), rarity, window=0)


def test_summary_selection_is_causal_prefix_invariant_and_window_bounded():
    rng = random.Random(3)
    streams = [bytes(rng.randrange(1, 60) for _ in range(150)) for _ in range(3)]
    rarity = mx.array([0.0] + [1.0 + (i % 7) for i in range(1, 257)])
    tokens = bench.w31.pad_tokens(streams)
    index, valid = fast.summary_tree_selection(tokens, rarity, 24)
    positions = mx.arange(tokens.shape[1])
    assert (index.shape, valid.shape) == ((3, 150, 16), (3, 150, 16))
    ends = mx.where(valid, index, -1).max(axis=-1)
    assert mx.all(mx.where(valid.any(axis=-1), ends <= positions - 24, True)).item()
    assert not mx.any(valid[:, :39]).item()
    assert mx.any(valid[:, 60:]).item()
    cut = 97
    prefix_index, prefix_valid = fast.summary_tree_selection(tokens[:, :cut], rarity, 24)
    assert mx.array_equal(prefix_index, index[:, :cut]).item() and mx.array_equal(prefix_valid, valid[:, :cut]).item()
    altered = mx.concatenate([tokens[:, :cut], (tokens[:, cut:] % 50) + 3], axis=1)
    alt_index, alt_valid = fast.summary_tree_selection(altered, rarity, 24)
    assert mx.array_equal(alt_index[:, :cut], index[:, :cut]).item() and mx.array_equal(alt_valid[:, :cut], valid[:, :cut]).item()
    short_index, short_valid = fast.summary_tree_selection(tokens[:, :10], rarity, 24)
    assert not mx.any(short_valid).item() and short_index.shape == (3, 10, 16)
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(ValueError):
            fast.summary_tree_selection(tokens, rarity, bad)


def test_summary_tier_finds_the_block_that_holds_the_latest_definition(tiny):
    models = tiny[0]
    episodes = bench.make_probes(11, 0.0, 'revised', 48, 8) + bench.make_probes(11, 0.4, 'unrevised', 96, 8)
    tokens = bench.w31.pad_tokens([ep.text for ep in episodes])
    index, valid = fast.summary_tree_selection(tokens, models['rarity'], bench.BANK.window)
    found = 0
    for row, ep in enumerate(episodes):
        slots = {slot for slot, ok in zip(index[row, ep.query].tolist(), valid[row, ep.query].tolist()) if ok}
        found += ep.value in slots and ep.value + 1 in slots
    assert found >= len(episodes) // 2


def test_bank_traces_and_readers_ignore_bytes_after_the_query(tiny):
    models = tiny[0]
    ep = bench.make_probes(11, 0.4, 'revised', 80, 4)[0]
    texts = [ep.text, ep.text[:ep.query + 1] + b'\x7f\x7e\x7d', ep.text[:ep.query + 1] + b'abc']
    streams = [text for text in texts]
    tokens = bench.w31.pad_tokens(streams)
    robin = models['readers'][bench.ROBIN]
    trace = bench.w34.bank_trace(
        bench.w34.MULTI, models['writer'], robin, models['robin_bank'], streams, tokens, models['rarity'],
    )
    cut = ep.query + 1
    for row in (1, 2):
        assert mx.array_equal(trace['index'][row, :cut], trace['index'][0, :cut]).item()
        assert mx.array_equal(trace['valid'][row, :cut], trace['valid'][0, :cut]).item()
    positions = mx.array([[ep.query]] * 3)
    slots, live = trace['index'][mx.arange(3)[:, None], positions], trace['valid'][mx.arange(3)[:, None], positions]
    base, _info = bench.w31.forward(models['base'], tokens, positions)
    out = robin(base, tokens, positions, slots, live, models['rarity'], window=bench.BANK.window)
    assert mx.allclose(out[1], out[0], atol=1e-5).item() and mx.allclose(out[2], out[0], atol=1e-5).item()
    summary = models['readers'][bench.SUMMARY]
    index, valid = fast.summary_tree_selection(tokens, models['rarity'], bench.BANK.window)
    s_slots, s_live = index[mx.arange(3)[:, None], positions], valid[mx.arange(3)[:, None], positions]
    s_out = summary(base, tokens, positions, s_slots, s_live, models['rarity'], window=bench.BANK.window)
    assert mx.allclose(s_out[1], s_out[0], atol=1e-5).item() and mx.allclose(s_out[2], s_out[0], atol=1e-5).item()


def test_generation_trace_equals_the_gold_extended_trace_at_every_generation_step(tiny):
    models = tiny[0]
    episodes = bench.make_probes(22, 0.4, 'revised', 48, 4)
    gold = [ep.text for ep in episodes]
    altered = [ep.text[:ep.query + 1] + b'*9!' for ep in episodes]
    robin = models['readers'][bench.ROBIN]
    traces = [
        bench.w34.bank_trace(
            bench.w34.MULTI, models['writer'], robin, models['robin_bank'], texts,
            bench.w31.pad_tokens(texts), models['rarity'],
        )
        for texts in (gold, altered)
    ]
    for row, ep in enumerate(episodes):
        for step in range(bench.GENERATED):
            at = ep.query + step
            assert mx.array_equal(traces[0]['index'][row, at], traces[1]['index'][row, at]).item()
            assert mx.array_equal(traces[0]['valid'][row, at], traces[1]['valid'][row, at]).item()


def test_provenance_is_read_only_after_generation(tiny, monkeypatch):
    models = tiny[0]
    episodes = bench.make_probes(11, 0.4, 'revised', 48, 4)
    calls = []
    original = bench._next_byte

    def counted(scores):
        result = original(scores)
        calls.append(1)
        return result

    class Guarded:
        def __init__(self, data):
            self.data = data

        text = property(lambda self: self.data.text)
        query = property(lambda self: self.data.query)

        def __getattr__(self, name):
            if len(calls) < bench.GENERATED:
                pytest.fail(f'annotation {name} read before any arm finished generating')
            return getattr(self.data, name)

    monkeypatch.setattr(bench, '_next_byte', counted)
    result = bench.probe_cell(models, [Guarded(ep) for ep in episodes])
    assert len(calls) == bench.GENERATED * len(bench.ARMS)
    assert set(result) == set(bench.ARMS)
    for arm, probe in result.items():
        assert probe['n'] == 4 and ('bank' in probe) == (arm in bench.BANK_ARMS)
        assert all(0 <= probe[name] <= 4 for name in ('exact', 'ast', 'semantic', 'obsolete', 'terminated'))
        assert probe['ubits'] > 0 and type(probe['ubits']) is int
        assert all(len(text) == bench.GENERATED for text in probe['generated'])
    for arm in bench.BANK_ARMS:
        bank = result[arm]['bank']
        assert 0 <= bank['hit_correct'] <= bank['hits'] <= 4 and bank['valid_slots'] <= 4 * bench.SLOTS
        assert 0 <= bank['code_slots'] <= bank['valid_slots']


def test_dense_arms_see_only_the_registered_retrieval_budget(tiny):
    models = tiny[0]
    swa = models['dense'][bench.SWA]
    block = swa.blocks[-1]
    assert getattr(block, 'window_size', None) == bench.SWA_BUDGET
    assert all(type(item).__name__ == 'TMT0Block' for item in models['dense'][bench.RECURRENT].blocks)
    assert not any(hasattr(item, 'slots') for item in swa.blocks)


def test_run_job_returns_a_complete_json_safe_row():
    hp = replace(bench.HP, updates=2, per_cell=4)
    row = bench.run_job(11, hp, bench.BANK)
    bench._require_complete_rows([row], (11,), 4)
    encoded = json.dumps(row, allow_nan=False)
    assert json.loads(encoded)['seed'] == 11
    params = row['params']
    counts = [params[arm] for arm in bench.ARMS]
    assert (max(counts) - min(counts)) / min(counts) <= 0.02
    for load in bench.LOADS:
        for cell in bench.CELLS:
            for arm in bench.ARMS:
                for metric in bench.METRICS:
                    assert math.isfinite(bench.seed_metric(row, load, cell, arm, metric))
    assert bench.seed_metric(row, 0.0, 'pooled', bench.ROBIN, 'code_write_rate') == 0.0
    with pytest.raises(ValueError):
        bench.run_job(9371001, hp, bench.BANK)


# ---- Wave 37b: causal invariance across all four arms and Robin body units ---

def _distribution(models, arm, texts, queries):
    """Full next-byte distribution at the three generation positions of each text."""
    tokens = bench.w31.pad_tokens(texts)
    positions = mx.array(queries)[:, None] + mx.arange(bench.GENERATED)
    rows = mx.arange(len(texts))[:, None]
    if arm in (bench.RECURRENT, bench.SWA):
        logits = bench.forward_batched_logits(models['dense'][arm], tokens)[rows, positions]
        return mx.softmax(logits, axis=-1)
    window, rarity, reader = models['bank'].window, models['rarity'], models['readers'][arm]
    base, _info = bench.w31.forward(models['base'], tokens, positions)
    if arm == bench.ROBIN:
        trace = bench.w34.bank_trace(
            bench.w34.MULTI, models['writer'], reader, models['robin_bank'], texts, tokens, rarity,
        )
        slots, live, _pointer, _found = bench.robin_reads(models, tokens, positions, trace)
    else:
        index, valid = fast.summary_tree_selection(tokens, rarity, window)
        slots, live = index[rows, positions], valid[rows, positions]
    return reader(base, tokens, positions, slots, live, rarity, window=window)


@pytest.mark.parametrize('arm', bench.ARMS)
def test_future_tokens_never_change_any_arm_output_at_or_before_the_query(tiny, arm):
    models = tiny[0]
    episodes = bench.make_probes(11, 0.4, 'revised', 48, 4) + bench.make_probes(22, 0.0, 'unrevised', 72, 4)
    queries = [ep.query for ep in episodes]
    gold = [ep.text for ep in episodes]
    reference = _distribution(models, arm, gold, queries)
    rng = random.Random(5)
    max_diff = 0.0
    for step in range(bench.GENERATED):
        altered = [
            text[:query + step + 1] + bytes(rng.randrange(1, 255) for _ in range(len(text) - query - step - 1))
            for text, query in zip(gold, queries)
        ]
        assert all(len(new) == len(old) for new, old in zip(altered, gold))
        changed = _distribution(models, arm, altered, queries)
        max_diff = max(max_diff, float(mx.abs(changed[:, step] - reference[:, step]).max().item()))
    assert max_diff == 0.0


def _synthetic_writer():
    writer = fast.UnitProfile([bytes(range(1, 60)) * 40])
    writer.profile = [0.0] * 256
    for byte in b'+-*1234':
        writer.profile[byte] = 1.0
    writer.cutoff = 0.5
    return writer


def test_unit_writer_offers_only_the_first_byte_of_each_admitted_run():
    writer = _synthetic_writer()
    stream = b'def A(A):return A+3\nxx*2-4\ny\n+'
    scores = writer.offers([stream], len(stream) + 3)[0].tolist()
    starts = [index for index, score in enumerate(scores) if score]
    assert [chr(stream[index]) for index in starts] == ['+', '*', '+']
    assert starts == [stream.index(b'+'), stream.index(b'*'), len(stream) - 1]
    assert max(scores) == 1.0 and set(scores) == {0.0, 1.0}
    assert scores[stream.index(b'3')] == 0.0 and scores[stream.index(b'-')] == 0.0
    assert not any(scores[len(stream):])
    assert writer.offers([b'+3\n'], 4)[0].tolist()[0] == 0.0
    admitted = writer.admitted_table().tolist()
    assert len(admitted) == 257 and not admitted[0] and not admitted[256] and admitted[ord('+')] and not admitted[ord('A')]


def test_unit_length_includes_the_stop_byte_and_is_causal():
    writer = _synthetic_writer()
    table = writer.admitted_table()
    tokens = mx.array([list(b'A+3\nA*2x A-')])
    starts = mx.array([[1, 5, 10]])
    assert unit_lengths_list(tokens, starts, table) == [3, 3, 2]
    changed = mx.array([list(b'A+3\nA*2x A-' )])
    assert mx.array_equal(changed, tokens).item()
    assert unit_lengths_list(mx.array([list(b'A+x')]), mx.array([[1]]), table) == [2]
    last = mx.array([list(b'A+')])
    assert unit_lengths_list(last, mx.array([[1]]), table) == [2]


def unit_lengths_list(tokens, starts, table):
    return fast.unit_lengths(tokens, starts, table)[0].tolist()


def test_chain_sets_follow_one_pointer_along_the_unit_and_stop_at_its_length():
    pointer, found = mx.array([40, 7, 9]), mx.array([True, False, True])
    lengths = mx.array([3, 3, 2])
    slots, live = fast.chain_sets(pointer, found, lengths, 3, 16)
    assert slots.shape == live.shape == (3, 3, 16)
    assert slots[:, :, 0].tolist() == [[40, 41, 42], [7, 8, 9], [9, 10, 11]]
    assert live[:, :, 0].tolist() == [[True, True, True], [False] * 3, [True, True, False]]
    assert not mx.any(live[:, :, 1:]).item()
    assert not mx.any(slots[:, :, 1:]).item()


def test_robin_reads_store_and_retrieve_the_operator_digit_and_newline(tiny, monkeypatch):
    models = dict(tiny[0], admitted=_synthetic_writer().admitted_table())
    ep = bench.make_probes(11, 0.0, 'revised', 48, 4)[0]
    tokens = bench.w31.pad_tokens([ep.text])
    positions = mx.array([[ep.query + step for step in range(bench.GENERATED)]])
    trace = dict(
        index=mx.broadcast_to(mx.array([ep.value] + [0] * 15, dtype=mx.int32), (1, tokens.shape[1], 16)),
        valid=mx.broadcast_to(mx.array([True] + [False] * 15), (1, tokens.shape[1], 16)),
    )
    monkeypatch.setattr(
        bench, 'select_pointer', lambda *args: (mx.array([[ep.value]]), mx.array([[True]])),
    )
    slots, live, pointer, found = bench.robin_reads(models, tokens, positions, trace)
    assert pointer.tolist() == [ep.value] and found.tolist() == [True]
    stored = [chr(tokens[0, slots[0, step, 0].item()].item()) for step in range(bench.GENERATED)]
    assert ''.join(stored) == ep.body + '\n'
    assert live[0, :, 0].tolist() == [True, True, True] and not mx.any(live[0, :, 1:]).item()
    monkeypatch.setattr(
        bench, 'select_pointer', lambda *args: (mx.array([[0]]), mx.array([[False]])),
    )
    _slots, dead, _pointer, found = bench.robin_reads(models, tokens, positions, trace)
    assert found.tolist() == [False] and not mx.any(dead[:, 1:]).item()


def test_trained_robin_unit_text_parses_and_scores_as_a_semantic_match():
    ep = bench.make_probes(11, 0.0, 'revised', 48, 4)[0]
    scored = bench._score_line(ep, list((ep.body + '\n').encode('ascii')))
    assert scored == dict(exact=1, ast=1, semantic=1, obsolete=0, terminated=1)
    unterminated = bench._score_line(ep, list(ep.body.encode('ascii')) + [ord('7')])
    assert unterminated['exact'] == 1 and unterminated['terminated'] == 0 and unterminated['semantic'] == 0
    assert unterminated['ast'] == 1


def test_parameter_spread_is_asserted_exactly_at_the_registered_tolerance(tiny):
    params = tiny[2]['params']
    assert bench.PARAM_TOLERANCE == 0.02
    assert bench.parameter_spread({arm: params[arm] for arm in bench.ARMS}) == params['spread'] <= 0.02
    assert bench.parameter_spread({'a': 100, 'b': 102}) == 0.02
    assert bench.parameter_spread({'a': 100, 'b': 102.5}) > bench.PARAM_TOLERANCE


def test_pooled_sensitivity_column_is_present_and_count_derived():
    rows = _rows(bench.HELDOUT_SEEDS, 8)
    results = bench.paired_results(rows)
    for family in results.values():
        for item in family:
            assert {'pooled_a', 'pooled_b', 'pooled_diff', 'pooled_sign_agrees'} <= item.keys()
    first = next(
        item for item in results['recall']
        if item['arm_a'] == bench.ROBIN and item['arm_b'] == bench.SUMMARY and item['cell'] == 'revised' and item['ratio'] == 0.4
    )
    spans = [span for row in rows for span in row['cells']['0.4']['revised'].values()]
    expected = sum(s[bench.ROBIN]['exact'] for s in spans) / sum(s[bench.ROBIN]['n'] for s in spans)
    assert first['pooled_a'] == expected and first['pooled_diff'] == first['pooled_a'] - first['pooled_b']
    assert first['pooled_sign_agrees'] is True and first['df'] == 7


def test_rates_are_exact_fractions_of_integer_counts():
    rows = _rows(bench.HELDOUT_SEEDS[:1], 8)
    row = rows[0]
    for arm in bench.ARMS:
        spans = list(row['cells']['0.4']['revised'].values())
        expected = Fraction(sum(Fraction(s[arm]['ubits'], 8 * bench.GENERATED * bench.MICRO) for s in spans), len(spans))
        assert bench.seed_fraction(row, 0.4, 'revised', arm, 'bpb') == expected
        assert bench.seed_metric(row, 0.4, 'revised', arm, 'bpb') == float(expected)
        assert type(bench.seed_fraction(row, 0.4, 'revised', arm, 'recall')) is Fraction
    for item in bench.pooled_disclosure(rows):
        assert 'bits' not in item


def test_the_journal_digest_holds_no_float_counts():
    rows = _rows(bench.HELDOUT_SEEDS[:2], 8)
    for row in rows:
        for load in row['cells'].values():
            for cell in load.values():
                for lag in cell.values():
                    for arm, probe in lag.items():
                        assert all(type(probe[key]) is int for key in ('n', 'exact', 'ast', 'semantic', 'obsolete', 'terminated', 'ubits'))
                        if 'bank' in probe:
                            assert all(type(value) is int for value in probe['bank'].values())


def test_w37b_adds_only_registered_files_and_never_reuses_retired_paths():
    assert bench.FROZEN_FILES == (
        'src/tmt/model/w37b_function_ast.py', 'src/tmt/runtime/w37b_function_def_recall.py',
        'scripts/run_w37b_function_def_recall.py', 'test/runtime/test_w37b_function_def_recall.py',
        'docs/w37b-d52-d41-function-def-ast-recall-prereg.md',
    )
    assert bench.RUN_ROOT == Path('/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall')
    assert bench.CANONICAL_LOCK == '/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall/held_out_w37b.lock'
    assert bench.STAGING_PREFIX == '.w37btmp.'


# ---- scorer invariant and JSON boundary guards ----------------------------

def _swa(rows, **fields):
    node = rows[0]['cells']['0.0']['revised']['48'][bench.SWA]
    node.update(fields)
    return node


def test_real_scorer_scores_an_unterminated_exact_prefix_as_exact_but_not_semantic():
    ep = replace(bench.make_probes(11, 0.0, 'revised', 48, 4)[0], body = '*1')
    scored = bench._score_line(ep, list(b'*12'))
    assert (scored['exact'], scored['semantic'], scored['ast'], scored['terminated']) == (1, 0, 1, 0)
    assert scored['exact'] > scored['semantic']
    clean = bench._score_line(ep, list(b'*1' + bytes([10])))
    assert (clean['exact'], clean['semantic'], clean['ast'], clean['terminated']) == (1, 1, 1, 1)


def test_scorer_invariants_hold_for_every_outcome_of_the_real_scorer():
    ep = replace(bench.make_probes(11, 0.0, 'revised', 48, 4)[0], body = '*1')
    for generated in ([42, 49, 10], [42, 49, 50], [42, 50, 10], [43, 49, 10], [42, 49, 32], [10, 10, 10]):
        got = bench._score_line(ep, generated)
        assert got['semantic'] <= got['ast']
        assert got['exact'] + got['terminated'] - 1 <= got['semantic']


def test_registered_bodies_parse_and_every_distinct_terminated_old_body_scores_obsolete():
    bodies = tuple(op + digit for op in '+-*' for digit in '1234')
    assert bench.BODIES == bodies
    ep = bench.make_probes(11, 0.0, 'revised', 48, 4)[0]
    prefix = bench._prefix_text(ep)
    for body in bodies:
        assert fast.ast_valid(prefix + body), body
        assert fast.semantically_equivalent(prefix + body, prefix + body), body
        for old_body in bodies:
            if old_body == body:
                continue
            assert not fast.semantically_equivalent(prefix + old_body, prefix + body), (old_body, body)
            revised = replace(ep, body=body, old_body=old_body)
            generated = (old_body + '\n').encode('ascii')
            assert bench._score_line(revised, generated) == dict(
                exact=0, ast=1, semantic=0, obsolete=1, terminated=1,
            ), (old_body, body)


def test_journal_accepts_exact_above_semantic_and_rejects_the_true_impossibilities():
    n = bench.HP.per_cell
    rows = _rows(bench.HELDOUT_SEEDS)
    semantic = round(n * 0.874)
    _swa(rows, exact = round(n * 0.908), semantic = semantic, ast = n, terminated = semantic, obsolete = 0)
    assert rows[0]['cells']['0.0']['revised']['48'][bench.SWA]['exact'] > semantic
    bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, n)
    for bad in (dict(exact = 2, semantic = 4, ast = 3, terminated = 0),
                dict(exact = n, semantic = n - 1, ast = n, terminated = n),
                dict(exact = n, semantic = n - 1, ast = n - 2, terminated = 0)):
        broken = _rows(bench.HELDOUT_SEEDS)
        _swa(broken, **bad)
        with pytest.raises(bench.JournalError, match = 'scorer counts'):
            bench._require_complete_rows(broken, bench.HELDOUT_SEEDS, n)


@pytest.mark.parametrize(('exact', 'obsolete', 'terminated', 'semantic', 'ast'), [
    (16, 16, 32, 16, 16),
    (0, 32, 32, 1, 32),
    (16, 16, 24, 8, 16),
], ids=['vps-reaudit3', 'obsolete-overlap', 'joint-bound-only'])
def test_journal_rejects_impossible_terminated_prefix_counts(exact, obsolete, terminated, semantic, ast):
    rows = _rows(bench.HELDOUT_SEEDS, 32)
    _swa(rows, exact=exact, obsolete=obsolete, terminated=terminated, semantic=semantic, ast=ast)
    with pytest.raises(bench.JournalError, match='scorer counts'):
        bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, 32)


@pytest.mark.parametrize(('exact', 'obsolete', 'terminated', 'semantic', 'ast'), [
    (16, 16, 32, 16, 32),
    (0, 32, 32, 0, 32),
    (32, 0, 32, 32, 32),
    (32, 0, 0, 0, 0),
    (0, 0, 32, 0, 0),
], ids=['mixed', 'all-obsolete', 'all-exact', 'unterminated-exact', 'all-invalid'])
def test_journal_accepts_scorer_boundary_counts(exact, obsolete, terminated, semantic, ast):
    rows = _rows(bench.HELDOUT_SEEDS, 32)
    _swa(rows, exact=exact, obsolete=obsolete, terminated=terminated, semantic=semantic, ast=ast)
    bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, 32)


def test_journal_accepts_published_summary_counts_in_a_synthetic_pooled_row():
    seeds = bench.DEV_SEEDS[:1]
    rows = _rows(seeds, 768)
    summary = rows[0]['cells']['0.0']['unrevised']['48'][bench.SUMMARY]
    summary.update(exact=697, semantic=671, ast=672, terminated=671)
    summary['bank'].update(hits=768, hit_correct=697)
    bench._require_complete_rows(rows, seeds, 768)


@pytest.mark.parametrize('depth', [2000, 200000])
def test_deeply_nested_json_is_a_journal_error_in_load_and_recovery(tmp_path, depth):
    nested = '[' * depth + ']' * depth
    journal, lock = tmp_path / 'journal', tmp_path / 'lock'
    journal.write_text(nested + chr(10), encoding = 'utf-8')
    lock.write_text(nested, encoding = 'utf-8')
    with pytest.raises(bench.JournalError, match = 'unreadable journal'):
        bench.load_journal(journal)
    with pytest.raises(bench.JournalError):
        bench.recover_freeze(lock)


@pytest.mark.parametrize('kind', ['params_huge', 'ubits_float_max', 'ubits_above_clip'])
def test_huge_integers_raise_journal_errors_through_validation_and_rebuild(tmp_path, kind):
    rows = _rows(bench.HELDOUT_SEEDS)
    if kind == 'params_huge':
        for row in rows:
            row['params'][bench.SWA] = 10 ** 400
    elif kind == 'ubits_float_max':
        _swa(rows, ubits = 10 ** 308)
    else:
        _swa(rows, ubits = bench.HP.per_cell * bench.GENERATED * bench.MAX_BITS_PER_BYTE * bench.MICRO + 1)
    with pytest.raises(bench.JournalError):
        bench._require_complete_rows(rows, bench.HELDOUT_SEEDS, bench.HP.per_cell)
    journal = tmp_path / 'recorded.rows.jsonl'
    _write_journal(journal, rows)
    with pytest.raises(bench.JournalError):
        bench.rebuild_from_journal(journal, FREEZE)


def test_clipped_likelihood_bound_covers_the_scorer_maximum():
    assert bench.MAX_BITS_PER_BYTE >= -math.log2(1e-12)

