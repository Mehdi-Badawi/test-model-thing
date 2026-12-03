from copy import deepcopy
import errno
import importlib.util
import math
import os
from pathlib import Path

import mlx.core as mx
import pytest

from tmt.model.w38b_kg_ppr import ARMS, PARAM_COUNTS, validate_parameter_match
from tmt.runtime import w38b_kg_publication as publication
from tmt.runtime.w38b_kg_benchmark import FROZEN_FILES, analysis, dev_controls, validate_journal
from tmt.runtime.w38b_kg_task import CELLS, DEV_SEEDS, HELDOUT_SEEDS, OOD_BYTES, PROBES, cell_probes, models
from tmt.util.validation import ValidationError


def test_exact_heldout_cohort_matches_preregistration():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)
    assert len(HELDOUT_SEEDS) == len(set(HELDOUT_SEEDS)) == 8
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    prereg = Path(__file__).resolve().parents[2] / FROZEN_FILES[0]
    assert f'The held-out seed tuple is `{HELDOUT_SEEDS}`.' in prereg.read_text(encoding='utf-8')


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_untrained_oracle_isolation_and_combined_gradient_routing(seed):
    nets, counts = models(seed)
    assert counts == PARAM_COUNTS
    control = dev_controls(seed, nets)
    assert all(score < 0.45 for score in control['untrained'].values())
    assert all(math.isfinite(norm) and norm > 1e-8 for norm in control['routing'].values())
    print(control, counts)


def test_episode_lag_and_balanced_choices():
    for (_, _, lag), probes in cell_probes(11).items():
        assert len(probes) == PROBES
        assert [sum(p.choices[i] == p.answer for p in probes) for i in range(4)] == [4] * 4
        for probe in probes:
            assert len(probe.prefix) - 1 - probe.latest_edge == lag
            assert probe.prefix[probe.latest_edge] in range(144, 176)


def test_final_only_and_full_forward_match_and_are_causal():
    nets, _ = models(11)
    tokens = mx.arange(36)[None, :]
    for net in nets:
        full = net(tokens, final_only=False)
        final = net(tokens[:, :-1], final_only=True)
        assert mx.allclose(full[:, -2:-1], final, atol=5e-6).item()


def test_plain_sequence_and_parameter_spread():
    class Pretender(list):
        def __iter__(self):
            pytest.fail('subclass must be rejected before iteration')

    for data in (Pretender([100] * 4), [True, 100, 100, 100], [100, 100, 100, 103]):
        with pytest.raises(ValidationError):
            validate_parameter_match(data)
    assert validate_parameter_match([100, 100, 100, 102]) == (100, 100, 100, 102)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    root = tmp_path / 'artifacts'
    for name, path in dict(ROOT=root, LOCK=root / 'pin', JOURNAL=root / 'rows', DEV=root / 'dev').items():
        monkeypatch.setattr(publication, name, path)
    return root


@pytest.mark.parametrize('lock', (True, False))
@pytest.mark.parametrize('error', (errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG, errno.EACCES))
def test_walk_reaches_leaf_after_enoent(paths, monkeypatch, lock, error):
    target = publication.LOCK if lock else paths / 'out'
    lstat = os.lstat
    seen = []

    def fake(path, *args, **kwargs):
        if type(path) is str:
            seen.append(path)
            if path == str(target):
                raise OSError(error, os.strerror(error))
        return lstat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'lstat', fake)
        validate = publication.resolve_pinned_lock if lock else publication.reject_unsafe_out_path
        with pytest.raises(ValidationError, match='unusable path component'):
            validate(str(target))
    assert seen[-2:] == [str(paths), str(target)]
    assert not paths.exists()


def test_reject_raw_path_and_lock_overlap(paths):
    class PathText(str):
        def __fspath__(self):
            pytest.fail('subclass must be rejected before coercion')

    for raw in (PathText(str(paths / 'out')), str(paths) + '/', str(paths) + '/./', str(paths) + '/a/../b',
                str(paths / ('é' * 128)), paths, publication.LOCK, publication.LOCK / 'child'):
        with pytest.raises(ValidationError):
            publication.reject_unsafe_out_path(raw)
    assert not paths.exists()


def test_symlink_guards_and_exclusive_publication(paths):
    paths.mkdir()
    (paths / 'dangling').symlink_to(paths / 'missing')
    publication.LOCK.symlink_to(paths / 'missing')
    with pytest.raises(ValidationError, match='symlink'):
        publication.resolve_pinned_lock(publication.LOCK)
    for path in (paths / 'dangling', paths / 'dangling' / 'out'):
        with pytest.raises(ValidationError, match='symlink'):
            publication.reject_unsafe_out_path(path)
    dest = publication.reject_unsafe_out_path(paths / ('x' * 255))
    with pytest.raises(ValueError):
        publication.publish_json(dest, {'value': math.nan})
    assert not dest.exists()
    publication.publish_json(dest, {'value': 1})
    with pytest.raises(FileExistsError):
        publication.publish_json(dest, {'value': 2})
    assert dest.read_bytes() == b'{"value":1}\n'
    assert not list(paths.glob('.w38b-*'))


@pytest.fixture
def cli_main():
    script = Path(__file__).resolve().parents[2] / 'scripts/run_w38b_kg.py'
    spec = importlib.util.spec_from_file_location('w38b_cli_test', script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli.main


def test_cli_rejects_overlap_before_freeze_or_creation(paths, cli_main, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', str(publication.LOCK),
                  '--out', str(publication.LOCK)])
    assert exc.value.code == 2
    assert 'outside reserved paths' in capsys.readouterr().err
    assert not paths.exists()


def test_cli_rejects_malformed_journal_without_output(paths, cli_main, capsys):
    paths.mkdir()
    source = paths / 'bad.jsonl'
    source.write_bytes(b'{"schema":1,"schema":1}\n')
    with pytest.raises(SystemExit) as exc:
        cli_main(['--publish-from-journal', str(source), '--out', str(paths / 'nested' / 'out')])
    assert exc.value.code == 2
    assert 'duplicate JSON field' in capsys.readouterr().err
    assert list(paths.iterdir()) == [source]


@pytest.fixture
def synthetic_journal():
    freeze = dict(commit='a' * 40, lf_sha256=dict.fromkeys(FROZEN_FILES, 'b' * 64))
    header = dict(schema=1, freeze=freeze, seeds=list(HELDOUT_SEEDS), arms=list(ARMS), params=list(PARAM_COUNTS))
    cells = [dict(hop=h, revised=r, lag=lag, n=PROBES, correct=4, accuracy=4 / PROBES) for h, r, lag in CELLS]
    rows = [dict(seed=seed, arm=arm, params=count, loss=1.0, cells=deepcopy(cells),
                 ood=dict(nll=OOD_BYTES * math.log(2), bytes=OOD_BYTES, bpb=1.0))
            for seed in HELDOUT_SEEDS for arm, count in zip(ARMS, PARAM_COUNTS, strict=True)]
    return [header, *rows]


@pytest.mark.parametrize('defect', ('duplicate', 'ratio', 'ood', 'unknown', 'seed', 'nan', 'params'))
def test_journal_schema_counts_and_ratios(synthetic_journal, defect):
    _, rows = validate_journal(synthetic_journal)
    result = analysis(rows, HELDOUT_SEEDS)
    assert len(result['contrasts']) == 24
    assert all(test['n'] == 8 and test['df'] == 7 and test['p_holm'] == 1 for test in result['contrasts'])
    first = synthetic_journal[1]
    if defect == 'duplicate':
        synthetic_journal[2] = first
    elif defect == 'ratio':
        first['cells'][0]['accuracy'] += 2e-9
    elif defect == 'ood':
        first['ood']['bpb'] += 2e-9
    elif defect == 'unknown':
        first['extra'] = 0
    elif defect == 'seed':
        first['seed'] = 11
    elif defect == 'nan':
        first['loss'] = math.nan
    else:
        synthetic_journal[0]['params'] = [100, 100, 100, 103]
    with pytest.raises(ValidationError):
        validate_journal(synthetic_journal)
