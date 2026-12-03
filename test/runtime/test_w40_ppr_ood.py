from copy import deepcopy
import errno
import importlib.util
import math
import os
from pathlib import Path
import re

import mlx.core as mx
import pytest

from tmt.model.w40_ppr_gate import ARMS, PARAM_COUNTS, validate_parameter_match
from tmt.runtime import w40_ppr_publication as publication
from tmt.runtime.w40_ppr_benchmark import FROZEN_FILES, analysis, metrics, validate_journal
from tmt.runtime.w40_ppr_benchmark import dev_controls as benchmark_controls
from tmt.runtime.w40_ppr_task import (
    CELLS, DEV_SEEDS, GATE_MICRO, HELDOUT_SEEDS, OOD_BYTES, OOD_PROSE, PROBES, TRAIN_PROSE, cell_probes, models,
    prose_pools_are_disjoint,
)
from tmt.util.validation import ValidationError


def test_exact_heldout_cohort_and_disjoint_prose_match_preregistration():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (8913001, 8913012, 8913023, 8913034, 8913045, 8913056, 8913067, 8913078)
    assert len(HELDOUT_SEEDS) == len(set(HELDOUT_SEEDS)) == 8
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    assert prose_pools_are_disjoint()
    prereg = (Path(__file__).resolve().parents[2] / FROZEN_FILES[0]).read_text(encoding='utf-8')
    assert 'HELDOUT_SEEDS = (8913001, 8913012, 8913023, 8913034, 8913045, 8913056, 8913067, 8913078)' in prereg
    for seed in HELDOUT_SEEDS:
        assert str(seed) in prereg
    for sentence in (*TRAIN_PROSE, *OOD_PROSE):
        assert sentence.decode('ascii') in prereg
    assert 'LAMBDA_L1 = 1.0' in prereg and 'PRIOR_LOGIT = -4.0' in prereg
    assert 'PARAM_COUNTS = (21619, 21623, 21623, 21597)' in prereg
    assert 'GATE_SCALE = 20.0' in prereg and 'PEAK_CENTER = 0.40' in prereg and 'ENTROPY_SCALE = 2.0' in prereg


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_untrained_ppr_oracle_is_below_chance_ceiling(seed):
    nets, counts = models(seed)
    assert counts == PARAM_COUNTS
    control = benchmark_controls(seed, nets)
    assert set(control['untrained']) == set(ARMS[1:])
    assert all(score < 0.45 for score in control['untrained'].values())


def test_episode_lag_revision_and_balanced_choices():
    for (_, _, lag), probes in cell_probes(11).items():
        assert len(probes) == PROBES
        assert [sum(probe.choices[index] == probe.answer for probe in probes) for index in range(4)] == [4, 4, 4, 4]
        for probe in probes:
            assert len(probe.prefix) - 1 - probe.latest_edge == lag
            assert probe.prefix[probe.latest_edge] in range(144, 176)


def test_final_bytes_do_not_change_earlier_logits():
    nets, _ = models(11)
    base = (mx.arange(112) % 250)[None, :]
    altered = mx.concatenate((base[:, :104], (base[:, 104:] + 9) % 250), axis=1)
    for net in nets:
        original, _, _ = net(base, final_only=False, return_gate=True)
        perturbed, _, _ = net(altered, final_only=False, return_gate=True)
        mx.eval(original, perturbed)
        earlier = float(mx.max(mx.abs(original[:, :104, :] - perturbed[:, :104, :])).item())
        assert earlier == 0.0
        assert float(mx.max(mx.abs(original[:, 104:, :] - perturbed[:, 104:, :])).item()) > 0.0


def test_parameter_snapshot_rejects_subclasses_and_spread():
    class Pretender(list):
        def __iter__(self):
            pytest.fail('subclass must be rejected before iteration')

    for data in (Pretender([100, 100, 100, 100]), [True, 100, 100, 100], [100, 100, 100, 103]):
        with pytest.raises(ValidationError):
            validate_parameter_match(data)
    values = [100, 100, 100, 102]
    frozen = validate_parameter_match(values)
    values[0] = 0
    assert frozen == (100, 100, 100, 102)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    root = tmp_path / 'artifacts'
    for name, path in {'ROOT': root, 'LOCK': root / 'held_out_w40.lock', 'JOURNAL': root / 'rows.jsonl', 'DEV': root / 'dev.json'}.items():
        monkeypatch.setattr(publication, name, path)
    return root


def _path_of_exact_bytes(base, total):
    current = str(base)
    index = 0
    while len(current) + 3 + 200 < total - 3:
        current += '/' + ('d%03d' % index).ljust(200, 'x')
        index += 1
    pad = total - len(current) - 3
    assert 0 < pad < 255
    current += '/' + ('p' * pad) + '/o'
    assert len(os.fsencode(current)) == total
    return Path(current)


def test_enoent_does_not_stop_the_lstat_scan(paths, monkeypatch):
    target = paths / 'missing' / 'deeper' / 'out.json'
    seen = []
    real = os.lstat

    def fake(path, *args, **kwargs):
        seen.append(str(path))
        if str(path) == str(target.parent):
            raise OSError(errno.ELOOP, 'loop')
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', fake)
    with pytest.raises(ValidationError, match='cannot be inspected'):
        publication.validated_out_path(target)
    assert str(paths / 'missing') in seen and str(target.parent) in seen
    seen.clear()

    def record(path, *args, **kwargs):
        seen.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', record)
    publication.validated_out_path(target)
    assert str(target) in seen
    assert any(name.startswith('.w40tmp.') and str(target.parent) in item for item in seen for name in (Path(item).name,))


def test_path_max_sibling_component_and_surrogates(paths):
    over = _path_of_exact_bytes(paths, 4096)
    with pytest.raises(ValidationError, match='PATH_MAX'):
        publication.resolve_pinned_lock(over)
    sibling_over = _path_of_exact_bytes(paths, 4095)
    assert len(os.fsencode(str(sibling_over))) == 4095
    with pytest.raises(ValidationError, match='PATH_MAX'):
        publication.validated_out_path(sibling_over)
    fitting = _path_of_exact_bytes(paths, 4095 - 30)
    assert publication._plain_out_path(fitting) == fitting
    with pytest.raises(ValidationError, match='255'):
        publication.validated_out_path(paths / ('c' * 256) / 'out.json')
    for bad in ('\ud800', Path('\ud800'), 'a/\ud800', Path('a') / '\ud800' / 'b.json'):
        with pytest.raises(ValidationError):
            publication.validated_out_path(bad)
        with pytest.raises(ValidationError):
            publication.resolve_pinned_lock(bad)


def test_plain_path_identity_and_subclass_rejection(paths):
    class PathText(str):
        def __fspath__(self):
            pytest.fail('subclass must be rejected before coercion')

    destination = paths / 'nested' / 'out.json'
    plain = publication._plain_out_path(str(destination))
    assert type(plain) is type(Path())
    assert publication._plain_out_path(plain) is plain
    assert publication.validated_out_path(plain) is plain
    with pytest.raises(ValidationError):
        publication.validated_out_path(PathText(str(destination)))


def test_sibling_enametoolong_is_rejected_before_create(paths, monkeypatch):
    destination = paths / 'sub' / 'out.json'
    real = os.lstat

    def fake(path, *args, **kwargs):
        if Path(str(path)).name.startswith('.w40tmp.'):
            raise OSError(errno.ENAMETOOLONG, 'name too long')
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', fake)
    with pytest.raises(ValidationError, match='sibling'):
        publication.validated_out_path(destination)
    assert not paths.exists()


def test_symlink_lock_and_exclusive_directory_fsync(paths, monkeypatch):
    paths.mkdir()
    (paths / 'dangling').symlink_to(paths / 'missing')
    publication.LOCK.symlink_to(paths / 'missing')
    with pytest.raises(ValidationError, match='symlink'):
        publication.resolve_pinned_lock(publication.LOCK)
    with pytest.raises(ValidationError, match='symlink'):
        publication.validated_out_path(paths / 'dangling' / 'out.json')
    publication.LOCK.unlink()
    destination = publication.validated_out_path(paths / 'out.json')
    directory_fds = []
    real_fsync = os.fsync

    def spy(fd):
        if stat_is_dir(fd):
            directory_fds.append(fd)
        return real_fsync(fd)

    def stat_is_dir(fd):
        return os.fstat(fd).st_mode & 0o170000 == 0o040000

    names = []
    real_open = os.open

    def open_spy(path, *args, **kwargs):
        names.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, 'fsync', spy)
    monkeypatch.setattr(os, 'open', open_spy)
    publication.publish_json(destination, {'value': 1})
    assert directory_fds
    temps = [name for name in names if Path(name).name.startswith('.w40tmp.')]
    assert len(temps) == 1
    assert re.fullmatch(r'\.w40tmp\.[0-9a-f]{16}', Path(temps[0]).name)
    assert len(Path(temps[0]).name.encode()) == 24
    with pytest.raises(ValidationError, match='already exists'):
        publication.publish_json(destination, {'value': 2})
    assert destination.read_bytes() == b'{"value":1}\n'
    assert not list(paths.glob('.w40tmp.*'))


@pytest.fixture
def cli_main():
    script = Path(__file__).resolve().parents[2] / 'scripts/run_w40_ppr_ood.py'
    spec = importlib.util.spec_from_file_location('w40_cli_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_cli_rejects_lock_collision_before_create(paths, cli_main, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', str(publication.LOCK), '--out', str(publication.LOCK)])
    assert exc.value.code == 2
    assert 'outside reserved paths' in capsys.readouterr().err
    assert not paths.exists()


def test_cli_rejects_duplicate_journal_field(paths, cli_main, capsys):
    paths.mkdir()
    source = paths / 'bad.jsonl'
    source.write_bytes(b'{"schema":1,"schema":1}\n')
    with pytest.raises(SystemExit) as exc:
        cli_main(['--publish-from-journal', str(source), '--out', str(paths / 'nested' / 'out.json')])
    assert exc.value.code == 2
    assert 'duplicate JSON field' in capsys.readouterr().err
    assert list(paths.iterdir()) == [source]


@pytest.fixture
def synthetic_journal():
    freeze = {'commit': 'a' * 40, 'lf_sha256': dict.fromkeys(FROZEN_FILES, 'b' * 64)}
    from tmt.runtime.w40_ppr_benchmark import _hyper_blob
    header = {
        'schema': 1,
        'freeze': freeze,
        'seeds': list(HELDOUT_SEEDS),
        'arms': list(ARMS),
        'params': list(PARAM_COUNTS),
        'hyper': _hyper_blob(),
    }
    cells = [{'hop': hop, 'revised': revised, 'lag': lag, 'n': PROBES, 'correct': 4, 'accuracy': 4 / PROBES} for hop, revised, lag in CELLS]
    rows = []
    for seed in HELDOUT_SEEDS:
        for arm, count in zip(ARMS, PARAM_COUNTS, strict=True):
            rows.append({
                'seed': seed,
                'arm': arm,
                'params': count,
                'loss': 1.0,
                'cells': deepcopy(cells),
                'ood': {'nll': OOD_BYTES * math.log(2), 'bytes': OOD_BYTES, 'bpb': 1.0},
                'gate': {
                    'kg_micro': 0 if arm == ARMS[0] else 192 * GATE_MICRO // 2,
                    'kg_n': 192,
                    'ood_micro': 0 if arm == ARMS[0] else OOD_BYTES * GATE_MICRO // 5,
                    'ood_n': OOD_BYTES,
                },
            })
    return [header, *rows]


def test_metrics_use_counts_when_cached_rates_are_wrong(synthetic_journal):
    _, rows = validate_journal(synthetic_journal)
    row = deepcopy(rows[1])
    row['cells'][0]['accuracy'] = 0.0
    row['ood']['bpb'] = 50.0
    row['gate']['cached_mean'] = 0.0
    derived = metrics(row)
    assert derived['1-hop'] == pytest.approx(4 / PROBES)
    assert derived['ood_bpb'] == pytest.approx(1.0)
    assert derived['gate_kg'] == pytest.approx(0.5)
    assert derived['gate_ood'] == pytest.approx(0.2)
    result = analysis(rows, HELDOUT_SEEDS)
    assert len(result['contrasts']) == 24
    assert len(result['gate_contrasts']) == 12
    assert all(item['n'] == 8 and item['df'] == 7 for item in result['contrasts'])


@pytest.mark.parametrize('defect', ('duplicate', 'ratio', 'ood', 'gate', 'seed', 'nan', 'params', 'hyper'))
def test_journal_schema_counts_and_ratios(synthetic_journal, defect):
    first = synthetic_journal[1]
    if defect == 'duplicate':
        synthetic_journal[2] = first
    elif defect == 'ratio':
        first['cells'][0]['accuracy'] += 2e-9
    elif defect == 'ood':
        first['ood']['bpb'] += 2e-9
    elif defect == 'gate':
        first['gate']['kg_n'] -= 1
    elif defect == 'seed':
        first['seed'] = 11
    elif defect == 'nan':
        first['loss'] = math.nan
    elif defect == 'params':
        synthetic_journal[0]['params'] = [100, 100, 100, 103]
    else:
        synthetic_journal[0]['hyper'] = {**synthetic_journal[0]['hyper'], 'updates': 1}
    with pytest.raises(ValidationError):
        validate_journal(synthetic_journal)


def test_dev_control_helper_rejects_a_heldout_seed():
    with pytest.raises(ValidationError):
        benchmark_controls(HELDOUT_SEEDS[0], None)


# Post-audit remediation regressions

SURROGATES = ('\ud800', '\udc80', '\udcff', '\udfff')


def _repeated_slash_path(base, total):
    head, tail = str(base), 'out.json'
    raw = head + '/' * (total - len(head) - len(tail)) + tail
    assert len(os.fsencode(raw)) == total and Path(raw) == base / tail
    return raw


def test_raw_repeated_slash_path_is_budgeted_before_normalisation(paths):
    raw = _repeated_slash_path(paths, 4159)
    with pytest.raises(ValidationError, match='PATH_MAX'):
        publication.validated_out_path(raw)
    with pytest.raises(ValidationError, match='PATH_MAX'):
        publication.resolve_pinned_lock(raw)


@pytest.mark.parametrize('bad', SURROGATES, ids=('d800', 'dc80', 'dcff', 'dfff'))
def test_every_surrogate_is_rejected_in_preflight_lock_and_cli(paths, cli_main, capsys, bad):
    for item in (f'{paths}/{bad}', f'{paths}/a{bad}b/out.json', Path(f'{paths}/{bad}')):
        with pytest.raises(ValidationError):
            publication.validated_out_path(item)
        with pytest.raises(ValidationError):
            publication.resolve_pinned_lock(item if item != Path(f'{paths}/{bad}') else str(item))
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', str(publication.LOCK), '--out', f'{paths}/{bad}'])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', f'{paths}/{bad}', '--out', str(paths / 'out.json')])
    assert exc.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert not paths.exists()


def test_cli_rejects_overlong_raw_paths_without_traceback(paths, cli_main, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', str(publication.LOCK), '--out', _repeated_slash_path(paths, 4159)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert 'PATH_MAX' in err and 'Traceback' not in err


def test_existing_tmp_named_destination_is_rejected_before_lock(paths, cli_main, capsys):
    paths.mkdir()
    existing = paths / '.w40tmp.existing'
    existing.write_bytes(b'keep')
    with pytest.raises(ValidationError, match='already exists'):
        publication.validated_out_path(existing)
    with pytest.raises(SystemExit) as exc:
        cli_main(['--mode', 'held_out', '--freeze', '0' * 40, '--pinned-lock', str(publication.LOCK), '--out', str(existing)])
    assert exc.value.code == 2
    assert 'already exists' in capsys.readouterr().err
    assert not publication.LOCK.exists()
    assert existing.read_bytes() == b'keep'
    assert publication.validated_out_path(paths / '.w40tmp.fresh') == paths / '.w40tmp.fresh'


@pytest.mark.parametrize('field', ('kg_micro', 'ood_micro'))
def test_journal_rejects_nonzero_gdn_base_openness(synthetic_journal, field):
    base = synthetic_journal[1]
    assert base['arm'] == ARMS[0]
    base['gate'][field] = 1
    with pytest.raises(ValidationError, match='gdn_base'):
        validate_journal(synthetic_journal)


def test_report_formats_infinite_t_statistic(synthetic_journal, tmp_path, capsys):
    import json
    _, rows = validate_journal(synthetic_journal)
    for row in rows:
        if row['arm'] == ARMS[1]:
            row['ood']['nll'] += 100.0
    result = analysis(rows, HELDOUT_SEEDS)
    stats = [item['t_stat'] for item in result['contrasts']]
    assert 'inf' in stats or '-inf' in stats
    artifact = tmp_path / 'artifact.json'
    artifact.write_text(json.dumps({'rows': rows, 'analysis': result}), encoding='utf-8')
    script = Path(__file__).resolve().parents[2] / 'scripts/run_w40_report.py'
    spec = importlib.util.spec_from_file_location('w40_report_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main([str(artifact)])
    out = capsys.readouterr().out
    assert re.search(r't=-?inf ', out)
