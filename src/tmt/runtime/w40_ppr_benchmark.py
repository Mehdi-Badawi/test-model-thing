"""Frozen Wave 40 cohort, paired tests, and the single held-out launch."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import time

from tmt.model.w40_ppr_gate import ARMS, PARAM_COUNTS, validate_parameter_match
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.runtime.w40_ppr_publication import (
    DEV, JOURNAL, LOCK, exclusive_file, publish_json, read_journal, resolve_pinned_lock, validated_out_path, write_record,
)
from tmt.runtime.w40_ppr_task import (
    CELLS, DEV_SEEDS, GATE_MICRO, HELDOUT_SEEDS, MARGIN, OOD_BYTES, PROBES, WORKERS, _micro, accuracy, cell_probes,
    hyper_snapshot, models, prose_bpb, train, untrained_ppr_accuracy,
)
from tmt.util.validation import ValidationError

BASE = 'a1f64693db246e938c40bcdb194236f4fc7c889d'
WORKTREE = Path(__file__).resolve().parents[3]
FROZEN_FILES = (
    'docs/w40-i15-ppr-ood-gate-preservation-prereg.md',
    'scripts/run_w40_ppr_ood.py',
    'scripts/run_w40_report.py',
    'src/tmt/model/w40_ppr_gate.py',
    'src/tmt/runtime/w40_ppr_benchmark.py',
    'src/tmt/runtime/w40_ppr_publication.py',
    'src/tmt/runtime/w40_ppr_task.py',
    'test/runtime/test_w40_ppr_ood.py',
)
PRIMARY = ('1-hop', '2-hop', 'revised', 'ood_bpb')
GATE_METRICS = ('gate_kg', 'gate_ood')
TOLERANCE = 1e-9
PPR_ARMS = tuple(arm for arm in ARMS if arm != 'gdn_base')


def git(*args):
    link = WORKTREE / '.git'
    text = link.read_text(encoding='utf-8') if link.is_file() else ''
    windows = bool(re.match(r'gitdir: [A-Za-z]:/', text.lstrip()))
    return subprocess.check_output(('git.exe' if windows else 'git', *args), cwd=WORKTREE)


def frozen_identity(commit, *, running=False):
    if type(commit) is not str or not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValidationError('freeze must be a full lowercase Git SHA')
    if git('rev-parse', f'{commit}^').decode().strip() != BASE:
        raise ValidationError('freeze must be the direct child of the prescribed base')
    expected = {f'A\t{filename}' for filename in FROZEN_FILES}
    if set(git('diff', '--no-renames', '--name-status', BASE, commit).decode().splitlines()) != expected:
        raise ValidationError('freeze must contain exactly the registered additions')
    if running and (git('rev-parse', 'HEAD').decode().strip() != commit or git('status', '--porcelain', '--untracked-files=all').strip()):
        raise ValidationError('held-out run requires a clean checkout at the freeze')
    digests = {}
    for filename in FROZEN_FILES:
        blob = git('show', f'{commit}:{filename}')
        if b'\r' in blob or not blob.endswith(b'\n'):
            raise ValidationError(f'expected frozen LF bytes for {filename}')
        if running and (WORKTREE / filename).read_bytes().replace(b'\r\n', b'\n') != blob:
            raise ValidationError(f'frozen checkout bytes differ for {filename}')
        digests[filename] = sha256(blob).hexdigest()
    return {'commit': commit, 'lf_sha256': digests}


def _shape(item, keys):
    if type(item) is not dict or set(item) != set(keys):
        raise ValidationError('journal object has incorrect fields')


def _number(value, minimum=0.0):
    if type(value) not in (int, float) or isinstance(value, bool) or not minimum <= value <= 1e100:
        raise ValidationError('journal number is out of range')
    return float(value)


def _ratio(value, expected):
    if abs(_number(value) - expected) > TOLERANCE:
        raise ValidationError('journal count/ratio mismatch')


def _snapshot(value, what):
    if type(value) is not tuple and type(value) is not list:
        raise ValidationError(f'{what} must be a plain tuple or list')
    return tuple(value)


def _hyper_blob():
    return json.loads(json.dumps(hyper_snapshot(), allow_nan=False, sort_keys=True, separators=(',', ':')))


def validate_journal(records):
    records = _snapshot(records, 'journal records')
    if len(records) != 1 + len(HELDOUT_SEEDS) * len(ARMS):
        raise ValidationError('journal must contain one header and 32 rows')
    header, *rows = records
    _shape(header, ('schema', 'freeze', 'seeds', 'arms', 'params', 'hyper'))
    if type(header['schema']) is not int or bool(header['schema'] is True) or header['schema'] != 1:
        raise ValidationError('unsupported journal schema')
    for name, expected, item_type in (('seeds', HELDOUT_SEEDS, int), ('arms', ARMS, str)):
        values = _snapshot(header[name], f'journal {name}')
        if any(type(item) is not item_type for item in values) or values != expected:
            raise ValidationError(f'invalid journal {name}')
    counts = validate_parameter_match(_snapshot(header['params'], 'journal params'))
    if counts != PARAM_COUNTS:
        raise ValidationError('journal parameter counts differ from the registered arms')
    if header['hyper'] != _hyper_blob():
        raise ValidationError('journal hyperparameters differ from the frozen recipe')
    identity = header['freeze']
    _shape(identity, ('commit', 'lf_sha256'))
    if type(identity['commit']) is not str or not re.fullmatch(r'[0-9a-f]{40}', identity['commit']):
        raise ValidationError('invalid journal freeze SHA')
    _shape(identity['lf_sha256'], FROZEN_FILES)
    if any(type(digest) is not str or not re.fullmatch(r'[0-9a-f]{64}', digest) for digest in identity['lf_sha256'].values()):
        raise ValidationError('invalid journal freeze digest')
    by_key = {}
    for row in rows:
        _shape(row, ('seed', 'arm', 'params', 'loss', 'cells', 'ood', 'gate'))
        seed, arm = row['seed'], row['arm']
        if type(seed) is not int or seed not in HELDOUT_SEEDS or type(arm) is not str or arm not in ARMS:
            raise ValidationError('invalid journal seed or arm')
        if (seed, arm) in by_key:
            raise ValidationError('duplicate journal seed/arm pair')
        by_key[seed, arm] = row
        if type(row['params']) is not int or row['params'] != counts[ARMS.index(arm)]:
            raise ValidationError('journal parameter count differs from header')
        _number(row['loss'])
        cells = _snapshot(row['cells'], 'journal cells')
        if len(cells) != len(CELLS):
            raise ValidationError('journal has incomplete recall cells')
        for cell, (hop, revised, lag) in zip(cells, CELLS, strict=True):
            _shape(cell, ('hop', 'revised', 'lag', 'n', 'correct', 'accuracy'))
            if (type(cell['hop']) is not int or cell['hop'] != hop or type(cell['revised']) is not bool
                    or cell['revised'] is not revised or type(cell['lag']) is not int or cell['lag'] != lag):
                raise ValidationError('invalid journal recall cell identity')
            if type(cell['n']) is not int or cell['n'] != PROBES or type(cell['correct']) is not int or not 0 <= cell['correct'] <= PROBES:
                raise ValidationError('invalid journal recall counts')
            _ratio(cell['accuracy'], cell['correct'] / PROBES)
        ood = row['ood']
        _shape(ood, ('nll', 'bytes', 'bpb'))
        if type(ood['bytes']) is not int or ood['bytes'] != OOD_BYTES:
            raise ValidationError('invalid journal OOD byte count')
        _ratio(ood['bpb'], _number(ood['nll']) / (OOD_BYTES * math.log(2)))
        gate = row['gate']
        _shape(gate, ('kg_micro', 'kg_n', 'ood_micro', 'ood_n'))
        expected_kg = len(CELLS) * PROBES
        for micro_key, count_key, expected_n in (('kg_micro', 'kg_n', expected_kg), ('ood_micro', 'ood_n', OOD_BYTES)):
            if type(gate[count_key]) is not int or gate[count_key] != expected_n:
                raise ValidationError('invalid journal gate count')
            if type(gate[micro_key]) is not int or not 0 <= gate[micro_key] <= expected_n * GATE_MICRO:
                raise ValidationError('invalid journal gate numerator')
            if arm == ARMS[0] and gate[micro_key] != 0:
                raise ValidationError('gdn_base has no reader; its journal gate openness must be 0')
    return header, [by_key[seed, arm] for seed in HELDOUT_SEEDS for arm in ARMS]


def metrics(row):
    """Infer every rate from integer counts or from nll/bytes. Ignore cached rates."""
    cells = row['cells']

    def pool(predicate):
        chosen = [cell for cell in cells if predicate(cell)]
        return sum(cell['correct'] for cell in chosen) / sum(cell['n'] for cell in chosen)

    ood = row['ood']
    gate = row['gate']
    return {
        '1-hop': pool(lambda cell: cell['hop'] == 1 and cell['revised'] is False),
        '2-hop': pool(lambda cell: cell['hop'] == 2 and cell['revised'] is False),
        'revised': pool(lambda cell: cell['revised'] is True),
        'ood_bpb': ood['nll'] / (ood['bytes'] * math.log(2)),
        'gate_kg': gate['kg_micro'] / gate['kg_n'] / GATE_MICRO,
        'gate_ood': gate['ood_micro'] / gate['ood_n'] / GATE_MICRO,
    }


def _contrasts(values, seeds, names):
    tests = []
    for metric in names:
        for baseline, arm in combinations(ARMS, 2):
            left = [values[seed, arm][metric] for seed in seeds]
            right = [values[seed, baseline][metric] for seed in seeds]
            tests.append({'metric': metric, 'arm': arm, 'baseline': baseline, **paired_t_summary(left, right)})
    holm_bonferroni(tests)
    return tests


def analysis(rows, seeds):
    seeds = _snapshot(seeds, 'analysis seeds')
    values = {(row['seed'], row['arm']): metrics(row) for row in rows}
    means = {arm: {metric: sum(values[seed, arm][metric] for seed in seeds) / len(seeds) for metric in (*PRIMARY, *GATE_METRICS)} for arm in ARMS}
    primary = _contrasts(values, seeds, PRIMARY)
    gates = _contrasts(values, seeds, GATE_METRICS)
    preserved = {item['arm']: item['ci95_high'] <= MARGIN for item in primary if item['metric'] == 'ood_bpb' and item['baseline'] == ARMS[0]}
    return {'means': means, 'contrasts': primary, 'gate_contrasts': gates, 'ood_preserved': preserved}


def dev_controls(seed, nets):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValidationError('untrained controls require a dev seed')
    cells = cell_probes(seed)
    scores = {arm: untrained_ppr_accuracy(nets[ARMS.index(arm)], cells) for arm in PPR_ARMS}
    if any(score >= 0.45 for score in scores.values()):
        raise ValidationError('untrained four-choice accuracy must be strictly below 45%')
    return {'seed': seed, 'untrained': scores}


def _fit_seed(seed, dev):
    if type(seed) is not int or seed not in (DEV_SEEDS if dev else HELDOUT_SEEDS):
        raise ValidationError('seed outside requested cohort')
    started = time.perf_counter()
    nets, counts = models(seed)
    controls = dev_controls(seed, nets) if dev else None
    cells = cell_probes(seed)
    results = []
    for arm, net, count in zip(ARMS, nets, counts, strict=True):
        loss = train(net, seed)
        recall, gate_sum, gate_n = accuracy(net, cells)
        ood = prose_bpb(net)
        results.append({
            'seed': seed,
            'arm': arm,
            'params': count,
            'loss': loss,
            'cells': recall,
            'ood': {'nll': ood['nll'], 'bytes': ood['bytes'], 'bpb': ood['bpb']},
            'gate': {
                'kg_micro': _micro(gate_sum),
                'kg_n': gate_n,
                'ood_micro': _micro(ood['gate_sum']),
                'ood_n': ood['gate_n'],
            },
        })
    print(f'Finished seed {seed} in {time.perf_counter() - started:.1f}s', flush=True)
    return controls, results


def run_dev():
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('spawn')) as pool:
        results = list(pool.map(_fit_seed, DEV_SEEDS, [True] * len(DEV_SEEDS)))
    controls = [control for control, _ in results]
    rows = [row for _, batch in results for row in batch]
    publish_json(validated_out_path(DEV, allow=(DEV,)), {'controls': controls, 'rows': rows, 'analysis': analysis(rows, DEV_SEEDS)})


def run_held_out(pinned_lock, out, freeze):
    lock = resolve_pinned_lock(pinned_lock)
    path = validated_out_path(out)
    identity = frozen_identity(freeze, running=True)
    if os.path.lexists(JOURNAL):
        raise ValidationError('held-out journal already exists')
    _, counts = models(DEV_SEEDS[0])
    with exclusive_file(lock) as marker:
        write_record(marker, {'freeze': identity['commit'], 'seeds': list(HELDOUT_SEEDS), 'pid': os.getpid(), 'out': os.fspath(path)})
    header = {
        'schema': 1,
        'freeze': identity,
        'seeds': list(HELDOUT_SEEDS),
        'arms': list(ARMS),
        'params': list(counts),
        'hyper': hyper_snapshot(),
    }
    with exclusive_file(JOURNAL) as journal:
        write_record(journal, header)
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('spawn')) as pool:
            for _, batch in pool.map(_fit_seed, HELDOUT_SEEDS, [False] * len(HELDOUT_SEEDS)):
                for row in batch:
                    write_record(journal, row)
                print(f'Journaled {batch[0]["seed"]}', flush=True)
    publish_from_journal(JOURNAL, path)


def publish_from_journal(journal, out):
    source, records = read_journal(journal)
    path = validated_out_path(out, reserved=(source,))
    header, rows = validate_journal(records)
    if frozen_identity(header['freeze']['commit']) != header['freeze']:
        raise ValidationError('journal freeze provenance differs from Git')
    publish_json(path, {**header, 'rows': rows, 'analysis': analysis(rows, HELDOUT_SEEDS)})
