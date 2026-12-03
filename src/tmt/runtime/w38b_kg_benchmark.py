"""Run and validate the frozen Wave 38b cohort and paired analysis."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
from statistics import mean
import subprocess

from tmt.model.w38b_kg_ppr import ARMS, PARAM_COUNTS, validate_parameter_match
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.runtime.w38b_kg_publication import (
    DEV, JOURNAL, LOCK, exclusive_file, publish_json, read_journal, reject_unsafe_out_path, resolve_pinned_lock, write_record,
)
from tmt.runtime.w38b_kg_task import (
    CELLS, DEV_SEEDS, HELDOUT_SEEDS, OOD_BYTES, PROBES, accuracy, cell_probes, models, prose_bpb, routing_probe, train,
)
from tmt.util.validation import ValidationError

BASE = 'a1f64693db246e938c40bcdb194236f4fc7c889d'
WORKTREE = Path(__file__).resolve().parents[3]
FROZEN_FILES = (
    'docs/w38b-i15-d52-kg-2hop-clean-prereg.md',
    'scripts/run_w38b_kg.py',
    'scripts/run_w38b_report.py',
    'src/tmt/model/w38b_kg_ppr.py',
    'src/tmt/runtime/w38b_kg_benchmark.py',
    'src/tmt/runtime/w38b_kg_publication.py',
    'src/tmt/runtime/w38b_kg_task.py',
    'test/runtime/test_w38b_kg.py',
)
METRICS = ('1-hop', '2-hop', 'revised', 'ood_bpb')
MARGIN = 0.10
WORKERS = 3
TOLERANCE = 1e-9


def git(*args):
    link = WORKTREE / '.git'
    windows = link.is_file() and bool(re.match(r'gitdir: [A-Za-z]:/', link.read_text(encoding='utf-8')))
    return subprocess.check_output(('git.exe' if windows else 'git', *args), cwd=WORKTREE)


def frozen_identity(commit, *, running=False):
    if type(commit) is not str or not re.fullmatch('[0-9a-f]{40}', commit):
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
    return dict(commit=commit, lf_sha256=digests)


def _shape(item, keys):
    if type(item) is not dict or item.keys() != set(keys):
        raise ValidationError('journal object has incorrect fields')


def _number(value, minimum=0.0):
    if type(value) not in (int, float) or not minimum <= value <= 1e100:
        raise ValidationError('journal number is out of range')
    return value


def _ratio(value, expected):
    if abs(_number(value) - expected) > TOLERANCE:
        raise ValidationError('journal count/ratio mismatch')


def validate_journal(records):
    if type(records) is not list and type(records) is not tuple:
        raise ValidationError('journal records must be a plain list or tuple')
    records = tuple(records)
    if len(records) != 1 + len(HELDOUT_SEEDS) * len(ARMS):
        raise ValidationError('journal must contain one header and 32 rows')
    header, *rows = records
    _shape(header, ('schema', 'freeze', 'seeds', 'arms', 'params'))
    if type(header['schema']) is not int or header['schema'] != 1:
        raise ValidationError('unsupported journal schema')
    for name, expected, item_type in (('seeds', HELDOUT_SEEDS, int), ('arms', ARMS, str)):
        values = header[name]
        if type(values) is not list and type(values) is not tuple:
            raise ValidationError(f'invalid journal {name}')
        values = tuple(values)
        if any(type(item) is not item_type for item in values) or values != expected:
            raise ValidationError(f'invalid journal {name}')
    counts = validate_parameter_match(header['params'])
    if counts != PARAM_COUNTS:
        raise ValidationError('journal parameter counts differ from the registered arms')
    identity = header['freeze']
    _shape(identity, ('commit', 'lf_sha256'))
    if type(identity['commit']) is not str or not re.fullmatch('[0-9a-f]{40}', identity['commit']):
        raise ValidationError('invalid journal freeze SHA')
    _shape(identity['lf_sha256'], FROZEN_FILES)
    if any(type(digest) is not str or not re.fullmatch('[0-9a-f]{64}', digest) for digest in identity['lf_sha256'].values()):
        raise ValidationError('invalid journal freeze digest')
    by_key = {}
    for row in rows:
        _shape(row, ('seed', 'arm', 'params', 'loss', 'cells', 'ood'))
        seed, arm = row['seed'], row['arm']
        if type(seed) is not int or seed not in HELDOUT_SEEDS or type(arm) is not str or arm not in ARMS:
            raise ValidationError('invalid journal seed or arm')
        if (seed, arm) in by_key:
            raise ValidationError('duplicate journal seed/arm pair')
        by_key[seed, arm] = row
        if type(row['params']) is not int or row['params'] != counts[ARMS.index(arm)]:
            raise ValidationError('journal parameter count differs from header')
        _number(row['loss'])
        cells = row['cells']
        if type(cells) is not list or len(cells) != len(CELLS):
            raise ValidationError('journal has incomplete recall cells')
        for cell, (hop, revised, lag) in zip(tuple(cells), CELLS, strict=True):
            _shape(cell, ('hop', 'revised', 'lag', 'n', 'correct', 'accuracy'))
            if (type(cell['hop']) is not int or cell['hop'] != hop or cell['revised'] is not revised
                    or type(cell['lag']) is not int or cell['lag'] != lag):
                raise ValidationError('invalid journal recall cell identity')
            if type(cell['n']) is not int or cell['n'] != PROBES or type(cell['correct']) is not int or not 0 <= cell['correct'] <= PROBES:
                raise ValidationError('invalid journal recall counts')
            _ratio(cell['accuracy'], cell['correct'] / PROBES)
        ood = row['ood']
        _shape(ood, ('nll', 'bytes', 'bpb'))
        if type(ood['bytes']) is not int or ood['bytes'] != OOD_BYTES:
            raise ValidationError('invalid journal OOD byte count')
        _ratio(ood['bpb'], _number(ood['nll']) / (OOD_BYTES * math.log(2)))
    return header, [by_key[seed, arm] for seed in HELDOUT_SEEDS for arm in ARMS]


def metrics(row):
    return {
        '1-hop': mean(c['correct'] / c['n'] for c in row['cells'] if c['hop'] == 1 and not c['revised']),
        '2-hop': mean(c['correct'] / c['n'] for c in row['cells'] if c['hop'] == 2 and not c['revised']),
        'revised': mean(c['correct'] / c['n'] for c in row['cells'] if c['revised']),
        'ood_bpb': row['ood']['nll'] / (OOD_BYTES * math.log(2)),
    }


def analysis(rows, seeds):
    values = {(row['seed'], row['arm']): metrics(row) for row in rows}
    means = {arm: {metric: mean(values[seed, arm][metric] for seed in seeds) for metric in METRICS} for arm in ARMS}
    tests = []
    for metric in METRICS:
        for baseline, arm in combinations(ARMS, 2):
            left = [values[seed, arm][metric] for seed in seeds]
            right = [values[seed, baseline][metric] for seed in seeds]
            tests.append(dict(metric=metric, arm=arm, baseline=baseline, **paired_t_summary(left, right)))
    holm_bonferroni(tests)
    gates = {t['arm']: t['ci95_high'] <= MARGIN for t in tests if t['metric'] == 'ood_bpb' and t['baseline'] == ARMS[0]}
    return dict(means=means, contrasts=tests, ood_preserved=gates)


def dev_controls(seed, nets):
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValidationError('untrained and routing controls require a dev seed')
    cells = cell_probes(seed)
    scores = {arm: mean(cell['accuracy'] for cell in accuracy(nets[ARMS.index(arm)], cells)) for arm in ARMS[1::2]}
    if any(score >= 0.45 for score in scores.values()):
        raise ValidationError('untrained four-choice accuracy must be strictly below 45%')
    routing = routing_probe(nets[-1], seed)
    if any(not math.isfinite(value) or value <= 1e-8 for value in routing.values()):
        raise ValidationError('combined KV branch lacks finite nonzero PPR or KV gradients')
    return dict(seed=seed, untrained=scores, routing=routing)


def _fit_seed(seed, dev):
    if type(seed) is not int or seed not in (DEV_SEEDS if dev else HELDOUT_SEEDS):
        raise ValidationError('seed outside requested cohort')
    nets, counts = models(seed)
    controls = dev_controls(seed, nets) if dev else None
    cells = cell_probes(seed)
    results = []
    for arm, net, count in zip(ARMS, nets, counts, strict=True):
        loss = train(net, seed)
        results.append(dict(seed=seed, arm=arm, params=count, loss=loss, cells=accuracy(net, cells), ood=prose_bpb(net)))
    return controls, results


def run_dev():
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('spawn')) as pool:
        results = list(pool.map(_fit_seed, DEV_SEEDS, [True] * len(DEV_SEEDS)))
    controls = [control for control, _ in results]
    rows = [row for _, batch in results for row in batch]
    publish_json(DEV, dict(controls=controls, rows=rows, analysis=analysis(rows, DEV_SEEDS)))


def run_held_out(pinned_lock, out, freeze):
    lock = resolve_pinned_lock(pinned_lock)
    path = reject_unsafe_out_path(out)
    identity = frozen_identity(freeze, running=True)
    if os.path.lexists(JOURNAL):
        raise ValidationError('held-out journal already exists')
    _, counts = models(DEV_SEEDS[0])
    with exclusive_file(lock) as marker:
        write_record(marker, dict(freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(), out=str(path)))
    header = dict(schema=1, freeze=identity, seeds=HELDOUT_SEEDS, arms=ARMS, params=counts)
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
    path = reject_unsafe_out_path(out, reserved=(source,))
    header, rows = validate_journal(records)
    if frozen_identity(header['freeze']['commit']) != header['freeze']:
        raise ValidationError('journal freeze provenance differs from Git')
    publish_json(path, dict(**header, rows=rows, analysis=analysis(rows, HELDOUT_SEEDS)))
