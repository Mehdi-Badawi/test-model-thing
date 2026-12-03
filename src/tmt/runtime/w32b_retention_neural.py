"""Paired Wave 32 and Wave 32b benchmark on identical raw probe streams."""

import concurrent.futures
import json
import math
import multiprocessing
import os
import random
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.w31_unsup_salience_sparse import sparse_selection
from tmt.model.w32_reader_alignment import aligned_log_probs
from tmt.model.w32b_retention_neural import NeuralReader, TransitionUtility
from tmt.runtime.i48_benchmark import student_t_two_sided_p
from tmt.runtime import w32_reader_alignment as w32

w31 = w32.w31
BASE = 'ff30e96f589de2c71cc7cba4c8ebdd53b84ebe55'
DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (33501, 33512, 33523, 33534, 33545, 33556, 33567, 33578)
RUN_ROOT = Path('/var/tmp/tmt-w32b-d52-retention-neural')
HELDOUT_LOCK = RUN_ROOT / 'held_out.lock'
FROZEN_FILES = (
    'src/tmt/model/w32b_retention_neural.py',
    'src/tmt/runtime/w32b_retention_neural.py',
    'scripts/w32b_retention_neural_run.py',
    'test/runtime/test_w32b_retention_neural.py',
    'docs/w32b-d52-unsupervised-retention-neural-prereg.md',
)
READERS = ('w32_neural', 'w32_aligned', 'learned', 'aligned')
BANKS = ('w32', 'w32b')


@dataclass(frozen=True)
class Bank:
    window: int = 24
    slots: int = 16
    cutoff: float = 0.25
    threshold: float = 0.925
    margin: float = 0.035


BANK = Bank()
HP = w32.HP
READER_WIDTH = 32
REPRESENTATION_STRIDE = 4
DISTILL_STEPS = 48
NONINFERIORITY_MARGIN = 0.02


def bank_trace(writer, reader, bank, streams, tokens):
    scores = writer.offers(streams, tokens.shape[1])
    previous = mx.concatenate([mx.zeros_like(tokens[:, :1]), tokens[:, :-1]], axis=1)
    addresses = mx.stop_gradient(reader.keys()[previous])
    index, valid = sparse_selection(scores, addresses, bank)
    return dict(score=scores, index=index, valid=valid)


def train(seed, hp, bank):
    batches = list(w31.train_batches(seed, hp))
    writer = TransitionUtility(stream for batch in batches for stream in batch)
    base = w32.build_model(seed, hp)
    mx.random.seed(seed + 10000)
    reader = NeuralReader(base.encoder.embed.weight.shape[0], READER_WIDTH)

    representation_step = nn.value_and_grad(reader, lambda ids: reader.representation_loss(ids))
    optimizer = optim.Adam(learning_rate=0.03)
    for streams in batches[::REPRESENTATION_STRIDE]:
        loss, grad = representation_step(w31.pad_tokens(streams))
        optimizer.update(reader, grad)
        mx.eval(reader.parameters(), optimizer.state, loss)
    representation_loss = float(loss.item())

    # Keep slot trajectories fixed during attention calibration.
    reader.key.freeze()
    distill_step = nn.value_and_grad(reader, lambda *args: reader.distillation_loss(*args))
    optimizer = optim.Adam(learning_rate=0.01)
    for streams in batches[-DISTILL_STEPS:]:
        tokens = w31.pad_tokens(streams)
        inputs = tokens[:, :-1]
        positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
        trace = bank_trace(writer, reader, bank, streams, inputs)
        mx.eval(trace)
        loss, grad = distill_step(tokens, positions, trace['index'], trace['valid'])
        optimizer.update(reader, grad)
        mx.eval(reader.parameters(), optimizer.state, loss)
    distillation_loss = float(loss.item())

    for step, streams in enumerate(batches):
        base_loss = w32.train_update(base, streams, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)

    losses = dict(w32=base_loss, representation=representation_loss, distillation=distillation_loss)
    finite = [mx.all(mx.isfinite(param)) for module in (base, reader)
              for _, param in tree_flatten(module.trainable_parameters())]
    if not all(math.isfinite(value) for value in losses.values()) or not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite training result for seed {seed}')
    return base, writer, reader, losses


def read(base, writer, reader, bank, streams, positions):
    tokens = w31.pad_tokens(streams)
    baseline, old_trace = w32.read(base, tokens, positions)
    trace = bank_trace(writer, reader, bank, streams, tokens)
    slots, valid = trace['index'], trace['valid']
    rows = mx.arange(tokens.shape[0])[:, None]
    neural = baseline['neural']
    learned = reader(neural, tokens, positions, slots[rows, positions], valid[rows, positions])
    aligned = aligned_log_probs(neural, tokens, positions, slots, valid)
    return dict(zip(READERS, (neural, baseline['aligned'], learned, aligned))), dict(zip(BANKS, (old_trace, trace)))


def predict(base, writer, reader, bank, prefixes):
    if not prefixes or any(type(prefix) is not bytes or not prefix or 0 in prefix for prefix in prefixes):
        raise TypeError('prediction requires raw non-NUL byte streams')
    query = mx.array([len(prefix) - 1 for prefix in prefixes])
    outputs, traces = read(base, writer, reader, bank, prefixes, query[:, None])
    return {name: output[:, 0] for name, output in outputs.items()}, traces, query


def probe_cell(base, writer, reader, bank, episodes):
    logits, traces, query = predict(base, writer, reader, bank, [ep.text[:-1] for ep in episodes])
    result = {'bank': {}}
    for name, names in zip(BANKS, (READERS[:2], READERS[2:])):
        pair = dict(zip(w32.READERS, (logits[reader] for reader in names)))
        scored = w32.score_probes(pair, traces[name], query, episodes, bank.window)
        result['bank'][name] = scored['bank']
        result.update(zip(names, (scored[reader] for reader in w32.READERS)))
    return result


def run_job(seed, hp, bank, freeze=None):
    if seed not in DEV_SEEDS:
        if seed not in HELDOUT_SEEDS or freeze is None:
            raise ValueError('seed is outside the active development or held-out grid')
        lock = json.loads(HELDOUT_LOCK.read_bytes())
        if lock['pid'] != os.getppid() or lock['freeze'] != freeze or tuple(lock['seeds']) != HELDOUT_SEEDS:
            raise ValueError('held-out worker requires the owning runner and its canonical lock')
    start = time.monotonic()
    base, writer, reader, losses = train(seed, hp, bank)
    train_sec = time.monotonic() - start
    cells = {}
    for ratio in w31.RATIOS:
        cells[str(ratio)] = by_cell = {}
        for cell_id, cell in enumerate(w31.CELLS):
            by_cell[cell] = by_span = {}
            for span in w31.SPANS:
                rng_seed = seed * 100003 + 1000 * cell_id + span
                rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
                episodes = [
                    w31.episode(rng, noise, span, cell, ratio, answer=w31.ANSWER_CHARS[i % 4])
                    for i in range(hp.per_cell)
                ]
                by_span[str(span)] = probe_cell(base, writer, reader, bank, episodes)
    return dict(
        seed=seed, losses=losses, cells=cells, train_sec=train_sec, seconds=time.monotonic() - start,
        params=dict(w32=base.count(), reader=sum(param.size for _, param in tree_flatten(reader.parameters()))),
        writer_contexts=len(writer.scores),
    )


def seed_metric(row, ratio, cell, name, metric):
    by_cell = row['cells'][str(ratio)]
    if metric == 'code_write_rate':
        telemetry = [span['bank'][name] for entries in by_cell.values() for span in entries.values()]
        return sum(item['code_writes'] for item in telemetry) / sum(item['code_offers'] for item in telemetry)
    spans = by_cell[cell].values()
    if metric == 'bank_hit':
        return statistics.mean(span['bank'][name][metric] for span in spans)
    if metric == 'acc_given_hit':
        bank_name = 'w32' if name in READERS[:2] else 'w32b'
        hits = sum(span['bank'][bank_name]['hits'] for span in spans)
        return sum(span[name]['hit_correct'] for span in spans) / hits if hits else None
    return statistics.mean(span[name][metric] for span in spans)


def paired_results(rows):
    def comparison(metric, ratio, cell, a, b):
        av, bv = [[seed_metric(row, ratio, cell, name, metric) for row in rows] for name in (a, b)]
        usable = sum(x is not None and y is not None for x, y in zip(av, bv))
        if usable == len(rows):
            return dict(w31.paired_contrast(av, bv, a, b, ratio), cell=cell, metric=metric)
        return dict(arm_a=a, arm_b=b, ratio=ratio, cell=cell, metric=metric, n=usable,
                    mean_diff=None, ci95_low=None, ci95_high=None, p_raw=None, p_holm=None)

    results = {
        metric: [comparison(metric, ratio, cell, 'learned', baseline)
                 for ratio in w31.RATIOS for cell in w31.CELLS for baseline in ('w32_neural', 'aligned')]
        for metric in w32.CONTRASTS
    }
    results['bank'] = [
        comparison('bank_hit', ratio, cell, 'w32b', 'w32')
        for ratio in w31.RATIOS for cell in w31.CELLS
    ] + [
        comparison('code_write_rate', ratio, 'pooled', 'w32', 'w32b') for ratio in w31.RATIOS[1:]
    ]
    noninferiority = []
    for metric in ('recall', 'acc_given_hit'):
        for cell in ('K16', 'revised'):
            entry = comparison(metric, 0.40, cell, 'learned', 'aligned')
            entry['null_diff'] = -NONINFERIORITY_MARGIN
            if entry['p_raw'] is not None:
                shifted = entry['mean_diff'] + NONINFERIORITY_MARGIN
                if entry['se_diff'] == 0:
                    entry['p_raw'] = float(shifted <= 0)
                else:
                    half_p = student_t_two_sided_p(shifted / entry['se_diff'], entry['df']) / 2
                    entry['p_raw'] = half_p if shifted >= 0 else 1 - half_p
            noninferiority.append(entry)
    results['noninferiority'] = noninferiority
    for family in results.values():
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
    return results


def frozen_identity(commit):
    root = w31.ROOT
    pointer = root / '.git'
    git_bin = 'git'
    if pointer.is_file() and pointer.read_text(encoding='utf-8').removeprefix('gitdir: ')[1:3] == ':/':
        git_bin = 'git.exe'

    def git(*args):
        return subprocess.check_output((git_bin, *args), cwd=root)

    if commit != git('rev-parse', 'HEAD').decode().strip() or BASE != git('rev-parse', 'HEAD^').decode().strip():
        raise ValueError('held-out execution requires the direct freeze commit on the requested base')
    additions = {f'A\t{name}' for name in FROZEN_FILES}
    if set(git('diff', '--no-renames', '--name-status', BASE, commit).decode().splitlines()) != additions:
        raise ValueError('freeze must contain only the registered additions')
    if git('status', '--porcelain', '--untracked-files=all').strip():
        raise ValueError('checkout has uncommitted changes')
    digests = {}
    for name in FROZEN_FILES:
        blob = git('show', f'{commit}:{name}')
        checkout = (root / name).read_bytes().replace(b'\r\n', b'\n')
        if b'\r' in blob or checkout != blob or not blob.endswith(b'\n'):
            raise ValueError(f'checkout and committed LF bytes differ for {name}')
        digests[name] = sha256(blob).hexdigest()
    return dict(commit=commit, lf_sha256=digests)


def acquire_lock(identity):
    with w31.exclusive_file(HELDOUT_LOCK) as handle:
        w31.write_json(handle, dict(
            freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(), started_unix=time.time(),
            host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
        ))


def run_benchmark(mode, workers, *, hp=HP, bank=BANK, freeze=None, dev_name='dev'):
    if mode not in ('dev', 'held_out') or not 1 <= workers <= 4 or os.nice(0) < 10:
        raise ValueError('use dev or held_out with one to four workers and nice -n 10')
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('execution requires Host R WSL1 Ubuntu')
    if hp.updates < 1 or hp.per_cell < 4 or hp.per_cell % 4:
        raise ValueError('positive updates and a positive multiple of four probes per span are required')
    if not 0 < bank.cutoff <= 1:
        raise ValueError('admission cutoff must be in (0, 1]')
    if mode == 'held_out':
        if hp != HP or bank != BANK or not freeze or dev_name != 'dev':
            raise ValueError('held-out mode requires the frozen grid and commit')
        name, seeds = 'held_out', HELDOUT_SEEDS
    else:
        if freeze or not dev_name.startswith('dev') or not dev_name.replace('-', '').isalnum():
            raise ValueError('development output name must begin with dev and use alphanumerics or hyphens')
        name, seeds = dev_name, DEV_SEEDS
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if RUN_ROOT.resolve() != RUN_ROOT:
        raise ValueError('run root must resolve to its canonical path')
    out = RUN_ROOT / f'{name}.json'
    journal = RUN_ROOT / f'{name}.rows.jsonl'
    if any(path.exists() or path.is_symlink() for path in (out, journal)):
        raise FileExistsError('output or journal already exists')
    identity = frozen_identity(freeze) if mode == 'held_out' else None
    if mode == 'held_out':
        acquire_lock(identity)

    start = time.monotonic()
    rows = []
    with w31.exclusive_file(journal) as raw, concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
    ) as pool:
        futures = [pool.submit(run_job, seed, hp, bank, identity) for seed in seeds]
        for completed in concurrent.futures.as_completed(futures):
            row = completed.result()
            w31.write_row(raw, row)
            rows.append(row)
            k16 = [seed_metric(row, 0.40, 'K16', reader, 'recall') for reader in READERS]
            retention = seed_metric(row, 0.40, 'K16', 'w32b', 'bank_hit')
            writes = seed_metric(row, 0.40, 'pooled', 'w32b', 'code_write_rate')
            print(f"{row['seed']} {row['seconds']:.1f}s | K16 recall {k16} | retention {retention:.3f}"
                  f" | pooled writes {writes:.4f} at 0.40", flush=True)
    rows.sort(key=lambda row: row['seed'])
    if [row['seed'] for row in rows] != list(seeds) or any(row['params'] != rows[0]['params'] for row in rows):
        raise ValueError('seed identities or parameter counts differ')
    payload = dict(
        status='complete', mode=mode, seeds=seeds, readers=READERS, hp=asdict(hp), bank=asdict(bank),
        workers=workers, niceness=os.nice(0), freeze=identity, rows=rows,
        wall_sec=time.monotonic() - start, contrasts=paired_results(rows),
    )
    w31.publish_output(out, payload)
    return payload
