"""Paired D#52 evaluation of two readouts from the same label-free bank."""

from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os
import random
import statistics
import subprocess
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.w31_unsup_salience_sparse import write_budget_loss
from tmt.model.w32_reader_alignment import aligned_log_probs, next_byte_loss, uniform_cache_loss
from tmt.runtime import w31_unsup_code_distractors as w31

BASE = 'e5a3a6371fa072ce1749911d4a48530430d44adb'
DEV_SEEDS = w31.DEV_SEEDS
HELDOUT_SEEDS = (33301, 33312, 33323, 33334, 33345, 33356, 33367, 33378)
RUN_ROOT = Path('/var/tmp/tmt-w32-d52-reader-align')
HELDOUT_LOCK = RUN_ROOT / 'held_out.lock'
READERS = ('neural', 'aligned')
CONTRASTS = ('recall', 'unrestricted_recall', 'acc_given_hit')
FROZEN_FILES = (
    'src/tmt/model/w32_reader_alignment.py',
    'src/tmt/runtime/w32_reader_alignment.py',
    'scripts/w32_reader_alignment_run.py',
    'test/runtime/test_w32_reader_alignment.py',
    'docs/w32-d52-unsupervised-reader-alignment-prereg.md',
)
HP = w31.Hyperparams()


def train_update(model, streams, hp, *, relaxed):
    tokens = w31.pad_tokens(streams)
    positions = mx.broadcast_to(mx.arange(tokens.shape[1] - 1), tokens[:, :-1].shape)
    block = model.blocks[-1]
    params = model.trainable_parameters()

    def objective(current):
        model.update(current)
        logits, info = w31.forward(model, tokens[:, :-1], positions, relaxed=relaxed)
        scores = info['score']
        eligible = positions + block.window < mx.sum(tokens != 0, axis=1)[:, None] - 1
        return (
            next_byte_loss(logits, tokens)
            + hp.budget_weight * write_budget_loss(
                scores, eligible, block.cutoff, hp.target_rate, hard_budget=hp.hard_budget,
            )
            + hp.cache_weight * uniform_cache_loss(scores, tokens, block.window, block.cutoff)
        )

    loss, grad = mx.value_and_grad(objective)(params)
    model.update(params)
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError('non-finite training loss')
    model.optimizer.apply(model, w31._clip_grads(grad, 2.0))
    return value


def read(model, tokens, positions):
    neural, trace = w31.forward(model, tokens, positions, capture=True)
    aligned = aligned_log_probs(neural, tokens, positions, trace['index'], trace['valid'])
    return dict(neural=neural, aligned=aligned), trace


def predict(model, prefixes):
    if not prefixes or any(not prefix for prefix in prefixes):
        raise ValueError('prediction requires nonempty raw prefixes')
    tokens = w31.pad_tokens(prefixes)
    query = mx.array([len(prefix) - 1 for prefix in prefixes])
    logits, trace = read(model, tokens, query[:, None])
    return {reader: logits[reader][:, 0] for reader in READERS}, trace, query


def score_probes(logits, trace, query, episodes, window):
    """Consume provenance only after both readers and the bank trace are fixed."""
    rows = mx.arange(len(episodes))
    index, valid = trace['index'], trace['valid']
    length = index.shape[1]
    latest = mx.array([ep.value for ep in episodes])
    slots, filled = index[rows, query], valid[rows, query]
    hit = mx.any(filled & (slots == latest[:, None]), axis=-1)
    hits = int(hit.sum().item())
    misses = len(episodes) - hits
    offers = mx.arange(max(length - window, 0))
    eligible = offers[None, :] + window <= query[:, None]
    code = mx.array([
        [i <= end and ep.code[i] for i in range(length)]
        for ep, end in zip(episodes, query.tolist())
    ])
    definition_positions = [set(ep.definitions) for ep in episodes]
    definitions = mx.array([[i in positions for i in range(length)] for positions in definition_positions])
    code_offers = eligible & code[:, :offers.size]
    definition_offers = eligible & definitions[:, :offers.size]
    writes = mx.any(valid[:, window:] & (index[:, window:] == offers[None, :, None]), axis=-1)
    before, after = index[:, window - 1:-1], index[:, window:]
    stayed = mx.any((before[..., None] == after[:, :, None, :]) & valid[:, window:, None, :], axis=-1)
    lost = valid[:, window - 1:-1] & definitions[rows[:, None, None], before] & ~stayed
    bank = dict(
        hits=hits, misses=misses, bank_hit=hits / len(episodes),
        code_offers=int(code_offers.sum().item()), code_writes=int((writes & code_offers).sum().item()),
        code_displaced_defs=int((lost & code_offers[..., None]).sum().item()),
        definition_offers=int(definition_offers.sum().item()),
        definition_writes=int((writes & definition_offers).sum().item()),
    )
    answers = mx.array([ep.answers[0] for ep in episodes])
    old = mx.array([ep.old_value for ep in episodes])
    if episodes[0].obsolete >= 0:
        bank['old_hit'] = float(mx.mean(mx.any(filled & (slots == old[:, None]), axis=-1)).item())
    values = mx.array(w31.ANSWER_TOKENS)
    readers = {}
    for reader in READERS:
        pred = mx.argmax(logits[reader][:, values], axis=-1)
        correct = pred == answers
        hit_correct = int((correct & hit).sum().item())
        miss_correct = int((correct & ~hit).sum().item())
        result = dict(
            recall=(hit_correct + miss_correct) / len(episodes),
            unrestricted_recall=float(mx.mean(mx.argmax(logits[reader], axis=-1) == values[answers]).item()),
            hit_correct=hit_correct, miss_correct=miss_correct,
            acc_given_hit=hit_correct / hits if hits else None,
            acc_given_miss=miss_correct / misses if misses else None,
        )
        if episodes[0].obsolete >= 0:
            result['obsolete'] = float(mx.mean(pred == mx.array([ep.obsolete for ep in episodes])).item())
        readers[reader] = result
    return {'bank': bank, **readers}


def probe_cell(model, episodes):
    # Each single-probe stream ends with its observed successor.
    prefixes = [ep.text[:-1] for ep in episodes]
    outputs = predict(model, prefixes)
    return score_probes(*outputs, episodes, model.blocks[-1].window)


def run_job(seed, hp):
    start = time.monotonic()
    model = build_model(seed, hp)
    train_tokens = 0
    for step, streams in enumerate(w31.train_batches(seed, hp)):
        loss = train_update(model, streams, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)
        train_tokens += sum(len(stream) - 1 for stream in streams)
    finite = [mx.all(mx.isfinite(tensor)) for _, tensor in tree_flatten(model.trainable_parameters())]
    if not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite trained parameters for seed {seed}')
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
                by_span[str(span)] = probe_cell(model, episodes)
    return dict(seed=seed, params=model.count(), train_tokens=train_tokens, loss=loss,
                train_sec=train_sec, seconds=time.monotonic() - start, cells=cells)


def build_model(seed, hp):
    return w31.build_arm_model(w31.arm_configs(hp)[w31.ARMS[-1]], seed, hp)


def seed_metric(row, ratio, cell, reader, metric):
    spans = row['cells'][str(ratio)][cell].values()
    if metric == 'acc_given_hit':
        hits = sum(span['bank']['hits'] for span in spans)
        return sum(span[reader]['hit_correct'] for span in spans) / hits if hits else None
    return statistics.mean(span[reader][metric] for span in spans)


def paired_results(rows):
    """Compare readers within seeds, with separate outcome-wise Holm families."""
    results = {}
    for metric in CONTRASTS:
        family = []
        for ratio in w31.RATIOS:
            for cell in w31.CELLS:
                bv, av = ([seed_metric(row, ratio, cell, reader, metric) for row in rows] for reader in READERS)
                if None in bv or None in av:
                    family.append(dict(cell=cell, ratio=ratio, n=len(rows) - bv.count(None),
                                       ci95_low=None, ci95_high=None, p_raw=None, p_holm=None))
                else:
                    family.append(dict(w31.paired_contrast(av, bv, *READERS[::-1], ratio), cell=cell))
        # Retain the full preregistered multiplicity when a conditional outcome
        # is undefined for a seed. Such outcomes cannot reject their nulls.
        ranked = [
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ]
        w31.holm_p_values(ranked)
        results[metric] = family
    return results


def frozen_identity(commit):
    root = w31.ROOT
    pointer = root / '.git'
    git_bin = 'git'
    if pointer.is_file() and pointer.read_text(encoding='utf-8').removeprefix('gitdir: ')[1:3] == ':/':
        git_bin = 'git.exe'

    def git(*args):
        return subprocess.check_output((git_bin, *args), cwd=root, text=True).strip()

    if commit != git('rev-parse', 'HEAD') or git('rev-parse', 'HEAD^') != BASE:
        raise ValueError('held-out execution requires HEAD to be the direct Wave 32 freeze on the requested base')
    additions = {f'A\t{name}' for name in FROZEN_FILES}
    if set(git('diff', '--no-renames', '--name-status', BASE, commit).splitlines()) != additions:
        raise ValueError('freeze must contain only the five registered additions')
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('checkout has uncommitted changes')
    return dict(commit=commit, lf_sha256={
        name: sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in FROZEN_FILES
    })


def acquire_lock(identity):
    with w31.exclusive_file(HELDOUT_LOCK) as handle:
        w31.write_json(handle, dict(
            freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(), started_unix=time.time(),
            host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
        ))


def run_benchmark(mode, workers, *, hp=HP, freeze=None, dev_name='dev'):
    if mode not in ('dev', 'held_out') or not 1 <= workers <= 4 or os.nice(0) < 10:
        raise ValueError('use dev or held_out with one to four workers and nice -n 10')
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('execution requires Host R WSL1 Ubuntu')
    if hp.updates < 1 or hp.per_cell < 4 or hp.per_cell % 4:
        raise ValueError('positive updates and a positive multiple of four probes per span are required')
    if mode == 'held_out':
        if hp != HP or not freeze:
            raise ValueError('held-out mode requires the frozen grid and commit')
        name, seeds = 'held_out', HELDOUT_SEEDS
    else:
        if freeze or not dev_name.startswith('dev') or not dev_name.replace('-', '').isalnum():
            raise ValueError('development output name must begin with dev and use alphanumerics or hyphens')
        name, seeds = dev_name, DEV_SEEDS
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    out = RUN_ROOT / f'{name}.json'
    journal = RUN_ROOT / f'{name}.rows.jsonl'
    if any(path.exists() or path.is_symlink() for path in (out, journal)):
        raise FileExistsError('output or journal already exists')
    identity = frozen_identity(freeze) if mode == 'held_out' else None
    params = build_model(DEV_SEEDS[0], hp).count()
    if mode == 'held_out':
        acquire_lock(identity)
    start = time.monotonic()
    rows = []
    with w31.exclusive_file(journal) as raw, concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
    ) as pool:
        futures = [pool.submit(run_job, seed, hp) for seed in seeds]
        for completed in concurrent.futures.as_completed(futures):
            row = completed.result()
            if row['params'] != params:
                raise ValueError('parameter counts differ from preflight')
            w31.write_row(raw, row)
            rows.append(row)
            summary = [seed_metric(row, 0.40, cell, reader, 'recall') for cell in ('K16', 'revised')
                       for reader in READERS]
            print(f"{row['seed']} {row['seconds']:.1f}s at 0.40, K16 then revised: {summary}", flush=True)
    rows.sort(key=lambda row: row['seed'])
    payload = dict(
        status='complete', mode=mode, seeds=seeds, readers=READERS, hp=asdict(hp), workers=workers,
        niceness=os.nice(0), params=dict.fromkeys(READERS, params), param_spread=0.0, freeze=identity,
        rows=rows, wall_sec=time.monotonic() - start, contrasts=paired_results(rows),
    )
    w31.publish_output(out, payload)
    return payload
