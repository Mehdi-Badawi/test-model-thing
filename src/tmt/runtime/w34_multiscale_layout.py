"""Wave 34 paired multi-scale layout benchmark.

Three arms share one base and the same episodes. The carried arm and the
context arm are the frozen Wave 32b and Wave 33 readers. The multi-scale arm
adds no writer parameters. Provenance is read only after traces and predictive
distributions are fixed.
"""

import concurrent.futures
import json
import math
import multiprocessing
import os
import random
import statistics
import subprocess
import time
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.w31_unsup_salience_sparse import sparse_selection
from tmt.model.w32b_retention_neural import NeuralReader, TransitionUtility
from tmt.model.w33_generalized_kv import ContextReader, ContextSurprise
from tmt.model.w34_multiscale_kv import BranchProfile, MultiScaleReader
from tmt.runtime import w33_layout_generalization as w33

w31 = w33.w31
w32 = w33.w32
BASE = '71e932be2ccb17add58fd5bf98f84c01c4d2fcef'
DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (41501, 41512, 41523, 41534, 41545, 41556, 41567, 41578)
RUN_ROOT = Path('/var/tmp/tmt-w34-d52-multiscale-kv')
CANONICAL_LOCK = '/var/tmp/tmt-w34-d52-multiscale-kv/held_out.lock'
HELDOUT_LOCK = Path(CANONICAL_LOCK)
FROZEN_FILES = (
    'src/tmt/model/w34_multiscale_kv.py',
    'src/tmt/runtime/w34_multiscale_layout.py',
    'scripts/w34_multiscale_layout_run.py',
    'test/runtime/test_w34_multiscale_layout.py',
    'docs/w34-d52-multiscale-conditional-kv-prereg.md',
)
ARMS = ('w32b_carried', 'w33_context_kv', 'w34_multiscale_kv')
CARRIED, CONTEXT, MULTI = ARMS
BASELINES = (CARRIED, CONTEXT)
REGIMES = w33.REGIMES
METRICS = ('recall', 'unrestricted_recall', 'acc_given_hit', 'bank_hit')
PRIMARY_CELLS = ('K16', 'revised')
HP = w32.HP
BANK = w33.BANK
TIED_CUTOFF = 0.5
READER_WIDTH = w33.READER_WIDTH
REPRESENTATION_STRIDE = w33.REPRESENTATION_STRIDE
DISTILL_STEPS = w33.DISTILL_STEPS
make_episode = w33.make_episode


def lock_is_canonical(text):
    if type(text) is not str or text != CANONICAL_LOCK:
        return False
    path = Path(text)
    try:
        # A cyclic link raises OSError (ELOOP) or RuntimeError. A missing lock does not.
        if path.is_symlink() or path.exists():
            os.stat(path)
        resolved = path.resolve()
        expected = HELDOUT_LOCK.resolve()
    except (RuntimeError, OSError):
        return False
    return path.is_absolute() and resolved == expected


def _rarity(writer, vocab):
    values = [0.0] * vocab
    values[:len(writer.rarity)] = writer.rarity
    return mx.array(values)


def _count_params(module):
    return sum(param.size for _, param in tree_flatten(module.parameters()))


def bank_trace(arm, writer, reader, bank, streams, tokens, rarity=None):
    scores = writer.offers(streams, tokens.shape[1])
    if arm == CARRIED:
        previous = mx.concatenate([mx.zeros_like(tokens[:, :1]), tokens[:, :-1]], axis=1)
        addresses = mx.stop_gradient(reader.keys()[previous])
    else:
        addresses = mx.stop_gradient(reader.addresses(tokens, rarity))
    index, valid = sparse_selection(scores, addresses, bank)
    return dict(score=scores, index=index, valid=valid)


def _fit_reader(reader, loss_of, batches, learning_rate, steps):
    optimizer = optim.Adam(learning_rate=learning_rate)
    loss = mx.array(0.0)
    for streams in steps(batches):
        tokens = w31.pad_tokens(streams)
        loss, grad = loss_of(tokens)
        optimizer.update(reader, grad)
        mx.eval(reader.parameters(), optimizer.state, loss)
    return float(loss.item())


def train(seed, hp, bank):
    batches = list(w31.train_batches(seed, hp))
    streams = [stream for batch in batches for stream in batch]
    carried_writer = TransitionUtility(streams)
    context_writer = ContextSurprise(streams)
    context_writer.fit_cutoff(streams, bank.window, hp.target_rate)
    multi_writer = BranchProfile(streams)
    context_bank = replace(
        bank, cutoff=context_writer.cutoff,
    )
    multi_bank = replace(bank, cutoff=TIED_CUTOFF)
    base = w32.build_model(seed, hp)
    vocab = base.encoder.embed.weight.shape[0]
    mx.random.seed(seed + 10000)
    carried = NeuralReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 20000)
    context = ContextReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 30000)
    multi = MultiScaleReader(vocab, READER_WIDTH)
    context_rarity = _rarity(context_writer, vocab)
    multi_rarity = _rarity(multi_writer, vocab)
    readers = {CARRIED: carried, CONTEXT: context, MULTI: multi}
    rarities = {CONTEXT: context_rarity, MULTI: multi_rarity}

    losses = {
        'carried_representation': _fit_reader(
            carried,
            lambda tokens: nn.value_and_grad(carried, lambda ids: carried.representation_loss(ids))(tokens),
            batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
        ),
        'context_representation': _fit_reader(
            context,
            lambda tokens: nn.value_and_grad(context, lambda ids: context.representation_loss(ids, context_rarity))(tokens),
            batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
        ),
        'multi_representation': _fit_reader(
            multi,
            lambda tokens: nn.value_and_grad(multi, lambda ids: multi.representation_loss(ids, multi_rarity))(tokens),
            batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
        ),
    }
    carried.key.freeze()
    context.key.freeze()
    multi.key.freeze()

    def distill(module, arm, writer, used_bank, objective):
        step = nn.value_and_grad(module, objective)
        optimizer = optim.Adam(learning_rate=0.01)
        loss = mx.array(0.0)
        for raw in batches[-DISTILL_STEPS:]:
            tokens = w31.pad_tokens(raw)
            inputs = tokens[:, :-1]
            positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
            trace = bank_trace(arm, writer, module, used_bank, raw, inputs, rarities.get(arm))
            mx.eval(trace)
            loss, grad = step(tokens, positions, trace['index'], trace['valid'])
            optimizer.update(module, grad)
            mx.eval(module.parameters(), optimizer.state, loss)
        return float(loss.item())

    losses['carried_distillation'] = distill(
        carried, CARRIED, carried_writer, bank, lambda *args: carried.distillation_loss(*args),
    )
    losses['context_distillation'] = distill(
        context, CONTEXT, context_writer, context_bank,
        lambda *args: context.distillation_loss(*args, context_rarity),
    )
    losses['multi_distillation'] = distill(
        multi, MULTI, multi_writer, multi_bank,
        lambda *args: multi.distillation_loss(*args, multi_rarity),
    )
    for step, raw in enumerate(batches):
        base_loss = w32.train_update(base, raw, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)
    losses['w32'] = base_loss
    additional = _count_params(multi)
    carried_count = _count_params(carried)
    context_count = _count_params(context)
    if not additional == carried_count == context_count:
        raise RuntimeError('multi-scale reader is not parameter-matched to the baselines')
    finite = [
        mx.all(mx.isfinite(param))
        for module in (base, carried, context, multi)
        for _, param in tree_flatten(module.parameters())
    ]
    if not all(math.isfinite(value) for value in losses.values()) or not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite training result for seed {seed}')
    writers = {CARRIED: carried_writer, CONTEXT: context_writer, MULTI: multi_writer}
    banks = {CARRIED: bank, CONTEXT: context_bank, MULTI: multi_bank}
    params = dict(base=base.count(), additional=additional, carried_reader=carried_count, context_reader=context_count)
    return base, readers, writers, banks, rarities, losses, params


def predict(base, readers, writers, banks, rarities, prefixes):
    if not prefixes or any(type(prefix) is not bytes or not prefix or 0 in prefix for prefix in prefixes):
        raise TypeError('prediction requires raw non-NUL byte streams')
    tokens = w31.pad_tokens(prefixes)
    query = mx.array([len(prefix) - 1 for prefix in prefixes])
    positions = query[:, None]
    baseline, _info = w31.forward(base, tokens, positions)
    traces, outputs = {}, {}
    rows = mx.arange(tokens.shape[0])[:, None]
    for arm in ARMS:
        rarity = rarities.get(arm)
        trace = bank_trace(arm, writers[arm], readers[arm], banks[arm], prefixes, tokens, rarity)
        slot = trace['index'][rows, positions]
        live = trace['valid'][rows, positions]
        if arm == CARRIED:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live)
        else:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live, rarity)
        traces[arm] = trace
    return outputs, traces, query


def probe_cell(base, readers, writers, banks, rarities, episodes):
    outputs, traces, query = predict(base, readers, writers, banks, rarities, [ep.text[:-1] for ep in episodes])
    return {
        arm: w33.score_arm(outputs[arm][:, 0], traces[arm], query, episodes, banks[arm].window)
        for arm in ARMS
    }


def run_job(seed, hp, bank, freeze=None):
    if seed not in DEV_SEEDS:
        if seed not in HELDOUT_SEEDS or freeze is None:
            raise ValueError('seed is outside the active development or held-out grid')
        lock = json.loads(HELDOUT_LOCK.read_bytes())
        if lock['pid'] != os.getppid() or lock['freeze'] != freeze or tuple(lock['seeds']) != HELDOUT_SEEDS:
            raise ValueError('held-out worker requires the owning runner and its canonical lock')
        if lock['lock'] != CANONICAL_LOCK:
            raise ValueError('held-out worker requires the canonical lock path')
    start = time.monotonic()
    base, readers, writers, banks, rarities, losses, params = train(seed, hp, bank)
    train_sec = time.monotonic() - start
    cells = {}
    for regime in REGIMES:
        cells[regime] = by_ratio = {}
        for ratio in w31.RATIOS:
            by_ratio[str(ratio)] = by_cell = {}
            for cell_id, cell in enumerate(w31.CELLS):
                by_cell[cell] = by_span = {}
                for span in w31.SPANS:
                    rng_seed = seed * 100003 + 1000 * cell_id + span + 17 * REGIMES.index(regime)
                    rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
                    episodes = [
                        make_episode(rng, noise, span, cell, ratio, w31.ANSWER_CHARS[i % 4], regime)
                        for i in range(hp.per_cell)
                    ]
                    by_span[str(span)] = probe_cell(base, readers, writers, banks, rarities, episodes)
    return dict(
        seed=seed, losses=losses, cells=cells, train_sec=train_sec, seconds=time.monotonic() - start,
        params=params,
        cutoff=dict(
            context=writers[CONTEXT].cutoff, multi=writers[MULTI].cutoff, multi_bank=TIED_CUTOFF,
            multi_gap=writers[MULTI].gap, multi_admitted_types=writers[MULTI].admitted_types,
        ),
        carried_contexts=len(writers[CARRIED].scores),
    )


def _spans(row, regime, ratio, cell):
    return row['cells'][regime][str(ratio)][cell].values()


def seed_metric(row, regime, ratio, cell, arm, metric):
    if metric == 'code_write_rate':
        banks = [span[arm]['bank'] for cell_name in w31.CELLS for span in _spans(row, regime, ratio, cell_name)]
        offers = sum(item['code_offers'] for item in banks)
        return sum(item['code_writes'] for item in banks) / offers if offers else None
    spans = _spans(row, regime, ratio, cell)
    if metric == 'bank_hit':
        return statistics.mean(span[arm]['bank'][metric] for span in spans)
    if metric == 'acc_given_hit':
        hits = sum(span[arm]['bank']['hits'] for span in spans)
        return sum(span[arm]['reader']['hit_correct'] for span in spans) / hits if hits else None
    return statistics.mean(span[arm]['reader'][metric] for span in spans)


def _comparison(rows, metric, regime, ratio, cell, baseline):
    values = [[seed_metric(row, regime, ratio, cell, arm, metric) for row in rows] for arm in (MULTI, baseline)]
    usable = sum(left is not None and right is not None for left, right in zip(*values))
    if usable == len(rows):
        return dict(
            w31.paired_contrast(values[0], values[1], MULTI, baseline, ratio),
            regime=regime, cell=cell, metric=metric,
        )
    return dict(
        arm_a=MULTI, arm_b=baseline, ratio=ratio, regime=regime, cell=cell, metric=metric, n=usable,
        mean_diff=None, ci95_low=None, ci95_high=None, p_raw=None, p_holm=None,
    )


def paired_results(rows):
    results = {}
    for metric in METRICS:
        family = [
            _comparison(rows, metric, regime, ratio, cell, baseline)
            for regime in REGIMES for ratio in w31.RATIOS for cell in w31.CELLS for baseline in BASELINES
        ]
        results[metric] = family
    results['code_write_rate'] = [
        _comparison(rows, 'code_write_rate', regime, ratio, 'pooled', baseline)
        for regime in REGIMES for ratio in w31.RATIOS[1:] for baseline in BASELINES
    ]
    for family in results.values():
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
    return results


def pooled_disclosure(rows):
    """Seed-mean rates are the Holm statistics. Pooled ratios are reported beside them."""
    disclosed = []
    for regime in REGIMES:
        for ratio in w31.RATIOS:
            for cell in w31.CELLS:
                for arm in ARMS:
                    spans = [span[arm] for row in rows for span in _spans(row, regime, ratio, cell)]
                    probes = sum(span['reader']['n'] for span in spans)
                    hits = sum(span['bank']['hits'] for span in spans)
                    correct = sum(span['reader']['correct'] for span in spans)
                    hit_correct = sum(span['reader']['hit_correct'] for span in spans)
                    given = [
                        seed_metric(row, regime, ratio, cell, arm, 'acc_given_hit') for row in rows
                    ]
                    disclosed.append(dict(
                        regime=regime, ratio=ratio, cell=cell, arm=arm, probes=probes, hits=hits,
                        seed_mean_recall=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'recall') for row in rows
                        ),
                        pooled_recall=correct / probes if probes else None,
                        seed_mean_bank_hit=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'bank_hit') for row in rows
                        ),
                        pooled_bank_hit=hits / probes if probes else None,
                        seed_mean_acc_given_hit=statistics.mean(value for value in given if value is not None)
                        if any(value is not None for value in given) else None,
                        pooled_acc_given_hit=hit_correct / hits if hits else None,
                        unrestricted_recall=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'unrestricted_recall') for row in rows
                        ),
                    ))
            for arm in ARMS:
                offers = writes = 0
                rates = []
                for row in rows:
                    rate = seed_metric(row, regime, ratio, 'pooled', arm, 'code_write_rate')
                    banks = [
                        span[arm]['bank'] for cell in w31.CELLS for span in _spans(row, regime, ratio, cell)
                    ]
                    offers += sum(item['code_offers'] for item in banks)
                    writes += sum(item['code_writes'] for item in banks)
                    if rate is not None:
                        rates.append(rate)
                disclosed.append(dict(
                    regime=regime, ratio=ratio, cell='pooled', arm=arm, metric='code_write_rate',
                    offers=offers, writes=writes,
                    seed_mean_rate=statistics.mean(rates) if rates else None,
                    pooled_rate=writes / offers if offers else None,
                ))
    return disclosed


def decision_summary(contrasts, disclosure):
    def pooled(regime, ratio, cell, arm, name):
        return next(
            item[name] for item in disclosure
            if item['regime'] == regime and item['ratio'] == ratio and item['cell'] == cell and item['arm'] == arm
            and name in item
        )

    def contrast(metric, regime, cell, baseline, ratio=0.40):
        return next(
            item for item in contrasts[metric]
            if item['regime'] == regime and item['cell'] == cell and item['arm_b'] == baseline and item['ratio'] == ratio
        )

    adjacent = dict(
        carried_k16_retention=pooled(REGIMES[0], 0.40, 'K16', CARRIED, 'pooled_bank_hit'),
        carried_code_rate=pooled(REGIMES[0], 0.40, 'pooled', CARRIED, 'pooled_rate'),
    )
    adjacent['retention_target_met'] = adjacent['carried_k16_retention'] >= 0.80
    adjacent['code_target_met'] = (
        adjacent['carried_code_rate'] is not None and adjacent['carried_code_rate'] <= 0.01
    )
    multi_targets = []
    for regime in REGIMES:
        retention = pooled(regime, 0.40, 'K16', MULTI, 'pooled_bank_hit')
        code = pooled(regime, 0.40, 'pooled', MULTI, 'pooled_rate')
        multi_targets.append(dict(
            regime=regime, k16_retention=retention, code_rate=code,
            retention_target_met=retention >= 0.80,
            code_target_met=code is not None and code <= 0.01,
        ))
    comparisons = []
    for baseline in BASELINES:
        for regime in REGIMES:
            for cell in PRIMARY_CELLS:
                for metric in ('bank_hit', 'recall', 'acc_given_hit'):
                    item = contrast(metric, regime, cell, baseline)
                    comparisons.append(dict(
                        baseline=baseline, regime=regime, cell=cell, metric=metric,
                        mean_diff=item['mean_diff'], ci95_low=item['ci95_low'], ci95_high=item['ci95_high'],
                        p_raw=item['p_raw'], p_holm=item['p_holm'],
                        improved=bool(
                            item['mean_diff'] is not None and item['mean_diff'] > 0
                            and item['p_holm'] is not None and item['p_holm'] < 0.05
                        ),
                    ))
    return dict(adjacent_carried=adjacent, multi_targets=multi_targets, multi_minus_baseline=comparisons)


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
            lock=CANONICAL_LOCK, freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(),
            started_unix=time.time(), host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
        ))


def load_journal(path):
    """Reload a worker journal and order it by seed, not by completion."""
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    rows.sort(key=lambda row: row['seed'])
    return rows


def rows_match_journal(memory, disk):
    memory = sorted(memory, key=lambda row: row['seed'])
    disk = sorted(disk, key=lambda row: row['seed'])
    if [row['seed'] for row in disk] != [row['seed'] for row in memory]:
        raise ValueError('journal rows disagree with the completed seed order')
    return memory, disk


def _require_held_out_grid(hp, bank, freeze, dev_name):
    if not lock_is_canonical(CANONICAL_LOCK):
        raise SystemExit(2)
    if hp.updates != 800 or hp.per_cell != 64 or hp.batch_mult != 6 or bank != BANK:
        raise ValueError('held-out mode requires the full training and probe grid')
    if hp != HP or not freeze or dev_name != 'dev':
        raise ValueError('held-out mode requires the frozen grid and commit')
    if HELDOUT_SEEDS != (41501, 41512, 41523, 41534, 41545, 41556, 41567, 41578):
        raise ValueError('held-out mode requires the full eight-seed grid')


def run_benchmark(mode, workers, *, hp=HP, bank=BANK, freeze=None, dev_name='dev'):
    if mode not in ('dev', 'held_out') or not 1 <= workers <= 4:
        raise ValueError('use dev or held_out with one to four workers')
    if mode == 'held_out':
        _require_held_out_grid(hp, bank, freeze, dev_name)
    if os.nice(0) < 10:
        raise ValueError('use dev or held_out with one to four workers and nice -n 10')
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('execution requires Host R WSL1 Ubuntu')
    if hp.updates < 1 or hp.per_cell < 4 or hp.per_cell % 4:
        raise ValueError('positive updates and a positive multiple of four probes per span are required')
    if not 0 < bank.cutoff <= 1:
        raise ValueError('carried admission cutoff must be in (0, 1]')
    if mode == 'held_out':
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
            retained = seed_metric(row, REGIMES[1], 0.40, 'K16', MULTI, 'bank_hit')
            carried = seed_metric(row, REGIMES[0], 0.40, 'K16', MULTI, 'bank_hit')
            print(
                f"{row['seed']} {row['seconds']:.1f}s | multi K16 retention adjacent {carried:.3f}"
                f" multi-byte {retained:.3f}",
                flush=True,
            )
    rows, disk = rows_match_journal(rows, load_journal(journal))
    if [row['seed'] for row in rows] != list(seeds) or any(row['params'] != rows[0]['params'] for row in rows):
        raise ValueError('seed identities or parameter counts differ')
    contrasts = paired_results(disk)
    if contrasts != paired_results(rows):
        raise ValueError('journal recomputation disagrees with the in-memory contrasts')
    disclosure = pooled_disclosure(disk)
    payload = dict(
        status='complete', mode=mode, seeds=list(seeds), arms=ARMS, regimes=REGIMES, metrics=METRICS,
        hp=asdict(hp), carried_bank=asdict(bank), tied_cutoff=TIED_CUTOFF, workers=workers,
        niceness=os.nice(0), freeze=identity, rows=disk, wall_sec=time.monotonic() - start,
        contrasts=contrasts, disclosure=disclosure, decisions=decision_summary(contrasts, disclosure),
        statistic=(
            'Holm uses paired within-seed rates of w34_multiscale_kv minus each baseline. '
            'An unavailable conditional contrast stays in the family through a placeholder '
            'p_raw of 1.0 and therefore ranks last. disclosure.pooled_* is the count ratio '
            'and is not the test statistic.'
        ),
    )
    w31.publish_output(out, payload)
    return payload
