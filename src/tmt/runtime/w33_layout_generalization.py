"""Wave 33 paired layout generalization benchmark.

Regime A reuses the frozen adjacent generator. Regimes B and C are raw byte
streams with the queried binding a fixed span before the query. Training,
admission, and reading see only those bytes. Provenance is read after the
traces and predictive distributions are fixed.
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
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.w31_unsup_salience_sparse import sparse_selection
from tmt.model.w32b_retention_neural import NeuralReader, TransitionUtility
from tmt.model.w33_generalized_kv import CONTEXT, ContextReader, ContextSurprise
from tmt.runtime import w32b_retention_neural as w32b

w31 = w32b.w31
w32 = w32b.w32
BASE = 'b8aa62913d9533878f69c3dc4103d7a06b22dd34'
DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (33601, 33612, 33623, 33634, 33645, 33656, 33667, 33678)
RUN_ROOT = Path('/var/tmp/tmt-w33-d52-layout-gen')
CANONICAL_LOCK = '/var/tmp/tmt-w33-d52-layout-gen/held_out.lock'
HELDOUT_LOCK = Path(CANONICAL_LOCK)
FROZEN_FILES = (
    'src/tmt/model/w33_generalized_kv.py',
    'src/tmt/runtime/w33_layout_generalization.py',
    'scripts/w33_layout_generalization_run.py',
    'test/runtime/test_w33_layout_generalization.py',
    'docs/w33-d52-nonadjacent-layout-generalization-prereg.md',
)
ARMS = ('w32b_carried', 'w33_context_kv')
REGIMES = ('adjacent', 'nonadjacent_multibyte', 'nonadjacent_lexical_overlap')
METRICS = ('recall', 'unrestricted_recall', 'acc_given_hit', 'bank_hit')
PRIMARY_CELLS = ('K16', 'revised')
HP = w32.HP
BANK = w32b.BANK
READER_WIDTH = w32b.READER_WIDTH
REPRESENTATION_STRIDE = w32b.REPRESENTATION_STRIDE
DISTILL_STEPS = w32b.DISTILL_STEPS


@dataclass(frozen=True)
class Layout:
    prefix: bytes
    middle: bytes
    suffix: bytes


LAYOUTS = (
    Layout(b'def ', b'=', b';'),
    Layout(b'set ', b'->', b';'),
    Layout(b'def ', b' = ', b';'),
)
OVERLAP_SNIPPETS = (
    'def A = x;', 'set B -> y;', 'get C: z', 'x = A + B;', 'def n = 1;',
    'set q -> 2;', 'a=b; c=d;', 'def f(A): pass;', 'val = KEY;', 'use M = 3;',
)


def lock_is_canonical(text):
    if type(text) is not str or text != CANONICAL_LOCK:
        return False
    path = Path(text)
    return path.is_absolute() and path.resolve() == HELDOUT_LOCK.resolve()


def _emit(text, marks, data, provenance=None):
    text.extend(data)
    marks.extend([False] * len(data) if provenance is None else provenance)


def _distractor(rng, length, ratio, snippets):
    pieces, marks = [], []
    while len(marks) < length:
        use_code = rng.random() < ratio
        source = snippets if use_code else w31.FILLER_WORDS
        piece = rng.choice(source)
        if pieces:
            piece = ' ' + piece
        piece = piece[:length - len(marks)]
        pieces.append(piece)
        marks.extend([use_code] * len(piece))
    return ''.join(pieces).encode('ascii'), marks


def _binding(rng, key, value):
    layout = rng.choice(LAYOUTS)
    body = layout.prefix + key.encode('ascii') + layout.middle + value.encode('ascii') + layout.suffix
    offset = len(layout.prefix) + 1 + len(layout.middle)
    if body[offset:offset + 1] != value.encode('ascii'):
        raise RuntimeError('binding offset does not land on the value byte')
    return body, offset


def episode_nonadjacent(rng, noise, span, cell, ratio, *, answer=None, regime):
    """Place the queried value exactly ``span`` bytes before the query byte."""
    if regime not in REGIMES[1:]:
        raise ValueError('nonadjacent episode requires a broken-layout regime')
    snippets = OVERLAP_SNIPPETS if regime == REGIMES[2] else w31.w30.CODE_SNIPPETS
    k = {'K4': 4, 'K16': 16}.get(cell, 8)
    keys = rng.sample(w31.w30.SYMBOLS, k)
    revised = rng.sample(keys, 4) if cell in ('revised', 'unrevised') else []
    query_pool = revised if cell == 'revised' else [key for key in keys if key not in revised]
    query = rng.choice(query_pool)
    original = {key: rng.choice(w31.ANSWER_CHARS) for key in keys}
    latest = {**original, **{
        key: rng.choice([value for value in w31.ANSWER_CHARS if value != original[key]]) for key in revised
    }}
    if answer is not None:
        latest[query] = answer
        if query not in revised:
            original[query] = answer
        elif original[query] == answer:
            original[query] = rng.choice([value for value in w31.ANSWER_CHARS if value != answer])
    gap = rng.randint(8, min(16, span - 19)) if revised else 0

    text, marks, definitions = bytearray(), [], []

    def define(key, value):
        body, offset = _binding(rng, key, value)
        pos = len(text) + offset
        definitions.append(pos)
        _emit(text, marks, body)
        return pos

    others = [key for key in keys if key != query]
    rng.shuffle(others)
    for key in others:
        define(key, original[key])
    old = define(query, original[query]) if cell == 'revised' else -1
    if revised:
        _emit(text, marks, *_distractor(noise, gap, ratio, snippets))
        for key in revised:
            if key != query:
                define(key, latest[key])
    value = define(query, latest[query])
    marker = f'get {query}:'.encode('ascii')
    pad = value + span - (len(marker) - 1) - len(text)
    if pad < 0:
        raise RuntimeError('definition block is longer than the requested span')
    _emit(text, marks, *_distractor(noise, pad, ratio, snippets))
    _emit(text, marks, marker)
    queries = [len(text) - 1]
    if queries[0] - value != span:
        raise RuntimeError('query lag drifted from the requested span')
    answers = [w31.ANSWER_CHARS.index(latest[query])]
    _emit(text, marks, latest[query].encode('ascii'))
    obsolete = w31.ANSWER_CHARS.index(original[query]) if old >= 0 else -1
    return w31.Episode(bytes(text), tuple(marks), tuple(definitions), tuple(queries), tuple(answers), value, old, obsolete)


def make_episode(rng, noise, span, cell, ratio, answer, regime):
    if regime == REGIMES[0]:
        return w31.episode(rng, noise, span, cell, ratio, answer=answer)
    return episode_nonadjacent(rng, noise, span, cell, ratio, answer=answer, regime=regime)


def _rarity(writer, vocab):
    values = [0.0] * vocab
    values[:len(writer.rarity)] = writer.rarity
    return mx.array(values)


def _count_params(module):
    return sum(param.size for _, param in tree_flatten(module.parameters()))


def bank_trace(arm, writer, reader, bank, streams, tokens, rarity=None):
    scores = writer.offers(streams, tokens.shape[1])
    if arm == ARMS[0]:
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
    context_bank = w32b.Bank(
        window=bank.window, slots=bank.slots, cutoff=context_writer.cutoff,
        threshold=bank.threshold, margin=bank.margin,
    )
    base = w32.build_model(seed, hp)
    vocab = base.encoder.embed.weight.shape[0]
    mx.random.seed(seed + 10000)
    carried = NeuralReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 20000)
    context = ContextReader(vocab, READER_WIDTH)
    rarity = _rarity(context_writer, vocab)

    carried_representation = _fit_reader(
        carried,
        lambda tokens: nn.value_and_grad(carried, lambda ids: carried.representation_loss(ids))(tokens),
        batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
    )
    context_representation = _fit_reader(
        context,
        lambda tokens: nn.value_and_grad(context, lambda ids: context.representation_loss(ids, rarity))(tokens),
        batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
    )
    carried.key.freeze()
    context.key.freeze()

    def distill(module, arm, writer, used_bank, objective):
        step = nn.value_and_grad(module, objective)
        optimizer = optim.Adam(learning_rate=0.01)
        loss = mx.array(0.0)
        for raw in batches[-DISTILL_STEPS:]:
            tokens = w31.pad_tokens(raw)
            inputs = tokens[:, :-1]
            positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
            trace = bank_trace(arm, writer, module, used_bank, raw, inputs, rarity)
            mx.eval(trace)
            loss, grad = step(tokens, positions, trace['index'], trace['valid'])
            optimizer.update(module, grad)
            mx.eval(module.parameters(), optimizer.state, loss)
        return float(loss.item())

    carried_distill = distill(
        carried, ARMS[0], carried_writer, bank,
        lambda *args: carried.distillation_loss(*args),
    )
    context_distill = distill(
        context, ARMS[1], context_writer, context_bank,
        lambda *args: context.distillation_loss(*args, rarity),
    )
    for step, raw in enumerate(batches):
        base_loss = w32.train_update(base, raw, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)
    losses = dict(
        w32=base_loss, carried_representation=carried_representation, carried_distillation=carried_distill,
        context_representation=context_representation, context_distillation=context_distill,
    )
    finite = [
        mx.all(mx.isfinite(param))
        for module in (base, carried, context)
        for _, param in tree_flatten(module.parameters())
    ]
    if not all(math.isfinite(value) for value in losses.values()) or not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite training result for seed {seed}')
    readers = {ARMS[0]: carried, ARMS[1]: context}
    writers = {ARMS[0]: carried_writer, ARMS[1]: context_writer}
    banks = {ARMS[0]: bank, ARMS[1]: context_bank}
    params = dict(base=base.count(), additional=_count_params(context), carried_reader=_count_params(carried))
    return base, readers, writers, banks, rarity, losses, params


def predict(base, readers, writers, banks, rarity, prefixes):
    if not prefixes or any(type(prefix) is not bytes or not prefix or 0 in prefix for prefix in prefixes):
        raise TypeError('prediction requires raw non-NUL byte streams')
    tokens = w31.pad_tokens(prefixes)
    query = mx.array([len(prefix) - 1 for prefix in prefixes])
    positions = query[:, None]
    baseline, _info = w31.forward(base, tokens, positions)
    traces, outputs = {}, {}
    rows = mx.arange(tokens.shape[0])[:, None]
    for arm in ARMS:
        trace = bank_trace(arm, writers[arm], readers[arm], banks[arm], prefixes, tokens, rarity)
        slot = trace['index'][rows, positions]
        live = trace['valid'][rows, positions]
        if arm == ARMS[0]:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live)
        else:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live, rarity)
        traces[arm] = trace
    return outputs, traces, query


def score_arm(logits, trace, query, episodes, window):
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
        hits=hits, misses=misses, n=len(episodes), bank_hit=hits / len(episodes),
        code_offers=int(code_offers.sum().item()), code_writes=int((writes & code_offers).sum().item()),
        code_displaced_defs=int((lost & code_offers[..., None]).sum().item()),
        definition_offers=int(definition_offers.sum().item()),
        definition_writes=int((writes & definition_offers).sum().item()),
    )
    if episodes[0].obsolete >= 0:
        old = mx.array([ep.old_value for ep in episodes])
        bank['old_hit'] = float(mx.mean(mx.any(filled & (slots == old[:, None]), axis=-1)).item())
    answers = mx.array([ep.answers[0] for ep in episodes])
    values = mx.array(w31.ANSWER_TOKENS)
    pred = mx.argmax(logits[:, values], axis=-1)
    correct = pred == answers
    hit_correct = int((correct & hit).sum().item())
    miss_correct = int((correct & ~hit).sum().item())
    result = dict(
        n=len(episodes), correct=int(correct.sum().item()), hit_correct=hit_correct, miss_correct=miss_correct,
        recall=(hit_correct + miss_correct) / len(episodes),
        unrestricted_recall=float(mx.mean(mx.argmax(logits, axis=-1) == values[answers]).item()),
        acc_given_hit=hit_correct / hits if hits else None,
        acc_given_miss=miss_correct / misses if misses else None,
    )
    if episodes[0].obsolete >= 0:
        result['obsolete'] = float(mx.mean(pred == mx.array([ep.obsolete for ep in episodes])).item())
    return {'bank': bank, 'reader': result}


def probe_cell(base, readers, writers, banks, rarity, episodes):
    outputs, traces, query = predict(base, readers, writers, banks, rarity, [ep.text[:-1] for ep in episodes])
    return {
        arm: score_arm(outputs[arm][:, 0], traces[arm], query, episodes, banks[arm].window)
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
    base, readers, writers, banks, rarity, losses, params = train(seed, hp, bank)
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
                    by_span[str(span)] = probe_cell(base, readers, writers, banks, rarity, episodes)
    return dict(
        seed=seed, losses=losses, cells=cells, train_sec=train_sec, seconds=time.monotonic() - start,
        params=params, cutoff=writers[ARMS[1]].cutoff,
        carried_contexts=len(writers[ARMS[0]].scores),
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


def _comparison(rows, metric, regime, ratio, cell):
    values = [[seed_metric(row, regime, ratio, cell, arm, metric) for row in rows] for arm in ARMS]
    usable = sum(left is not None and right is not None for left, right in zip(*values))
    if usable == len(rows):
        return dict(
            w31.paired_contrast(values[1], values[0], ARMS[1], ARMS[0], ratio),
            regime=regime, cell=cell, metric=metric,
        )
    return dict(
        arm_a=ARMS[1], arm_b=ARMS[0], ratio=ratio, regime=regime, cell=cell, metric=metric, n=usable,
        mean_diff=None, ci95_low=None, ci95_high=None, p_raw=None, p_holm=None,
    )


def paired_results(rows):
    results = {}
    for metric in METRICS:
        family = [
            _comparison(rows, metric, regime, ratio, cell)
            for regime in REGIMES for ratio in w31.RATIOS for cell in w31.CELLS
        ]
        results[metric] = family
    results['code_write_rate'] = [
        _comparison(rows, 'code_write_rate', regime, ratio, 'pooled')
        for regime in REGIMES for ratio in w31.RATIOS[1:]
    ]
    for family in results.values():
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
    return results


def pooled_disclosure(rows):
    """Seed-mean rates are the Holm statistics. Pooled ratios can disagree and are reported beside them."""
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
                        seed_mean_acc_given_hit=seed_metric(rows[0], regime, ratio, cell, arm, 'acc_given_hit')
                        if len(rows) == 1 else statistics.mean(
                            value for value in (
                                seed_metric(row, regime, ratio, cell, arm, 'acc_given_hit') for row in rows
                            ) if value is not None
                        ) if any(seed_metric(row, regime, ratio, cell, arm, 'acc_given_hit') is not None for row in rows)
                        else None,
                        pooled_acc_given_hit=hit_correct / hits if hits else None,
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

    def contrast(metric, regime, cell, ratio=0.40):
        return next(
            item for item in contrasts[metric]
            if item['regime'] == regime and item['cell'] == cell and item['ratio'] == ratio
        )

    adjacent = dict(
        carried_k16_retention=pooled(REGIMES[0], 0.40, 'K16', ARMS[0], 'pooled_bank_hit'),
        carried_k16_code_rate=pooled(REGIMES[0], 0.40, 'pooled', ARMS[0], 'pooled_rate'),
    )
    adjacent['retention_target_met'] = adjacent['carried_k16_retention'] >= 0.80
    adjacent['code_target_met'] = (
        adjacent['carried_k16_code_rate'] is not None and adjacent['carried_k16_code_rate'] <= 0.01
    )
    generalization = []
    for regime in REGIMES[1:]:
        for cell in PRIMARY_CELLS:
            for metric in ('bank_hit', 'recall', 'acc_given_hit'):
                item = contrast(metric, regime, cell)
                generalization.append(dict(
                    regime=regime, cell=cell, metric=metric,
                    mean_diff=item['mean_diff'], p_holm=item['p_holm'],
                    improved=bool(item['mean_diff'] is not None and item['mean_diff'] > 0 and item['p_holm'] is not None and item['p_holm'] < 0.05),
                ))
    return dict(adjacent_carried=adjacent, context_minus_carried=generalization)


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
    # The lock records the single held-out attempt, including a failed attempt.
    # Journal publication can be retried independently without removing it.
    with w31.exclusive_file(HELDOUT_LOCK) as handle:
        w31.write_json(handle, dict(
            lock=CANONICAL_LOCK, freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(),
            started_unix=time.time(), host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
        ))


def _reload_journal(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def _summarize_rows(rows):
    if any(row['params'] != rows[0]['params'] for row in rows):
        raise ValueError('parameter counts differ between seeds')
    contrasts = paired_results(rows)
    disclosure = pooled_disclosure(rows)
    return dict(
        status='complete', seeds=[row['seed'] for row in rows], arms=ARMS, regimes=REGIMES, metrics=METRICS,
        rows=rows, contrasts=contrasts, disclosure=disclosure, decisions=decision_summary(contrasts, disclosure),
        statistic='Holm uses paired within-seed rates. disclosure.pooled_* is the count ratio and is not the test statistic.',
    )


def journal_payload(journal):
    """Rebuild the statistical report for a complete journal without running any seed."""
    completion_order = _reload_journal(journal)
    rows = sorted(completion_order, key=lambda row: row['seed'])
    seeds = tuple(row['seed'] for row in rows)
    if seeds == HELDOUT_SEEDS:
        mode = 'held_out'
    elif seeds == DEV_SEEDS:
        mode = 'dev'
    else:
        raise ValueError('journal must contain exactly one row per seed of a registered grid')
    return dict(
        _summarize_rows(rows), mode=mode, journal_completion_order=[row['seed'] for row in completion_order],
    )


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
        raise ValueError('carried admission cutoff must be in (0, 1]')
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
            retained = seed_metric(row, REGIMES[1], 0.40, 'K16', ARMS[1], 'bank_hit')
            carried = seed_metric(row, REGIMES[1], 0.40, 'K16', ARMS[0], 'bank_hit')
            print(f"{row['seed']} {row['seconds']:.1f}s | B K16 retention carried {carried:.3f}"
                  f" context {retained:.3f}", flush=True)
    rows.sort(key=lambda row: row['seed'])
    disk = sorted(_reload_journal(journal), key=lambda row: row['seed'])
    if [row['seed'] for row in disk] != [row['seed'] for row in rows]:
        raise ValueError('journal seed identities disagree with the completed seeds')
    if [row['seed'] for row in rows] != list(seeds):
        raise ValueError('completed seed identities differ from the registered grid')
    payload = _summarize_rows(disk)
    if payload['contrasts'] != paired_results(rows):
        raise ValueError('journal recomputation disagrees with the in-memory contrasts')
    payload.update(
        mode=mode,
        hp=asdict(hp), carried_bank=asdict(bank), workers=workers, niceness=os.nice(0), freeze=identity,
        wall_sec=time.monotonic() - start,
    )
    w31.publish_output(out, payload)
    return payload
