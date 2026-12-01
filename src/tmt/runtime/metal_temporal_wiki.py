"""Synthetic Mini-TemporalWiki BPE continual-learning experiment on Metal.

T1 is the prior stream and T2 the arriving revision stream.  This is a toy
synthetic probe, not a Wikipedia dataset or an estimate of real-world accuracy.
"""
from __future__ import annotations

import argparse
from itertools import cycle
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_matrix as matrix, scaled_archs as scaled
from tmt.runtime import temporal_wiki_data as data
from tmt.runtime.consolidation import ConsolidationConfig

ARCHS = ('tmt0', 'tmt1', 'gdn', 'cms')
DIMS = (128, 256, 512)
WIDTHS = {**matrix.WIDTHS, 512: (768, 764, 750, 740, 510)}
METHODS = ('Online', 'Selective Rolling LwF', '10%-Buffer Hybrid',
           'Lead-Stratified Micro-Replay', '1:1 Replay')
DEV = (11, 22)
HELD_OUT = (99, 110, 121)
BATCH = 16
SEQ_LEN = 64
MERGES = 64


class StreamingBuffer:
    """Bounded reservoir of observed documents, optionally stratified by lead.

    Stratification is format-informed: the first two bytes are the entity lead.
    Only observed documents are accepted; no evaluation labels enter this API.
    """
    def __init__(self, capacity, seed, *, stratified=False):
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.stratified = stratified
        self.items = []
        self.seen = 0

    def observe(self, document):
        doc = bytes(document)
        self.seen += 1
        if self.stratified:
            lead = doc[:2]
            for index, old in enumerate(self.items):
                if old[:2] == lead:
                    self.items[index] = doc
                    return
        if len(self.items) < self.capacity:
            self.items.append(doc)
        else:
            index = self.rng.randrange(self.seen)
            if index < self.capacity:
                self.items[index] = doc

    def sample(self):
        if not self.items:
            raise ValueError('cannot replay before an arrival')
        return self.rng.choice(self.items)

    def payload_bytes(self):
        return sum(len(item) for item in self.items)

    def resident_bytes(self):
        return (sys.getsizeof(self) + sys.getsizeof(self.__dict__) + sys.getsizeof(self.rng)
                + sys.getsizeof(self.items) + sum(sys.getsizeof(item) for item in self.items))


def config(arch, dim):
    return {**scaled.model_config(arch, 4), 'dim': dim,
            'ffn_dim': WIDTHS[dim][scaled.BLOCKS.index(arch)],
            'batch_size': BATCH, 'seq_len': SEQ_LEN, 'lr': (10000, 20000, 0.0005)}


def tokenizer_for(prior):
    # Word-only merges stop the tokenizer from swallowing a prompt/answer
    # boundary. Only prior factual and synthetic prose training text is used.
    training = (*prior, *(line.encode() for line in data.BACKGROUND_PROSE))
    pieces = [piece for doc in training for piece in re.findall(rb'[A-Za-z]+|[^A-Za-z]+', doc)]
    return BPE(data.train_bpe(pieces, MERGES))


def make_batch(documents, tokenizer):
    rows = [tokenizer.encode(doc) for doc in documents]
    if len(rows) != BATCH or any(not row or len(row) > SEQ_LEN for row in rows):
        raise ValueError('training documents must fit the fixed batch and sequence length')
    return rows, [row[1:] + [256] for row in rows]


def completion_span(document, tokenizer):
    """Locate the observed value in a training document using its known format."""
    prefix, rest = document.split(b' uses ', 1)
    answer, _ = rest.split(b' ', 1)
    left = tokenizer.encode(prefix + b' uses ')
    answer_tokens = tokenizer.encode(answer)
    whole = tokenizer.encode(document)
    if whole[:len(left) + len(answer_tokens)] != left + answer_tokens:
        raise ValueError('BPE merged across the completion boundary')
    return len(left) - 1, len(left) - 1 + len(answer_tokens)


def completion_mask(documents, replay_lanes, tokenizer, width):
    # True positions retain CE. Only replay rows are changed.
    masks = []
    for lane, doc in enumerate(documents):
        if lane < replay_lanes:
            start, end = completion_span(doc, tokenizer)
            masks.append([start <= pos < end for pos in range(width)])
        else:
            masks.append([True] * width)
    return mx.array(masks)


def completion_only_loss(logits, targets, mask):
    ce = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return mx.where(mask, 0.0, -ce)


def train(model, documents, updates):
    schedule = cycle(documents)
    targets = 0
    for _ in range(updates):
        current, target = make_batch([next(schedule) for _ in range(BATCH)], model.tokenizer)
        model.train_window(current, target, reset=(True,) * BATCH, check_finite=True)
        targets += sum(map(len, target))
    return targets


def score_candidates(model, facts):
    # Each of the 24 templates is evaluated per cohort, with facts rotated
    # deterministically.  Candidate suffixes are scored in full, not by first
    # token; all four use identical, separately encoded question prefixes.
    questions = [(data.PROBE_TEMPLATES[i].format(name=facts[i % len(facts)].name),
                  facts[i % len(facts)]) for i in range(len(data.PROBE_TEMPLATES))]
    rows, specifications = [], []
    for prompt, fact in questions:
        prefix = model.tokenizer.encode(prompt.encode())
        for value in data.VALUES:
            suffix = model.tokenizer.encode(value.encode())
            rows.append(prefix + suffix[:-1])
            specifications.append((len(prefix) - 1, suffix))
    scores = []
    for offset in range(0, len(rows), BATCH):
        chunk = rows[offset:offset + BATCH]
        _, logits = model.rollout_window(chunk, reset=True, fast=False)
        for lane, (position, suffix) in enumerate(specifications[offset:offset + BATCH]):
            selected = logits[lane, position:position + len(suffix)]
            targets = mx.array(suffix)
            nll = mx.sum(mx.logsumexp(selected, axis=-1) - selected[mx.arange(len(suffix)), targets])
            scores.append(nll.item())
    predictions = [data.VALUES[min(range(len(data.VALUES)), key=lambda j: scores[i * 4 + j])]
                   for i in range(len(questions))]
    return 100.0 * sum(pred == fact.new for pred, (_, fact) in zip(predictions, questions)) / len(questions)


def prose_bpb(model):
    total_nll = 0.0
    byte_count = 0
    for text in data.UNSEEN_PROSE:
        raw = text.encode()
        encoded = model.tokenizer.encode(raw)
        if len(encoded) < 2:
            raise ValueError('prose requires at least two BPE tokens')
        _, logits = model.rollout_window([encoded[:-1]], reset=True, fast=False)
        target = mx.array(encoded[1:])
        selected = logits[0]
        total_nll += mx.sum(mx.logsumexp(selected, axis=-1) - selected[mx.arange(len(target)), target]).item()
        byte_count += sum(len(model.tokenizer.decode(token)) for token in encoded[1:])
    return total_nll / (math.log(2) * byte_count)


def evaluate(model, unchanged, revised):
    return {'unchanged_pct': score_candidates(model, unchanged),
            'revised_pct': score_candidates(model, revised), 'unseen_prose_bpb': prose_bpb(model)}


def initial_unchanged(facts):
    return tuple(data.Fact(f.name, f.old, f.old) for f in facts)


def full_sleep_peak(config_, merges, state, prior, arriving, updates, seed):
    """Run the logit-storing wake/sleep reference and record real peak payload."""
    tok = BPE(merges)
    capacity = sum(len(tok.encode(doc)) for doc in (*prior, *arriving))
    opts = ConsolidationConfig(capacity=capacity, context_length=SEQ_LEN,
                               sleep_steps=updates, seed=seed)
    from dataclasses import asdict
    worker = Model({**config_, 'consolidation': asdict(opts)}, merges)
    cl.restore_training(worker, *state)
    mx.reset_peak_memory()
    worker.consolidation.wake_documents(worker, prior)
    worker.consolidation.wake_documents(worker, arriving)
    episodes = worker.consolidation.memory.episodes
    if len(episodes) != capacity:
        raise RuntimeError('full sleep failed to retain every observed token')
    payload = matrix.episode_bytes(episodes)
    ce_payload = sum(4 * (len(e.context) + 1) for e in episodes)
    worker.consolidation.sleep(worker, batched=True)
    return {'episode_payload_bytes': payload, 'ce_only_episode_payload_bytes': ce_payload,
            'peak_mlx_active_bytes': mx.get_peak_memory(),
            'episodes': len(episodes)}


def run_method(model, state, prior, arriving, seed, method, updates):
    cl.restore_training(model, *state)
    if method in (METHODS[2], METHODS[3]):
        cap = 6 if method == METHODS[2] else 16
        buffer = StreamingBuffer(cap, seed + 43, stratified=method == METHODS[3])
        for doc in prior:
            buffer.observe(doc)
    else:
        buffer = None
    retained_prior = tuple(prior) if method == METHODS[4] else ()
    anchor = None
    if method in (METHODS[1], METHODS[2]):
        anchor = Model(model.config, model.tokenizer.mergelist())
        anchor.update(state[0])
        mx.eval(anchor.parameters())
    if buffer is not None:
        peak_payload, peak_resident = buffer.payload_bytes(), buffer.resident_bytes()
    else:
        peak_payload = sum(map(len, retained_prior))
        peak_resident = (sys.getsizeof(retained_prior) + sum(map(sys.getsizeof, retained_prior))
                         if retained_prior else 0)
    replay_tokens = target_tokens = processed_tokens = replay_documents = stream_documents = 0
    start = perf_counter()
    mx.reset_peak_memory()
    stream = cycle(arriving)
    for step in range(updates):
        is_full_replay = method == METHODS[4] and step % 2
        incoming = [] if is_full_replay else [next(stream) for _ in range(BATCH)]
        training = list(incoming)
        replay_lanes = 0
        if is_full_replay:
            replay_offset = (step // 2 * BATCH) % len(retained_prior)
            training = [retained_prior[(replay_offset + i) % len(retained_prior)] for i in range(BATCH)]
            replay_lanes = BATCH
        elif method == METHODS[2]:
            replay_lanes = 1 if step % 2 == 0 else 2
            training[:replay_lanes] = [buffer.sample() for _ in range(replay_lanes)]
        elif method == METHODS[3]:
            replay_lanes = 2
            training[:replay_lanes] = [buffer.sample() for _ in range(replay_lanes)]
        current, target = make_batch(training, model.tokenizer)
        processed_tokens += sum(map(len, target))
        if method == METHODS[3]:
            replay_count = sum(completion_span(doc, model.tokenizer)[1] - completion_span(doc, model.tokenizer)[0]
                               for doc in training[:replay_lanes])
            target_tokens += sum(map(len, target[replay_lanes:])) + replay_count
        else:
            replay_count = sum(len(row) for row in target[:replay_lanes])
            target_tokens += sum(map(len, target))
        replay_tokens += replay_count
        replay_documents += replay_lanes
        stream_documents += len(incoming)
        extra = None
        if method == METHODS[3]:
            width = max(map(len, target))
            dest = mx.array([row + [0] * (width - len(row)) for row in target])
            keep = completion_mask(training, replay_lanes, model.tokenizer, width)
            extra = lambda out, dest=dest, keep=keep: {'completion_only': completion_only_loss(out, dest, keep)}
        if anchor is not None:
            _, logits = anchor.rollout_window(current, reset=True, fast=False)
            mx.eval(logits)
            width = max(map(len, target))
            dest = mx.array([row + [0] * (width - len(row)) for row in target])
            keep = matrix.lwf_mask(logits, dest, True, replay_lanes)
            extra = lambda out, teacher=logits, mask=keep: {'lwf': mx.where(mask, matrix.kl(teacher, out), 0.0)}
        model.train_window(current, target, reset=(True,) * BATCH, logit_loss=extra, check_finite=True)
        # Only stream observations are admitted, after the current training step.
        # Repeated stream passes are observations too. Full replay's substituted
        # step consumes no new arrivals.
        if buffer is not None:
            for doc in incoming:
                buffer.observe(doc)
            peak_payload = max(peak_payload, buffer.payload_bytes())
            peak_resident = max(peak_resident, buffer.resident_bytes())
    return {'updates': updates, 'processed_tokens': processed_tokens,
            'optimized_tokens': target_tokens, 'replay_tokens': replay_tokens,
            'optimized_documents': updates * BATCH, 'replay_documents': replay_documents,
            'stream_documents_seen': stream_documents,
            'buffer_payload_bytes': peak_payload, 'buffer_resident_bytes': peak_resident,
            'anchor_bytes': matrix.array_bytes(anchor.trainable_parameters()) if anchor is not None else 0,
            'peak_mlx_active_bytes': mx.get_peak_memory(), 'seconds': perf_counter() - start}


def run_one(dim, arch, seed, warmup, updates, pretrain=32):
    prior, arriving, unchanged, revised, _ = data.make_corpus(seed)
    probes = [template.format(name=f.name) + v for template in data.PROBE_TEMPLATES
              for f in (*unchanged, *revised) for v in data.VALUES]
    byte_overlap, word_overlap = data.overlaps((*prior, *arriving, *data.BACKGROUND_PROSE),
                                               (*probes, *data.UNSEEN_PROSE))
    if byte_overlap or word_overlap:
        raise RuntimeError('training and held-out material overlap')
    tokenizer = tokenizer_for(prior)
    merges = tokenizer.mergelist()
    cfg = config(arch, dim)
    checkpoint.seed(seed)
    model = Model(cfg, merges)
    pretrain_tokens = train(model, tuple(line.encode() for line in data.BACKGROUND_PROSE), pretrain)
    pretrain_bpb = prose_bpb(model)
    warmup_tokens = train(model, prior, warmup)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    before = evaluate(model, initial_unchanged(unchanged), tuple(data.Fact(f.name, f.old, f.old) for f in revised))
    sleep = full_sleep_peak(cfg, merges, state, prior, arriving, updates, seed)
    arms = {}
    for method in METHODS:
        training = run_method(model, state, prior, arriving, seed, method, updates)
        metrics = evaluate(model, initial_unchanged(unchanged), revised)
        metrics['unseen_prose_bpb_delta'] = metrics['unseen_prose_bpb'] - before['unseen_prose_bpb']
        training['resident_to_sleep_payload_pct'] = 100 * training['buffer_resident_bytes'] / sleep['episode_payload_bytes']
        training['resident_to_ce_episode_payload_pct'] = (100 * training['buffer_resident_bytes']
                                                        / sleep['ce_only_episode_payload_bytes'])
        arms[method] = {'training': training, 'after': metrics}
    return {'dim': dim, 'architecture': arch, 'seed': seed, 'parameters': model.count(),
            'vocab': tokenizer.size, 'pretrain_tokens': pretrain_tokens, 'pretrain_prose_bpb': pretrain_bpb,
            'warmup_tokens': warmup_tokens, 'before': before,
            'full_sleep': sleep, 'arms': arms}


def check_freeze(freeze):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    requested = subprocess.check_output(['git', 'rev-parse', '--verify', freeze + '^{commit}'], text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()
    if head != requested or status:
        raise RuntimeError('held-out evaluation requires a clean tree at the requested freeze commit')
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dims', type=int, nargs='+', choices=DIMS, default=DIMS)
    parser.add_argument('--architectures', nargs='+', choices=ARCHS, default=ARCHS)
    parser.add_argument('--seeds', type=int, nargs='+', default=DEV)
    parser.add_argument('--pretrain-updates', type=int, default=32)
    parser.add_argument('--warmup-updates', type=int, default=64)
    parser.add_argument('--updates', type=int, default=32)
    parser.add_argument('--freeze', help='required clean commit for held-out seeds')
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    if args.pretrain_updates <= 0 or args.warmup_updates <= 0 or args.updates <= 0 or args.updates % 2:
        parser.error('warmup must be positive and updates must be a positive even number')
    if not set(args.seeds) <= set(DEV + HELD_OUT) or len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be unique and drawn from the dev or held-out sets')
    held = bool(set(args.seeds) & set(HELD_OUT))
    if held and (not args.freeze or set(args.seeds) & set(DEV)):
        parser.error('held-out seeds require --freeze and cannot be mixed with dev seeds')
    if held and (args.pretrain_updates, args.warmup_updates, args.updates) != (32, 64, 32):
        parser.error('held-out runs must use the frozen development budgets 32/64/32')
    freeze = check_freeze(args.freeze) if held else None
    with checkpoint.preserve_seed(), args.output.open('x' if held else 'a', encoding='utf-8') as out:
        for dim in args.dims:
            for seed in args.seeds:
                for arch in args.architectures:
                    start = perf_counter()
                    result = run_one(dim, arch, seed, args.warmup_updates, args.updates, args.pretrain_updates)
                    result.update(device=str(mx.default_device()), mlx_version=mx.__version__,
                                  freeze=freeze, pretrain_updates=args.pretrain_updates,
                                  warmup_updates=args.warmup_updates, updates=args.updates,
                                  wall_seconds=perf_counter() - start)
                    out.write(json.dumps(result, allow_nan=False) + '\n')
                    out.flush()
                    print(f'{dim} {seed} {arch}: {result["wall_seconds"]:.1f}s', file=sys.stderr, flush=True)
    if held:
        check_freeze(freeze)


if __name__ == '__main__':
    main()
