"""Paired continual learning across three BPE gazetteer snapshots."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import batched
import json
import math
from pathlib import Path
from random import Random
import re
from statistics import mean
import subprocess
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.blocks import Window
from tmt.model.model import Model
from tmt.runtime import checkpoint, scaled_archs as scaled
from tmt.runtime.cl_benchmark import DecoderAdapter, restore_training
from tmt.runtime.modular_matrix import RANK
from tmt.runtime.temporal_wiki_data import PROBES, PROSE, TRAIN, Article, fit_tokenizer, make_wiki, prompt


DEV_SEEDS = (11, 22, 33)
HELD_OUT_SEEDS = (44, 55, 66)
ADAPTER = 'tmt0+modular_adapter'
CONFIGURATIONS = (*scaled.BLOCKS, ADAPTER)
ONLINE = 'Online'
PLAIN = 'Plain LwF'
ROLLING = 'Rolling Plain LwF'
HYBRID = '10%-Buffer Hybrid LwF-Sleep'
FULL = 'Full Sleep Uniform KL'
EWC = 'Decoupled EWC'
CONTROL = 'FormatControl'
ARMS = (ONLINE, PLAIN, ROLLING, HYBRID, FULL, EWC, CONTROL)
BATCH = 5
WIDTH = scaled.WIDTH


@dataclass(frozen=True)
class Protocol:
    warmup_epochs: int = 12
    shift_epochs: int = 6
    learning_rate: float = 0.003
    plain_weight: float = 1.0
    hybrid_weight: float = 4.0
    hybrid_temperature: float = 0.5
    full_arrival_weight: float = 0.25
    sleep_teacher_weight: float = 0.5
    fast_lr: float = 4.0
    ewc_strength: float = 100.0


def config_for(configuration, protocol):
    block = 'tmt0' if configuration == ADAPTER else configuration
    config = scaled.model_config(block, scaled.LAYERS)
    return {**config, 'batch_size': BATCH, 'seq_len': WIDTH,
            'lr': (*config['lr'][:2], protocol.learning_rate)}


def nbytes(tree):
    return sum(value.nbytes for _, value in tree_flatten(tree))


def nparams(tree):
    return sum(value.size for _, value in tree_flatten(tree))


def log_probs(logits):
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def kl(student, teacher, temperature=1.0):
    src, dst = log_probs(student / temperature), log_probs(teacher / temperature)
    return temperature ** 2 * mx.sum(mx.exp(dst) * (dst - src), axis=-1)


class Learner:
    def __init__(self, model, adapter=None):
        self.model = model
        self.adapter = adapter

    @property
    def trainable(self):
        return self.model if self.adapter is None else self.adapter

    @property
    def step(self):
        return (self.model.optimizer.opt.step.item() if self.adapter is None else self.adapter.optimizer_step)

    def features_logits(self, contexts):
        features, logits = self.model.rollout_window(contexts, reset=True, fast=False)
        return features, logits if self.adapter is None else self.adapter(features, logits)

    def train(self, articles, penalty=None):
        inputs, targets = [row.tokens for row in articles], [row.targets for row in articles]
        if self.adapter is None:
            self.model.train_window(inputs, targets, reset=(True,) * BATCH, logit_loss=penalty, check_finite=True)
        else:
            self.adapter.train_window(self.model, inputs, targets, reset=True, logit_loss=penalty)


class Anchor:
    def __init__(self, learner, seed):
        model = learner.model
        with checkpoint.preserve_seed():
            copy = Model(model.config, model.tokenizer.mergelist())
            copy.update(tree_map(mx.array, model.trainable_parameters()))
            adapter = None
            if learner.adapter is not None:
                adapter = DecoderAdapter(copy, RANK, seed)
                adapter.update(tree_map(mx.array, learner.adapter.trainable_parameters()))
        self.teacher = Learner(copy, adapter)
        weights = [copy.trainable_parameters()] + ([] if adapter is None else [adapter.trainable_parameters()])
        self.byte_count = nbytes(weights)
        mx.eval(weights)

    def logits(self, articles):
        _, logits = self.teacher.features_logits([row.tokens for row in articles])
        return mx.stop_gradient(logits)


class DecoupledEWC:
    def __init__(self, learner, articles, strength):
        self.module = learner.trainable
        self.reference = self.module.trainable_parameters()
        self.strength = strength
        fisher = tree_map(mx.zeros_like, self.reference)
        model = learner.model
        model.reset(batch_size=1)
        probes = [block.probe() for block in model.blocks]
        for row in articles:
            context = row.tokens[:-2]
            if learner.adapter is None:
                inputs = mx.array([context])
                width = len(context)
                window = Window([context], (True,), mx.zeros((1, 1), dtype=mx.bool_),
                                mx.array([width]), mx.ones((1, width), dtype=mx.bool_))

                def answer_logits():
                    features, _, _ = model._forward_window(model.encoder(inputs), probes, window)
                    return model.decoder(features[:, -1])[0][0]
            else:
                features, base = model.rollout_window([context], reset=True, fast=False)

                def answer_logits():
                    return learner.adapter(features[0, -1], base[0, -1])

            def nll(params):
                self.module.update(params)
                logits = answer_logits()
                return mx.logsumexp(logits) - logits[row.answer]

            try:
                grads = mx.grad(nll)(self.reference)
            finally:
                self.module.update(self.reference)
            fisher = tree_map(lambda total, grad: total + mx.square(grad), fisher, grads)
            mx.eval(fisher)
        self.fisher = tree_map(lambda value: value / len(articles), fisher)
        if not all(mx.all(mx.isfinite(value)).item() for _, value in tree_flatten(self.fisher)):
            raise RuntimeError('non-finite empirical Fisher')

    def pull(self, learning_rate):
        def interpolate(param, ref, fisher):
            weight = mx.minimum(learning_rate * self.strength * fisher, 1.0)
            return param * (1 - weight) + ref * weight

        self.module.update(tree_map(interpolate, self.module.trainable_parameters(), self.reference, self.fisher))
        mx.eval(self.module.parameters())


@dataclass(frozen=True)
class Episode:
    article: Article
    arrival: mx.array
    teacher: mx.array

    @property
    def nbytes(self):
        return self.read_bytes(include_arrival=True)

    def read_bytes(self, *, include_arrival):
        # One int32 length and the input IDs. Shifted targets and EOS are implicit.
        return (4 * (len(self.article.tokens) + 1) + self.teacher.nbytes
                + (self.arrival.nbytes if include_arrival else 0))


def wake(learner, articles, fast_lr):
    """Write a transient decoder residual, one token at a time in arrival order."""
    residual = mx.zeros((learner.model.tokenizer.size, learner.model.config['dim']))
    result = []
    for batch in batched(articles, BATCH):
        features, logits = learner.features_logits([row.tokens for row in batch])
        for lane, row in enumerate(batch):
            arrival, teacher = [], []
            for position, target in enumerate(row.targets):
                x = features[lane, position]
                slow = logits[lane, position]
                before = slow + residual @ x
                error = mx.softmax(before).at[target].add(-1.0)
                residual = residual - (fast_lr / (1 + mx.sum(mx.square(x)))) * error[:, None] * x[None, :]
                arrival.append(before.astype(mx.float16))
                teacher.append((slow + residual @ x).astype(mx.float16))
            episode = Episode(row, mx.stack(arrival), mx.stack(teacher))
            mx.eval(residual, episode.arrival, episode.teacher)
            result.append(episode)
    return tuple(result)


def retain(episodes, fraction, rng):
    if fraction == 100:
        return episodes
    # Stratify by template, where every document has identical payload size.
    result = []
    for template in range(len(TRAIN)):
        matching = [ep for ep in episodes if ep.article.template == template]
        result.extend(rng.sample(matching, len(matching) * fraction // 100))
    return tuple(result)


def stream_batches(rows, epochs, rng, pool=None):
    """Keep template, width and update count paired. Sleep shuffles each template's pool."""
    by_template = {}
    for template in range(len(TRAIN)):
        source = [row for row in rows if row.template == template]
        deck = [] if pool is None else [ep for ep in pool if ep.article.template == template]
        by_template[template] = source, deck
    offsets = [0] * len(TRAIN)
    for _ in range(epochs):
        for template, (source, deck) in by_template.items():
            order = list(range(len(source)))
            rng.shuffle(order)
            for indexes in batched(order, BATCH):
                if pool is None:
                    yield tuple(source[index] for index in indexes)
                else:
                    chosen = []
                    for _ in indexes:
                        if offsets[template] == 0:
                            rng.shuffle(deck)
                        chosen.append(deck[offsets[template]])
                        offsets[template] = (offsets[template] + 1) % len(deck)
                    yield tuple(chosen)


def evaluate(learner, wiki, stage):
    tokenizer = learner.model.tokenizer
    names = (*wiki.stable, *wiki.revised)
    contexts = [prompt(tokenizer, template, name) for template in PROBES for name in names]
    lengths = [len(row) - 1 for row in contexts]
    _, logits = learner.features_logits(contexts)
    scores = log_probs(logits[mx.arange(len(contexts)), mx.array(lengths)])
    choices = mx.array(sorted(set(wiki.snapshots[0].values())))
    predicted = choices[mx.argmax(scores[:, choices], axis=-1)].tolist()
    current = [wiki.snapshots[stage][name] for name in names] * len(PROBES)
    prior = [wiki.snapshots[max(0, stage - 1)][name] for name in names] * len(PROBES)
    origin = [wiki.snapshots[0][name] for name in names] * len(PROBES)
    lanes = mx.arange(len(contexts))
    matched = scores[lanes, mx.array(current)]
    gaps = (matched - scores[lanes, mx.array(prior)]).tolist()
    origin_gaps = (matched - scores[lanes, mx.array(origin)]).tolist()
    nll = (-matched).tolist()
    good = [guess == target for guess, target in zip(predicted, current, strict=True)]
    stable = [i for i in range(len(contexts)) if i % len(names) < len(wiki.stable)]
    revised = [i for i in range(len(contexts)) if i % len(names) >= len(wiki.stable)]

    prose = [tokenizer.encode(text.encode()) for text in PROSE]
    _, output = learner.features_logits([row[:-1] for row in prose])
    prose_nll = sum(-log_probs(output[i, :len(row) - 1])[mx.arange(len(row) - 1), mx.array(row[1:])].sum().item()
                    for i, row in enumerate(prose))
    prose_bytes = sum(len(tokenizer.decode(token)) for row in prose for token in row[1:])
    metrics = {'unchanged_nll': mean(nll[i] for i in stable), 'revised_nll': mean(nll[i] for i in revised),
               'unchanged_accuracy': mean(good[i] for i in stable), 'revised_accuracy': mean(good[i] for i in revised),
               'current_minus_previous': mean(gaps[i] for i in revised),
               'current_minus_t0': mean(origin_gaps[i] for i in revised),
               'prose_bpb': prose_nll / (math.log(2) * prose_bytes)}
    if not all(map(math.isfinite, metrics.values())):
        raise RuntimeError('non-finite evaluation metric')
    return metrics


def run_arm(learner, wiki, name, protocol, seed, before):
    start = perf_counter()
    frozen = Anchor(learner, seed) if name in (PLAIN, HYBRID) else None
    ewc = DecoupledEWC(learner, wiki.arrivals[0], protocol.ewc_strength) if name == EWC else None
    fraction = 10 if name == HYBRID else 100 if name == FULL else 0
    history, available_bytes = (), 0
    if fraction:
        episodes = wake(learner, wiki.arrivals[0], protocol.fast_lr)
        history = retain(episodes, fraction, Random(f'{seed}:retain:0'))
        available_bytes = sum(ep.nbytes for ep in episodes)
        del episodes
    setup_seconds = perf_counter() - start
    phases = []
    for stage in (1, 2):
        start = perf_counter()
        teacher = Anchor(learner, seed) if name == ROLLING else frozen
        rows = wiki.controls[stage] if name == CONTROL else wiki.arrivals[stage]
        current = wake(learner, rows, protocol.fast_lr) if fraction else ()
        rng = Random(f'{seed}:train:{stage}')
        schedule = stream_batches(rows, protocol.shift_epochs, rng, (*history, *current) if fraction else None)
        step = learner.step
        optimized_tokens = replay_tokens = replay_reads = stale_replay_tokens = 0
        cached = {id(ep) for ep in history}
        for batch in schedule:
            if fraction:
                for ep in batch:
                    if id(ep) in cached:
                        row = ep.article
                        replay_tokens += len(row.tokens)
                        replay_reads += ep.read_bytes(include_arrival=name == FULL)
                        if row.answer != wiki.snapshots[stage][row.name]:
                            stale_replay_tokens += len(row.tokens)
                if name == FULL:
                    arrival = mx.stack([ep.arrival for ep in batch])
                post_write = mx.stack([ep.teacher for ep in batch])
                batch = tuple(ep.article for ep in batch)
            if teacher is not None:
                anchor_logits = teacher.logits(batch)

            def penalties(logits):
                terms = {}
                if fraction:
                    terms['fast_teacher'] = protocol.sleep_teacher_weight * kl(logits, post_write)
                if name == FULL:
                    terms['arrival_anchor'] = protocol.full_arrival_weight * kl(logits, arrival)
                elif name == HYBRID:
                    terms['anchor'] = protocol.hybrid_weight * kl(logits, anchor_logits, protocol.hybrid_temperature)
                elif teacher is not None:
                    terms['anchor'] = protocol.plain_weight * kl(logits, anchor_logits)
                return terms

            learner.train(batch, penalties if fraction or teacher is not None else None)
            optimized_tokens += sum(len(row.tokens) for row in batch)
            if ewc is not None:
                ewc.pull(protocol.learning_rate)
        updates = learner.step - step
        expected_tokens = protocol.shift_epochs * sum(len(row.tokens) for row in wiki.arrivals[stage])
        if updates != len(rows) // BATCH * protocol.shift_epochs or optimized_tokens != expected_tokens:
            raise RuntimeError('optimizer update or token budget changed')
        metrics = {
            'updates': updates,
            'optimized_tokens': optimized_tokens,
            'fresh_optimized_tokens': optimized_tokens - replay_tokens,
            'wake_tokens': sum(len(ep.article.tokens) for ep in current),
            'replay_tokens': replay_tokens,
            'stale_replay_tokens': stale_replay_tokens,
            'replay_read_bytes': replay_reads,
            'prior_buffer_bytes': sum(ep.nbytes for ep in history),
            'full_prior_buffer_bytes': available_bytes,
            'current_buffer_bytes': sum(ep.nbytes for ep in current),
            'anchor_weight_bytes': teacher.byte_count if teacher is not None else 0,
            'ewc_reference_bytes': nbytes(ewc.reference) if ewc is not None else 0,
            'fisher_bytes': nbytes(ewc.fisher) if ewc is not None else 0,
        }
        if stage == 1 and fraction:
            history = (*history, *retain(current, fraction, Random(f'{seed}:retain:1')))
            available_bytes += sum(ep.nbytes for ep in current)
        metrics['wall_seconds'] = perf_counter() - start
        metrics.update(evaluate(learner, wiki, stage))
        metrics['prose_delta_bpb'] = metrics['prose_bpb'] - before['prose_bpb']
        phases.append(metrics)
    return {'setup_seconds': setup_seconds, 'T1': phases[0], 'T2': phases[1]}


def run_configuration(seed, configuration, tokenizer, wiki, protocol, arms=ARMS, progress=None):
    start = perf_counter()
    checkpoint.seed(seed)
    model = Model(config_for(configuration, protocol), tokenizer.mergelist())
    learner = Learner(model)
    for batch in stream_batches(wiki.arrivals[0], protocol.warmup_epochs, Random(f'{seed}:warmup')):
        learner.train(batch)
    warmup_seconds = perf_counter() - start
    state = model.trainable_parameters(), tree_map(lambda value: value, model.optimizer.opt.state)
    before = evaluate(learner, wiki, 0)
    results = {}
    for arm in arms:
        restore_training(model, *state)
        adapter = DecoderAdapter(model, RANK, seed) if configuration == ADAPTER else None
        learner = Learner(model, adapter)
        results[arm] = run_arm(learner, wiki, arm, protocol, seed, before)
        if progress is not None:
            progress(f'{seed} {configuration} {arm}')
    trained = nparams(learner.trainable.trainable_parameters())
    total = model.count() + (trained if learner.adapter is not None else 0)
    return {'parameters': total, 'adaptation_parameters': trained, 'warmup_seconds': warmup_seconds,
            'T0': before, 'arms': results}


def verify_freeze(sha):
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True, stderr=subprocess.PIPE).strip()

    try:
        head = git('rev-parse', 'HEAD')
        dirty = git('status', '--porcelain', '--untracked-files=all', '--', 'src')
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError('held-out evaluation requires a Git checkout of the freeze commit') from exc
    if head != sha or dirty:
        raise ValueError('check out the exact freeze SHA with a clean source tree to evaluate held-out seeds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'held-out'))
    parser.add_argument('--output', type=Path, required=True, help='JSON Lines output; one row per seed and configuration')
    parser.add_argument('--configuration', choices=CONFIGURATIONS)
    parser.add_argument('--dev-grid', action='store_true', help='run the alternative hybrid and EWC settings on dev seeds')
    parser.add_argument('--freeze-sha', help='full Git commit SHA of the frozen benchmark')
    args = parser.parse_args()
    if args.phase == 'held-out':
        if not args.freeze_sha or not re.fullmatch('[0-9a-f]{40}', args.freeze_sha) or args.dev_grid:
            parser.error('held-out requires a full freeze SHA and the frozen protocol')
        try:
            verify_freeze(args.freeze_sha)
        except ValueError as exc:
            parser.error(str(exc))
        from tmt.runtime.temporal_wiki_frozen import FROZEN
        protocols = ((FROZEN, ARMS),)
        seeds = HELD_OUT_SEEDS
    else:
        if args.freeze_sha:
            parser.error('--freeze-sha applies to held-out only')
        protocols = ((Protocol(hybrid_weight=1.0, hybrid_temperature=1.0, ewc_strength=1000.0), (HYBRID, EWC)),) \
            if args.dev_grid else ((Protocol(), ARMS),)
        seeds = DEV_SEEDS
    tokenizer = fit_tokenizer()
    configurations = (args.configuration,) if args.configuration else CONFIGURATIONS
    with args.output.open('x', encoding='utf-8') as sink, checkpoint.preserve_seed():
        for seed in seeds:
            wiki = make_wiki(seed, tokenizer)
            for configuration in configurations:
                for protocol, arms in protocols:
                    row = run_configuration(seed, configuration, tokenizer, wiki, protocol, arms,
                                            progress=lambda message: print(message, flush=True))
                    record = {'phase': args.phase, 'freeze_sha': args.freeze_sha, 'seed': seed,
                              'configuration': configuration, 'vocab': tokenizer.size, 'protocol': asdict(protocol),
                              **row}
                    print(json.dumps(record, allow_nan=False), file=sink, flush=True)


if __name__ == '__main__':
    main()
