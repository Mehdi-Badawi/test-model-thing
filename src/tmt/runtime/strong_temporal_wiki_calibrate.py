"""Development-only Metal calibration for disjoint synthetic temporal facts.

This command never evaluates the held-out probe wording or held-out seeds.
"""
from __future__ import annotations

import argparse
from itertools import cycle
import json
from pathlib import Path
import re
from time import perf_counter

import mlx.core as mx

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint, metal_temporal_wiki as wiki
from tmt.runtime import strong_temporal_wiki_data as data, temporal_wiki_data as base

DEV_SEEDS = (11, 22)


def make_tokenizer(prior):
    training = (*prior, *(line.encode() for line in data.BACKGROUND))
    pieces = [piece for doc in training for piece in re.findall(rb'[A-Za-z]+|[^A-Za-z]+', doc)]
    return BPE(base.train_bpe(pieces, wiki.MERGES))


def weighted_batch(model, examples, weight):
    """Upweight known fact completions in supervised T1 examples only."""
    docs, values = zip(*examples, strict=True)
    current, target = wiki.make_batch(docs, model.tokenizer)
    width = max(map(len, target))
    masks = []
    for doc, value in examples:
        answer = value.encode()
        prefix, _ = doc.split(b' ' + answer + b' ', 1)
        prefix += b' '
        left = model.tokenizer.encode(prefix)
        answer_tokens = model.tokenizer.encode(answer)
        if model.tokenizer.encode(doc)[:len(left) + len(answer_tokens)] != left + answer_tokens:
            raise ValueError('BPE merged across a factual completion boundary')
        start, end = len(left) - 1, len(left) - 1 + len(answer_tokens)
        masks.append([start <= index < end for index in range(width)])
    mask = mx.array(masks)
    dest = mx.array([row + [0] * (width - len(row)) for row in target])

    def extra(logits):
        ce = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, dest[..., None], axis=-1)[..., 0]
        return {'fact_weight': mx.where(mask, weight * ce, 0.0)}

    model.train_window(current, target, reset=(True,) * wiki.BATCH,
                       logit_loss=extra, check_finite=True)


def score_dev(model, facts):
    """Evaluate all facts with both dev templates and all candidate suffixes."""
    rows, specifications = [], []
    for fact in facts:
        for template_index, template in enumerate(data.DEV):
            prefix = model.tokenizer.encode(template.format(name=fact.name, value='').encode())
            for value in base.VALUES:
                suffix = model.tokenizer.encode(value.encode())
                rows.append(prefix + suffix[:-1])
                specifications.append((len(prefix) - 1, suffix, fact.old, template_index))
    scores = []
    for offset in range(0, len(rows), wiki.BATCH):
        _, logits = model.rollout_window(rows[offset:offset + wiki.BATCH], reset=True, fast=False)
        for lane, (position, suffix, _, _) in enumerate(specifications[offset:offset + wiki.BATCH]):
            selected = logits[lane, position:position + len(suffix)]
            targets = mx.array(suffix)
            scores.append(mx.sum(mx.logsumexp(selected, axis=-1)
                                 - selected[mx.arange(len(suffix)), targets]).item())
    correct = [0] * len(data.DEV)
    count = [0] * len(data.DEV)
    for index in range(0, len(scores), len(base.VALUES)):
        _, _, expected, template = specifications[index]
        predicted = base.VALUES[min(range(len(base.VALUES)), key=lambda i: scores[index + i])]
        count[template] += 1
        correct[template] += predicted == expected
    return {'pct': 100 * sum(correct) / sum(count),
            'by_template_pct': [100 * n / d for n, d in zip(correct, count, strict=True)]}


def calibrate(dim, arch, seed, updates, *, lr, weight, background_updates=32):
    if seed not in DEV_SEEDS:
        raise ValueError('calibration is restricted to the two development seeds')
    data.validate_disjoint()
    prior, _, unchanged, revised, _ = data.make_corpus(seed)
    examples = tuple((template.format(name=f.name, value=f.old).encode(), f.old)
                     for template in data.TRAIN for f in (*unchanged, *revised))
    assert tuple(doc for doc, _ in examples) == prior
    tokenizer = make_tokenizer(prior)
    cfg = {**wiki.config(arch, dim), 'lr': (10000, 20000, lr)}
    checkpoint.seed(seed)
    model = Model(cfg, tokenizer.mergelist())
    mx.reset_peak_memory()
    start = perf_counter()
    wiki.train(model, tuple(line.encode() for line in data.BACKGROUND), background_updates)
    schedule = cycle(examples)
    for _ in range(updates):
        weighted_batch(model, [next(schedule) for _ in range(wiki.BATCH)], weight)
    before = {'unchanged': score_dev(model, unchanged), 'revised_old': score_dev(model, revised)}
    return {'seed': seed, 'dim': dim, 'architecture': arch, 'updates': updates,
            'background_updates': background_updates, 'lr': lr, 'fact_extra_weight': weight,
            'device': str(mx.default_device()), 'mlx_version': mx.__version__,
            'before': before, 'peak_mlx_active_bytes': mx.get_peak_memory(),
            'seconds': perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dims', nargs='+', type=int, choices=(256, 512), default=(256, 512))
    parser.add_argument('--architectures', nargs='+', choices=wiki.ARCHS, default=wiki.ARCHS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=DEV_SEEDS, default=DEV_SEEDS)
    parser.add_argument('--updates', type=int, default=1536)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--fact-extra-weight', type=float, default=8.0)
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    if args.updates <= 0 or args.lr <= 0 or args.fact_extra_weight < 0:
        parser.error('invalid training parameters')
    with checkpoint.preserve_seed(), args.output.open('x', encoding='utf-8') as out:
        for dim in args.dims:
            for arch in args.architectures:
                for seed in args.seeds:
                    result = calibrate(dim, arch, seed, args.updates,
                                       lr=args.lr, weight=args.fact_extra_weight)
                    out.write(json.dumps(result, allow_nan=False) + '\n')
                    out.flush()
                    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
