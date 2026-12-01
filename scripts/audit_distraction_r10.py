#!/usr/bin/env python3
"""Audit R10's full schedule and optimizer inputs under stream perturbations."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from tmt.runtime.distraction_benchmark import DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS
from tmt.runtime.distraction_content import AssertionCodec, ContentSleep, R10_SETTINGS
from tmt.runtime.distraction_data import make_content_stress_corpus, make_corpus
from tmt.runtime.distraction_sleep import CYCLE_RECORDS


REGIMES = ('standard', 'hard-adversarial', 'mixed', 'paraphrase', 'persistent')


def corpus_for(seed, regime):
    args = (seed, DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS)
    if regime in ('paraphrase', 'persistent'):
        return make_content_stress_corpus(*args, regime)
    return make_corpus(*args, adversarial=regime == 'hard-adversarial', mixed=regime == 'mixed')


def schedule_trace(corpus, seed, settings=R10_SETTINGS):
    scheduler = ContentSleep(None, corpus.focus, seed, AssertionCodec(corpus.tokenizer), settings)
    digest = sha256()
    arrivals, used, admits = Counter(), Counter(), Counter()
    checkpoints = {}
    for start in range(0, len(corpus.stream), CYCLE_RECORDS):
        slots = corpus.stream[start:start + CYCLE_RECORDS]
        records = tuple(slot.incoming for slot in slots)
        plan = scheduler.plan(records)
        encoded = [
            plan.admitted, plan.wake, plan.recent,
            [item.tokens for item in plan.wake_focus],
            [scheduler.training_record(records[i]).tokens for i in plan.wake],
            [item.tokens for item in plan.focus],
            [scheduler.training_record(records[i]).tokens for i in plan.recent],
        ]
        digest.update(json.dumps(encoded, separators=(',', ':')).encode('ascii'))
        arrivals.update(slot.partition for slot in slots)
        used.update(slots[i].partition for i in set(plan.wake).union(plan.recent))
        admits.update(slots[i].partition for i in plan.admitted)
        end = start + len(slots)
        if end in (5 * len(corpus.focus), 10 * len(corpus.focus)):
            checkpoints[str(end // len(corpus.focus))] = {
                'schedule_and_training_input_sha256': digest.hexdigest(),
                'arrivals': dict(arrivals),
                'used': {key: used[key] for key in arrivals},
                'admitted': {key: admits[key] for key in arrivals},
            }
    return checkpoints


def audit(seed, regime):
    corpus = corpus_for(seed, regime)
    reference = schedule_trace(corpus, seed)
    rng = Random(f'distraction-content-perturb:{seed}:{regime}')
    wrappers = [slot.incoming.prompt[0] for slot in corpus.stream]
    permuted = wrappers.copy()
    rng.shuffle(permuted)
    # Sample from outside the observed wrapper set, including for constant-wrapper cells.
    pool = sorted(set(range(corpus.tokenizer.size)) - set(wrappers))
    rekeyed = rng.choices(pool, k=len(wrappers))
    partitions = [slot.partition for slot in corpus.stream]
    shuffled_partitions = partitions.copy()
    rng.shuffle(shuffled_partitions)
    traces = {}
    changed = {}
    first_tokens = {record.prompt[0] for record in corpus.focus}
    positive_control = {}
    for name, tokens, labels in (
        ('wrapper-permutation', permuted, partitions),
        ('wrapper-rekey', rekeyed, partitions),
        ('partition-shuffle', wrappers, shuffled_partitions),
    ):
        stream = tuple(
            replace(slot, incoming=replace(slot.incoming, prompt=(token, *slot.incoming.prompt[1:])), partition=label)
            for slot, token, label in zip(corpus.stream, tokens, labels, strict=True)
        )
        traces[name] = schedule_trace(replace(corpus, stream=stream), seed)
        changed[name] = sum(a != b or c != d for a, b, c, d in zip(wrappers, tokens, partitions, labels, strict=True))
        positive_control[name] = sum(
            (a in first_tokens) != (b in first_tokens) for a, b in zip(wrappers, tokens, strict=True)
        )
        for budget, row in reference.items():
            assert traces[name][budget]['schedule_and_training_input_sha256'] == row['schedule_and_training_input_sha256']
            if name != 'partition-shuffle':
                assert traces[name][budget] == row

    boundary = None
    if regime == 'persistent':
        codec = AssertionCodec(corpus.tokenizer)
        claims = {}
        for index, slot in enumerate(corpus.stream):
            if slot.partition not in ('noise', 'novel_update'):
                continue
            entity, _ = codec.parse(slot.incoming.prompt)
            claim = claims.setdefault(entity, (slot.partition, index, [], set()))
            claim[2].append(index)
            claim[3].add(slot.incoming.answer)
        boundary = {
            str(multiple): {
                partition: [
                    {'first_arrival': first, 'arrivals': sum(i < limit for i in ids), 'answers': len(answers)}
                    for assigned, first, ids, answers in claims.values() if assigned == partition
                ]
                for partition in ('novel_update', 'noise')
            }
            for multiple in (5, 10) for limit in (multiple * len(corpus.focus),)
        }
        complement = {'novel_update': 'noise', 'noise': 'novel_update'}
        swapped = tuple(replace(slot, partition=complement.get(slot.partition, slot.partition)) for slot in corpus.stream)
        traces['boundary-role-swap'] = schedule_trace(replace(corpus, stream=swapped), seed)
        for budget, row in reference.items():
            counterpart = traces['boundary-role-swap'][budget]
            assert counterpart['schedule_and_training_input_sha256'] == row['schedule_and_training_input_sha256']
            for field in ('arrivals', 'used', 'admitted'):
                assert counterpart[field]['novel_update'] == row[field]['noise']
                assert counterpart[field]['noise'] == row[field]['novel_update']
    for name, settings in (
        ('anchor-off', replace(R10_SETTINGS, anchor_enabled=False)),
        ('view-merge-off', replace(R10_SETTINGS, merge_views=False)),
        ('contrast-off', replace(R10_SETTINGS, competing_entities=0)),
    ):
        traces[name] = schedule_trace(corpus, seed, settings)
    return {
        'reference': reference, 'traces': traces, 'changed': changed, 'first_token_changes': positive_control,
        'boundary': boundary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {
        'settings': asdict(R10_SETTINGS),
        'seeds': {str(seed): {regime: audit(seed, regime) for regime in REGIMES} for seed in args.seeds},
    }
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
