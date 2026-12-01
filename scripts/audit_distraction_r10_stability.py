"""Exercise the R10 stability gate with variable prefixes and a real leaky arm."""
from collections import Counter
from dataclasses import replace
from random import Random

from audit_distraction_r10 import REGIMES, corpus_for, schedule_trace, trace_scheduler
from tmt.runtime.distraction_benchmark import UNIFIED_ARMS
from tmt.runtime.distraction_content import STABLE_CONTENT_SETTINGS
from tmt.runtime.distraction_gate import UnifiedSleep


CHECKPOINTS = ('5', '10')
WRAPPER_INTERVENTIONS = ('single-token-rekey', 'variable-length-rekey')
INVARIANTS = (*WRAPPER_INTERVENTIONS, 'partition-shuffle')


def rekey(corpus, seed, *, variable_length=False):
    originals = {slot.incoming.prompt[0] for slot in corpus.stream}
    focus = {record.prompt[0] for record in corpus.focus}
    pool = sorted(set(range(corpus.tokenizer.size)) - originals - focus)
    rng = Random(f'distraction-r10-stability-rekey:{seed}')
    mapping = dict(zip(sorted(originals), rng.sample(pool, len(originals)), strict=True))
    lengths = [1 + index % 4 if variable_length else 1 for index in range(len(corpus.stream))]
    rng.shuffle(lengths)
    stream = []
    for slot, length in zip(corpus.stream, lengths, strict=True):
        old, *body = slot.incoming.prompt
        # Body lexemes can occur in the wrapper, including repeated openers.
        prefix = (mapping[old], *body[:length - 1])
        stream.append(replace(slot, incoming=replace(slot.incoming, prompt=(*prefix, *body))))
    return replace(corpus, stream=tuple(stream)), dict(sorted(Counter(lengths).items()))


def audit_cell(seed, regime):
    corpus = corpus_for(seed, regime)
    single, _ = rekey(corpus, seed)
    variable, lengths = rekey(corpus, seed, variable_length=True)
    labels = [slot.partition for slot in corpus.stream]
    Random(f'distraction-r10-stability-labels:{seed}:{regime}').shuffle(labels)
    relabeled = replace(corpus, stream=tuple(
        replace(slot, partition=label) for slot, label in zip(corpus.stream, labels, strict=True)
    ))
    malformed = replace(variable, stream=tuple(
        replace(slot, incoming=replace(slot.incoming, prompt=slot.incoming.prompt[:-1]))
        for slot in variable.stream
    ))
    variants = {
        'single-token-rekey': single,
        'variable-length-rekey': variable,
        'partition-shuffle': relabeled,
        'malformed': malformed,
    }
    if regime == 'persistent':
        opposite = {'novel_update': 'noise', 'noise': 'novel_update'}
        variants['boundary-role-swap'] = replace(corpus, stream=tuple(
            replace(slot, partition=opposite.get(slot.partition, slot.partition)) for slot in corpus.stream
        ))
    return {
        'reference': schedule_trace(corpus, seed, STABLE_CONTENT_SETTINGS),
        'traces': {name: schedule_trace(stream, seed, STABLE_CONTENT_SETTINGS) for name, stream in variants.items()},
        'variable_lengths': lengths,
        'changed_wrappers': {
            name: sum(
                old.incoming.prompt[0] != new.incoming.prompt[0]
                for old, new in zip(corpus.stream, variants[name].stream, strict=True)
            )
            for name in WRAPPER_INTERVENTIONS
        },
        'changed_labels': sum(slot.partition != label for slot, label in zip(corpus.stream, labels, strict=True)),
    }


def first_token_traces(seed):
    corpus = corpus_for(seed, 'hard-adversarial')
    rekeyed, _ = rekey(corpus, seed)
    return {
        name: trace_scheduler(stream, UnifiedSleep(None, stream.focus, seed, UNIFIED_ARMS['FirstToken']))
        for name, stream in (('reference', corpus), ('single-token-rekey', rekeyed))
    }


def audit_split(seeds):
    return {str(seed): {regime: audit_cell(seed, regime) for regime in REGIMES} for seed in seeds}
