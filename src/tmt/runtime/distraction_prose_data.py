"""Synthetic planning prose with frequency-trained, word-boundary BPE."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random
import re

from tmt.model.tokenizers import BPE
from tmt.runtime.distraction_data import ARRIVAL_PARTITIONS, Fact, Record, Slot
from tmt.runtime.distraction_sleep import CYCLE_RECORDS


REGIMES = ('standard', 'high-entropy', 'persistent-answer')
FOCUS = 'Records confirm {entity} remains'
PROBE = 'Briefings confirm {entity} remains'
CHATTER = 'Rumors suggest {entity} seems'
ENDING = '.'
PANEL_SIZE = 64
VALUES = tuple(' viable feasible resilient reliable suitable secure accessible affordable practical stable promising fragile risky costly unsuitable unstable vulnerable uncertain impractical remote congested disputed understaffed unreliable'.split())
PLACES = tuple(
    stem + ending
    for stem, ending in product(
        'Alder Ash Birch Cedar Cherry Chestnut Elm Fir Hawthorn Hazel Holly Juniper Larch Laurel Linden Maple Oak Pine Poplar Rowan Spruce Sycamore Walnut Willow'.split(),
        'bank bay bend brook burn bury cliff cote crest dale den field ford gate glen grove haven hill holm land lea mere park ridge'.split(),
    )
)


@cache
def prose_tokenizer() -> BPE:
    # Fit on pooled unpaired words and prose scaffolds. Pairs never span a word
    # boundary, so neither a prompt/answer pair nor an entity assignment can merge.
    scaffolds = (
        'Records confirm the proposed location remains viable.',
        'Briefings confirm the proposed location remains suitable.',
        'Rumors suggest the proposed location seems unreliable.',
    )
    chunks = Counter(part for line in scaffolds for part in re.findall(r' ?[A-Za-z]+|[^A-Za-z ]', line))
    chunks.update(f' {word}' for word in (*PLACES, *VALUES))
    words = {tuple(word.encode('ascii')): count for word, count in chunks.items()}
    merges = []
    while True:
        pairs = Counter()
        for tokens, count in words.items():
            for pair in zip(tokens, tokens[1:]):
                pairs[pair] += count
        if not pairs:
            break
        pair = min(pairs, key=lambda candidate: (-pairs[candidate], candidate))
        merged = 257 + len(merges)
        merges.append(pair)
        updated = {}
        for tokens, count in words.items():
            output = []
            index = 0
            while index < len(tokens):
                if tokens[index:index + 2] == pair:
                    output.append(merged)
                    index += 2
                else:
                    output.append(tokens[index])
                    index += 1
            updated[tuple(output)] = count
        words = updated
    return BPE(merges)


@cache
def prose_record(template: str, entity: str, value: str) -> Record:
    tokenizer = prose_tokenizer()
    prompt = template.format(entity=entity)
    answer = ' ' + value
    record = Record(*(tuple(tokenizer.encode(text.encode('ascii'))) for text in (prompt, answer, ENDING)))
    if (
        (len(record.prompt), len(record.answer), len(record.ending)) != (4, 1, 1)
        or list(record.tokens) != tokenizer.encode((prompt + answer + ENDING).encode('ascii'))
    ):
        raise RuntimeError('prose record changed token cost or crossed a word boundary')
    return record


@dataclass(frozen=True)
class ProseCorpus:
    warmup: tuple[Record, ...]
    focus: tuple[Record, ...]
    panels: dict[str, tuple[Fact, ...]]
    stream: tuple[Slot, ...]
    revisions: tuple[int | None, ...] = ()


def make_prose_corpus(seed: int, regime: str, warmup_epochs: int, *, stream: bool = True) -> ProseCorpus:
    if regime not in REGIMES:
        raise ValueError(f'unknown prose regime: {regime}')
    rng = Random(f'prose-facts:{seed}')
    remaining = iter(rng.sample(PLACES, len(PLACES)))

    def facts(count: int) -> tuple[Fact, ...]:
        return tuple(Fact(next(remaining), *rng.sample(VALUES, 2)) for _ in range(count))

    unchanged = facts(2 * PANEL_SIZE)
    revised = facts(PANEL_SIZE)
    novel = facts(PANEL_SIZE)
    novel_chatter = facts(PANEL_SIZE)
    familiar_chatter = tuple(
        Fact(fact.entity, *rng.sample([v for v in VALUES if v not in (fact.value, fact.alternative)], 2))
        for fact in revised
    )
    demos = facts(PANEL_SIZE)
    neutral = facts(PANEL_SIZE)
    focus = tuple(prose_record(FOCUS, fact.entity, fact.value) for fact in (*unchanged, *revised))
    warmup = tuple(
        prose_record((FOCUS, PROBE, CHATTER)[(epoch + index) % 3], fact.entity, fact.value)
        for epoch in range(warmup_epochs)
        for index, fact in enumerate(rng.sample(demos, len(demos)))
    )
    panels = {
        'unchanged': unchanged,
        'revised': tuple(Fact(fact.entity, fact.alternative, fact.value) for fact in revised),
        'novel': novel,
        'familiar_chatter': familiar_chatter,
        'novel_chatter': novel_chatter,
    }
    if not stream:
        return ProseCorpus(warmup, focus, panels, ())

    order_rng = Random(f'prose-order:{seed}')
    chatter_rng = Random(f'prose-chatter:{seed}')
    neutral_rng = Random(f'prose-neutral:{seed}')
    orders = [order_rng.sample(range(PANEL_SIZE), PANEL_SIZE) for _ in range(2)]
    evidence = []
    visits = Counter()
    counts = (2, 3, 3, 4) if regime == 'persistent-answer' else (3, 3, 3, 3)
    for cycle in range(10 * len(focus) // CYCLE_RECORDS):
        pair = 2 * cycle % PANEL_SIZE
        batch = []
        for index in range(pair, pair + 2):
            familiar_index, novel_index = (order[index] for order in orders)
            edit = panels['revised'][familiar_index]
            addition = novel[novel_index]
            for fact, partition, count, revision in zip(
                (edit, addition, novel_chatter[novel_index], familiar_chatter[familiar_index]),
                ARRIVAL_PARTITIONS, counts, (1, 1, None, None), strict=True,
            ):
                noisy = partition in ('familiar_noise', 'noise')
                template = CHATTER if noisy and regime == 'standard' else FOCUS
                values = (fact.value,) * count
                if noisy and (regime == 'high-entropy' or (regime == 'persistent-answer' and partition == 'noise')):
                    excluded = {fact.value, fact.alternative}
                    if partition == 'familiar_noise':
                        excluded.update((edit.value, edit.alternative))
                    keep_first = not visits[fact.entity]
                    draws = chatter_rng.sample([value for value in VALUES if value not in excluded], count - keep_first)
                    values = (fact.value, *draws) if keep_first else tuple(draws)
                for value in values:
                    control = neutral_rng.choice(neutral)
                    batch.append((Slot(
                        prose_record(template, fact.entity, value), partition,
                        prose_record(template, control.entity, neutral_rng.choice(VALUES)),
                    ), revision))
                if noisy:
                    visits[fact.entity] += 1
        evidence.extend(order_rng.sample(batch, len(batch)))
    arrivals, revisions = zip(*evidence, strict=True)
    return ProseCorpus(warmup, focus, panels, arrivals, revisions)
