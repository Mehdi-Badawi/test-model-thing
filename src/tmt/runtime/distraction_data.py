"""MIT-licensed synthetic board meeting and party chatter fixtures."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from random import Random

from tmt.model.tokenizers import BPE


BUDGETS = (0, 1, 2, 5, 10)
RECORD_TEMPLATE = 'the record for {entity}: status is '
FOCUS_TEMPLATE = 'Memo note: ' + RECORD_TEMPLATE
PARTY_TEMPLATE = 'Party chat: ' + RECORD_TEMPLATE
PROBE_TEMPLATES = ('For the final, ' + RECORD_TEMPLATE, 'Review the archive: ' + RECORD_TEMPLATE)
ENDING = '.\n'

VALUES = tuple(
    f'{color}/{grade}'
    for color, grade in product(
        ('Amber', 'Bronze', 'Coral', 'Gold', 'Indigo', 'Jade', 'Pearl', 'Silver'),
        ('Fine', 'Ready', 'Set'),
    )
)
ENTITIES = {
    group: tuple(f'{group}{index:02d}' for index in range(size))
    for group, size in (('board', 24), ('party', 32), ('form', 16), ('demo', 24))
}


@dataclass(frozen=True)
class Fact:
    entity: str
    value: str
    alternative: str


@dataclass(frozen=True)
class Record:
    prompt: tuple[int, ...]
    answer: tuple[int, ...]
    ending: tuple[int, ...]

    @property
    def tokens(self) -> tuple[int, ...]:
        return self.prompt + self.answer + self.ending

    @property
    def target_tokens(self) -> int:
        return len(self.tokens) - 1


@dataclass(frozen=True)
class Slot:
    incoming: Record
    partition: str
    neutral: Record
    replay: Record | None = None


@dataclass(frozen=True)
class Corpus:
    tokenizer: BPE
    warmup: tuple[Record, ...]
    focus: tuple[Record, ...]
    stream: tuple[Slot, ...]
    salient: tuple[Fact, ...]
    updated: tuple[Fact, ...]
    noise_seen: tuple[Fact, ...]
    noise_unseen: tuple[Fact, ...]
    novel: Fact | None = None

    @property
    def focus_tokens(self) -> int:
        return sum(record.target_tokens for record in self.focus)


def make_tokenizer() -> BPE:
    # Fixed grammar lexemes keep the experiment small and all records equally costly.
    # The merges contain no fact associations, and neither exam wrapper is a lexeme.
    lexemes = (
        'Memo note: ', 'Party chat: ', 'the ', 'record ', 'for ', ': status is ', ENDING,
        *(word for value in VALUES for word in value.split('/')),
        *(entity for group in ENTITIES.values() for entity in group),
    )
    merges = {}
    for lexeme in lexemes:
        first, *rest = lexeme.encode('ascii')
        for byte in rest:
            pair = (first, byte)
            first = merges.setdefault(pair, 257 + len(merges))
    return BPE(merges)


def record_encoder(tokenizer: BPE):
    def record(template: str, entity: str, value: str) -> Record:
        prompt = template.format(entity=entity)
        encoded = Record(
            tuple(tokenizer.encode(prompt.encode('ascii'))),
            tuple(tokenizer.encode(value.encode('ascii'))),
            tuple(tokenizer.encode(ENDING.encode('ascii'))),
        )
        if (
            len(encoded.prompt) != 6 or len(encoded.answer) != 3 or len(encoded.ending) != 1
            or list(encoded.tokens) != tokenizer.encode((prompt + value + ENDING).encode('ascii'))
        ):
            raise RuntimeError('benchmark record changed token length or crossed an answer boundary')
        return encoded
    return record


def make_corpus(seed: int, focus_epochs: int, warmup_epochs: int) -> Corpus:
    rng = Random(seed)
    tokenizer = make_tokenizer()
    record = record_encoder(tokenizer)

    def shuffled(items):
        return rng.sample(items, len(items))

    board_values = shuffled(VALUES)
    # Rotate the answers within eight chosen facts without changing their marginal.
    updated_ids = shuffled(ENTITIES['board'])[:8]
    old_values = [board_values[ENTITIES['board'].index(entity)] for entity in updated_ids]
    refreshed = dict(zip(updated_ids, old_values[1:] + old_values[:1]))
    salient = tuple(
        Fact(entity, value, refreshed.get(entity, board_values[(index + 1) % len(board_values)]))
        for index, (entity, value) in enumerate(zip(ENTITIES['board'], board_values))
    )
    updated = tuple(Fact(fact.entity, fact.alternative, fact.value) for fact in salient if fact.entity in refreshed)
    party_ids = shuffled(ENTITIES['party'])
    noise_values = shuffled(VALUES)[:16]
    seen, unseen = (
        tuple(
            Fact(entity, value, values[(index + 1) % len(values)])
            for index, (entity, value) in enumerate(zip(entities, values, strict=True))
        )
        for entities, values in ((party_ids[:16], noise_values), (party_ids[16:], shuffled(noise_values)))
    )

    original = [record(FOCUS_TEMPLATE, fact.entity, fact.value) for fact in salient]
    shift = [record(FOCUS_TEMPLATE, fact.entity, fact.value) for fact in updated]
    noise = [record(PARTY_TEMPLATE, fact.entity, fact.value) for fact in seen]
    warmup_values = tuple(zip(ENTITIES['demo'], shuffled(VALUES)))
    warmup_templates = (FOCUS_TEMPLATE, PARTY_TEMPLATE)
    warmup = tuple(
        record(warmup_templates[(epoch + index) % 2], entity, value)
        for epoch in range(warmup_epochs)
        for index, (entity, value) in enumerate(shuffled(warmup_values))
    )
    focus = tuple(item for _ in range(focus_epochs) for item in shuffled(original))

    # In each 32-slot round, all eight shifts land in primary slots. This lets
    # replay replace alternate noise slots without reducing shift exposure.
    n_slots = BUDGETS[-1] * len(focus)
    stream = []
    while len(stream) < n_slots:
        primary_noise = shuffled(noise)[:8]
        primary = shuffled([(item, 'updated') for item in shift] + [(item, 'noise') for item in primary_noise])
        neutral = [
            (entity, value)
            for _ in range(2)
            for entity, value in zip(shuffled(ENTITIES['form']), shuffled(noise_values))
        ]
        rehearsals = shuffled(original)[:16]
        for index, ((incoming, partition), party, replay) in enumerate(zip(primary, shuffled(noise), rehearsals)):
            template = FOCUS_TEMPLATE if partition == 'updated' else PARTY_TEMPLATE
            stream.append(Slot(incoming, partition, record(template, *neutral[2 * index])))
            stream.append(Slot(party, 'noise', record(PARTY_TEMPLATE, *neutral[2 * index + 1]), replay))
    return Corpus(tokenizer, warmup, focus, tuple(stream[:n_slots]), salient, updated, seen, unseen)


def make_stress_corpus(corpus: Corpus) -> Corpus:
    """Swap chatter keys while preserving the arrival order and token budget."""
    record = record_encoder(corpus.tokenizer)
    revised = {fact.entity for fact in corpus.updated}
    stable = [fact for fact in corpus.salient if fact.entity not in revised]
    displaced, *chatter = corpus.noise_seen
    novel = replace(displaced, entity=ENTITIES['form'][0])
    # Rotate unchanged board answers so chatter presents conflicting values.
    familiar = tuple(
        Fact(fact.entity, following.value, fact.value)
        for fact, following in zip(stable[:-1], stable[1:], strict=True)
    )
    replacements = {
        record(PARTY_TEMPLATE, source.entity, source.value):
        (record(PARTY_TEMPLATE, target.entity, target.value), 'noise')
        for source, target in zip(chatter, familiar, strict=True)
    }
    replacements[record(PARTY_TEMPLATE, displaced.entity, displaced.value)] = (
        record(FOCUS_TEMPLATE, novel.entity, novel.value), 'novel',
    )
    stream = []
    for slot in corpus.stream:
        if slot.partition == 'noise':
            incoming, partition = replacements[slot.incoming]
            slot = replace(slot, incoming=incoming, partition=partition)
        stream.append(slot)
    return replace(corpus, stream=tuple(stream), noise_seen=familiar, novel=novel)
