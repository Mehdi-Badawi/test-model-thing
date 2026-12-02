"""MIT-licensed synthetic board meeting and party chatter fixtures."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from random import Random

from tmt.model.tokenizers import BPE


BUDGETS = (0, 1, 2, 5, 10)
ADVERSARIAL_BUDGETS = (0, 2, 5, 10)
ARRIVAL_PARTITIONS = ('updated', 'novel_update', 'noise', 'familiar_noise')
MIXED_PARTITIONS = (*ARRIVAL_PARTITIONS, 'standard_noise')
RECORD_TEMPLATE = 'the record for {entity}: status is '
PARAPHRASE_TEMPLATE = 'for the record {entity}: status is '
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
    novel: tuple[Fact, ...] = ()
    noise_familiar: tuple[Fact, ...] = ()
    noise_familiar_unseen: tuple[Fact, ...] = ()
    challenge_probes: tuple[tuple[str, Fact], ...] = ()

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


def make_corpus(
    seed: int, focus_epochs: int, warmup_epochs: int, *,
    matched_syntax: bool = False, adversarial: bool = False, mixed: bool = False,
) -> Corpus:
    rng = Random(seed)
    tokenizer = make_tokenizer()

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
    noise_template = FOCUS_TEMPLATE if matched_syntax else PARTY_TEMPLATE
    noise = [record(noise_template, fact.entity, fact.value) for fact in seen]
    warmup_values = tuple(zip(ENTITIES['demo'], shuffled(VALUES)))
    warmup_templates = (FOCUS_TEMPLATE, PARTY_TEMPLATE)
    warmup = tuple(
        record(warmup_templates[(epoch + index) % 2], entity, value)
        for epoch in range(warmup_epochs)
        for index, (entity, value) in enumerate(shuffled(warmup_values))
    )
    focus = tuple(item for _ in range(focus_epochs) for item in shuffled(original))
    if adversarial or mixed:
        return hard_stream(seed, tokenizer, record, warmup, focus, salient, updated, party_ids, original, mixed=mixed)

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
            template = FOCUS_TEMPLATE if partition == 'updated' else noise_template
            stream.append(Slot(incoming, partition, record(template, *neutral[2 * index])))
            stream.append(Slot(party, 'noise', record(noise_template, *neutral[2 * index + 1]), replay))
    return Corpus(tokenizer, warmup, focus, tuple(stream[:n_slots]), salient, updated, seen, unseen)


def paraphrase_stream(corpus: Corpus, seed: int) -> Corpus:
    """Use both content views for all cohorts with one shared outer wrapper."""
    rng = Random(f'distraction-content-views:{seed}')
    left_text, right_text = PARAPHRASE_TEMPLATE.split('{entity}')
    left = tuple(corpus.tokenizer.encode(left_text.encode('ascii')))
    right = tuple(corpus.tokenizer.encode(right_text.encode('ascii')))

    def rephrase(record: Record) -> Record:
        if not rng.getrandbits(1):
            return record
        entity = record.prompt[-2]
        prompt = (*record.prompt[:-5], *left, entity, *right)
        if len(prompt) != len(record.prompt):
            raise RuntimeError('paraphrase changed the target-token budget')
        return replace(record, prompt=prompt)

    return replace(corpus, stream=tuple(
        replace(slot, incoming=rephrase(slot.incoming), neutral=rephrase(slot.neutral))
        for slot in corpus.stream
    ))


def persistent_boundary(corpus: Corpus, seed: int) -> Corpus:
    """Assign opposite roles to persistent unknown claims independently of stream generation."""
    rng = Random(f'distraction-content-boundary:{seed}')
    novel = tuple(rng.sample(corpus.noise_seen, len(corpus.noise_seen) // 2))
    chatter = tuple(fact for fact in corpus.noise_seen if fact not in novel)
    entities = {tuple(corpus.tokenizer.encode(fact.entity.encode('ascii')))[0] for fact in novel}
    return replace(
        corpus,
        stream=tuple(
            replace(slot, partition='novel_update')
            if slot.incoming.prompt[-2] in entities else slot
            for slot in corpus.stream
        ),
        novel=novel,
        noise_seen=chatter,
        noise_unseen=tuple(Fact(fact.entity, fact.alternative, fact.value) for fact in chatter),
    )


def make_content_stress_corpus(seed: int, focus_epochs: int, warmup_epochs: int, condition: str) -> Corpus:
    if condition == 'paraphrase':
        return paraphrase_stream(make_corpus(seed, focus_epochs, warmup_epochs, adversarial=True), seed)
    if condition == 'persistent':
        return persistent_boundary(make_corpus(seed, focus_epochs, warmup_epochs, matched_syntax=True), seed)
    raise ValueError(f'unknown content stress condition {condition!r}')


def hard_stream(seed, tokenizer, record, warmup, focus, salient, updated, party_ids, original, *, mixed=False) -> Corpus:
    regime = 'mixed' if mixed else 'adversarial'
    rng = Random(f'{regime}-distraction:{seed}')
    updated = tuple(rng.sample(updated, 4))
    novel = tuple(Fact(entity, *rng.sample(VALUES, 2)) for entity in party_ids[:4])
    novel_chatter = party_ids[4:16]
    revised = {fact.entity: fact.value for fact in updated}
    current = {fact.entity: fact.value for fact in salient}
    familiar_chatter = (*revised, *rng.sample(sorted(current.keys() - revised.keys()), 8))
    variants = {}
    held_back = {}
    for entity in (*familiar_chatter, *novel_chatter):
        allowed = [value for value in VALUES if value not in (current.get(entity), revised.get(entity))]
        rng.shuffle(allowed)
        held_back[entity], *variants[entity] = allowed

    first_chatter = {}

    def chatter(cohort, partition, count):
        arrivals = []
        for entity in rng.sample(cohort, count):
            value = rng.choice(variants[entity])
            first_chatter.setdefault(entity, value)
            arrivals.append((record(FOCUS_TEMPLATE, entity, value), partition))
        return arrivals

    familiar_updates = [record(FOCUS_TEMPLATE, fact.entity, fact.value) for fact in updated]
    novel_updates = [record(FOCUS_TEMPLATE, fact.entity, fact.value) for fact in novel]
    standard = ()
    if mixed:
        standard_values = rng.sample(VALUES, 16)
        standard = tuple(
            Fact(entity, value, standard_values[(index + 1) % len(standard_values)])
            for index, (entity, value) in enumerate(zip(party_ids[16:], standard_values, strict=True))
        )
    standard_records = {record(PARTY_TEMPLATE, fact.entity, fact.value): fact for fact in standard}
    standard_seen = set()
    stream = []
    for block in range(BUDGETS[-1] * len(focus) // 24):
        familiar = chatter(familiar_chatter, 'familiar_noise', 6 if mixed else 9)
        unfamiliar = chatter(novel_chatter, 'noise', 6 if mixed else 9)
        if mixed:
            # Two facts per cohort recur every block; the other two alternate.
            # At 10x the sparse facts have the exposure of dense facts at 5x.
            revisions = [*familiar_updates[:2], familiar_updates[2 + block % 2]]
            additions = [*novel_updates[:2], novel_updates[2 + block % 2]]
            repeated_records = rng.sample(tuple(standard_records), 6)
            standard_seen.update(repeated_records)
            repeated = [(item, 'standard_noise') for item in repeated_records]
        else:
            revisions = rng.sample(familiar_updates, 3)
            additions = rng.sample(novel_updates, 3)
            repeated = []
        primary = [
            *((item, 'updated') for item in revisions),
            *((item, 'novel_update') for item in additions),
            *familiar[:3], *unfamiliar[:3],
        ]
        secondary = familiar[3:] + unfamiliar[3:] + repeated
        rng.shuffle(primary)
        rng.shuffle(secondary)
        for index, (incoming, partition) in enumerate(
            item for pair in zip(primary, secondary, strict=True) for item in pair
        ):
            neutral = record(FOCUS_TEMPLATE, rng.choice(ENTITIES['form']), rng.choice(VALUES))
            replay = rng.choice(original) if index % 2 else None
            stream.append(Slot(incoming, partition, neutral, replay))

    def probes(entities):
        return tuple(
            Fact(entity, first_chatter[entity], held_back[entity])
            for entity in entities if entity in first_chatter
        )

    def controls(facts):
        return tuple(Fact(fact.entity, fact.alternative, fact.value) for fact in facts)

    seen = probes(novel_chatter) + tuple(fact for item, fact in standard_records.items() if item in standard_seen)
    seen_familiar = probes(familiar_chatter)
    return Corpus(
        tokenizer, warmup, focus, tuple(stream), salient, updated, seen, controls(seen),
        novel, seen_familiar, controls(seen_familiar),
    )
