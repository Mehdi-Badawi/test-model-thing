"""Causal admission on canonical propositions for the synthetic distraction benchmark."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from random import Random

from tmt.model.tokenizers import BPE
from tmt.runtime.distraction_data import FOCUS_TEMPLATE, PARAPHRASE_TEMPLATE, RECORD_TEMPLATE, Record
from tmt.runtime.distraction_gate import Pair, PairRecurrence, PairRecurrenceSettings
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, SleepConsolidation, SleepPlan


class AssertionCodec:
    """Parse either record-body grammar and render the canonical training record."""

    def __init__(self, tokenizer: BPE):
        def pattern(template: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
            left, right = template.split('{entity}')
            return tuple(tokenizer.encode(left.encode('ascii'))), tuple(tokenizer.encode(right.encode('ascii')))

        self.bodies = tuple(pattern(template) for template in (RECORD_TEMPLATE, PARAPHRASE_TEMPLATE))
        self.canonical = pattern(FOCUS_TEMPLATE)

    def parse(self, prompt: tuple[int, ...]) -> tuple[int, int]:
        for view, (left, right) in enumerate(self.bodies):
            tail = prompt[-(len(left) + 1 + len(right)):]
            if (
                len(tail) == len(left) + 1 + len(right)
                and tail[:len(left)] == left and tail[-len(right):] == right
            ):
                return tail[len(left)], view
        raise ValueError('invalid synthetic assertion body')

    def render(self, record: Record, entity: int) -> Record:
        left, right = self.canonical
        return replace(record, prompt=(*left, entity, *right))


@dataclass(frozen=True)
class ContentSettings:
    window_arrivals: int = 240
    anchored_minimum: int = 5
    anchored_share: float = 0.30
    anchored_lead: int = 2
    novel_minimum: int = 8
    novel_share: float = 0.80
    cross_view_minimum: int = 2
    competing_entities: int = 4
    wake_limit: int = 6
    recent_limit: int = 3
    anchor_enabled: bool = True
    merge_views: bool = True


R10_SETTINGS = ContentSettings()


class ContentConsistency:
    """Track evidence for an entity and its current candidate answer in a bounded window."""

    def __init__(self, codec: AssertionCodec, focus: tuple[Record, ...], settings: ContentSettings):
        self.codec = codec
        self.settings = settings
        self.anchors = {codec.parse(record.prompt)[0]: record.answer for record in focus}
        self.counts = PairRecurrence(PairRecurrenceSettings(settings.window_arrivals))
        self.views: deque[tuple[Pair, int]] = deque(maxlen=settings.window_arrivals)

    def observe(self, record: Record) -> tuple[int, bool]:
        entity, view = self.codec.parse(record.prompt)
        key = (entity,) if self.settings.merge_views else (entity, view)
        pair = key, record.answer
        self.counts.observe(pair)
        self.views.append((pair, view))
        count = self.counts.pairs[pair]
        share = count / self.counts.prompts[key]
        if self.settings.anchor_enabled and entity in self.anchors:
            if count < self.settings.anchored_minimum or share < self.settings.anchored_share:
                return entity, False
            competitor = max(
                (hits for (prompt, answer), hits in self.counts.pairs.items() if prompt == key and answer != record.answer),
                default=0,
            )
            return entity, count - competitor >= self.settings.anchored_lead
        if share < self.settings.novel_share:
            return entity, False
        minimum = self.settings.cross_view_minimum
        if self.settings.merge_views and count >= 2 * minimum:
            views = Counter(prior_view for prior_pair, prior_view in self.views if prior_pair == pair)
            if sum(hits >= minimum for hits in views.values()) >= 2:
                return entity, True
        if count < self.settings.novel_minimum:
            return entity, False
        # A single stable answer establishes consistency only when inconsistent
        # alternatives are observable among other unfamiliar entities.
        alternatives: dict[int, set[tuple[int, ...]]] = defaultdict(set)
        for prompt, answer in self.counts.pairs:
            neighbor = prompt[0]
            if neighbor != entity and neighbor not in self.anchors:
                alternatives[neighbor].add(answer)
        return entity, sum(len(variants) > 1 for variants in alternatives.values()) >= self.settings.competing_entities


class ContentSleep(SleepConsolidation):
    """Train on canonical assertions and replay only current focus claims."""

    def __init__(
        self, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int,
        codec: AssertionCodec, settings: ContentSettings = R10_SETTINGS,
        *, normalize_training: bool = True,
    ):
        super().__init__(teacher, focus, seed, gated=False)
        self.settings = settings
        self.codec = codec
        self.normalize_training = normalize_training
        self.gate = ContentConsistency(codec, self.focus, settings)
        self.focus_entities = {record: codec.parse(record.prompt)[0] for record in self.focus}
        self.superseded: set[int] = set()
        self.replay_rng = Random(f'distraction-content-replay:{seed}')

    def plan(self, incoming: tuple[Record, ...]) -> SleepPlan:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        observed = tuple(self.gate.observe(record) for record in incoming)
        eligible = tuple(index for index, (_, allowed) in enumerate(observed) if allowed)
        plan, _, _ = self.draw_plan(
            eligible, gate_wake=True, wake_limit=self.settings.wake_limit, recent_limit=self.settings.recent_limit,
        )
        for index in (*plan.wake, *plan.recent):
            entity = observed[index][0]
            if entity in self.gate.anchors:
                if incoming[index].answer == self.gate.anchors[entity]:
                    self.superseded.discard(entity)
                else:
                    self.superseded.add(entity)
        pool = tuple(record for record in self.focus if self.focus_entities[record] not in self.superseded)
        if not self.superseded or not pool:
            return plan
        return replace(
            plan,
            wake_focus=self.fill_replay(plan.wake_focus, pool),
            focus=self.fill_replay(plan.focus, pool),
        )

    def fill_replay(self, draw: tuple[Record, ...], pool: tuple[Record, ...]) -> tuple[Record, ...]:
        replay = [record for record in draw if record in pool]
        unused = tuple(record for record in pool if record not in replay)
        missing = len(draw) - len(replay)
        distinct = min(missing, len(unused))
        replacements = iter(self.replay_rng.sample(unused, distinct) + self.replay_rng.choices(pool, k=missing - distinct))
        return tuple(record if record in pool else next(replacements) for record in draw)

    def train_cycle(self, model, incoming):
        plan = self.plan(incoming)
        training = tuple(self.training_record(record) for record in incoming)
        return plan, self.train_wake(model, training, plan), self.train_sleep(model, training, plan)

    def training_record(self, record: Record) -> Record:
        if not self.normalize_training:
            return record
        entity, _ = self.codec.parse(record.prompt)
        return self.codec.render(record, entity)
