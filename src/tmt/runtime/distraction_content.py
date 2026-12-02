"""Causal admission on canonical propositions for the synthetic distraction benchmark."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from random import Random

from tmt.model.tokenizers import BPE
from tmt.runtime.distraction_data import FOCUS_TEMPLATE, PARAPHRASE_TEMPLATE, RECORD_TEMPLATE, Record
from tmt.runtime.distraction_gate import Pair, PairRecurrence, PairRecurrenceSettings
from tmt.runtime.distraction_sleep import (
    CYCLE_RECORDS, RECENT_REPLAYS, WAKE_RECORDS, FocusTeacher, SleepConsolidation, SleepPlan,
)


class AssertionCodec:
    """Parse either record-body grammar and render the canonical training record."""

    def __init__(self, tokenizer: BPE):
        def pattern(template: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
            left, right = template.split('{entity}')
            return tuple(tokenizer.encode(left.encode('ascii'))), tuple(tokenizer.encode(right.encode('ascii')))

        self.bodies = tuple(pattern(template) for template in (RECORD_TEMPLATE, PARAPHRASE_TEMPLATE))
        self.canonical = pattern(FOCUS_TEMPLATE)

    def parse(self, prompt: tuple[int, ...]) -> tuple[int, int] | None:
        for view, (left, right) in enumerate(self.bodies):
            tail = prompt[-(len(left) + 1 + len(right)):]
            if (
                len(tail) == len(left) + 1 + len(right)
                and tail[:len(left)] == left and tail[-len(right):] == right
            ):
                return tail[len(left)], view
        return None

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


@dataclass(frozen=True)
class StableContentSettings(ContentSettings):
    wake_limit: int = WAKE_RECORDS
    recent_limit: int = RECENT_REPLAYS
    coverage_cycles: int = 32
    coverage_minimum: int = 23
    periodic_minimum: int = 12
    crowded_minimum: int = 6
    balanced_replay: bool = True
    stream_lr_scale: float = 0.60


STABLE_CONTENT_SETTINGS = StableContentSettings()


class ContentConsistency:
    """Track evidence for an entity and its current candidate answer in a bounded window."""

    def __init__(
        self, codec: AssertionCodec, focus: tuple[Record, ...], settings: ContentSettings,
        *, cadence_enabled: bool = True,
    ):
        self.codec = codec
        self.settings = settings
        self.cadence_enabled = cadence_enabled
        self.anchors = {
            parsed[0]: record.answer for record in focus if (parsed := codec.parse(record.prompt)) is not None
        }
        self.counts = PairRecurrence(PairRecurrenceSettings(settings.window_arrivals))
        self.views: deque[tuple[Pair, int] | None] = deque(maxlen=settings.window_arrivals)
        self.arrival = 0
        self.cycle_observations: deque[tuple[int, Pair]] = deque()

    def observe(self, record: Record) -> tuple[int | None, bool]:
        cycle = self.arrival // CYCLE_RECORDS
        self.arrival += 1
        settings = self.settings
        timed = self.cadence_enabled and isinstance(settings, StableContentSettings)
        if timed:
            horizon = max(settings.coverage_cycles, 2 * settings.periodic_minimum)
            while self.cycle_observations and self.cycle_observations[0][0] <= cycle - horizon:
                self.cycle_observations.popleft()
        parsed = self.codec.parse(record.prompt)
        if parsed is None:
            self.counts.advance(None)
            self.views.append(None)
            return None, False
        entity, view = parsed
        key = (entity,) if self.settings.merge_views else (entity, view)
        pair = key, record.answer
        self.counts.advance(pair)
        self.views.append((pair, view))
        if timed:
            self.cycle_observations.append((cycle, pair))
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
            views = Counter(item[1] for item in self.views if item is not None and item[0] == pair)
            if sum(hits >= minimum for hits in views.values()) >= 2:
                return entity, True
        if count < settings.novel_minimum and not timed:
            return entity, False
        # A single stable answer establishes consistency only when inconsistent
        # alternatives are observable among other unfamiliar entities.
        alternatives: dict[int, set[tuple[int, ...]]] = defaultdict(set)
        for prompt, answer in self.counts.pairs:
            neighbor = prompt[0]
            if neighbor != entity and neighbor not in self.anchors:
                alternatives[neighbor].add(answer)
        if sum(len(variants) > 1 for variants in alternatives.values()) < settings.competing_entities:
            return entity, False
        # Crowds of individually consistent unfamiliar claims make a high pair
        # share weak evidence. Demand recurrence across cycles in that setting.
        if timed and sum(
            len(alternatives.get(prompt[0], ())) == 1 and hits >= 2
            for prompt, hits in self.counts.prompts.items() if prompt != key
        ) >= settings.crowded_minimum:
            return entity, self.recurrent_cycles(pair, cycle, settings)
        return entity, count >= settings.novel_minimum

    def recurrent_cycles(self, pair: Pair, cycle: int, settings: StableContentSettings) -> bool:
        occupied = {seen for seen, candidate in self.cycle_observations if candidate == pair}
        if cycle + 1 >= settings.coverage_cycles:
            if sum(seen > cycle - settings.coverage_cycles for seen in occupied) >= settings.coverage_minimum:
                return True
        # A sparse but regular assertion can recur on alternating cycles.
        return any(
            all(cycle - stride * offset in occupied for offset in range(settings.periodic_minimum))
            for stride in (1, 2)
        )


class ContentSleep(SleepConsolidation):
    """Train on canonical assertions and replay only current focus claims."""

    def __init__(
        self, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int,
        codec: AssertionCodec, settings: ContentSettings = R10_SETTINGS,
        *, normalize_training: bool = True, cadence_enabled: bool = True,
    ):
        super().__init__(teacher, focus, seed, gated=False)
        self.settings = settings
        self.codec = codec
        self.normalize_training = normalize_training
        self.gate = ContentConsistency(codec, self.focus, settings, cadence_enabled=cadence_enabled)
        self.focus_entities = {
            record: parsed[0] for record in self.focus if (parsed := codec.parse(record.prompt)) is not None
        }
        self.superseded: set[int] = set()
        self.replay_rng = Random(f'distraction-content-replay:{seed}')
        self.replay_order = deque(self.replay_rng.sample(self.focus, len(self.focus))) if (
            isinstance(settings, StableContentSettings) and settings.balanced_replay
        ) else None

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
        pool = tuple(record for record in self.focus if self.focus_entities.get(record) not in self.superseded)
        if self.replay_order is not None:
            # Cover every remaining anchor in sleep before drawing it again.
            # Wake filling keeps the paired random schedule.
            pool = pool or self.focus
            ordered = [record for record in self.replay_order if record in pool]
            focus = tuple(ordered[index % len(ordered)] for index in range(len(plan.focus)))
            self.replay_order = deque(record for record in self.replay_order if record not in focus)
            self.replay_order.extend(dict.fromkeys(focus))
            return replace(plan, focus=focus, wake_focus=self.fill_replay(plan.wake_focus, pool))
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
        selected = set(plan.wake).union(plan.recent)
        training = tuple(self.training_record(record) if index in selected else record for index, record in enumerate(incoming))
        return plan, self.train_wake(model, training, plan), self.train_sleep(model, training, plan)

    def training_record(self, record: Record) -> Record:
        if not self.normalize_training:
            return record
        parsed = self.codec.parse(record.prompt)
        return self.codec.render(record, parsed[0]) if parsed is not None else record
