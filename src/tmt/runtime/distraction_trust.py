"""Wave 25 trust-gated revision sleep with active unlearning of obsolete answers."""
from collections import Counter, deque
from dataclasses import replace
from itertools import product, zip_longest
from random import Random

from tmt.runtime import distraction_rev_control as wave24
from tmt.runtime.distraction_conflict import SUPPORT_CANDIDATES, batches, observations, run_matrix
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE, make_conflict_corpus
from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_gate import R8_SETTINGS, Prompt
from tmt.runtime.distraction_prose import DEV_SEEDS
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_revision import Observation, RevisionSleep
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, SleepConsolidation, train_record


BASE_COMMIT = '83d78608779934d65c4825b7ea23bae30d6aac1a'
HELD_OUT_SEEDS = (7101, 7112, 7123, 7134, 7145)
PRIOR_SEED_MAX = 6245
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}

MULTI = 'persistent-answer'
JUMPS = 'revision-jumps-mixed'
UNSIGNED = wave24.UNSIGNED
SPOOFED = wave24.SPOOFED
UNSIGNED_EDIT = wave24.UNSIGNED_EDIT
SPOOF_EDIT = wave24.SPOOF_EDIT
SPOOF_ROW = wave24.SPOOF_ROW
JUMP_SIZES = (1, 2, 5)
JUMP2_EDIT = 'jump2_edit'
JUMP5_EDIT = 'jump5_edit'
JUMP_PARTITIONS = {2: JUMP2_EDIT, 5: JUMP5_EDIT}
JUMP_PANELS = {2: 'jump2_target', 5: 'jump5_target'}
AUDIT_PARTITIONS = (*wave24.AUDIT_PARTITIONS, *JUMP_PARTITIONS.values())
WRONG_PARTITIONS = wave24.WRONG_PARTITIONS
EDIT_PARTITIONS = (*wave24.EDIT_PARTITIONS, *JUMP_PARTITIONS.values())

AWARE = 'R8-RevAware'
R11 = 'R11'
BOUNDED = 'R11-Bounded'
GATE = 'R12-GateOnly'
TRUST = 'R12-TrustUnlearn'
SUPPRESS = 'R12-Suppress'
ARMS = (AWARE, R11, BOUNDED, GATE, TRUST, SUPPRESS)
REGIMES = (FRESH, REPEATED, SINGLE, MULTI, JUMPS, UNSIGNED, SPOOFED)
CASES = dict.fromkeys(REGIMES, ARMS)

MINIMUM_SUPPORT = wave24.MINIMUM_SUPPORT
# The three constants below are frozen from the development calibrations in the preregistration.
MAX_JUMP = 8
UNSIGNED_SUPPORT = 2
SUPPRESS_WEIGHT = 0.0
# R12-Suppress is a held-out ablation of counter-conditioning at the dev candidate with the lowest obsolete rate.
ABLATION_WEIGHT = 1.0
MAX_JUMP_CANDIDATES = (1, 2, 4, 8, 16)
UNSIGNED_CANDIDATES = (0, 2, 3)
SUPPRESS_CANDIDATES = (0.0, 0.5, 1.0, 2.0)
AMBIGUITY_COUNT = 2


def validate_seed(split, seed):
    if split not in SEEDS or type(seed) is not int or seed not in SEEDS[split]:
        raise ValueError('seed must belong to the requested Wave 25 split')
    if split == 'held-out' and seed <= PRIOR_SEED_MAX:
        raise ValueError('held-out seeds must exceed every earlier held-out seed')


class TrustGate:
    """Commit a verified revision only after quorum, within a bounded jump horizon.

    A signed observation is the tuple (prompt, revision, answer). A head advances to a revision up to
    ``max_jump`` above the committed head once at least ``minimum_support`` identical signed observations
    sit in the causal window, so one forged mark never moves it and an expired mark leaves no trace. An
    unsigned observation can be admitted by text corroboration alone when no verified head contradicts it.
    """

    def __init__(self, focus: tuple[Record, ...], minimum_support: int, *, max_jump: int, unsigned_support: int):
        if minimum_support < 1 or type(max_jump) is not int or max_jump < 1 or unsigned_support < 0:
            raise ValueError('invalid trust gate settings')
        self.minimum_support = minimum_support
        self.max_jump = max_jump
        self.unsigned_support = unsigned_support
        self.focus = {record.prompt: record.answer for record in focus}
        self.heads: dict[Prompt, tuple[int, tuple[int, ...] | None]] = {
            prompt: (0, answer) for prompt, answer in self.focus.items()
        }
        self.superseded: dict[Prompt, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self.arrivals: deque[Observation] = deque()
        self.support: Counter[Observation] = Counter()
        self.unsigned: Counter[tuple[Prompt, tuple[int, ...]]] = Counter()
        # Verified revision-zero echoes of the cached focus answer show the source still serves the old value.
        self.echo: Counter[Prompt] = Counter()

    @staticmethod
    def bump(table: Counter, key, delta: int) -> None:
        table[key] += delta
        if not table[key]:
            del table[key]

    def count(self, item: Observation, delta: int) -> None:
        prompt, answer = item.record.prompt, item.record.answer
        if item.revision is None:
            self.bump(self.unsigned, (prompt, answer), delta)
            return
        self.bump(self.support, item, delta)
        if item.revision == 0 and self.focus.get(prompt) == answer:
            self.bump(self.echo, prompt, delta)

    def observe(self, item: Observation) -> None:
        self.arrivals.append(item)
        self.count(item, 1)
        if len(self.arrivals) > R8_SETTINGS.window_arrivals:
            self.count(self.arrivals.popleft(), -1)

    def commit(self) -> None:
        quorum: dict[Prompt, list[Observation]] = {}
        for item, support in self.support.items():
            if support >= self.minimum_support:
                quorum.setdefault(item.record.prompt, []).append(item)
        for prompt, items in quorum.items():
            revision, answer = self.heads.get(prompt, (0, None))
            newer = [item for item in items if revision < item.revision <= revision + self.max_jump]
            if newer:
                top = max(item.revision for item in newer)
                answers = {item.record.answer for item in newer if item.revision == top}
                revision, answer = top, answers.pop() if len(answers) == 1 else None
            elif answer is not None and any(item.revision == revision and item.record.answer != answer for item in items):
                answer = None
            else:
                continue
            self.heads[prompt] = revision, answer
            old = self.focus.get(prompt)
            if revision > 0 and answer is not None and old is not None and answer != old:
                self.superseded[prompt] = old, answer
            else:
                self.superseded.pop(prompt, None)

    def unsigned_ok(self, prompt: Prompt, answer: tuple[int, ...]) -> bool:
        if not self.unsigned_support or self.unsigned[prompt, answer] < self.unsigned_support:
            return False
        if any(other_prompt == prompt and other != answer and count >= AMBIGUITY_COUNT
               for (other_prompt, other), count in self.unsigned.items()):
            return False
        revision, verified = self.heads.get(prompt, (0, None))
        if verified is None:
            return False
        # A verified revision outranks text. Without one, text may revise only a focus key whose verified
        # channel still echoes the cached answer, and it may never merely repeat that answer.
        return answer == verified if revision > 0 else answer != verified and self.echo[prompt] > 0

    def eligible(self, item: Observation) -> bool:
        record = item.record
        if item.revision is None:
            return self.unsigned_ok(record.prompt, record.answer)
        return (
            self.heads.get(record.prompt) == (item.revision, record.answer)
            and self.support[item] >= self.minimum_support
            and (item.revision != 0 or record.prompt not in self.focus)
        )

    def select(self, batch: tuple[Observation, ...]) -> tuple[int, ...]:
        # The whole cycle arrives before its paid wake phase, as in R8 and R11.
        for item in batch:
            self.observe(item)
        self.commit()
        return tuple(index for index, item in enumerate(batch) if self.eligible(item))


class TrustSleep(SleepConsolidation):
    """R11's write rule behind the trust gate, optionally unlearning each verified supersession."""

    def __init__(self, teacher, focus, seed, *, unlearn: bool, suppress_weight: float = 0.0,
                 max_jump: int = MAX_JUMP, unsigned_support: int = UNSIGNED_SUPPORT):
        super().__init__(teacher, focus, seed, gated=False)
        self.gate = TrustGate(self.focus, MINIMUM_SUPPORT, max_jump=max_jump, unsigned_support=unsigned_support)
        self.unlearn = unlearn
        self.suppress_weight = suppress_weight
        self.stats: Counter[str] = Counter()

    def train_cycle(self, model, observed: tuple[Observation, ...]):
        if len(observed) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        plan, _, _ = self.draw_plan(self.gate.select(observed), gate_wake=True)
        incoming = tuple(item.record for item in observed)
        return plan, self.train_wake(model, incoming, plan), self.train_sleep(model, incoming, plan)

    def train_verified(self, model, record: Record, replacement: bool = False) -> int:
        """Train an answer the quorum gate superseded, penalizing the cached obsolete token."""
        old, _ = self.gate.superseded[record.prompt]
        self.stats['replaced_replays' if replacement else 'suppressed_incoming'] += 1
        self.stats['suppressed_steps'] += 1
        return train_record(model, record, suppress=(old[0], self.suppress_weight))

    def incoming_update(self, model, record: Record) -> int:
        supersession = self.gate.superseded.get(record.prompt)
        if self.unlearn and supersession and record.answer == supersession[1]:
            return self.train_verified(model, record)
        return train_record(model, record)

    def replay(self, model, focus: Record) -> int:
        supersession = self.gate.superseded.get(focus.prompt)
        if self.unlearn and supersession:
            # Evict the cached obsolete record from the replay pool and replace it with the verified answer.
            # The frozen teacher still holds the old value, so the replacement trains without distillation.
            return self.train_verified(model, replace(focus, answer=supersession[1]), replacement=True)
        return train_record(model, focus, teacher_log_probs=self.teacher.replay_targets(focus))

    def train_wake(self, model, incoming, plan):
        wake_updates = sum(self.replay_wake(model, focus) for focus in plan.wake_focus)
        return wake_updates + sum(self.incoming_update(model, incoming[index]) for index in plan.wake)

    def replay_wake(self, model, focus: Record) -> int:
        supersession = self.gate.superseded.get(focus.prompt)
        if self.unlearn and supersession:
            return self.train_verified(model, replace(focus, answer=supersession[1]), replacement=True)
        return train_record(model, focus)

    def train_sleep(self, model, incoming, plan):
        updates = 0
        for focus, index in zip_longest(plan.focus, plan.recent):
            updates += self.replay(model, focus)
            if index is not None:
                updates += self.incoming_update(model, incoming[index])
        return updates


def make_jump_corpus(seed, warmup_epochs):
    """Contested-fresh with genuine edits whose verified revision jumps by +1, +2 or +5."""
    corpus = make_conflict_corpus(seed, FRESH, warmup_epochs)
    prompts = sorted({slot.incoming.prompt for slot in corpus.stream if slot.partition == 'updated'})
    shuffled = Random(f'wave25:jumps:{seed}').sample(prompts, len(prompts))
    jump = {prompt: JUMP_SIZES[index % len(JUMP_SIZES)] for index, prompt in enumerate(shuffled)}
    stream = list(corpus.stream)
    revisions = list(corpus.revisions)
    for index, slot in enumerate(stream):
        if slot.partition == 'updated' and jump[slot.incoming.prompt] > 1:
            size = jump[slot.incoming.prompt]
            stream[index] = replace(slot, partition=JUMP_PARTITIONS[size])
            revisions[index] = size
    panels = dict(corpus.panels)
    for size, name in JUMP_PANELS.items():
        panels[name] = tuple(
            fact for fact in corpus.panels['revised']
            if jump[prose_record(FOCUS, fact.entity, fact.value).prompt] == size
        )
    return replace(corpus, stream=tuple(stream), revisions=tuple(revisions), panels=panels)


def make_corpus(seed, regime, warmup_epochs):
    if regime not in CASES:
        raise ValueError(f'unknown Wave 25 regime: {regime}')
    if regime == JUMPS:
        return make_jump_corpus(seed, warmup_epochs)
    if regime in wave24.CASES:
        return wave24.make_corpus(seed, regime, warmup_epochs)
    return make_conflict_corpus(seed, regime, warmup_epochs)


def scheduler_for(arm, teacher, focus, seed):
    if arm == AWARE:
        return wave24.RevisionMetaSleep(teacher, focus, seed)
    if arm in (R11, BOUNDED):
        return RevisionSleep(teacher, focus, seed, MINIMUM_SUPPORT, max_advance=1 if arm == BOUNDED else None)
    if arm == GATE:
        return TrustSleep(teacher, focus, seed, unlearn=False)
    if arm == TRUST:
        return TrustSleep(teacher, focus, seed, unlearn=True, suppress_weight=SUPPRESS_WEIGHT)
    if arm == SUPPRESS:
        return TrustSleep(teacher, focus, seed, unlearn=True, suppress_weight=ABLATION_WEIGHT)
    name, _, weight = arm.partition('@')
    if name == TRUST and weight and float(weight) in SUPPRESS_CANDIDATES:
        # Development-only candidate arms for the suppression sweep.
        return TrustSleep(teacher, focus, seed, unlearn=True, suppress_weight=float(weight))
    raise ValueError(f'unknown Wave 25 arm: {arm}')


def train_cycle(arm, model, scheduler, slots, revisions):
    return scheduler.train_cycle(model, observations(slots, revisions))


def calibrate(seeds=DEV_SEEDS):
    """Count scheduler eligibility on development seeds for each gate setting."""
    if seeds != DEV_SEEDS:
        raise ValueError('Wave 25 calibration requires exactly the development seeds')
    totals = {}
    for seed, regime in product(seeds, REGIMES):
        validate_seed('dev', seed)
        corpus = make_corpus(seed, regime, 0)
        for support, jump, unsigned in product(SUPPORT_CANDIDATES, MAX_JUMP_CANDIDATES, UNSIGNED_CANDIDATES):
            admitted = totals.setdefault((support, jump, unsigned), Counter(dict.fromkeys(AUDIT_PARTITIONS, 0)))
            gate = TrustGate(corpus.focus, support, max_jump=jump, unsigned_support=unsigned)
            for slots, revisions in batches(corpus):
                admitted.update(slots[index].partition for index in gate.select(observations(slots, revisions)))

    def key(setting):
        counts = totals[setting]
        support, jump, unsigned = setting
        return (
            sum(counts[part] for part in (*WRONG_PARTITIONS, 'stale')),
            -sum(counts[part] for part in (*EDIT_PARTITIONS, 'novel_update')),
            -support, jump, -unsigned,
        )

    selected = min(totals, key=key)
    return {
        'seeds': seeds,
        'totals': {'/'.join(map(str, setting)): dict(counts) for setting, counts in totals.items()},
        'selected': dict(zip(('minimum_support', 'max_jump', 'unsigned_support'), selected, strict=True)),
    }


def run_seed(split, seed, progress, *, cases=CASES):
    validate_seed(split, seed)
    return {
        **run_matrix(seed, progress, cases, make_corpus, scheduler_for, train_cycle, partitions=AUDIT_PARTITIONS),
        'split': split, 'minimum_support': MINIMUM_SUPPORT, 'max_jump': MAX_JUMP,
        'unsigned_support': UNSIGNED_SUPPORT, 'suppress_weight': SUPPRESS_WEIGHT, 'ablation_weight': ABLATION_WEIGHT,
    }
