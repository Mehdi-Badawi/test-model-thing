"""Wave 27 R12b unchanged-fact preservation for trust-gated active unlearning."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
import json
from random import Random
from time import perf_counter

from tmt.runtime import distraction_trust as wave25
from tmt.runtime.distraction_benchmark import ModelState, SleepAudit
from tmt.runtime.distraction_conflict import AUDIT_CYCLES, BUDGETS, audit_schedule, batches, observations
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE
from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, BaseSettings, evaluate_panels, filtering_metrics, new_prose_model, train_focus,
)
from tmt.runtime.distraction_prose_data import make_prose_corpus, prose_tokenizer
from tmt.runtime.distraction_revision import Observation, RevisionSleep
from tmt.runtime.distraction_sleep import (
    CYCLE_RECORDS, KL_WEIGHT, FocusTeacher, SleepPlan, train_record,
)
from tmt.runtime.distraction_trust import (
    AUDIT_PARTITIONS, MAX_JUMP, MINIMUM_SUPPORT, MULTI, SPOOF_EDIT, SPOOF_ROW, SPOOFED, UNSIGNED,
    UNSIGNED_EDIT, UNSIGNED_SUPPORT, WRONG_PARTITIONS, TrustSleep, make_corpus,
)


BASE_COMMIT = '2cd7c4ba452caa9dd575b81019e60971fee413aa'
HELD_OUT_SEEDS = (26501, 26512, 26523, 26534, 26545)
PRIOR_SEED_MAX = 7145
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}

REGIMES = (FRESH, REPEATED, SINGLE, MULTI, SPOOFED, UNSIGNED)
CALIBRATION_REGIMES = (FRESH, REPEATED, SINGLE, SPOOFED)

R11 = 'R11'
R12 = 'R12'
R12B_FLOOR = 'R12b-FloorOnly'
R12B = 'R12b-Preserve'
ARMS = (R11, R12, R12B_FLOOR, R12B)
CASES = dict.fromkeys(REGIMES, ARMS)

# Exact serialized state overhead cap for balanced-coverage queues (indices 0..191 only, zero extra records).
MAX_PRESERVATION_STATE_BYTES = 2048

# Preregistered dev candidate grid: (sleep_floor_num, sleep_floor_den, kl_weight).
# All candidates use wake_floor = 1/1 (100% unsuperseded wake backfill), wake_kl = True, balanced = True.
PRESERVATION_CANDIDATES: tuple[tuple[int, int, float], ...] = (
    (1, 2, 2.0),
    (1, 2, 3.0),
    (2, 3, 1.0),
    (2, 3, 2.0),
    (2, 3, 3.0),
)

# Frozen from strict dev-seed (11, 22, 33) calibration before the freeze commit.
FROZEN_SLEEP_FLOOR = (2, 3)
FROZEN_WAKE_FLOOR = (1, 1)
FROZEN_KL_WEIGHT = 2.0
FROZEN_WAKE_KL = True
FROZEN_BALANCED = True

STATS_KEYS = (
    'replaced_replays',
    'suppressed_incoming',
    'suppressed_steps',
    'sleep_focus_slots',
    'sleep_unsuperseded_replays',
    'sleep_superseded_replays',
    'wake_focus_slots',
    'wake_unsuperseded_replays',
    'wake_superseded_replays',
    'sleep_kl_replays',
    'wake_kl_replays',
    'floor_violations',
    'replay_pool_bytes',
    'max_preservation_state_bytes',
)


@dataclass(frozen=True)
class PreservationConfig:
    sleep_floor_num: int = FROZEN_SLEEP_FLOOR[0]
    sleep_floor_den: int = FROZEN_SLEEP_FLOOR[1]
    wake_floor_num: int = FROZEN_WAKE_FLOOR[0]
    wake_floor_den: int = FROZEN_WAKE_FLOOR[1]
    wake_kl: bool = FROZEN_WAKE_KL
    kl_weight: float = FROZEN_KL_WEIGHT
    balanced: bool = FROZEN_BALANCED

    def __post_init__(self):
        for name, num, den in (
            ('sleep_floor', self.sleep_floor_num, self.sleep_floor_den),
            ('wake_floor', self.wake_floor_num, self.wake_floor_den),
        ):
            if type(num) is not int or type(den) is not int or den < 1 or not 0 <= num <= den:
                raise ValueError(f'{name} must be an exact rational in [0, 1]')
        if self.kl_weight < 0:
            raise ValueError('kl_weight must be nonnegative')

    @staticmethod
    def required_unchanged(count: int, num: int, den: int) -> int:
        if count <= 0 or num <= 0:
            return 0
        return (num * count + den - 1) // den

    def label(self) -> str:
        return f'{R12B}@{self.sleep_floor_num}/{self.sleep_floor_den}:{self.kl_weight:g}'


def candidate_arm_name(num: int, den: int, kl_weight: float) -> str:
    return PreservationConfig(sleep_floor_num=num, sleep_floor_den=den, kl_weight=kl_weight).label()


def validate_seed(split: str, seed: int) -> None:
    if split not in SEEDS or type(seed) is not int or seed not in SEEDS[split]:
        raise ValueError('seed must belong to the requested Wave 27 split')
    if split == 'held-out' and seed <= PRIOR_SEED_MAX:
        raise ValueError('held-out seeds must exceed every earlier held-out seed')


def serialized_focus_bytes(focus: tuple[Record, ...]) -> int:
    payload = [[list(r.prompt), list(r.answer), list(r.ending)] for r in focus]
    return len(json.dumps(payload, separators=(',', ':')).encode('utf-8'))


def zero_preservation_stats(focus: tuple[Record, ...]) -> dict[str, int]:
    stats = dict.fromkeys(STATS_KEYS, 0)
    stats['replay_pool_bytes'] = serialized_focus_bytes(focus)
    return stats


class PreservationSleep(TrustSleep):
    """Trust-gated active unlearning with causal unchanged replay floor, balanced coverage, and KL anchoring."""

    def __init__(
        self,
        teacher: FocusTeacher,
        focus: tuple[Record, ...],
        seed: int,
        config: PreservationConfig | None = None,
        *,
        max_jump: int = MAX_JUMP,
        unsigned_support: int = UNSIGNED_SUPPORT,
    ):
        super().__init__(
            teacher, focus, seed, unlearn=True, suppress_weight=0.0,
            max_jump=max_jump, unsigned_support=unsigned_support,
        )
        self.config = PreservationConfig() if config is None else config
        # Dedicated RNG keeps self.rng and self.wake_focus_rng identical to R11/R12 for wake/recent selection.
        self.strat_rng = Random(f'wave27-preservation:{seed}')
        self.unsup_queue: deque[int] = deque()
        self.sup_queue: deque[int] = deque()
        self.seen_superseded: set[int] = set()
        self.stats = Counter(zero_preservation_stats(self.focus))

    def preservation_state_bytes(self) -> int:
        payload = {
            'u': list(self.unsup_queue),
            's': list(self.sup_queue),
            'k': sorted(self.seen_superseded),
        }
        return len(json.dumps(payload, separators=(',', ':')).encode('utf-8'))

    def verify_state_cap(self) -> int:
        size = self.preservation_state_bytes()
        if (
            len(self.unsup_queue) > len(self.focus)
            or len(self.sup_queue) > len(self.focus)
            or len(self.seen_superseded) > len(self.focus)
            or size > MAX_PRESERVATION_STATE_BYTES
        ):
            raise RuntimeError(f'preservation state exceeded serialized byte cap ({size} > {MAX_PRESERVATION_STATE_BYTES})')
        if size > self.stats['max_preservation_state_bytes']:
            self.stats['max_preservation_state_bytes'] = size
        return size

    def _sync_superseded(self) -> None:
        # Strictly causal: enqueue newly committed superseded focus indices without touching partition labels.
        new_indices = [
            index for index, record in enumerate(self.focus)
            if record.prompt in self.gate.superseded and index not in self.seen_superseded
        ]
        if new_indices:
            self.strat_rng.shuffle(new_indices)
            for index in new_indices:
                self.seen_superseded.add(index)
                self.sup_queue.appendleft(index)
        # Drop any index whose key was later fenced (removed from self.gate.superseded).
        stale_indices = {index for index in self.seen_superseded if self.focus[index].prompt not in self.gate.superseded}
        if stale_indices:
            self.seen_superseded.difference_update(stale_indices)
            self.sup_queue = deque(index for index in self.sup_queue if index not in stale_indices)

    def _draw_from_pool(self, pool_indices: list[int], queue: deque[int], count: int) -> list[Record]:
        if count <= 0 or not pool_indices:
            return []
        target = min(count, len(pool_indices))
        if not self.config.balanced:
            return [self.focus[index] for index in self.strat_rng.sample(pool_indices, target)]
        valid = set(pool_indices)
        chosen: list[Record] = []
        chosen_indices: set[int] = set()
        while len(chosen) < target:
            if not queue:
                refill = [index for index in pool_indices if index not in chosen_indices]
                if not refill:
                    refill = list(pool_indices)
                self.strat_rng.shuffle(refill)
                queue.extend(refill)
            index = queue.popleft()
            if index in valid and index not in chosen_indices:
                chosen.append(self.focus[index])
                chosen_indices.add(index)
        return chosen

    def _stratified_sample(self, count: int, floor_num: int, floor_den: int, *, phase: str) -> tuple[Record, ...]:
        if count <= 0:
            return ()
        self._sync_superseded()
        unsup_idx = [index for index, record in enumerate(self.focus) if record.prompt not in self.gate.superseded]
        sup_idx = [index for index, record in enumerate(self.focus) if record.prompt in self.gate.superseded]
        required = self.config.required_unchanged(count, floor_num, floor_den)
        if not sup_idx or floor_num >= floor_den:
            n_unch = min(len(unsup_idx), count)
            n_sup = min(len(sup_idx), count - n_unch)
        else:
            n_unch = min(len(unsup_idx), required)
            n_sup = min(len(sup_idx), count - n_unch)
            if n_unch + n_sup < count:
                n_unch = min(len(unsup_idx), count - n_sup)
        if len(unsup_idx) >= required and n_unch < required:
            self.stats['floor_violations'] += 1
        picked = (
            self._draw_from_pool(unsup_idx, self.unsup_queue, n_unch)
            + self._draw_from_pool(sup_idx, self.sup_queue, n_sup)
        )
        self.strat_rng.shuffle(picked)
        self.stats[f'{phase}_focus_slots'] += count
        self.stats[f'{phase}_unsuperseded_replays'] += n_unch
        self.stats[f'{phase}_superseded_replays'] += n_sup
        self.verify_state_cap()
        return tuple(picked)

    def draw_plan(self, eligible: tuple[int, ...], *, gate_wake: bool) -> tuple[SleepPlan, list[int], list[Record]]:
        base_plan, ranked, focus_draw = super().draw_plan(eligible, gate_wake=gate_wake)
        wake_focus = (
            self._stratified_sample(
                len(base_plan.wake_focus), self.config.wake_floor_num, self.config.wake_floor_den, phase='wake',
            )
            if gate_wake else ()
        )
        focus = self._stratified_sample(
            len(base_plan.focus), self.config.sleep_floor_num, self.config.sleep_floor_den, phase='sleep',
        )
        return replace(base_plan, wake_focus=wake_focus, focus=focus), ranked, focus_draw

    def replay(self, model, focus: Record) -> int:
        supersession = self.gate.superseded.get(focus.prompt)
        if supersession:
            return self.train_verified(model, replace(focus, answer=supersession[1]), replacement=True)
        self.stats['sleep_kl_replays'] += 1
        return train_record(
            model, focus,
            teacher_log_probs=self.teacher.replay_targets(focus),
            kl_weight=self.config.kl_weight,
        )

    def replay_wake(self, model, focus: Record) -> int:
        supersession = self.gate.superseded.get(focus.prompt)
        if supersession:
            return self.train_verified(model, replace(focus, answer=supersession[1]), replacement=True)
        if self.config.wake_kl:
            self.stats['wake_kl_replays'] += 1
            return train_record(
                model, focus,
                teacher_log_probs=self.teacher.replay_targets(focus),
                kl_weight=self.config.kl_weight,
            )
        return train_record(model, focus)


def parse_candidate_arm(arm: str) -> PreservationConfig | None:
    prefix = f'{R12B}@'
    if not arm.startswith(prefix):
        return None
    spec = arm[len(prefix):]
    ratio, sep, weight = spec.partition(':')
    num_s, slash, den_s = ratio.partition('/')
    if not sep or not slash:
        return None
    try:
        num, den, kl_weight = int(num_s), int(den_s), float(weight)
    except ValueError:
        return None
    if (num, den, kl_weight) not in PRESERVATION_CANDIDATES:
        return None
    return PreservationConfig(sleep_floor_num=num, sleep_floor_den=den, kl_weight=kl_weight)


def scheduler_for(arm: str, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int):
    if arm == R11:
        return RevisionSleep(teacher, focus, seed, MINIMUM_SUPPORT)
    if arm == R12:
        return TrustSleep(teacher, focus, seed, unlearn=True, suppress_weight=0.0)
    if arm == R12B_FLOOR:
        return PreservationSleep(
            teacher, focus, seed,
            PreservationConfig(
                sleep_floor_num=FROZEN_SLEEP_FLOOR[0],
                sleep_floor_den=FROZEN_SLEEP_FLOOR[1],
                wake_floor_num=FROZEN_WAKE_FLOOR[0],
                wake_floor_den=FROZEN_WAKE_FLOOR[1],
                wake_kl=False,
                kl_weight=KL_WEIGHT,
                balanced=FROZEN_BALANCED,
            ),
        )
    if arm == R12B:
        return PreservationSleep(teacher, focus, seed, PreservationConfig())
    candidate = parse_candidate_arm(arm)
    if candidate is not None:
        return PreservationSleep(teacher, focus, seed, candidate)
    raise ValueError(f'unknown Wave 27 arm: {arm}')


def train_cycle(arm: str, model, scheduler, slots, revisions):
    return scheduler.train_cycle(model, observations(slots, revisions))


def preservation_snapshot(scheduler, focus: tuple[Record, ...]) -> dict[str, int]:
    stats = zero_preservation_stats(focus)
    if hasattr(scheduler, 'stats'):
        for key, value in scheduler.stats.items():
            if key in stats:
                stats[key] = int(value)
    return stats


def run_preservation_matrix(seed: int, progress, cases, *, state_override: ModelState | None = None):
    started = perf_counter()
    settings = BaseSettings()
    reference = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_prose_model(seed, settings)
    if state_override is None:
        train_focus(model, reference, seed, settings.focus_epochs)
        state = ModelState.capture(model)
    else:
        state = state_override
        state.restore(model)
    focus_step = int(state.optimizer['step'].item())
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(state.parameters)
    base_seconds = perf_counter() - started
    progress(f'seed {seed} focus complete in {base_seconds:.1f}s')
    rows = []
    invariance = {}
    for regime, arms in cases.items():
        corpus = make_corpus(seed, regime, settings.warmup_epochs)
        state.restore(model)
        baseline = evaluate_panels(model, corpus, regime)
        invariance[regime] = {}
        for arm in arms:
            def new_scheduler():
                return scheduler_for(arm, teacher, corpus.focus, seed)

            invariance[regime][arm] = audit_schedule(
                arm, seed, settings, state, corpus, train_cycle, new_scheduler,
            )
            state.restore(model)
            scheduler = new_scheduler()
            audit = SleepAudit(AUDIT_PARTITIONS)
            arrivals = Counter(dict.fromkeys(AUDIT_PARTITIONS, 0))
            writes = arrivals.copy()
            updates = 0
            train_seconds = 0.0
            for cycle, (slots, revisions) in enumerate(batches(corpus), 1):
                cycle_started = perf_counter()
                plan, wake, sleep = train_cycle(arm, model, scheduler, slots, revisions)
                train_seconds += perf_counter() - cycle_started
                audit.add(slots, plan, wake, sleep)
                if wake != sleep or wake + sleep != sum(slot.incoming.target_tokens for slot in slots):
                    raise RuntimeError('wake/sleep budget mismatch')
                updates += wake + sleep
                arrivals.update(slot.partition for slot in slots)
                writes.update(slots[index].partition for index in set(plan.wake).union(plan.recent))
                if cycle * CYCLE_RECORDS % (BUDGETS[0] * len(corpus.focus)):
                    continue
                multiple = cycle * CYCLE_RECORDS // len(corpus.focus)
                optimizer_step = int(model.optimizer.opt.step.item())
                if updates != multiple * sum(record.target_tokens for record in corpus.focus) or optimizer_step != focus_step + updates:
                    raise RuntimeError('optimizer budget mismatch')
                panels = evaluate_panels(model, corpus, regime)
                rows.append({
                    'regime': regime,
                    'arm': arm,
                    'multiple': multiple,
                    'panels': panels,
                    **filtering_metrics(panels, baseline),
                    'writes': dict(writes),
                    'arrivals': dict(arrivals),
                    'updates': updates,
                    'optimizer_step': optimizer_step,
                    'train_seconds': train_seconds,
                    'updates_per_second': updates / train_seconds if train_seconds > 0 else 0.0,
                    'sleep': audit.report(scheduler.threshold),
                    'preservation': preservation_snapshot(scheduler, corpus.focus),
                })
            progress(f'seed {seed} {regime} {arm}: {updates} updates in {train_seconds:.1f}s ({updates / train_seconds:.1f} upd/s)')
    return {
        'seed': seed,
        'settings': asdict(settings),
        'parameters': model.count(),
        'vocabulary': prose_tokenizer().size,
        'focus_step': focus_step,
        'base_seconds': base_seconds,
        'rows': rows,
        'invariance': invariance,
        'seconds': perf_counter() - started,
    }


def run_seed(split: str, seed: int, progress, *, cases=CASES):
    validate_seed(split, seed)
    return {
        **run_preservation_matrix(seed, progress, cases),
        'split': split,
        'minimum_support': MINIMUM_SUPPORT,
        'max_jump': MAX_JUMP,
        'unsigned_support': UNSIGNED_SUPPORT,
        'frozen_config': asdict(PreservationConfig()),
        'max_preservation_state_bytes': MAX_PRESERVATION_STATE_BYTES,
    }
