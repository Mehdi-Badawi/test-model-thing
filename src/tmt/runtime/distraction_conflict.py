"""Run matched Host R BPE prose conflict experiments."""
from collections import Counter
from dataclasses import asdict
from itertools import product
from time import perf_counter

from tmt.runtime.distraction_benchmark import ModelState, SleepAudit
from tmt.runtime.distraction_conflict_data import PARTITIONS, WAVE_REGIMES, WRONG, make_conflict_corpus
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, BaseSettings, check_stream_invariance, evaluate_panels, filtering_metrics, make_scheduler,
    new_prose_model, train_focus,
)
from tmt.runtime.distraction_prose_data import make_prose_corpus, prose_tokenizer
from tmt.runtime.distraction_revision import Observation, RevisionGate, RevisionSleep
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher


BASE_COMMIT = 'eb25302113fc15ea5660e401ff14060306b73635'
HELD_OUT_SEEDS = (601, 612, 623, 634, 645, 656)
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}
PRIOR_SEED_MAX = 599
ARMS = ('R8', 'R8-Conflict', 'R11')
BUDGETS = (5, 10)
SUPPORT_CANDIDATES = (1, 2, 3, 4)
MINIMUM_SUPPORT = 2
AUDIT_CYCLES = 4


def validate_seed(split, seed):
    if split not in SEEDS or type(seed) is not int:
        raise ValueError('unknown Wave 22 split or seed')
    if split == 'held-out' and seed <= PRIOR_SEED_MAX:
        raise ValueError('held-out seeds must exceed 599')
    if seed not in SEEDS[split]:
        raise ValueError(f'seed does not belong to the Wave 22 {split} split')


def batches(corpus):
    for start in range(0, len(corpus.stream), CYCLE_RECORDS):
        end = start + CYCLE_RECORDS
        yield corpus.stream[start:end], corpus.revisions[start:end]


def observations(slots, revisions):
    return tuple(Observation(slot.incoming, revision) for slot, revision in zip(slots, revisions, strict=True))


def calibrate(seeds=DEV_SEEDS):
    if seeds != DEV_SEEDS:
        raise ValueError('Wave 22 calibration requires exactly the three development seeds')
    rows = []
    for seed, regime in product(seeds, WAVE_REGIMES):
        corpus = make_conflict_corpus(seed, regime, 0)
        for minimum in SUPPORT_CANDIDATES:
            gate = RevisionGate(corpus.focus, minimum)
            admitted = Counter(dict.fromkeys(PARTITIONS, 0))
            for slots, revisions in batches(corpus):
                admitted.update(slots[index].partition for index in gate.select(observations(slots, revisions)))
            rows.append({'seed': seed, 'regime': regime, 'minimum': minimum, 'admitted': dict(admitted)})
    totals = {minimum: Counter() for minimum in SUPPORT_CANDIDATES}
    for row in rows:
        totals[row['minimum']].update(row['admitted'])
    selected = min(totals, key=lambda minimum: (
        sum(totals[minimum][name] for name in (*WRONG, 'stale')),
        -sum(totals[minimum][name] for name in ('updated', 'novel_update')),
        -minimum,
    ))
    return {'rows': rows, 'totals': totals, 'selected': selected}


def scheduler_for(arm, teacher, focus, seed):
    if arm == 'R11':
        return RevisionSleep(teacher, focus, seed, MINIMUM_SUPPORT)
    if arm in ARMS:
        return make_scheduler(arm, teacher, focus, seed)
    raise ValueError(f'unknown Wave 22 arm: {arm}')


def train_cycle(arm, model, scheduler, slots, revisions):
    incoming = observations(slots, revisions) if arm == 'R11' else tuple(slot.incoming for slot in slots)
    return scheduler.train_cycle(model, incoming)


def audit_invariance(arm, seed, settings, state, teacher, corpus):
    return audit_schedule(arm, seed, settings, state, corpus,
                          train_cycle, lambda: scheduler_for(arm, teacher, corpus.focus, seed))


def audit_schedule(arm, seed, settings, state, corpus, cycle_trainer, new_scheduler):
    end = AUDIT_CYCLES * CYCLE_RECORDS

    def schedule(model, slots):
        scheduler = new_scheduler()
        return tuple(
            cycle_trainer(arm, model, scheduler, slots[start:start + CYCLE_RECORDS],
                          corpus.revisions[start:start + CYCLE_RECORDS])
            for start in range(0, len(slots), CYCLE_RECORDS)
        )

    return check_stream_invariance(arm, seed, settings, state, corpus.stream[:end], schedule)


def run_seed(split, seed, progress):
    validate_seed(split, seed)
    cases = {regime: ARMS for regime in WAVE_REGIMES}
    return {
        **run_matrix(seed, progress, cases, make_conflict_corpus, scheduler_for, train_cycle),
        'split': split, 'minimum_support': MINIMUM_SUPPORT,
    }


def run_matrix(seed, progress, cases, make_corpus, make_scheduler, cycle_trainer, *, partitions=PARTITIONS):
    started = perf_counter()
    settings = BaseSettings()
    reference = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_prose_model(seed, settings)
    train_focus(model, reference, seed, settings.focus_epochs)
    state = ModelState.capture(model)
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
            arm_started = perf_counter()
            def new_scheduler():
                return make_scheduler(arm, teacher, corpus.focus, seed)

            invariance[regime][arm] = audit_schedule(arm, seed, settings, state, corpus,
                                                    cycle_trainer, new_scheduler)
            state.restore(model)
            scheduler = new_scheduler()
            audit = SleepAudit(partitions)
            arrivals = Counter(dict.fromkeys(partitions, 0))
            writes = arrivals.copy()
            updates = 0
            for cycle, (slots, revisions) in enumerate(batches(corpus), 1):
                plan, wake, sleep = cycle_trainer(arm, model, scheduler, slots, revisions)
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
                    'regime': regime, 'arm': arm, 'multiple': multiple, 'panels': panels,
                    **filtering_metrics(panels, baseline), 'writes': dict(writes), 'arrivals': dict(arrivals),
                    'updates': updates, 'optimizer_step': optimizer_step, 'sleep': audit.report(scheduler.threshold),
                    **({'unlearning': dict(scheduler.stats)} if hasattr(scheduler, 'stats') else {}),
                })
            progress(f'seed {seed} {regime} {arm}: {updates} updates in {perf_counter() - arm_started:.1f}s')
    return {
        'seed': seed, 'settings': asdict(settings),
        'parameters': model.count(), 'vocabulary': prose_tokenizer().size, 'focus_step': focus_step,
        'base_seconds': base_seconds, 'rows': rows, 'invariance': invariance, 'seconds': perf_counter() - started,
    }
