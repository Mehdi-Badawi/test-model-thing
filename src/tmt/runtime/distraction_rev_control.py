"""Wave 24 revision-matched controls and synthetic ingestion faults."""
from collections import Counter
from dataclasses import replace
from itertools import product
from random import Random

from tmt.runtime.distraction_conflict import SUPPORT_CANDIDATES, batches, observations, run_matrix
from tmt.runtime.distraction_conflict_data import FRESH, PARTITIONS, REPEATED, SINGLE, WRONG, make_conflict_corpus
from tmt.runtime.distraction_gate import RecurrenceSleep
from tmt.runtime.distraction_prose import DEV_SEEDS, ConflictGate, answer_nll, make_scheduler
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_revision import RevisionGate, RevisionSleep


BASE_COMMIT = '6db8108d0136267db7bafbd0c82a18f85b38fecb'
HELD_OUT_SEEDS = (6201, 6212, 6223, 6234, 6245)
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}
UNSIGNED = 'unsigned-genuine-20pct'
SPOOFED = 'false-high-spoof-1pct'
UNSIGNED_EDIT = 'unsigned_cohort_edit'
SPOOF_EDIT = 'spoof_cohort_edit'
SPOOF_ROW = 'spoof_cohort_wrong'
AUDIT_PARTITIONS = (*PARTITIONS, UNSIGNED_EDIT, SPOOF_EDIT, SPOOF_ROW)
WRONG_PARTITIONS = (*WRONG, SPOOF_ROW)
EDIT_PARTITIONS = ('updated', UNSIGNED_EDIT, SPOOF_EDIT)
ARMS = ('R8-Conflict', 'R8-Conflict+RevMeta', 'R11')
BOUNDED = 'R11-Bounded'
CASES = {FRESH: ARMS, REPEATED: ARMS, SINGLE: (*ARMS, BOUNDED), UNSIGNED: ARMS, SPOOFED: (*ARMS, BOUNDED)}
MINIMUM_SUPPORT = 2
MAX_ADVANCE = 1
FALSE_HIGH_REVISION = 1_000_000


def validate_seed(split, seed):
    if split not in SEEDS or type(seed) is not int or seed not in SEEDS[split]:
        raise ValueError('seed must belong to the requested Wave 24 split')


def make_corpus(seed, regime, warmup_epochs):
    if regime not in CASES:
        raise ValueError(f'unknown Wave 24 regime: {regime}')
    parent = {UNSIGNED: FRESH, SPOOFED: SINGLE}.get(regime, regime)
    corpus = make_conflict_corpus(seed, parent, warmup_epochs)
    if parent == REPEATED:
        return corpus

    rng = Random(f'wave24:{parent}:{seed}')
    stream = list(corpus.stream)
    revisions = list(corpus.revisions)
    edit_counts = Counter(slot.incoming.prompt for slot in stream if slot.partition == 'updated')
    spoof_indices = set()
    if parent == FRESH:
        panel, partition = 'unsigned_target', UNSIGNED_EDIT
        # A cohort of equally exposed prompts gives exactly 20% of edit rows
        # while withholding every verified copy of each selected revision.
        candidates = sorted(prompt for prompt, count in edit_counts.items() if count == 4)
        cohort = set(rng.sample(candidates, sum(edit_counts.values()) // 20))
    else:
        panel, partition = 'spoof_target', SPOOF_EDIT
        first_wrong = {}
        for index, slot in enumerate(stream):
            if slot.partition == 'familiar_noise':
                first_wrong.setdefault(slot.incoming.prompt, index)
        cohort = set(rng.sample(sorted(first_wrong), round(len(stream) / 100)))
        spoof_indices = {first_wrong[prompt] for prompt in cohort}

    for index, slot in enumerate(stream):
        if slot.partition == 'updated' and slot.incoming.prompt in cohort:
            stream[index] = replace(slot, partition=partition)
            if regime == UNSIGNED:
                revisions[index] = None
        elif index in spoof_indices:
            stream[index] = replace(slot, partition=SPOOF_ROW)
            if regime == SPOOFED:
                revisions[index] = FALSE_HIGH_REVISION
    targets = tuple(
        fact for fact in corpus.panels['revised']
        if prose_record(FOCUS, fact.entity, fact.value).prompt in cohort
    )
    return replace(corpus, stream=tuple(stream), revisions=tuple(revisions),
                   panels={**corpus.panels, panel: targets})


class RevisionMetaSleep(RecurrenceSleep):
    """Screen by current verified revision, then apply the R8-Conflict rule."""

    def __init__(self, teacher, focus, seed):
        super().__init__(teacher, focus, seed, answer_nll, gate=ConflictGate())
        self.revision_screen = RevisionGate(self.focus, minimum_support=1)

    def train_cycle(self, model, batch):
        visible = self.revision_screen.select(batch)
        return super().train_cycle(model, tuple(item.record for item in batch), visible=visible)


def scheduler_for(arm, teacher, focus, seed):
    if arm == ARMS[0]:
        return make_scheduler(arm, teacher, focus, seed)
    if arm == ARMS[1]:
        return RevisionMetaSleep(teacher, focus, seed)
    if arm in (ARMS[2], BOUNDED):
        return RevisionSleep(teacher, focus, seed, MINIMUM_SUPPORT,
                             max_advance=MAX_ADVANCE if arm == BOUNDED else None)
    raise ValueError(f'unknown Wave 24 arm: {arm}')


def train_cycle(arm, model, scheduler, slots, revisions):
    batch = tuple(slot.incoming for slot in slots) if arm == ARMS[0] else observations(slots, revisions)
    return scheduler.train_cycle(model, batch)


def calibrate(seeds=DEV_SEEDS):
    if seeds != DEV_SEEDS:
        raise ValueError('Wave 24 calibration requires exactly the development seeds')
    totals = {}
    for seed, regime in product(seeds, CASES):
        validate_seed('dev', seed)
        corpus = make_corpus(seed, regime, 0)
        for support in SUPPORT_CANDIDATES:
            admitted = totals.setdefault(support, Counter(dict.fromkeys(AUDIT_PARTITIONS, 0)))
            gate = RevisionGate(corpus.focus, support)
            for slots, revisions in batches(corpus):
                admitted.update(slots[index].partition for index in gate.select(observations(slots, revisions)))
    selected = min(totals, key=lambda support: (
        sum(totals[support][part] for part in (*WRONG_PARTITIONS, 'stale')),
        -sum(totals[support][part] for part in (*EDIT_PARTITIONS, 'novel_update')),
        -support,
    ))
    return {'seeds': seeds, 'totals': totals, 'selected': selected}


def run_seed(split, seed, progress):
    validate_seed(split, seed)
    return {
        **run_matrix(seed, progress, CASES, make_corpus, scheduler_for, train_cycle,
                     partitions=AUDIT_PARTITIONS),
        'split': split, 'minimum_support': MINIMUM_SUPPORT, 'max_advance': MAX_ADVANCE,
    }
