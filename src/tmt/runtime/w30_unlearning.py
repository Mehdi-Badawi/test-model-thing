"""Compact, parameter-matched Wave 30 active-unlearning experiment."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import chain
from random import Random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.model.w30_fact_kv import BLOCK, FactKVBlock
from tmt.runtime import checkpoint
from tmt.runtime.distraction_benchmark import MODEL_CONFIG, ModelState
from tmt.runtime.distraction_conflict import BUDGETS, batches, observations
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE, make_conflict_corpus
from tmt.runtime.distraction_preservation import R12, PreservationSleep, scheduler_for as original_scheduler
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, BaseSettings, evaluate_panels, filtering_metrics, new_prose_model, train_focus,
)
from tmt.runtime.distraction_prose_data import FOCUS, prose_record, prose_tokenizer
from tmt.runtime.distraction_rev_control import FALSE_HIGH_REVISION
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, WeightedCE
from tmt.runtime.distraction_trust import (
    AUDIT_PARTITIONS, EDIT_PARTITIONS, SPOOF_EDIT, SPOOF_ROW, SPOOFED, WRONG_PARTITIONS,
)


BASE = '35c8e37e84f9339961542de6dbbe96ca80f8270f'
PREREG = 'docs/w30-r12-salience-kv-active-unlearning-prereg.md'
HELD_OUT_SEEDS = (28501, 28512, 28523, 28534, 28545)
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}
REGIMES = (REPEATED, FRESH, SPOOFED)
ARMS = ('tmt0+R12', 'tmt0+R12b', 'salience_kv+R12', 'salience_kv+R12b', 'salience_kv_evict+R12b')
TMT, KV = 'tmt0', 'salience_kv'
SETTINGS = BaseSettings(dim=48)
KV_HEAD_DIM = 4
PAIRS = 4
ANCHORS = 16
WARMUP_PER_EPOCH = 8
AUDIT_CYCLES = 2
MAX_SIDECAR_BYTES = 1024
GENUINE = (*EDIT_PARTITIONS, 'novel_update')


def validate_seed(split, seed):
    if type(seed) is not int or seed not in SEEDS.get(split, ()):
        raise ValueError('seed must belong to the requested Wave 30 cohort')


def _pair(cycle):
    return tuple(sorted({slot.incoming.prompt for slot, _ in cycle if slot.partition == 'novel_update'}))


def _cycles(corpus):
    return [tuple(zip(slots, revisions, strict=True)) for slots, revisions in batches(corpus)]


def compact_corpus(seed, regime):
    fresh = make_conflict_corpus(seed, FRESH, SETTINGS.warmup_epochs)
    source = fresh if regime == FRESH else make_conflict_corpus(seed, SINGLE if regime == SPOOFED else regime, 0)
    selected = dict.fromkeys(_pair(cycle) for cycle in _cycles(fresh)[:PAIRS])
    if len(selected) != PAIRS:
        raise ValueError('expected distinct ordinary pairs')
    precursor_pair = next(iter(selected))
    retained = []
    precursors = {}
    source_cycles = _cycles(source)
    for offset in (0, len(source_cycles) // 2):
        seen = set()
        for cycle in source_cycles[offset:offset + len(source_cycles) // 2]:
            key = _pair(cycle)
            if key not in selected or key in seen:
                continue
            if not any(slot.partition == 'updated' for slot, _ in cycle):
                precursors.setdefault(key, cycle)
                continue
            if key == precursor_pair:
                retained.append(cycle if regime == FRESH else precursors[key])
            retained.append(cycle)
            seen.add(key)
        if seen != set(selected):
            raise ValueError('incomplete cadence exposure')

    slots, revisions = map(list, zip(*chain.from_iterable(retained), strict=True))
    def keys(partition):
        return {slot.incoming.prompt for slot in slots if slot.partition == partition}

    def fact_key(fact):
        return prose_record(FOCUS, fact.entity, fact.value).prompt

    revised = keys('updated')
    novel = keys('novel_update')
    noise = keys('noise')
    panels = {
        'unchanged': fresh.panels['unchanged'][:ANCHORS],
        'revised': tuple(fact for fact in fresh.panels['revised'] if fact_key(fact) in revised),
        'novel': tuple(fact for fact in fresh.panels['novel'] if fact_key(fact) in novel),
        'novel_chatter': tuple(fact for fact in fresh.panels['novel_chatter'] if fact_key(fact) in noise),
        'familiar_chatter': tuple(fact for fact in fresh.panels['familiar_chatter'] if fact_key(fact) in revised),
    }
    if any(len(panels[name]) != 2 * PAIRS for name in panels if name != 'unchanged'):
        raise ValueError('incomplete compact probe panels')
    if regime == SPOOFED:
        first_wrong = {}
        for index, slot in enumerate(slots):
            if slot.partition == 'familiar_noise':
                first_wrong.setdefault(slot.incoming.prompt, index)
        target = set(Random(f'w30-spoof:{seed}').sample(sorted(first_wrong), round(len(slots) / 100)))
        for index, slot in enumerate(slots):
            if slot.incoming.prompt not in target:
                continue
            if slot.partition == 'updated':
                slots[index] = replace(slot, partition=SPOOF_EDIT)
            elif index == first_wrong[slot.incoming.prompt]:
                slots[index] = replace(slot, partition=SPOOF_ROW)
                revisions[index] = FALSE_HIGH_REVISION
        panels['spoof_target'] = tuple(fact for fact in panels['revised'] if fact_key(fact) in target)
    focus = (*fresh.focus[:ANCHORS], *(record for record in fresh.focus if record.prompt in revised))
    warmup = tuple(
        record for index, record in enumerate(fresh.warmup)
        if index % len(fresh.panels['revised']) < WARMUP_PER_EPOCH
    )
    if len(slots) != 10 * len(focus):
        raise ValueError('invalid compact arrival budget')
    return replace(fresh, focus=focus, warmup=warmup, panels=panels, stream=tuple(slots), revisions=tuple(revisions))


class FactKVModel(Model):
    """Keep the bounded bank across the benchmark's otherwise independent records."""

    gate = None
    offer_completed_records = True

    @property
    def bank(self) -> FactKVBlock:
        return self.blocks[0]

    def reset(self, *, batch_size=1):
        if batch_size != 1:
            return super().reset(batch_size=batch_size)
        self.bank.reset_episode()
        self._record_tokens = []

    def train_step(self, inputs, *args, **kwargs):
        output = super().train_step(inputs, *args, **kwargs)
        self._record_tokens.append(inputs[0])
        if self.offer_completed_records and len(self._record_tokens) == 5:
            self.offer_record(tuple(self._record_tokens[:4]), self._record_tokens[4])
        return output

    def offer_record(self, prompt, answer):
        supersession = self.gate.superseded.get(prompt) if self.gate is not None else None
        return self.bank.offer_fact(prompt[2], answer, obsolete=supersession is not None and supersession[0] == (answer,))

    def tag_bytes(self):
        return self.bank.fact_tags.nbytes


def new_model(seed, backbone):
    if backbone == TMT:
        return new_prose_model(seed, SETTINGS)
    if backbone != KV:
        raise ValueError(f'unknown backbone {backbone}')
    config = {
        **MODEL_CONFIG, 'block': BLOCK, 'dim': SETTINGS.dim,
        'swa_heads': 2, 'swa_head_dim': KV_HEAD_DIM, 'lr': (0, 1, 10 * SETTINGS.lr),
    }
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = FactKVModel(config, prose_tokenizer().mergelist())
    model.loss = WeightedCE(model.config, model.aux)
    return model


class EvictSleep(PreservationSleep):
    def __init__(self, teacher, focus, seed):
        super().__init__(teacher, focus, seed)
        self.evicted = 0

    def admit(self, model, observed):
        previous = set(self.gate.superseded)
        eligible = self.gate.select(observed)
        model.gate = self.gate
        for prompt in self.gate.superseded.keys() - previous:
            old, _ = self.gate.superseded[prompt]
            self.evicted += model.bank.evict_fact(prompt[2], old[0])
        return eligible

    def train_cycle(self, model, observed):
        if len(observed) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        plan, _, _ = self.draw_plan(self.admit(model, observed), gate_wake=True)
        incoming = tuple(item.record for item in observed)
        return plan, self.train_wake(model, incoming, plan), self.train_sleep(model, incoming, plan)


def scheduler_for(arm, teacher, focus, seed):
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm}')
    if arm == ARMS[-1]:
        return EvictSleep(teacher, focus, seed)
    if arm.endswith('+R12b'):
        return PreservationSleep(teacher, focus, seed)
    return original_scheduler(R12, teacher, focus, seed)


def backbone_for(arm):
    return TMT if arm.startswith('tmt0+') else KV


def causality_delta(model, tokens):
    cutoff = len(tokens) // 2
    mutated = tokens[:cutoff] + tuple((token + 7) % model.aux['vocab'] for token in tokens[cutoff:])
    start = model.snapshot()

    def forward(stream):
        model.restore(start)
        pred = [model.step(mx.array(token), frozen=True)[1][0] for token in stream]
        mx.eval(pred)
        return mx.stack(pred[:cutoff])

    delta = float(mx.max(mx.abs(forward(tokens) - forward(mutated))).item())
    model.restore(start)
    return delta


def check_invariance(model, state, corpus, seed, schedule):
    sample = corpus.stream[:AUDIT_CYCLES * CYCLE_RECORDS]
    labels = [slot.partition for slot in sample]
    shuffled = Random(f'w30-label-permutation:{seed}').sample(labels, len(labels))
    if labels == shuffled:
        raise RuntimeError('label permutation failed to change the stream')

    def run(stream):
        state.restore(model)
        scheduler = schedule()
        trace = tuple(
            scheduler.train_cycle(model, observations(
                stream[start:start + CYCLE_RECORDS], corpus.revisions[start:start + CYCLE_RECORDS],
            ))
            for start in range(0, len(sample), CYCLE_RECORDS)
        )
        snapshot = ModelState.capture(model)
        return trace, tree_flatten((snapshot.parameters, snapshot.optimizer, snapshot.runtime))

    original, first = run(sample)
    relabeled, second = run(tuple(replace(slot, partition=label) for slot, label in zip(sample, shuffled, strict=True)))
    if original != relabeled or any(
        name != other or not mx.array_equal(value, compared).item()
        for (name, value), (other, compared) in zip(first, second, strict=True)
    ):
        raise RuntimeError('partition-label permutation changed the schedule or state')
    return 0.0


def prepare_focus(seed, backbone):
    reference = compact_corpus(seed, FRESH)
    model = new_model(seed, backbone)
    if backbone == KV:
        # Warmup teaches the syntax. The cross-record fact bank starts with the
        # focus facts that the trust gate subsequently tracks.
        model.offer_completed_records = False
        train_focus(model, reference, seed, 0)
        model.offer_completed_records = True
        reference = replace(reference, warmup=())
    train_focus(model, reference, seed, SETTINGS.focus_epochs)
    token_stream = tuple(chain.from_iterable(record.tokens for record in reference.focus[:12]))
    delta = causality_delta(model, token_stream)
    if delta != 0.0:
        raise RuntimeError('nonzero future-token causality delta')
    return model, {'parameters': model.count(), 'causality': delta}


def run_cell(seed, regime, arm, state):
    start = perf_counter()
    backbone = backbone_for(arm)
    model = new_model(seed, backbone)
    corpus = compact_corpus(seed, regime)
    state.restore(model)
    baseline = evaluate_panels(model, corpus, regime)
    teacher = FocusTeacher(new_model(seed, backbone), wrapper_tokens=0)
    state.restore(teacher.model)

    def schedule():
        return scheduler_for(arm, teacher, corpus.focus, seed)

    invariance = check_invariance(model, state, corpus, seed, schedule)
    state.restore(model)
    scheduler = schedule()
    arrivals = Counter(dict.fromkeys(AUDIT_PARTITIONS, 0))
    writes = arrivals.copy()
    updates = 0
    train_seconds = 0.0
    rows = []
    initial_step = int(state.optimizer['step'].item())
    for cycle, (slots, revisions) in enumerate(batches(corpus), 1):
        before = perf_counter()
        plan, wake, sleep = scheduler.train_cycle(model, observations(slots, revisions))
        train_seconds += perf_counter() - before
        if wake != sleep or wake + sleep != sum(slot.incoming.target_tokens for slot in slots):
            raise RuntimeError('wake/sleep budget mismatch')
        updates += wake + sleep
        arrivals.update(slot.partition for slot in slots)
        writes.update(slots[index].partition for index in set(plan.wake).union(plan.recent))
        multiple, remainder = divmod(cycle * CYCLE_RECORDS, len(corpus.focus))
        if remainder or multiple not in BUDGETS:
            continue
        if updates != multiple * sum(record.target_tokens for record in corpus.focus):
            raise RuntimeError('incorrect cumulative paid-token budget')
        if int(model.optimizer.opt.step.item()) != initial_step + updates:
            raise RuntimeError('optimizer step does not match the paid-token budget')
        panels = evaluate_panels(model, corpus, regime)
        sidecar = scheduler.stats.get('max_preservation_state_bytes', 0)
        if backbone == KV:
            sidecar += model.tag_bytes()
        row = {
            'multiple': multiple, 'panels': panels, **filtering_metrics(panels, baseline),
            'wrong': sum(writes[part] for part in WRONG_PARTITIONS), 'stale': writes['stale'],
            'genuine': sum(writes[part] for part in GENUINE),
            'genuine_arrivals': sum(arrivals[part] for part in GENUINE),
            'sidecar': sidecar, 'evicted': getattr(scheduler, 'evicted', 0), 'updates': updates,
            'train_seconds': train_seconds, 'arrivals': dict(arrivals),
        }
        if (sidecar > MAX_SIDECAR_BYTES or row['wrong'] or row['stale']
                or row['genuine'] != row['genuine_arrivals'] or scheduler.stats.get('floor_violations', 0)):
            raise RuntimeError(f'validity gate failed for {seed} {regime} {arm} at {multiple}x: {row}')
        rows.append(row)
    return {'seed': seed, 'arm': arm, 'regime': regime, 'invariance': invariance, 'rows': rows,
            'seconds': perf_counter() - start}
