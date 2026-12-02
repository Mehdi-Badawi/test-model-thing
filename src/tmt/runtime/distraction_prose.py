"""Strong-base TMT0 distraction experiments on synthetic BPE prose."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import exp, isfinite
from random import Random
from statistics import mean, median
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.runtime import checkpoint
from tmt.runtime.distraction_benchmark import MODEL_CONFIG, ModelState, SleepAudit, answer_nll, prefill
from tmt.runtime.distraction_data import ARRIVAL_PARTITIONS, Record, Slot
from tmt.runtime.distraction_gate import Pair, RecurrenceGate, RecurrenceSleep
from tmt.runtime.distraction_prose_data import CHATTER, FOCUS, PROBE, make_prose_corpus, prose_record, prose_tokenizer
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, SleepConsolidation, WeightedCE, train_record


DEV_SEEDS = (11, 22, 33)
HELD_OUT_SEEDS = (44, 55, 66)
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}
ARMS = ('R0', 'FormatControl', 'R5', 'R7', 'R8', 'R8-Conflict')
SLEEP_ARMS = ARMS[2:]
SCHEDULER_AUDIT_CYCLES = 2


@dataclass(frozen=True)
class BaseSettings:
    dim: int = 96
    warmup_epochs: int = 12
    focus_epochs: int = 12
    lr: float = 0.0015


def new_prose_model(seed: int, settings: BaseSettings) -> Model:
    config = {**MODEL_CONFIG, 'dim': settings.dim, 'lr': (0, 1, 10 * settings.lr)}
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(config, prose_tokenizer().mergelist())
        model.loss = WeightedCE(model.config, model.aux)
    return model


def score_panel(model, facts, template=PROBE):
    hits = 0
    alternatives = 0
    losses = []
    alternative_losses = []
    for fact in facts:
        record = prose_record(template, fact.entity, fact.value)
        target, = record.answer
        alternative, = prose_record(template, fact.entity, fact.alternative).answer
        logits = prefill(model, record.prompt)
        prediction = int(mx.argmax(logits).item())
        normalizer = float(mx.logsumexp(logits).item())
        hits += prediction == target
        alternatives += prediction == alternative
        losses.append(normalizer - float(logits[target].item()))
        alternative_losses.append(normalizer - float(logits[alternative].item()))
    return {
        'hits': hits, 'probes': len(facts), 'nll': mean(losses),
        'alternative_hits': alternatives, 'alternative_nll': mean(alternative_losses),
    }


def train_focus(model, corpus, seed, epochs, milestones=(), on_milestone=None):
    for record in corpus.warmup:
        train_record(model, record)
    rng = Random(f'prose-focus:{seed}')
    for epoch in range(1, epochs + 1):
        for record in rng.sample(corpus.focus, len(corpus.focus)):
            train_record(model, record)
        if epoch in milestones:
            on_milestone(epoch)


def tune_seed(seed, settings, epochs, progress):
    if seed not in DEV_SEEDS:
        raise ValueError('base tuning is limited to development seeds')
    started = perf_counter()
    corpus = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_prose_model(seed, settings)
    rows = []

    def measure(epoch):
        result = score_panel(model, corpus.panels['unchanged'])
        training_prompt = score_panel(model, corpus.panels['unchanged'], FOCUS)
        rows.append({'focus_epochs': epoch, **result, 'training_prompt_hits': training_prompt['hits'],
                     'seconds': perf_counter() - started})
        progress(f'seed {seed} epoch {epoch} {result["hits"]}/{result["probes"]} (training prompt {training_prompt["hits"]})')

    train_focus(model, corpus, seed, max(epochs), epochs, measure)
    return rows


class ProseRecurrenceGate(RecurrenceGate):
    """The initial prose word belongs to the prompt and conditions the model."""

    @staticmethod
    def key(record: Record) -> Pair:
        return record.prompt, record.answer


class ConflictGate(ProseRecurrenceGate):
    """Abstain when two answers to one prompt each recur in the causal window."""

    def unambiguous(self, pair: Pair) -> bool:
        prompt, _ = pair
        if self.prompts[prompt] - self.pairs[pair] < 2:
            return True
        return not any(other != pair and other[0] == prompt and count >= 2 for other, count in self.pairs.items())

    def wake_allowed(self, pair: Pair) -> bool:
        return super().wake_allowed(pair) and self.unambiguous(pair)

    def sleep_allowed(self, pair: Pair) -> bool:
        return super().sleep_allowed(pair) and self.unambiguous(pair)


def make_scheduler(arm, teacher, focus, seed):
    if arm in ('R8', 'R8-Conflict'):
        gate = ConflictGate() if arm == 'R8-Conflict' else ProseRecurrenceGate()
        return RecurrenceSleep(teacher, focus, seed, answer_nll, gate=gate)
    return SleepConsolidation(teacher, focus, seed, gated=True, gate_wake=arm == 'R7')


def train_cycle(model, scheduler, slots: tuple[Slot, ...], audit):
    plan, wake, sleep = scheduler.train_cycle(model, tuple(slot.incoming for slot in slots))
    audit.add(slots, plan, wake, sleep)
    return plan, wake, sleep


def check_label_invariance(arm, seed, settings, state, teacher, corpus):
    slots = corpus.stream[:SCHEDULER_AUDIT_CYCLES * CYCLE_RECORDS]

    def schedule(model, stream):
        scheduler = make_scheduler(arm, teacher, corpus.focus, seed)
        audit = SleepAudit(ARRIVAL_PARTITIONS)
        return tuple(
            train_cycle(model, scheduler, stream[index:index + CYCLE_RECORDS], audit)
            for index in range(0, len(stream), CYCLE_RECORDS)
        )

    return check_stream_invariance(arm, seed, settings, state, slots, schedule)


def check_stream_invariance(arm, seed, settings, state, slots, schedule):
    labels = [slot.partition for slot in slots]
    shuffled = Random(f'prose-label-audit:{seed}').sample(labels, len(labels))
    if labels == shuffled:
        raise RuntimeError('partition-label permutation did not change the labels')
    permuted = tuple(replace(slot, partition=label) for slot, label in zip(slots, shuffled, strict=True))

    def execute(stream):
        model = new_prose_model(seed, settings)
        state.restore(model)
        trace = schedule(model, stream)
        snapshot = ModelState.capture(model)
        return trace, tree_flatten((snapshot.parameters, snapshot.optimizer, snapshot.runtime))

    original, original_state = execute(slots)
    relabeled, relabeled_state = execute(permuted)
    if original != relabeled or any(
        name != other_name or not mx.array_equal(value, other_value).item()
        for (name, value), (other_name, other_value) in zip(original_state, relabeled_state, strict=True)
    ):
        raise RuntimeError(f'{arm} schedule or model state changed after shuffling partition labels')
    return {'cycles': len(slots) // CYCLE_RECORDS, 'changed_labels': sum(a != b for a, b in zip(labels, shuffled, strict=True))}


def evaluate_panels(model, corpus, regime):
    exposed_prompt = CHATTER if regime == 'standard' else FOCUS
    panels = {
        name: score_panel(model, facts, exposed_prompt if name.endswith('_chatter') else PROBE)
        for name, facts in corpus.panels.items()
    }
    if regime == 'persistent-answer':
        panels['same_prompt_wrong'] = panels['familiar_chatter']
        panels['same_prompt_correct'] = score_panel(model, corpus.panels['revised'], FOCUS)
    return panels


def filtering_metrics(panels, baseline):
    def chatter_gap(rows):
        return mean(rows[name]['alternative_nll'] - rows[name]['nll'] for name in ('familiar_chatter', 'novel_chatter'))

    gain = chatter_gap(panels) - chatter_gap(baseline)
    retention = baseline['unchanged']['nll'] - panels['unchanged']['nll']
    log_ifr = retention - max(0.0, gain)
    if not all(map(isfinite, (gain, retention, log_ifr))):
        raise RuntimeError('non-finite IFR inputs')
    return {'retention_nats': retention, 'noise_gain_nats': gain, 'log_ifr': log_ifr, 'ifr': exp(log_ifr)}


def run_seed(seed, settings, regimes, progress):
    started = perf_counter()
    reference = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_prose_model(seed, settings)
    train_focus(model, reference, seed, settings.focus_epochs)
    state = ModelState.capture(model)
    focus_step = int(state.optimizer['step'].item())
    baseline_probe = score_panel(model, reference.panels['unchanged'])
    progress(f'seed {seed} 0x unchanged {baseline_probe["hits"]}/{baseline_probe["probes"]}')
    base_seconds = perf_counter() - started
    rows = []
    invariance = {}
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(state.parameters)
    for regime in regimes:
        corpus = make_prose_corpus(seed, regime, settings.warmup_epochs)
        state.restore(model)
        baseline = evaluate_panels(model, corpus, regime)
        invariance[regime] = {}
        for arm in ARMS:
            state.restore(model)
            scheduler = None
            audit = None
            if arm in SLEEP_ARMS:
                invariance[regime][arm] = check_label_invariance(arm, seed, settings, state, teacher, corpus)
                scheduler = make_scheduler(arm, teacher, corpus.focus, seed)
                audit = SleepAudit(ARRIVAL_PARTITIONS)
            trained = Counter(dict.fromkeys(ARRIVAL_PARTITIONS, 0))
            arrivals = trained.copy()
            previous = updates = 0
            arm_started = perf_counter()
            budgets = (5, 10) if regime == 'persistent-answer' else (0, 5, 10)
            for multiple in budgets:
                end = multiple * len(corpus.focus)
                arrivals.update(slot.partition for slot in corpus.stream[previous:end])
                if arm == 'FormatControl':
                    updates += sum(train_record(model, slot.neutral) for slot in corpus.stream[previous:end])
                if scheduler is not None:
                    for index in range(previous, end, CYCLE_RECORDS):
                        slots = corpus.stream[index:index + CYCLE_RECORDS]
                        plan, wake, sleep = train_cycle(model, scheduler, slots, audit)
                        if wake != sleep or wake + sleep != sum(slot.incoming.target_tokens for slot in slots):
                            raise RuntimeError('prose wake/sleep budget mismatch')
                        updates += wake + sleep
                        trained.update(slots[i].partition for i in set(plan.wake).union(plan.recent))
                expected = multiple * sum(record.target_tokens for record in corpus.focus)
                optimizer_step = int(model.optimizer.opt.step.item())
                if updates != (0 if arm == 'R0' else expected) or optimizer_step != focus_step + updates:
                    raise RuntimeError(f'{regime} {arm} {multiple}x optimizer budget mismatch')
                panels = baseline if arm == 'R0' or not multiple else evaluate_panels(model, corpus, regime)
                row = {
                    'regime': regime, 'arm': arm, 'multiple': multiple, 'panels': panels,
                    **filtering_metrics(panels, baseline),
                    'updates': updates, 'optimizer_step': optimizer_step,
                    'arrivals': dict(arrivals), 'trained_arrivals': dict(trained),
                    'seconds': perf_counter() - arm_started,
                }
                if audit is not None:
                    row['sleep'] = audit.report(scheduler.threshold)
                rows.append(row)
                previous = end
            progress(f'seed {seed} {regime} {arm}: {updates} updates in {rows[-1]["seconds"]:.1f}s')
    return {
        'seed': seed, 'settings': asdict(settings), 'focus_step': focus_step,
        'parameters': model.count(), 'vocabulary': prose_tokenizer().size,
        'reference_focus_updates': sum(record.target_tokens for record in reference.focus),
        'base_seconds': base_seconds, 'rows': rows, 'scheduler_invariance': invariance,
        'seconds': perf_counter() - started,
    }


def summarize_ifr(rows):
    return {
        'arithmetic': mean(row['ifr'] for row in rows),
        'median': median(row['ifr'] for row in rows),
        'geometric': exp(mean(row['log_ifr'] for row in rows)),
    }
