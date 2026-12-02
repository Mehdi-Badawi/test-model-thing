"""Wave 29: parameter-matched ``tmt0x3+swa`` backbone under the audited R11 / R12 / R12b contested-revision gates.

Everything here is additive. The scheduler classes (``RevisionSleep``, ``TrustSleep``, ``PreservationSleep``), the
corpora, the budgets and the audit machinery are the audited Wave 22-27 code; only the *backbone* changes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from random import Random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.hybrid import HYBRID_ARMS
from tmt.model.model import Model
from tmt.runtime import checkpoint
from tmt.runtime import distraction_preservation as pres
from tmt.runtime.distraction_benchmark import MODEL_CONFIG, ModelState, SleepAudit
from tmt.runtime.distraction_conflict import AUDIT_CYCLES, BUDGETS, batches
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE
from tmt.runtime.distraction_preservation import (
    AUDIT_PARTITIONS, R11, R12, R12B, PreservationConfig, PreservationSleep, preservation_snapshot,
    train_cycle,
)
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, BaseSettings, evaluate_panels, filtering_metrics, new_prose_model, train_focus,
)
from tmt.runtime.distraction_prose_data import make_prose_corpus, prose_tokenizer
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, WeightedCE
from tmt.runtime.distraction_trust import SPOOFED, make_corpus


BASE_COMMIT = 'f1cbe3c451c6fe4c360a415c938842ac376d75c4'
PREREGISTRATION = 'docs/w29-r12-hybrid-swa-active-unlearning-prereg.md'
HELD_OUT_SEEDS = (27701, 27712, 27723, 27734, 27745)
PRIOR_SEED_MAX = 26545
SEEDS = {'dev': DEV_SEEDS, 'held-out': HELD_OUT_SEEDS}

TMT0 = 'tmt0'
HYBRID = 'tmt0x3+swa'
BACKBONES = (TMT0, HYBRID)
GATES = (R11, R12, R12B)
REGIMES = (FRESH, REPEATED, SINGLE, SPOOFED)
CASES = dict.fromkeys(REGIMES, GATES)

# Hybrid width chosen so the 4-layer tmt0,tmt0,tmt0,swa stack is within 2% of the 1-layer dim-96 tmt0 baseline.
HYBRID_DIM = 84
SWA_WINDOW = 24
SWA_HEADS = 2
SWA_HEAD_DIM = 8
MAX_PARAM_GAP = 0.02
MAX_SIDECAR_BYTES = 1024

# R12b constants: the audited Wave 27 values, re-confirmed (or not) on dev seeds 11/22/33 for the hybrid.
FROZEN_SLEEP_FLOOR = (2, 3)
FROZEN_KL_WEIGHT = 2.0

DEV_CONTESTED = (FRESH, REPEATED)


def frozen_config() -> PreservationConfig:
    return PreservationConfig(
        sleep_floor_num=FROZEN_SLEEP_FLOOR[0], sleep_floor_den=FROZEN_SLEEP_FLOOR[1], kl_weight=FROZEN_KL_WEIGHT,
    )


def validate_seed(split: str, seed: int) -> None:
    if split not in SEEDS or type(seed) is not int or seed not in SEEDS[split]:
        raise ValueError('seed must belong to the requested Wave 29 split')
    if split == 'held-out' and seed <= PRIOR_SEED_MAX:
        raise ValueError('held-out seeds must exceed every earlier held-out seed')


def new_model(seed: int, settings: BaseSettings, backbone: str) -> Model:
    if backbone == TMT0:
        return new_prose_model(seed, settings)
    if backbone != HYBRID:
        raise ValueError(f'unknown Wave 29 backbone: {backbone}')
    dim = HYBRID_DIM if settings.dim == BaseSettings().dim else settings.dim
    stack = HYBRID_ARMS[HYBRID]
    config = {
        **MODEL_CONFIG, 'dim': dim, 'layers': len(stack), 'block_stack': stack,
        'lr': (0, 1, 10 * settings.lr),
        'swa_window': SWA_WINDOW, 'swa_heads': SWA_HEADS, 'swa_head_dim': SWA_HEAD_DIM,
    }
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(config, prose_tokenizer().mergelist())
        model.loss = WeightedCE(model.config, model.aux)
    return model


def parameter_counts(seed: int = DEV_SEEDS[0], settings: BaseSettings | None = None) -> dict[str, int]:
    settings = BaseSettings() if settings is None else settings
    return {backbone: new_model(seed, settings, backbone).count() for backbone in BACKBONES}


def parameter_gap(counts: dict[str, int]) -> float:
    return abs(counts[HYBRID] - counts[TMT0]) / counts[TMT0]


def causality_delta(model: Model, prompt: tuple[int, ...], cutoff: int | None = None) -> float:
    """Max |logit| difference at steps <= cutoff when every later token is changed (must be exactly 0.0)."""
    vocab = model.aux['vocab']
    cutoff = len(prompt) // 2 if cutoff is None else cutoff
    mutated = prompt[:cutoff + 1] + tuple((token + 7) % vocab for token in prompt[cutoff + 1:])
    if mutated[cutoff + 1:] == prompt[cutoff + 1:]:
        raise ValueError('mutation did not change the suffix')

    # Roll the *full* sequences so that any leak from future tokens would reach the compared prefix.
    def rollout_full(tokens):
        model.reset()
        outputs = []
        for token in tokens:
            _, (logits, _) = model.step(mx.array(token), frozen=True)
            mx.eval(logits)
            outputs.append(mx.array(logits))
        return outputs[:cutoff + 1]

    a, b = rollout_full(prompt), rollout_full(mutated)
    return max(float(mx.max(mx.abs(x - y)).item()) for x, y in zip(a, b, strict=True))


def scheduler_for(arm: str, teacher: FocusTeacher, focus, seed: int):
    if arm == R12B:
        return PreservationSleep(teacher, focus, seed, frozen_config())
    return pres.scheduler_for(arm, teacher, focus, seed)


def check_invariance(arm, seed, settings, backbone, state, corpus, new_scheduler) -> dict:
    """Wave 22 label-permutation audit (exact 0.0 leakage), using this wave's backbone factory."""
    slots = corpus.stream[:AUDIT_CYCLES * CYCLE_RECORDS]
    labels = [slot.partition for slot in slots]
    shuffled = Random(f'prose-label-audit:{seed}').sample(labels, len(labels))
    if labels == shuffled:
        raise RuntimeError('partition-label permutation did not change the labels')
    permuted = tuple(replace(slot, partition=label) for slot, label in zip(slots, shuffled, strict=True))

    def execute(stream):
        model = new_model(seed, settings, backbone)
        state.restore(model)
        scheduler = new_scheduler()
        trace = tuple(
            train_cycle(arm, model, scheduler, stream[start:start + CYCLE_RECORDS],
                        corpus.revisions[start:start + CYCLE_RECORDS])
            for start in range(0, len(stream), CYCLE_RECORDS)
        )
        snapshot = ModelState.capture(model)
        return trace, tree_flatten((snapshot.parameters, snapshot.optimizer, snapshot.runtime))

    original, original_state = execute(slots)
    relabeled, relabeled_state = execute(permuted)
    if original != relabeled or any(
        name != other_name or not mx.array_equal(value, other_value).item()
        for (name, value), (other_name, other_value) in zip(original_state, relabeled_state, strict=True)
    ):
        raise RuntimeError(f'{backbone} {arm} schedule or model state changed after shuffling partition labels')
    return {'cycles': len(slots) // CYCLE_RECORDS, 'changed_labels': sum(a != b for a, b in zip(labels, shuffled, strict=True))}


def prepare_focus(seed: int, backbone: str, split: str) -> dict:
    """Train the shared-corpus focus checkpoint for one (seed, backbone); returns a picklable payload."""
    validate_seed(split, seed)
    started = perf_counter()
    settings = BaseSettings()
    reference = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_model(seed, settings, backbone)
    train_focus(model, reference, seed, settings.focus_epochs)
    state = ModelState.capture(model)
    focus_step = int(state.optimizer['step'].item())
    probe = reference.focus[0].tokens
    return {
        'seed': seed, 'backbone': backbone, 'settings': asdict(settings), 'parameters': model.count(),
        'vocabulary': prose_tokenizer().size, 'focus_step': focus_step,
        'base_seconds': perf_counter() - started,
        'causality_delta': causality_delta(model, tuple(probe)),
        'state': state,
    }


def run_cell(split: str, seed: int, backbone: str, regime: str, arm: str, focus: dict) -> dict:
    """One (seed, backbone, regime, gate) cell: audited 10x stream, snapshots at 5x and 10x."""
    validate_seed(split, seed)
    settings = BaseSettings(**focus['settings'])
    state: ModelState = focus['state']
    focus_step = int(focus['focus_step'])
    model = new_model(seed, settings, backbone)
    teacher = FocusTeacher(new_model(seed, settings, backbone), wrapper_tokens=0)
    teacher.model.update(state.parameters)
    corpus = make_corpus(seed, regime, settings.warmup_epochs)
    state.restore(model)
    baseline = evaluate_panels(model, corpus, regime)

    def new_scheduler():
        return scheduler_for(arm, teacher, corpus.focus, seed)

    invariance = check_invariance(arm, seed, settings, backbone, state, corpus, new_scheduler)
    state.restore(model)
    scheduler = new_scheduler()
    audit = SleepAudit(AUDIT_PARTITIONS)
    arrivals = Counter(dict.fromkeys(AUDIT_PARTITIONS, 0))
    writes = arrivals.copy()
    updates = 0
    train_seconds = 0.0
    rows = []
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
            'backbone': backbone, 'regime': regime, 'arm': arm, 'multiple': multiple, 'panels': panels,
            **filtering_metrics(panels, baseline),
            'writes': dict(writes), 'arrivals': dict(arrivals), 'updates': updates,
            'optimizer_step': optimizer_step, 'train_seconds': train_seconds,
            'updates_per_second': updates / train_seconds if train_seconds > 0 else 0.0,
            'sleep': audit.report(scheduler.threshold),
            'preservation': preservation_snapshot(scheduler, corpus.focus),
        })
    return {
        'seed': seed, 'backbone': backbone, 'regime': regime, 'arm': arm,
        'invariance': invariance, 'rows': rows, 'updates': updates, 'train_seconds': train_seconds,
    }
