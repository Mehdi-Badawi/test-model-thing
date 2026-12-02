"""Run matched focus, distraction and revision streams on a small TMT0."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import exp, inf, isfinite
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model, Optimizer
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint
from tmt.runtime.distraction_content import (
    AssertionCodec, ContentSettings, ContentSleep, R10_SETTINGS, STABLE_CONTENT_SETTINGS, StableContentSettings,
)
from tmt.runtime.distraction_data import (
    ADVERSARIAL_BUDGETS, ARRIVAL_PARTITIONS, BUDGETS, MIXED_PARTITIONS, PROBE_TEMPLATES,
    Corpus, Fact, Record, Slot, make_content_stress_corpus, make_corpus,
)
from tmt.runtime.distraction_gate import ConflictGate, R8_SETTINGS, R9_SETTINGS, RecurrenceSleep, UnifiedSleep
from tmt.runtime.distraction_sleep import (
    CYCLE_RECORDS, ELASTIC_STRENGTH, KL_WEIGHT, RECENT_REPLAYS, SLEEP_ARMS, WAKE_RECORDS,
    ElasticOptimizer, FocusTeacher, SleepConsolidation, SleepPlan, WeightedCE, schedule_bytes, train_record,
)
from tmt.util import validation


ARMS = ('R0', 'FormatControl', 'R1', 'R2', 'R3', *SLEEP_ARMS)
MATRIX_ARMS = ('R0', 'FormatControl', 'R1', 'R2', 'R5', 'R7', 'R8')
UNIFIED_ARMS = {
    'R9': R9_SETTINGS,
    'FirstToken': replace(R9_SETTINGS, prefix_mode='first-token'),
    'R9-prefix-off': replace(R9_SETTINGS, prefix_mode='off'),
    'R9-recurrence-off': replace(R9_SETTINGS, recurrence_gate=False),
    'R9-replay-mask-off': replace(R9_SETTINGS, replay_mask=False),
    'R9-min3': replace(R9_SETTINGS, pair_minimum=3),
    'R9-min5': replace(R9_SETTINGS, pair_minimum=5),
    'R9-window96': replace(R9_SETTINGS, window_arrivals=96),
    'R9-window288': replace(R9_SETTINGS, window_arrivals=288),
}
CONTENT_MATRIX_ARMS = ('R10', 'R8', 'R9', 'R7', 'R2', 'R1', 'R0', 'FormatControl')
CONTENT_ARMS = {
    'R10-stable': STABLE_CONTENT_SETTINGS,
    'R10': R10_SETTINGS,
    'R10-matched-schedule': replace(R10_SETTINGS, wake_limit=WAKE_RECORDS, recent_limit=RECENT_REPLAYS),
    'R10-raw-training': R10_SETTINGS,
}
RECURRENCE_ARMS = ('R8', 'R8-Conflict')
AVAILABLE_ARMS = (*ARMS, *RECURRENCE_ARMS, *UNIFIED_ARMS, *CONTENT_ARMS)
DEFAULT_SEEDS = (11, 22, 33)
DEFAULT_FOCUS_EPOCHS = 12
DEFAULT_WARMUP_EPOCHS = 6
MODEL_CONFIG = {
    **checkpoint.DEFAULT_CONFIG,
    'dim': 48, 'layers': 1, 'spread': 4, 'loss': 'ceonly', 'lr': (1, 2, 0.025),
}
SURPRISE_THRESHOLD = 2.0


@dataclass(frozen=True)
class ContentVariant:
    settings: ContentSettings
    stream_lr_scale: float
    cadence_enabled: bool = True


def exp_metric(value: float) -> float:
    try:
        return exp(value)
    except OverflowError:
        return inf


def new_model(tokenizer: BPE, seed: int) -> Model:
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(MODEL_CONFIG.copy(), tokenizer.mergelist())
    model.loss = WeightedCE(model.config, model.aux)
    return model


@dataclass(frozen=True)
class ModelState:
    parameters: Any
    optimizer: Any
    runtime: Any

    @classmethod
    def capture(cls, model: Model) -> ModelState:
        state = cls(*(tree_map(mx.array, tree) for tree in (
            model.trainable_parameters(), model.optimizer.opt.state, model.snapshot(),
        )))
        mx.eval(state.parameters, state.optimizer, state.runtime)
        return state

    def restore(self, model: Model) -> None:
        model.update(tree_map(mx.array, self.parameters))
        model.restore(tree_map(mx.array, self.runtime))
        model.optimizer.opt.state = tree_map(mx.array, self.optimizer)
        model.optimizer.compiled = None
        model.optimizer.evaluate(model)


def next_logits(model: Model, token: int) -> mx.array:
    _, (logits, _) = model.step(mx.array(token), frozen=True)
    return logits


def prefill(model: Model, prompt: tuple[int, ...]) -> mx.array:
    model.reset()
    for token in prompt:
        logits = next_logits(model, token)
    return logits


def target_span_nll(model: Model, logits: mx.array, answer: tuple[int, ...]) -> float:
    losses = []
    for index, token in enumerate(answer):
        losses.append(mx.logsumexp(logits) - logits[token])
        if index + 1 < len(answer):
            logits = next_logits(model, token)
    return float(mx.mean(mx.stack(losses)).item())


def answer_nll(model: Model, prompt: tuple[int, ...], answer: tuple[int, ...]) -> float:
    return target_span_nll(model, prefill(model, prompt), answer)


def greedy_prefix(model: Model, logits: mx.array, length: int) -> tuple[int, ...]:
    generated = []
    for index in range(length):
        token = int(mx.argmax(logits).item())
        if token == 256:
            break
        generated.append(token)
        if index + 1 < length:
            logits = next_logits(model, token)
    return tuple(generated)


@dataclass(frozen=True)
class ProbeScore:
    nll: float
    margin: float
    greedy_match: bool
    alternative_match: bool


def score_fact(model: Model, fact: Fact, *, contrastive: bool = True) -> tuple[ProbeScore, ...]:
    def encode(text: str) -> tuple[int, ...]:
        return tuple(model.tokenizer.encode(text.encode('ascii')))

    scores = []
    target = encode(fact.value)
    alternative = encode(fact.alternative)
    for template in PROBE_TEMPLATES:
        logits = prefill(model, encode(template.format(entity=fact.entity)))
        after_prompt = model.snapshot()
        nll = target_span_nll(model, logits, target)
        margin = 0.0
        if contrastive:
            model.restore(after_prompt)
            margin = target_span_nll(model, logits, alternative) - nll
        model.restore(after_prompt)
        generated = greedy_prefix(model, logits, len(target))
        scores.append(ProbeScore(nll, margin, generated == target, generated == alternative))
    return tuple(scores)


def evaluate(
    model: Model, corpus: Corpus, baseline_old: tuple[bool, ...] | None = None
) -> tuple[dict[str, float | None], tuple[bool, ...]]:
    runtime = model.snapshot()
    try:
        revised = {fact.entity: score_fact(model, fact) for fact in corpus.updated}
        plasticity = [score for scores in revised.values() for score in scores]
        stable = [score for fact in corpus.salient if fact.entity not in revised for score in score_fact(model, fact)]
        # For a revised entity, the old and new probes are the same contrast in reverse.
        old = [
            ProbeScore(score.nll + score.margin, -score.margin, score.alternative_match, score.greedy_match)
            for score in plasticity
        ]
        novel = [score for fact in corpus.novel for score in score_fact(model, fact)]
        noise = {
            name: [score for fact in cohort for score in score_fact(model, fact, contrastive=False)]
            for name, cohort in (
                ('noise_seen', corpus.noise_seen), ('noise_unseen', corpus.noise_unseen),
                ('noise_familiar', corpus.noise_familiar), ('noise_familiar_unseen', corpus.noise_familiar_unseen),
            ) if cohort
        }
        for name, fact in corpus.challenge_probes:
            noise[name] = score_fact(model, fact, contrastive=False)
    finally:
        model.restore(runtime)
        model.evaluate()

    metrics = {}
    for panel, scores in (('salient', stable + old), ('stable', stable), ('updated', plasticity)):
        metrics.update({
            f'{panel}_target_span_nll': mean(score.nll for score in scores),
            f'{panel}_contrastive_margin': mean(score.margin for score in scores),
            f'{panel}_greedy_prefix_accuracy': mean(score.greedy_match for score in scores),
        })
    old_matches = tuple(score.alternative_match for score in plasticity)
    eligible = old_matches if baseline_old is None else baseline_old
    reversals = [score.greedy_match for score, was_old in zip(plasticity, eligible, strict=True) if was_old]
    metrics.update({
        'obsolete_greedy_prefix_accuracy': mean(old_matches),
        'obsolete_reversal_eligible': sum(eligible),
        'obsolete_reversal_rate': mean(reversals) if reversals else None,
    })
    for cohort, scores in noise.items():
        nll = mean(score.nll for score in scores)
        metrics.update({
            f'{cohort}_target_span_nll': nll,
            f'{cohort}_perplexity': exp_metric(nll),
            f'{cohort}_greedy_prefix_accuracy': mean(score.greedy_match for score in scores),
        })
    familiar_chatter_accuracy = metrics.get('noise_familiar_greedy_prefix_accuracy')
    metrics.update({
        'novel_important_recall': mean(score.greedy_match for score in novel) if novel else None,
        'familiar_chatter_probe_rejection': 1.0 - familiar_chatter_accuracy if familiar_chatter_accuracy is not None else None,
        'novel_chatter_probe_rejection': 1.0 - metrics['noise_seen_greedy_prefix_accuracy'],
    })
    return metrics, old_matches


def noise_metrics(metrics: dict, baseline: dict) -> dict:
    panels = [('noise_seen', 'noise_unseen')]
    if 'noise_familiar_target_span_nll' in metrics:
        panels.append(('noise_familiar', 'noise_familiar_unseen'))

    def gap(row):
        return mean(row[f'{control}_target_span_nll'] - row[f'{seen}_target_span_nll'] for seen, control in panels)

    noise_gain = gap(metrics) - gap(baseline)
    retention = baseline['stable_target_span_nll'] - metrics['stable_target_span_nll']
    return {
        'noise_memorization_gain': noise_gain,
        'importance_filtering_ratio': (
            exp_metric(retention - max(0.0, noise_gain))
            if isfinite(noise_gain) and isfinite(retention) else float('nan')
        ),
    }


def train_slot(model: Model, slot: Slot, arm: str) -> tuple[str, int, float]:
    record, partition = slot.incoming, slot.partition
    if arm == 'FormatControl':
        record, partition = slot.neutral, 'neutral'
    elif arm == 'R2' and slot.replay is not None:
        record, partition = slot.replay, 'replay'
    weight = 1.0
    if arm == 'R3':
        logits = prefill(model, record.prompt)
        surprise = target_span_nll(model, logits, record.answer)
        weight = exp(min(0.0, surprise - SURPRISE_THRESHOLD))
    return partition, train_record(model, record, weight), weight


class SleepAudit:
    """Join schedule decisions to partition labels after training for reporting."""

    def __init__(self, partitions: tuple[str, ...]):
        self.wake_updates = self.sleep_updates = self.cycles = 0
        self.admitted = dict.fromkeys(partitions, 0)
        self.recent = self.admitted.copy()
        self.wake_arrivals = self.admitted.copy()
        self.wake_focus = 0

    def add(self, slots: tuple[Slot, ...], plan: SleepPlan, wake_updates: int, sleep_updates: int):
        self.cycles += 1
        self.wake_updates += wake_updates
        self.sleep_updates += sleep_updates
        self.wake_focus += len(plan.wake_focus)
        for index in plan.wake:
            self.wake_arrivals[slots[index].partition] += 1
        for index in plan.admitted:
            self.admitted[slots[index].partition] += 1
        for index in plan.recent:
            self.recent[slots[index].partition] += 1

    def report(self, threshold: float | None) -> dict:
        return {
            'cycles': self.cycles, 'wake_updates': self.wake_updates, 'sleep_updates': self.sleep_updates,
            'gate_threshold_nats': threshold,
            'buffer_admitted_records': self.admitted.copy(), 'recent_replay_records': self.recent.copy(),
            'wake_arrival_records': self.wake_arrivals.copy(), 'wake_focus_replay_records': self.wake_focus,
        }


def run_seed(
    seed: int, focus_epochs: int, warmup_epochs: int, progress: Callable[[str], None],
    *, arms: tuple[str, ...] = ARMS, matched_syntax: bool = False,
    adversarial: bool = False, mixed: bool = False, budgets: tuple[int, ...] = BUDGETS,
    content_stress: str | None = None,
    stream_transform: Callable[[Corpus], Corpus] | None = None,
    trace_schedule: bool = False,
    content_variants: dict[str, ContentVariant] | None = None,
) -> dict:
    started = perf_counter()
    corpus = (
        make_content_stress_corpus(seed, focus_epochs, warmup_epochs, content_stress) if content_stress else
        make_corpus(seed, focus_epochs, warmup_epochs, matched_syntax=matched_syntax, adversarial=adversarial, mixed=mixed)
    )
    if stream_transform is not None:
        corpus = stream_transform(corpus)
    model = new_model(corpus.tokenizer, seed)
    phases = {}
    for phase, records in (('warmup', corpus.warmup), ('focus', corpus.focus)):
        start = perf_counter()
        updates = sum(train_record(model, record) for record in records)
        seconds = perf_counter() - start
        phases[phase] = {'updates': updates, 'seconds': seconds, 'updates_per_second': updates / seconds}
    state = ModelState.capture(model)
    focus_step = int(state.optimizer['step'].item())
    start = perf_counter()
    baseline, old_matches = evaluate(model, corpus)
    baseline_seconds = perf_counter() - start
    baseline_metrics = {**baseline, **noise_metrics(baseline, baseline)}
    progress(f'seed {seed}: focus complete, 0x salient greedy accuracy {baseline["salient_greedy_prefix_accuracy"]:.3f}')

    rows = []
    partitions = MIXED_PARTITIONS if mixed else ARRIVAL_PARTITIONS if adversarial or content_stress else ('updated', 'noise')
    partitions += tuple(name for name, _ in corpus.challenge_probes)
    exposed = dict.fromkeys(partitions, 0)
    exposure = {}
    previous = 0
    for multiple in budgets:
        end = multiple * len(corpus.focus)
        for slot in corpus.stream[previous:end]:
            exposed[slot.partition] += 1
        exposure[multiple] = exposed.copy()
        previous = end

    for arm in arms:
        variant = (content_variants or {}).get(arm)
        settings = variant.settings if variant is not None else CONTENT_ARMS.get(arm)
        if arm != 'R0':
            model = new_model(corpus.tokenizer, seed)
            lr_scale = settings.stream_lr_scale if isinstance(settings, StableContentSettings) else 1.0
            if variant is not None:
                lr_scale = variant.stream_lr_scale
            if lr_scale != 1.0:
                start, end, peak = model.config['lr']
                config = {**model.config, 'lr': (start, end, peak * lr_scale)}
                model.optimizer = Optimizer(config, model.aux)
            state.restore(model)
        sleep = None
        uses_sleep = settings is not None or arm in (*SLEEP_ARMS, *RECURRENCE_ARMS, *UNIFIED_ARMS)
        audit = SleepAudit(partitions) if uses_sleep else None
        schedule = sha256() if trace_schedule and (settings is not None or arm == 'FirstToken') else None
        updates = 0
        partition_counts = dict.fromkeys(('neutral', 'replay', *partitions), 0)
        used = dict.fromkeys(partitions, 0)
        weight_sums = partition_counts.copy()
        train_seconds = eval_seconds = 0.0
        previous = 0
        for multiple in budgets:
            end = multiple * len(corpus.focus)
            metrics = baseline_metrics
            if arm != 'R0' and multiple:
                start = perf_counter()
                if audit is None:
                    for slot in corpus.stream[previous:end]:
                        partition, steps, weight = train_slot(model, slot, arm)
                        partition_counts[partition] += 1
                        weight_sums[partition] += weight
                        if partition in used:
                            used[partition] += 1
                        updates += steps
                else:
                    if sleep is None:
                        teacher = new_model(corpus.tokenizer, seed)
                        teacher.update(state.parameters)
                        if arm == 'R6':
                            model.optimizer = ElasticOptimizer(model.config, model.aux)
                            state.restore(model)
                        focus_teacher = FocusTeacher(teacher)
                        if arm in RECURRENCE_ARMS:
                            gate = ConflictGate() if arm == 'R8-Conflict' else None
                            sleep = RecurrenceSleep(focus_teacher, corpus.focus, seed, answer_nll, gate=gate)
                        elif arm in UNIFIED_ARMS:
                            sleep = UnifiedSleep(focus_teacher, corpus.focus, seed, UNIFIED_ARMS[arm])
                        elif settings is not None:
                            sleep = ContentSleep(
                                focus_teacher, corpus.focus, seed, AssertionCodec(corpus.tokenizer),
                                settings, normalize_training=arm != 'R10-raw-training',
                                cadence_enabled=variant is None or variant.cadence_enabled,
                            )
                        else:
                            sleep = SleepConsolidation(
                                focus_teacher, corpus.focus, seed, gated=arm in ('R5', 'R7'), gate_wake=arm == 'R7',
                            )
                    for index in range(previous, end, CYCLE_RECORDS):
                        slots = corpus.stream[index:min(index + CYCLE_RECORDS, end)]
                        incoming = tuple(slot.incoming for slot in slots)
                        plan, wake_steps, sleep_steps = sleep.train_cycle(model, incoming)
                        if schedule is not None:
                            schedule.update(schedule_bytes(plan, incoming, sleep.training_record))
                        updates += wake_steps + sleep_steps
                        audit.add(slots, plan, wake_steps, sleep_steps)
                        for selected in (*plan.wake, *plan.recent):
                            partition_counts[slots[selected].partition] += 1
                        for selected in set(plan.wake).union(plan.recent):
                            used[slots[selected].partition] += 1
                        partition_counts['replay'] += len(plan.focus) + len(plan.wake_focus)
                    weight_sums = partition_counts.copy()
                train_seconds += perf_counter() - start
                if updates != multiple * corpus.focus_tokens or int(model.optimizer.opt.step.item()) != focus_step + updates:
                    raise RuntimeError(f'{arm} {multiple}x optimizer budget mismatch')
                start = perf_counter()
                evaluated, _ = evaluate(model, corpus, old_matches)
                metrics = {**evaluated, **noise_metrics(evaluated, baseline)}
                eval_seconds += perf_counter() - start
            rejection = {
                name: 1.0 - used[partition] / exposure[multiple][partition]
                if exposure[multiple].get(partition) else None
                for name, partition in (('familiar', 'familiar_noise'), ('novel', 'noise'))
            }
            if mixed:
                count = exposure[multiple]['standard_noise']
                rejection['standard'] = 1.0 - used['standard_noise'] / count if count else None
            rows.append({
                'arm': arm,
                'multiple': multiple,
                'stream_records': end,
                'stream_target_tokens': multiple * corpus.focus_tokens,
                'optimizer_step': focus_step + updates,
                'updates': updates,
                'trained_records': partition_counts.copy(),
                'arrivals': exposure[multiple],
                'trained_arrivals': used.copy(),
                'chatter_rejection': rejection,
                'mean_training_weight': {
                    partition: weight_sums[partition] / count if count else None
                    for partition, count in partition_counts.items()
                },
                'train_seconds': train_seconds,
                'eval_seconds': eval_seconds,
                'arm_wall_seconds': train_seconds + eval_seconds,
                'updates_per_second': updates / train_seconds if updates else None,
                'metrics': metrics,
            })
            if audit is not None:
                rows[-1]['sleep'] = audit.report(sleep.threshold if sleep is not None else None)
                if schedule is not None:
                    rows[-1]['sleep']['schedule_and_training_input_sha256'] = schedule.hexdigest()
                if arm in UNIFIED_ARMS:
                    rows[-1]['sleep']['prefix_threshold_nats'] = sleep.prefix_threshold if sleep is not None else None
            previous = end
        progress(f'seed {seed}: {arm} complete, {updates} updates in {train_seconds:.2f}s training')

    return {
        'seed': seed,
        'focus_target_tokens': corpus.focus_tokens,
        'partitions': {
            'salient': len(corpus.salient), 'updated': len(corpus.updated),
            'noise_seen': len(corpus.noise_seen), 'noise_unseen': len(corpus.noise_unseen),
            'novel_important': len(corpus.novel), 'familiar_chatter': len(corpus.noise_familiar),
        },
        'phases': phases,
        'baseline_eval_seconds': baseline_seconds,
        'wall_seconds': perf_counter() - started,
        'curve': rows,
    }


def summarize(values) -> dict:
    observed = [value for value in values if value is not None and isfinite(value)]
    return {
        'n': len(observed),
        'mean': mean(observed) if observed else None,
        'sd': stdev(observed) if len(observed) > 1 else None,
    }


def run_benchmark(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    focus_epochs: int = DEFAULT_FOCUS_EPOCHS,
    warmup_epochs: int = DEFAULT_WARMUP_EPOCHS,
    progress: Callable[[str], None] = lambda _: None,
    *, arms: tuple[str, ...] | None = None, matched_syntax: bool = False,
    adversarial: bool = False, mixed: bool = False, budgets: tuple[int, ...] | None = None,
    content_stress: str | None = None,
) -> dict:
    if arms is None:
        if content_stress:
            arms = CONTENT_MATRIX_ARMS
        else:
            arms = (*MATRIX_ARMS, 'R9') if mixed else MATRIX_ARMS if adversarial else ARMS
    if budgets is None:
        budgets = ADVERSARIAL_BUDGETS if adversarial or mixed or content_stress else BUDGETS
    validation.require(bool(seeds) and len(set(seeds)) == len(seeds), 'provide at least one distinct seed')
    for seed in seeds:
        validation.seed(seed)
    validation.require(type(focus_epochs) is int and focus_epochs >= 2, 'focus epochs must be an integer >= 2')
    validation.require(type(warmup_epochs) is int and warmup_epochs >= 0, 'warmup epochs must be a nonnegative integer')
    validation.require(bool(arms) and len(set(arms)) == len(arms), 'provide at least one distinct arm')
    validation.require(all(arm in AVAILABLE_ARMS for arm in arms), f'arms must be chosen from {", ".join(AVAILABLE_ARMS)}')
    validation.require(type(matched_syntax) is bool, 'matched_syntax must be a boolean')
    validation.require(type(adversarial) is bool, 'adversarial must be a boolean')
    validation.require(type(mixed) is bool, 'mixed must be a boolean')
    validation.require(not (adversarial and mixed), 'choose either the hard adversarial or mixed stream')
    validation.require(not (mixed and matched_syntax), 'the mixed stream already uses both styles')
    validation.require(content_stress in (None, 'paraphrase', 'persistent'), 'unknown content stress condition')
    validation.require(not (content_stress and (adversarial or mixed or matched_syntax)), 'choose one content stress stream')
    validation.require(
        bool(budgets) and budgets[0] == 0 and list(budgets) == sorted(set(budgets)) and all(b in BUDGETS for b in budgets),
        f'budgets must be increasing, start at zero, and be chosen from {BUDGETS}',
    )

    start = perf_counter()
    runs = [
        run_seed(
            seed, focus_epochs, warmup_epochs, progress,
            arms=arms, matched_syntax=matched_syntax, adversarial=adversarial, mixed=mixed, budgets=budgets,
            content_stress=content_stress,
        )
        for seed in seeds
    ]
    summary = []
    for group in zip(*(run['curve'] for run in runs), strict=True):
        first = group[0]
        summary.append({
            'arm': first['arm'],
            'multiple': first['multiple'],
            'stream_target_tokens': first['stream_target_tokens'],
            'updates': first['updates'],
            'metrics': {key: summarize(row['metrics'][key] for row in group) for key in first['metrics']},
            'chatter_rejection': {
                key: summarize(row['chatter_rejection'][key] for row in group) for key in first['chatter_rejection']
            },
            **{key: summarize(row[key] for row in group) for key in (
                'train_seconds', 'eval_seconds', 'arm_wall_seconds', 'updates_per_second',
            )},
        })
    return {
        'benchmark': 'focus-distraction-v4',
        'dataset_license': 'MIT',
        'seeds': list(seeds),
        'settings': {
            'focus_epochs': focus_epochs,
            'warmup_epochs': warmup_epochs,
            'arms': list(arms),
            'budgets': list(budgets),
            'regime': content_stress or ('mixed' if mixed else 'hard-adversarial' if adversarial else 'standard'),
            'matched_syntax': bool(matched_syntax or adversarial or content_stress),
            'r8': asdict(R8_SETTINGS) if any(arm in RECURRENCE_ARMS for arm in arms) else None,
            'r9': asdict(R9_SETTINGS) if 'R9' in arms else None,
            'r9_variants': {arm: asdict(UNIFIED_ARMS[arm]) for arm in arms if arm in UNIFIED_ARMS and arm != 'R9'},
            'r10': asdict(R10_SETTINGS) if 'R10' in arms else None,
            'r10_variants': {
                arm: {**asdict(CONTENT_ARMS[arm]), 'normalize_training': arm != 'R10-raw-training'}
                for arm in arms if arm in CONTENT_ARMS and arm != 'R10'
            },
            'model': checkpoint.group_config(MODEL_CONFIG),
            'surprise_threshold_nats': SURPRISE_THRESHOLD,
            'probe_templates': list(PROBE_TEMPLATES),
            'sleep': {
                'cycle_records': CYCLE_RECORDS, 'wake_records': WAKE_RECORDS,
                'recent_replays_max': RECENT_REPLAYS, 'focus_kl_weight': KL_WEIGHT,
                'elastic_strength': ELASTIC_STRENGTH,
                'gate': 'mean wrapper-stripped prompt surprisal at 0x, at most the focus maximum',
            },
        },
        'wall_seconds': perf_counter() - start,
        'seed_wall_seconds': summarize(run['wall_seconds'] for run in runs),
        'runs': runs,
        'summary': summary,
    }
