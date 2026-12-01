"""Four-night scoped-overlap benchmark for the byte model and its fast residual."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.blocks import Config
from tmt.model.model import Model
from tmt.runtime import checkpoint
from tmt.runtime.consolidation import (
    Episode, EpisodicMemory, recency_replay_schedule, recency_update_counts, replay_prefix, replay_schedule,
)
from tmt.util.validation import require


type Example = tuple[tuple[int, ...], int]

SEEDS = (11, 22, 33)
CAPACITY = NIGHT_STEPS = 64
RECENCY_CURRENT_STEPS = NIGHT_STEPS // 2
WARMUP_STEPS = 160
CHECKPOINT_VERSION = 1
PUNCTUATION = ord('.')
LABEL_SUM = ord('0') + ord('1')
TRAIN_DELIMITERS = b':='
HELD_WRAPPERS = ((ord('['), ord(':')), (ord('{'), ord('=')))
HELD_MARKERS = frozenset(marker for marker, _ in HELD_WRAPPERS)

# Each post-S1 session flips four labels in a new scope and adds four new keys.
# S3 draws overlaps from S1/S2, and S4 draws them from all three earlier sessions.
CURRICULUM = (
    (ord('A'), tuple(zip(b'abcdefgh', b'01010101', strict=True))),
    (ord('B'), tuple(zip(b'abcdijkl', b'10100101', strict=True))),
    (ord('C'), tuple(zip(b'efijmnop', b'10100101', strict=True))),
    (ord('D'), tuple(zip(b'ghknqrst', b'10100101', strict=True))),
)
NIGHTS = len(CURRICULUM)


class Arm(StrEnum):
    ONLINE = 'Online'
    CE_REPLAY = 'CE Replay'
    CE_STRATIFIED = 'CE Replay (session-stratified)'
    UNIFORM = 'Sleep Uniform KL'
    GATED = 'Sleep Surprise-Gated KL'
    ORIGIN_UNIFORM = 'Sleep Origin-Anchored Uniform KL'
    ORIGIN_GATED = 'Sleep Origin-Anchored Surprise-Gated KL'
    CE_RECENCY = 'ce_replay_recency_50_50'
    ORIGIN_RECENCY = 'sleep_origin_kl_recency_50_50'
    DUAL_ANCHOR_RECENCY = 'sleep_dual_anchor_kl_recency_50_50'
    FORMAT_CONTROL = 'FormatControl'

    @property
    def label(self) -> str:
        if self in (Arm.CE_REPLAY, Arm.UNIFORM, Arm.GATED):
            return f'{self.value} (reservoir)'
        if self in (Arm.ORIGIN_UNIFORM, Arm.ORIGIN_GATED):
            return f'{self.value} (stratified)'
        return self.value


RECENCY_ARMS = (Arm.CE_RECENCY, Arm.ORIGIN_RECENCY, Arm.DUAL_ANCHOR_RECENCY)
ORIGIN_ARMS = (Arm.ORIGIN_UNIFORM, Arm.ORIGIN_GATED, Arm.ORIGIN_RECENCY, Arm.DUAL_ANCHOR_RECENCY)
SLEEP_ARMS = (Arm.UNIFORM, Arm.GATED, *ORIGIN_ARMS, Arm.FORMAT_CONTROL)


def session_stream(night: int, seed: int) -> list[Example]:
    scope, facts = CURRICULUM[night - 1]
    rng = random.Random(seed * 10 + night)
    stream = []
    for epoch in range(NIGHT_STEPS // (2 * len(facts))):
        delimiter = TRAIN_DELIMITERS[epoch % len(TRAIN_DELIMITERS)]
        batch = []
        for key, label in facts:
            prompt = (scope, delimiter, key)
            batch.extend(((prompt, label), ((*prompt, label), PUNCTUATION)))
        rng.shuffle(batch)
        stream.extend(batch)
    return stream


def model_config(arm: Arm, seed: int) -> Config:
    config = {
        **checkpoint.DEFAULT_CONFIG, 'dim': 12, 'layers': 1, 'spread': 8,
        'loss': 'ceonly', 'lr': (1000, 2000, 0.02),
    }
    if arm in SLEEP_ARMS:
        config['consolidation'] = {
            'capacity': CAPACITY, 'context_length': 4, 'sleep_steps': NIGHT_STEPS, 'seed': seed,
            'fast_lr': 4.0, 'teacher_weight': 0.5, 'anchor_weight': 0.25,
            'anchor_mode': 'surprise_gated' if arm in (Arm.GATED, Arm.ORIGIN_GATED) else 'uniform',
            'anchor_temperature': 1.0,
        }
        if arm in ORIGIN_ARMS:
            config['consolidation'].update(session_stratified=True, origin_anchored=True)
        if arm in RECENCY_ARMS:
            config['consolidation']['recency_current_steps'] = RECENCY_CURRENT_STEPS
        if arm == Arm.DUAL_ANCHOR_RECENCY:
            config['consolidation']['dual_anchor'] = True
    return config


def learn(model: Model, context: tuple[int, ...], target: int) -> None:
    replay_prefix(model, context[:-1])
    model.train_step((context[-1], target, False))


def check_training_example(context: tuple[int, ...], target: int) -> None:
    require(HELD_MARKERS.isdisjoint((*context, target)), 'held-out wrapper marker in training')


def warmup(seed: int) -> Model:
    """Teach the punctuation on disjoint scopes and keys, shared by all arms."""
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(model_config(Arm.ONLINE, seed))

    keys = b'uvwxyz&%'
    scopes = b'WXYZ'
    rng = random.Random(seed)
    for epoch in range(WARMUP_STEPS // len(keys)):
        delimiter = TRAIN_DELIMITERS[epoch % len(TRAIN_DELIMITERS)]
        prompts = [
            (scopes[(index + epoch) % len(scopes)], delimiter, key, b'01'[(index + epoch // 2) % 2])
            for index, key in enumerate(keys)
        ]
        rng.shuffle(prompts)
        for prompt in prompts:
            check_training_example(prompt, PUNCTUATION)
            learn(model, prompt, PUNCTUATION)
    model.reset()
    return model


@dataclass(frozen=True)
class ProbeScore:
    accuracy: float
    format_probability: float


def score(model: Model) -> tuple[ProbeScore, ...]:
    """Evaluate both held-out wrappers for every fact from slow weights only."""
    snapshot = model.snapshot()
    scores = []
    try:
        for scope, facts in CURRICULUM:
            correct = []
            punctuation = []
            for key, label in facts:
                for marker, delimiter in HELD_WRAPPERS:
                    # Predict the value after the key, then the punctuation after the true value.
                    replay_prefix(model, (marker, scope, delimiter))
                    _, (value, _) = model.step(mx.array(key), frozen=True, fast=False)
                    _, (surface, _) = model.step(mx.array(label), frozen=True, fast=False)
                    correct.append((value[label] > value[LABEL_SUM - label]).item())
                    punctuation.append(mx.softmax(surface)[PUNCTUATION].item())
            scores.append(ProbeScore(mean(correct), mean(punctuation)))
    finally:
        model.restore(snapshot)
    return tuple(scores)


@dataclass(frozen=True)
class NightResult:
    night: int
    probes: tuple[ProbeScore, ...]
    slow_updates: int
    reservoir_seen: int
    reservoir_size: int
    seconds: float
    reservoir_by_session: tuple[int, ...] = ()
    updates_by_session: tuple[int, ...] = ()


def optimizer_step(model: Model) -> int:
    return model.optimizer.opt.state['step'].item()


class ArmRun:
    def __init__(self, arm: Arm, seed: int, model: Model) -> None:
        self.arm = arm
        self.seed = seed
        self.model = model
        self.nights: list[NightResult] = []
        self.replay = None
        if arm in (Arm.CE_REPLAY, Arm.CE_STRATIFIED, Arm.CE_RECENCY):
            self.replay = EpisodicMemory[Example](CAPACITY, seed, session_stratified=arm != Arm.CE_REPLAY)

    @classmethod
    def start(cls, arm: Arm, seed: int, snapshot: Model) -> ArmRun:
        with checkpoint.preserve_seed():
            checkpoint.seed(seed)
            model = Model(model_config(arm, seed))
        model.update(tree_map(mx.array, snapshot.parameters()))
        model.restore(snapshot.snapshot())
        model.optimizer.opt.state = tree_map(mx.array, snapshot.optimizer.opt.state)
        return cls(arm, seed, model)

    def advance(self) -> NightResult:
        night = len(self.nights) + 1
        require(night <= NIGHTS, 'all nights are already complete')
        started = perf_counter()
        prior_step = optimizer_step(self.model)
        replay_seed = (self.seed << 8) + night
        sleep = self.model.consolidation
        seen = stored = 0
        distribution: Counter[int] = Counter()
        trained: Counter[int] = Counter()

        def record_update(context: tuple[int, ...], target: int) -> None:
            check_training_example(context, target)
            trained[context[0]] += 1

        def record_replay(episode: Episode) -> None:
            record_update(episode.context, episode.target)

        # The control encodes S1 once, then sleeps on those same S1 episodes each night.
        arrivals = session_stream(night, self.seed) if self.arm != Arm.FORMAT_CONTROL or night == 1 else []
        for context, target in arrivals:
            check_training_example(context, target)

        if sleep is not None:
            for context, target in arrivals:
                sleep.wake_step(self.model, (context[-1], target, False), context[:-1])
            require(optimizer_step(self.model) == prior_step, 'wake updated the slow optimizer')
            sleep.sleep(self.model, replay_seed=replay_seed, on_replay=record_replay)
            seen, stored = sleep.memory.seen, len(sleep.memory.episodes)
            distribution.update(episode.context[0] for episode in sleep.memory.episodes)
        else:
            examples = iter(arrivals)
            if self.replay is not None:
                for example in arrivals:
                    self.replay.add(example, session=night if self.replay.session_stratified else 1)
                if self.arm == Arm.CE_RECENCY:
                    examples = recency_replay_schedule(
                        self.replay.episodes_by_session, NIGHT_STEPS, RECENCY_CURRENT_STEPS, replay_seed,
                    )
                else:
                    examples = replay_schedule(self.replay.episodes, NIGHT_STEPS, replay_seed)
                seen, stored = self.replay.seen, len(self.replay.episodes)
                distribution.update(context[0] for context, _ in self.replay.episodes)
            for context, target in examples:
                record_update(context, target)
                learn(self.model, context, target)

        updates = optimizer_step(self.model) - prior_step
        require(updates == NIGHT_STEPS, 'night did not use the matched slow-update budget')
        by_session = tuple(trained[scope] for scope, _ in CURRICULUM)
        require(sum(by_session) == updates and not any(by_session[night:]), 'invalid training session counts')
        if self.arm in RECENCY_ARMS:
            require(by_session[:night] == recency_update_counts(night, NIGHT_STEPS, RECENCY_CURRENT_STEPS),
                    'night recency split differs from protocol')
        self.model.reset()
        probes = score(self.model)
        result = NightResult(night, probes, updates, seen, stored, perf_counter() - started,
                             tuple(distribution[scope] for scope, _ in CURRICULUM), by_session)
        self.nights.append(result)
        return result

    def save(self, path: Path) -> None:
        require(self.nights, 'complete a night before saving the benchmark')
        config = {
            **self.model.config,
            'multisession': {
                'version': CHECKPOINT_VERSION, 'arm': self.arm.value, 'seed': self.seed,
                'nights': [asdict(row) for row in self.nights],
                'replay': self.replay.episodes if self.replay is not None else (),
            },
        }
        if self.replay is not None and self.replay.session_stratified:
            config['multisession']['replay_session_seen'] = self.replay.session_seen
        checkpoint.save(path, self.model, config, None)

    @classmethod
    def load(cls, path: Path, arm: Arm, seed: int) -> ArmRun:
        model, config = checkpoint.load(path)
        state = config.pop('multisession', None)
        require(isinstance(state, dict) and state.get('version') == CHECKPOINT_VERSION,
                'incompatible multi-session checkpoint')
        require(state['arm'] == arm.value and state['seed'] == seed and config == model_config(arm, seed),
                'checkpoint belongs to a different arm, seed, or protocol')
        run = cls(arm, seed, model)
        for row in state['nights']:
            probes = tuple(ProbeScore(**probe) for probe in row['probes'])
            run.nights.append(NightResult(**{**row, 'probes': probes}))
        require(0 < len(run.nights) <= NIGHTS, 'invalid checkpoint night count')
        for night, row in enumerate(run.nights, 1):
            if arm == Arm.ONLINE:
                seen = 0
            elif arm == Arm.FORMAT_CONTROL:
                seen = NIGHT_STEPS
            else:
                seen = night * NIGHT_STEPS
            require(row.night == night and len(row.probes) == NIGHTS and row.slow_updates == NIGHT_STEPS
                    and row.reservoir_seen == seen and row.reservoir_size == min(seen, CAPACITY),
                    'invalid checkpoint night history')
            counts = row.updates_by_session
            if counts or arm in RECENCY_ARMS:
                require(len(counts) == NIGHTS and all(type(count) is int and count >= 0 for count in counts)
                        and sum(counts) == NIGHT_STEPS and not any(counts[night:]),
                        'invalid checkpoint session update counts')
            if arm in RECENCY_ARMS:
                require(counts[:night] == recency_update_counts(night, NIGHT_STEPS, RECENCY_CURRENT_STEPS),
                        'checkpoint recency split differs from protocol')
        require(optimizer_step(model) == WARMUP_STEPS + len(run.nights) * NIGHT_STEPS,
                'checkpoint optimizer step differs from night history')

        last = run.nights[-1]
        session_seen = (NIGHT_STEPS,) * len(run.nights)
        if run.replay is not None:
            replay_session_seen = state.get('replay_session_seen', ())
            if run.replay.session_stratified:
                require(replay_session_seen == session_seen, 'checkpoint replay session counts differ from night history')
            run.replay.restore(last.reservoir_seen, state['replay'], session_seen=replay_session_seen)
        if model.consolidation is not None:
            tensors = model.consolidation.checkpoint_tensors()
            require(tensors['seen'].item() == last.reservoir_seen and mx.all(tensors['fast'] == 0).item(),
                    'checkpoint is not at a completed sleep boundary')
            if arm in ORIGIN_ARMS:
                require(tensors['session_complete'].item() and tuple(tensors['session_seen'].tolist()) == session_seen,
                        'checkpoint sleep session counts differ from night history')
        return run


def run_matrix(through_night: int, directory: Path | None, resume: bool) -> list[ArmRun]:
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in SEEDS:
        snapshot = None
        for arm in Arm:
            path = directory / f'{seed}-{arm.name.lower()}.safetensors' if directory is not None else None
            if path is not None and path.exists():
                require(resume, f'{path} exists; use --resume or a new checkpoint directory')
                run = ArmRun.load(path, arm, seed)
                require(len(run.nights) <= through_night, f'{path} is past the requested night')
            else:
                if snapshot is None:
                    snapshot = warmup(seed)
                run = ArmRun.start(arm, seed, snapshot)
            while len(run.nights) < through_night:
                row = run.advance()
                if path is not None:
                    run.save(path)
                print(f'Seed {seed} · {arm.label} · N{row.night} · {row.slow_updates} slow updates',
                      file=sys.stderr, flush=True)
            runs.append(run)
    return runs


def final_metrics(run: ArmRun) -> tuple[float, float, float, float]:
    final = [probe.accuracy for probe in run.nights[-1].probes]
    earlier = [row.probes for row in run.nights[:-1]]
    bwt = [final[i] - earlier[i][i].accuracy for i in range(len(earlier))]
    forgetting = [max(row[i].accuracy for row in earlier[i:]) - final[i] for i in range(len(earlier))]
    return mean(final[:-1]), final[-1], mean(bwt), mean(forgetting)


def markdown_report(runs: list[ArmRun], wall_seconds: float) -> str:
    def stat(values, scale=100):
        values = [value * scale for value in values]
        return f'{mean(values):.2f} ± {stdev(values):.2f}'

    def table(headers, rows):
        return '\n'.join('| ' + ' | '.join(row) + ' |' for row in (headers, ['---'] * len(headers), *rows))

    grouped = {arm: [run for run in runs if run.arm == arm] for arm in Arm}
    nights = len(runs[0].nights)
    night_headers = [f'N{n + 1}' for n in range(nights)]
    accuracy = [
        [arm.label, f'S{i + 1}', *[stat(run.nights[n].probes[i].accuracy for run in arms) for n in range(nights)]]
        for arm, arms in grouped.items() for i in range(NIGHTS)
    ]
    sections = ['### Held-out accuracy (%)', table(['Arm', 'Probe', *night_headers], accuracy)]
    if nights == NIGHTS:
        outcome = [[arm.label, *[stat(values) for values in zip(*(final_metrics(run) for run in arms))],
                    stat(mean(probe.accuracy for probe in run.nights[-1].probes) for run in arms)]
                   for arm, arms in grouped.items()]
        sections.extend(['### Night 4 outcomes', table(
            ['Arm', 'S1–S3 retention (%)', 'S4 plasticity (%)', 'Backward transfer (pp)', 'Forgetting (pp)',
             'All-4 mean (%)'], outcome
        )])
    surface = [
        [arm.label, *[stat(mean(probe.format_probability for probe in run.nights[n].probes) for run in arms)
                      for n in range(nights)], stat((sum(row.seconds for row in run.nights) for run in arms), scale=1)]
        for arm, arms in grouped.items()
    ]
    sections.extend(['### Held-out punctuation confidence and arm time',
                     table(['Arm', *[f'{n} (%)' for n in night_headers], 'Arm total (s)'], surface),
                     f'Matrix wall-clock: {wall_seconds:.2f} s. Values are mean ± sample SD across {len(SEEDS)} seeds.'])
    return '\n\n'.join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, help='save each arm after every completed night')
    parser.add_argument('--resume', action='store_true', help='continue the saved arms in --checkpoint-dir')
    parser.add_argument('--through-night', type=int, choices=range(1, NIGHTS + 1), default=NIGHTS)
    parser.add_argument('--output', type=Path, help='write per-seed results and elapsed time as JSON')
    args = parser.parse_args()
    if args.resume and args.checkpoint_dir is None:
        parser.error('--resume requires --checkpoint-dir')
    if args.output is not None and args.output.exists():
        parser.error('--output already exists')

    started = perf_counter()
    runs = run_matrix(args.through_night, args.checkpoint_dir, args.resume)
    wall_seconds = perf_counter() - started
    if args.output is not None:
        checkpoint.write_json(args.output, {
            'seeds': SEEDS, 'slow_updates_per_night': NIGHT_STEPS, 'reservoir_capacity': CAPACITY,
            'recency_current_steps': RECENCY_CURRENT_STEPS, 'held_out_wrapper_leaks': 0,
            'shared_warmup_steps': WARMUP_STEPS, 'wall_seconds': wall_seconds,
            'runs': [{'arm': run.arm.label, 'seed': run.seed, 'nights': [asdict(row) for row in run.nights]}
                     for run in runs],
        }, exclusive=True)
    print(markdown_report(runs, wall_seconds))


if __name__ == '__main__':
    main()
