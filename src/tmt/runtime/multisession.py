"""Four-night scoped-overlap benchmark for the byte model and its fast residual."""

from __future__ import annotations

import argparse
import random
import sys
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
from tmt.runtime.consolidation import EpisodicMemory, replay_prefix, replay_schedule
from tmt.util.validation import require


type Example = tuple[tuple[int, ...], int]

SEEDS = (11, 22, 33)
CAPACITY = NIGHT_STEPS = 64
WARMUP_STEPS = 160
CHECKPOINT_VERSION = 1
PUNCTUATION = ord('.')
LABEL_SUM = ord('0') + ord('1')
TRAIN_DELIMITERS = b':='
HELD_WRAPPERS = ((ord('['), ord(':')), (ord('{'), ord('=')))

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
    UNIFORM = 'Sleep Uniform KL'
    GATED = 'Sleep Surprise-Gated KL'
    FORMAT_CONTROL = 'FormatControl'


SLEEP_ARMS = (Arm.UNIFORM, Arm.GATED, Arm.FORMAT_CONTROL)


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
            'anchor_mode': 'surprise_gated' if arm == Arm.GATED else 'uniform',
            'anchor_temperature': 1.0,
        }
    return config


def learn(model: Model, context: tuple[int, ...], target: int) -> None:
    replay_prefix(model, context[:-1])
    model.train_step((context[-1], target, False))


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


def optimizer_step(model: Model) -> int:
    return model.optimizer.opt.state['step'].item()


class ArmRun:
    def __init__(self, arm: Arm, seed: int, model: Model) -> None:
        self.arm = arm
        self.seed = seed
        self.model = model
        self.nights: list[NightResult] = []
        self.replay = EpisodicMemory[Example](CAPACITY, seed) if arm == Arm.CE_REPLAY else None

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

        if sleep is not None:
            # The control encodes S1 once, then sleeps on those same S1 episodes each night.
            if self.arm != Arm.FORMAT_CONTROL or night == 1:
                for context, target in session_stream(night, self.seed):
                    sleep.wake_step(self.model, (context[-1], target, False), context[:-1])
            require(optimizer_step(self.model) == prior_step, 'wake updated the slow optimizer')
            sleep.sleep(self.model, replay_seed=replay_seed)
            seen, stored = sleep.memory.seen, len(sleep.memory.episodes)
        else:
            arrivals = session_stream(night, self.seed)
            examples = iter(arrivals)
            if self.replay is not None:
                for example in arrivals:
                    self.replay.add(example)
                examples = replay_schedule(self.replay.episodes, NIGHT_STEPS, replay_seed)
                seen, stored = self.replay.seen, len(self.replay.episodes)
            for context, target in examples:
                learn(self.model, context, target)

        updates = optimizer_step(self.model) - prior_step
        require(updates == NIGHT_STEPS, 'night did not use the matched slow-update budget')
        self.model.reset()
        probes = score(self.model)
        result = NightResult(night, probes, updates, seen, stored, perf_counter() - started)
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
        require(optimizer_step(model) == WARMUP_STEPS + len(run.nights) * NIGHT_STEPS,
                'checkpoint optimizer step differs from night history')

        last = run.nights[-1]
        if run.replay is not None:
            run.replay.restore(last.reservoir_seen, list(state['replay']))
        if model.consolidation is not None:
            tensors = model.consolidation.checkpoint_tensors()
            require(tensors['seen'].item() == last.reservoir_seen and mx.all(tensors['fast'] == 0).item(),
                    'checkpoint is not at a completed sleep boundary')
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
                print(f'Seed {seed} · {arm} · N{row.night} · {row.slow_updates} slow updates',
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
        [arm.value, f'S{i + 1}', *[stat(run.nights[n].probes[i].accuracy for run in arms) for n in range(nights)]]
        for arm, arms in grouped.items() for i in range(NIGHTS)
    ]
    sections = ['### Held-out accuracy (%)', table(['Arm', 'Probe', *night_headers], accuracy)]
    if nights == NIGHTS:
        outcome = [[arm.value, *[stat(values) for values in zip(*(final_metrics(run) for run in arms))]]
                   for arm, arms in grouped.items()]
        sections.extend(['### Night 4 outcomes', table(
            ['Arm', 'S1–S3 retention (%)', 'S4 plasticity (%)', 'Backward transfer (pp)', 'Forgetting (pp)'], outcome
        )])
    surface = [
        [arm.value, *[stat(mean(probe.format_probability for probe in run.nights[n].probes) for run in arms)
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
            'shared_warmup_steps': WARMUP_STEPS, 'wall_seconds': wall_seconds,
            'runs': [{'arm': run.arm.value, 'seed': run.seed, 'nights': [asdict(row) for row in run.nights]}
                     for run in runs],
        }, exclusive=True)
    print(markdown_report(runs, wall_seconds))


if __name__ == '__main__':
    main()
