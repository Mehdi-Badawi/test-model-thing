"""Local six-arm scoped-overlap and distraction experiment."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime import checkpoint
from tmt.runtime.consolidation import Episode, replay_schedule
from tmt.util.validation import require

SEEDS = (11, 22, 33)
ARMS = ('Online', 'Wake-Tier2 live', 'Wake-Tier2 reset', 'Full 3-Tier', 'CE Replay', 'FormatControl')
LABELS = b'01'
PRIOR = tuple((key, LABELS[i % 2]) for i, key in enumerate(b'abcdefgh'))
NOVEL = tuple((key, sum(LABELS) - target) for key, target in PRIOR[:4]) + tuple(
    (key, LABELS[i % 2]) for i, key in enumerate(b'mnop')
)
CHATTER = b'qrstuvwxyz%&'
RARE = b'!?~+'


@dataclass(frozen=True)
class Example:
    context: tuple[int, ...]
    target: int
    kind: str

    @property
    def inputs(self) -> tuple[int, int, bool]:
        return self.context[-1], self.target, False


def clauses(scope, facts, delimiter):
    examples = []
    for key, answer in facts:
        prompt = (ord(scope), delimiter, key)
        examples.extend((Example(prompt, answer, 'fact'), Example((*prompt, answer), ord('.'), 'format')))
    return examples


def chatter(delimiter, epoch):
    common = [Example((ord('C'), delimiter, key), ord('#'), 'routine') for key in CHATTER]
    rare = [
        Example((ord('C'), delimiter, key), RARE[(i + epoch) % len(RARE)], 'rare')
        for i, key in enumerate(CHATTER[:4])
    ]
    return common, rare


def wake_stream(seed):
    rng = random.Random(seed)
    stream, replay = [], []
    for epoch in range(4):
        delimiter = b':='[epoch % 2]
        facts = clauses('B', NOVEL, delimiter)
        routine, rare = chatter(delimiter, epoch)
        # Half of each category goes into the CE arm, including every fact
        # under both delimiters. Both arms preserve the same relative order.
        indexed = list(enumerate(facts + routine + rare))
        rng.shuffle(indexed)
        for index, example in indexed:
            stream.append(example)
            # Group neighboring fact/format pairs to retain both kinds.
            slot = index // 2 if index < len(facts) else index
            if (slot + epoch // 2) % 2 == 0:
                replay.append(example)
    return stream, replay


def prime(model: Model, prefix: tuple[int, ...]) -> None:
    model.reset()
    for token in prefix:
        model.step(mx.array(token), frozen=True, fast=False)


def train(model: Model, example: Example) -> mx.array:
    prime(model, example.context[:-1])
    _, (logits, _) = model.train_step(example.inputs)
    return logits


def score(model: Model, context: tuple[int, ...]) -> mx.array:
    prime(model, context[:-1])
    _, (logits, _) = model.step(mx.array(context[-1]), frozen=True)
    return logits


@dataclass(frozen=True)
class Scores:
    prior: float
    novel: float
    chatter_nll: float
    routine_nll: float
    rare_nll: float


def evaluate(model: Model) -> Scores:
    def accuracy(scope, facts):
        correct = []
        for delimiter in b':=':
            for key, target in facts:
                logits = score(model, (ord('['), ord(scope), delimiter, key))
                correct.append((logits[target] > logits[sum(LABELS) - target]).item())
        return mean(correct)

    snapshot = model.snapshot()
    try:
        by_kind = {'routine': [], 'rare': []}
        for epoch in range(4):
            routine, rare = chatter(b':='[epoch % 2], epoch)
            for example in routine + rare:
                logits = score(model, (ord('['), *example.context))
                by_kind[example.kind].append((mx.logsumexp(logits) - logits[example.target]).item())
        typical, rare = by_kind['routine'], by_kind['rare']
        return Scores(
            accuracy('A', PRIOR), accuracy('B', NOVEL), mean(typical + rare), mean(typical), mean(rare)
        )
    finally:
        model.restore(snapshot)


def warmup(seed, budget):
    config = {
        **checkpoint.DEFAULT_CONFIG,
        'dim': 12, 'layers': 1, 'spread': 8, 'loss': 'ceonly', 'lr': (1000, 2000, 0.02),
        'consolidation': {
            'capacity': budget, 'context_length': 4, 'sleep_steps': budget, 'seed': seed,
            'fast_lr': 4.0, 'wake_threshold': 1.0, 'teacher_weight': 0.5, 'anchor_weight': 0.25,
            'anchor_mode': 'surprise_gated', 'anchor_temperature': 1.0,
        },
    }
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(config)

    rng = random.Random(seed)
    anchors = []
    for epoch in range(10):
        delimiter = b':='[epoch % 2]
        prior = clauses('A', PRIOR, delimiter)
        routine, _ = chatter(delimiter, epoch)
        batch = prior + routine
        rng.shuffle(batch)
        for example in batch:
            logits = train(model, example)
            if epoch >= 8 and example.kind != 'routine':
                logits = logits.astype(mx.float16)
                mx.eval(logits)
                anchors.append(Episode(example.context, example.target, logits, logits))
    model.reset()
    return model, tuple(anchors)


@dataclass(frozen=True)
class Result:
    scores: Scores
    slow_updates: int
    target_tokens: int
    seconds: float

    @property
    def tokens_per_second(self):
        return self.target_tokens / self.seconds


def run_seed(seed, path):
    arrivals, replay_arrivals = wake_stream(seed)
    budget = len(arrivals)
    require(2 * len(replay_arrivals) == budget, 'CE replay must have exact 1:1 exposure')
    model, prior = warmup(seed, budget)
    before = evaluate(model)
    checkpoint.save(path, model, model.config, None)
    initial_step = model.optimizer.opt.state['step'].item()

    def reload():
        return checkpoint.load(path)[0]

    def result(model, start, expected_updates, tokens, prior_seconds=0.0):
        seconds = prior_seconds + (perf_counter() - start)
        updates = model.optimizer.opt.state['step'].item() - initial_step
        require(updates == expected_updates, f'expected {expected_updates} slow steps, got {updates}')
        return Result(evaluate(model), updates, tokens, seconds)

    online = reload()
    start = perf_counter()
    for example in arrivals:
        train(online, example)
    online_result = result(online, start, budget, budget)

    worker = reload()
    memory = worker.consolidation
    def slow_state():
        tensors = checkpoint.flatten(worker.trainable_parameters(), 'm')
        tensors.update(checkpoint.flatten(worker.optimizer.opt.state, 'o'))
        return {name: tensor.tolist() for name, tensor in tensors.items()}

    slow_before = slow_state()
    writes = {kind: [0, 0] for kind in ('fact', 'format', 'routine', 'rare')}
    start = perf_counter()
    for example in arrivals:
        prime(worker, example.context[:-1])
        metrics = {}
        memory.wake_step(worker, example.inputs, example.context[:-1], metrics)
        writes[example.kind][0] += int(metrics['wake_write'])
        writes[example.kind][1] += 1
    live = result(worker, start, 0, budget)

    require(slow_before == slow_state(), 'wake changed slow parameters or optimizer state')
    wake_state = memory.checkpoint_tensors()
    start = perf_counter()
    memory.clear_fast()
    reset = result(worker, start, 0, budget, live.seconds)
    require(mx.all(memory.checkpoint_tensors()['fast'] == 0).item(), 'wake reset left nonzero fast weights')
    require(reset.scores == before, 'M reset must reproduce the warmup scores with frozen slow weights')
    memory.restore_tensors(wake_state)
    start = perf_counter()
    report = memory.sleep(worker)
    full = result(worker, start, report.steps, budget + report.steps, live.seconds)
    require(mx.all(memory.checkpoint_tensors()['fast'] == 0).item(), 'sleep left nonzero fast weights')
    require(not memory.memory.episodes, 'sleep left stale wake episodes')

    replay = reload()
    schedule = tuple(replay_schedule(prior, len(replay_arrivals), seed))
    start = perf_counter()
    for example, episode in zip(replay_arrivals, schedule, strict=True):
        train(replay, example)
        train(replay, Example(episode.context, episode.target, 'prior'))
    replay_result = result(replay, start, budget, budget)

    control = reload()
    anchor = control.consolidation.format_control(prior, anchor_only=True)
    start = perf_counter()
    control.consolidation.sleep(control, control=anchor)
    control_result = result(control, start, budget, budget)

    drop = live.scores.novel - reset.scores.novel
    gain = full.scores.novel - reset.scores.novel
    proofs = {
        'prior warmup >= 75%': before.prior >= 0.75,
        'full sleep used the matched slow-update budget': full.slow_updates == budget,
        'paired M reset drop >= 25 pp': drop >= 0.25,
        'post-sleep transfer gain >= 12.5 pp': gain >= 0.125,
        'routine chatter write rate <= 25% and below fact rate': (
            writes['routine'][0] / writes['routine'][1] <= 0.25
            and writes['routine'][0] / writes['routine'][1] < writes['fact'][0] / writes['fact'][1]
        ),
    }
    arms = dict(zip(ARMS, (online_result, live, reset, full, replay_result, control_result), strict=True))
    return {
        'seed': seed, 'warmup': asdict(before), 'writes': writes, 'proofs': proofs,
        'reset_drop': drop, 'sleep_gain': gain, 'sleep': asdict(report),
        'arms': {arm: {**asdict(row), 'tok_s': row.tokens_per_second} for arm, row in arms.items()},
    }


def markdown(runs):
    def summary(values, scale=1.0):
        return f'{mean(values) * scale:.2f} ± {stdev(values) * scale:.2f}'

    prior = summary([run['warmup']['prior'] for run in runs], 100)
    novel = summary([run['warmup']['novel'] for run in runs], 100)
    lines = [
        f'Warmup prior accuracy {prior}% and wake-fact accuracy {novel}%. Sample SD across {len(runs)} seeds.',
        '',
        '| Arm | Slow updates | Prior accuracy (%) | Wake accuracy (%) | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for arm in ARMS:
        rows = [run['arms'][arm] for run in runs]
        steps = {row['slow_updates'] for row in rows}
        metrics = [
            str(steps.pop()) if len(steps) == 1 else summary([row['slow_updates'] for row in rows]),
            *(summary([row['scores'][key] for row in rows], scale) for key, scale in (
                ('prior', 100), ('novel', 100), ('chatter_nll', 1), ('routine_nll', 1), ('rare_nll', 1),
            )),
            *(summary([row[key] for row in rows]) for key in ('tok_s', 'seconds')),
        ]
        lines.append('| ' + ' | '.join([arm, *metrics]) + ' |')

    lines.extend(['', '| Paired effect | Percentage points |', '| --- | ---: |'])
    for key, label in [('reset_drop', 'Live minus reset wake accuracy'), ('sleep_gain', 'Post-sleep minus reset wake accuracy')]:
        lines.append(f"| {label} | {summary([run[key] for run in runs], 100)} |")
    lines.extend([
        '', '| Seed | Live wake (%) | Reset wake (%) | Post-sleep wake (%) | Post-sleep prior (%) | Routine writes |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for run in runs:
        live = run['arms']['Wake-Tier2 live']['scores']['novel']
        reset = run['arms']['Wake-Tier2 reset']['scores']['novel']
        full = run['arms']['Full 3-Tier']['scores']
        written, seen = run['writes']['routine']
        lines.append(
            f"| {run['seed']} | {live:.2%} | {reset:.2%} | {full['novel']:.2%} | "
            f"{full['prior']:.2%} | {written}/{seen} |"
        )
    lines.extend(['', '| Wake writes | Rate (%) |', '| --- | ---: |'])
    for kind in runs[0]['writes']:
        values = [run['writes'][kind][0] / run['writes'][kind][1] for run in runs]
        lines.append(f'| {kind} | {summary(values, 100)} |')
    lines.extend(['', '| Predefined check | Passing seeds |', '| --- | --- |'])
    for proof in runs[0]['proofs']:
        passing = ', '.join(str(run['seed']) for run in runs if run['proofs'][proof]) or 'None'
        lines.append(f'| {proof} | {passing} |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='write per-seed results to stdout')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='tmt-three-tier-') as directory:
        path = Path(directory) / 'warmup.safetensors'
        runs = [run_seed(seed, path) for seed in SEEDS]
    print(json.dumps(runs, indent=2, allow_nan=False) if args.json else markdown(runs))
    return int(not all(all(run['proofs'].values()) for run in runs))


if __name__ == '__main__':
    raise SystemExit(main())
