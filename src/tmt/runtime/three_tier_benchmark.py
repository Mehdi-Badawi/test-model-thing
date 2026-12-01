"""Matched-budget wake-gating and prior-rehearsal ablation."""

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
BUDGET = 128
PRIOR_RATIO = 0.625
ONLINE, CE, CONTROL = 'Online', 'CE Replay', 'FormatControl'
RAW = '3-Tier Raw Surprise (wake-only)'
BALANCED = '3-Tier Raw Surprise (balanced)'
LEARN = '3-Tier Learnability Gain'
RECUR = '3-Tier Recurrence+Surprise'
GATED_ARMS = (RAW, BALANCED, LEARN, RECUR)
KINDS = ('routine', 'rare', 'fact', 'format')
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


def score(model: Model, context: tuple[int, ...], *, fast=True) -> mx.array:
    prime(model, context[:-1])
    _, (logits, _) = model.step(mx.array(context[-1]), frozen=True, fast=fast)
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


def run_seed(seed, path, *, candidates=None):
    arrivals, replay_arrivals = wake_stream(seed)
    require(len(arrivals) == 2 * len(replay_arrivals) == BUDGET, 'expected a 128-step matched budget')
    model, prior = warmup(seed, BUDGET)
    before = evaluate(model)
    checkpoint.save(path, model, model.config, None)
    initial_step = model.optimizer.opt.state['step'].item()

    def reload(**options):
        reference, config = checkpoint.load(path)
        if not options:
            return reference
        config = {**config, 'consolidation': {**config['consolidation'], **options}}
        with checkpoint.preserve_seed():
            worker = Model(config)
        worker.update(reference.parameters())
        worker.restore(reference.snapshot())
        worker.optimizer.opt.state = reference.optimizer.opt.state
        return worker

    def result(model, seconds, expected_updates, tokens):
        updates = model.optimizer.opt.state['step'].item() - initial_step
        require(updates == expected_updates, f'expected {expected_updates} slow steps, got {updates}')
        row = Result(evaluate(model), updates, tokens, seconds)
        return {**asdict(row), 'tok_s': row.tokens_per_second}

    arm_rows = {}
    if candidates is None:
        online = reload()
        start = perf_counter()
        for example in arrivals:
            train(online, example)
        arm_rows[ONLINE] = result(online, perf_counter() - start, BUDGET, BUDGET)

        replay = reload()
        schedule = tuple(replay_schedule(prior, len(replay_arrivals), seed))
        start = perf_counter()
        for example, episode in zip(replay_arrivals, schedule, strict=True):
            train(replay, example)
            train(replay, Example(episode.context, episode.target, 'prior'))
        arm_rows[CE] = result(replay, perf_counter() - start, BUDGET, BUDGET)

        control = reload()
        anchor = control.consolidation.format_control(prior, anchor_only=True)
        start = perf_counter()
        control.consolidation.sleep(control, control=anchor)
        arm_rows[CONTROL] = result(control, perf_counter() - start, BUDGET, BUDGET)

        comparisons = {
            RAW: dict(wake_gate='raw_surprise'),
            BALANCED: dict(wake_gate='raw_surprise', three_tier_sleep_prior_ratio=PRIOR_RATIO),
            LEARN: dict(wake_gate='learnability_gain', three_tier_sleep_prior_ratio=PRIOR_RATIO),
            RECUR: dict(wake_gate='recurrence_surprise', three_tier_sleep_prior_ratio=PRIOR_RATIO),
        }
    else:
        comparisons = candidates
    frozen_prior = None
    for arm, options in comparisons.items():
        worker = reload(**options)
        ratio = worker.consolidation.config.three_tier_sleep_prior_ratio
        memory = worker.consolidation
        if memory.config.sleep_objective == 'prior_anchor_kl':
            if frozen_prior is None:
                frozen_prior = []
                for episode in prior:
                    logits = score(model, episode.context, fast=False).astype(mx.float16)
                    mx.eval(logits)
                    frozen_prior.append(Episode(episode.context, episode.target, logits, logits))
                frozen_prior = tuple(frozen_prior)
            memory.set_sleep_prior(frozen_prior)
        elif ratio:
            memory.set_sleep_prior(prior)

        def slow_state():
            tensors = checkpoint.flatten(worker.trainable_parameters(), 'm')
            tensors.update(checkpoint.flatten(worker.optimizer.opt.state, 'o'))
            return {name: tensor.tolist() for name, tensor in tensors.items()}

        slow_before = slow_state()
        counts = {kind: {'seen': 0, 'writes': 0, 'promotions': 0} for kind in KINDS}
        start = perf_counter()
        for example in arrivals:
            prime(worker, example.context[:-1])
            metrics = {}
            memory.wake_step(worker, example.inputs, example.context[:-1], metrics)
            row = counts[example.kind]
            row['seen'] += 1
            row['writes'] += int(metrics['wake_write'])
            row['promotions'] += int(metrics['wake_promote'])
        wake_seconds = perf_counter() - start
        live = result(worker, wake_seconds, 0, BUDGET)
        require(slow_before == slow_state(), 'wake changed slow parameters or optimizer state')
        require(
            memory.memory.seen == sum(row['promotions'] for row in counts.values()),
            'promotion counts must match reservoir admissions'
        )

        wake_state = memory.checkpoint_tensors()
        start = perf_counter()
        memory.clear_fast()
        reset = result(worker, wake_seconds + (perf_counter() - start), 0, BUDGET)
        require(mx.all(memory.checkpoint_tensors()['fast'] == 0).item(), 'wake reset left nonzero fast weights')
        require(reset['scores'] == asdict(before), 'M reset must reproduce warmup scores')
        memory.restore_tensors(wake_state)

        start = perf_counter()
        report = memory.sleep(worker)
        post = result(worker, wake_seconds + (perf_counter() - start), BUDGET, 2 * BUDGET)
        require(report.steps == BUDGET, 'sleep must use the matched budget')
        require(report.prior_steps == int(BUDGET * ratio), 'wrong benchmark sleep prior quota')
        require(mx.all(memory.checkpoint_tensors()['fast'] == 0).item(), 'sleep left nonzero fast weights')
        require(not memory.memory.episodes, 'sleep left stale wake episodes')

        arm_rows[arm] = {
            **post, 'live': live, 'reset': reset, 'counts': counts, 'sleep': asdict(report),
            'reset_drop': live['scores']['novel'] - reset['scores']['novel'],
            'sleep_gain': post['scores']['novel'] - reset['scores']['novel'],
        }

    if candidates is not None:
        return {'seed': seed, 'warmup': asdict(before), 'arms': arm_rows}

    raw, balanced = arm_rows[RAW], arm_rows[BALANCED]
    require(raw['counts'] == balanced['counts'], 'sleep ratio changed wake admissions')
    require(raw['live']['scores'] == balanced['live']['scores'], 'sleep ratio changed live wake scores')

    def filters(arm):
        counts = arm_rows[arm]['counts']
        for event in ('writes', 'promotions'):
            rates = {kind: counts[kind][event] / counts[kind]['seen'] for kind in KINDS}
            if rates['rare'] or rates['routine'] > 0.25 or rates['routine'] >= rates['fact']:
                return False
        return True

    proofs = {
        'Prior warmup >= 75%': before.prior >= 0.75,
        'Balanced raw retains at least as much prior as wake-only raw': (
            arm_rows[BALANCED]['scores']['prior'] >= arm_rows[RAW]['scores']['prior']
        ),
        'Learnability blocks rare chatter and favors facts over routine chatter': filters(LEARN),
        'Recurrence blocks rare chatter and favors facts over routine chatter': filters(RECUR),
        'Learnability live minus reset wake accuracy >= 25 pp': arm_rows[LEARN]['reset_drop'] >= 0.25,
        'Learnability post-sleep wake transfer >= 12.5 pp': arm_rows[LEARN]['sleep_gain'] >= 0.125,
    }
    return {'seed': seed, 'warmup': asdict(before), 'arms': arm_rows, 'proofs': proofs}


def retention_deltas(runs):
    return [run['arms'][LEARN]['scores']['prior'] - run['arms'][CE]['scores']['prior'] for run in runs]


def markdown(runs, *, gated_arms=GATED_ARMS):
    def summary(values, scale=1):
        return f'{mean(values) * scale:.2f} ± {stdev(values) * scale:.2f}'

    def table(headers, rows):
        lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        return '\n'.join(lines + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])

    def phase_rows(run):
        rows = {}
        for arm, row in run['arms'].items():
            if arm in gated_arms:
                rows[f'{arm} live'] = row['live']
                rows[f'{arm} reset'] = row['reset']
            rows[arm] = row
        return rows

    def score_cells(rows):
        metrics = [
            ('scores', 'prior', 100), ('scores', 'novel', 100),
            ('scores', 'chatter_nll', 1), ('scores', 'routine_nll', 1), ('scores', 'rare_nll', 1),
            (None, 'tok_s', 1), (None, 'seconds', 1),
        ]
        cells = [rows[0]['slow_updates']]
        for group, name, scale in metrics:
            values = [(row[group] if group else row)[name] for row in rows]
            cells.append(summary(values, scale) if len(rows) > 1 else f'{values[0] * scale:.2f}')
        return cells

    def rate_cells(row):
        cells = []
        for event in ('writes', 'promotions'):
            counts = row['counts']
            total = sum(counts[kind][event] for kind in KINDS)
            cells.extend(counts[kind][event] / counts[kind]['seen'] for kind in KINDS)
            cells.append(counts['fact'][event] / total if total else None)
        return [row['reset_drop'], row['sleep_gain'], *cells]

    score_headers = ('Arm', 'Slow steps', 'Prior %', 'Wake %', 'Chatter NLL', 'Routine NLL', 'Rare NLL', 'tok/s', 'Seconds')
    rate_headers = ('Arm', 'Live minus reset (pp)', 'Sleep minus reset (pp)', *(
        f'{label} {kind} %' for label in ('Write', 'Promote')
        for kind in (*KINDS, 'fact precision')
    ))
    prior = summary([run['warmup']['prior'] for run in runs], 100)
    novel = summary([run['warmup']['novel'] for run in runs], 100)
    phases = [phase_rows(run) for run in runs]
    lines = [
        f'Warmup prior accuracy {prior}% and wake accuracy {novel}%. Values use sample SD across {len(runs)} seeds.',
        '### Across seeds',
        table(score_headers, (
            (arm, *score_cells([phase[arm] for phase in phases]))
            for arm in phases[0]
        )),
        table(rate_headers, (
            (arm, *(summary(list(values), 100) if all(value is not None for value in values) else '—'
                    for values in zip(*(rate_cells(run['arms'][arm]) for run in runs), strict=True)))
            for arm in gated_arms
        )),
    ]
    for run, phase in zip(runs, phases, strict=True):
        lines.extend([
            f"### Seed {run['seed']}",
            f"Warmup prior {run['warmup']['prior']:.2%}, wake {run['warmup']['novel']:.2%}.",
            table(score_headers, ((arm, *score_cells([row])) for arm, row in phase.items())),
            table(rate_headers, (
                (arm, *(f'{value * 100:.2f}' if value is not None else '—' for value in rate_cells(run['arms'][arm])))
                for arm in gated_arms
            )),
        ])
    lines.extend([
        '### Outcome checks',
        table(('Check', 'Passing seeds'), (
            (proof, ', '.join(str(run['seed']) for run in runs if run['proofs'][proof]) or 'None')
            for proof in runs[0]['proofs']
        )),
    ])
    deltas = retention_deltas(runs)
    delta_rows = [(f"Seed {run['seed']}", f'{delta * 100:+.2f}') for run, delta in zip(runs, deltas, strict=True)]
    delta_rows.append(('Mean ± sample SD', summary(deltas, 100)))
    lines.append(table(('Learnability prior retention minus CE Replay', 'Percentage points'), delta_rows))
    return '\n\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='write per-seed results to stdout')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='tmt-three-tier-') as directory:
        path = Path(directory) / 'warmup.safetensors'
        runs = [run_seed(seed, path) for seed in SEEDS]
    print(json.dumps(runs, indent=2, allow_nan=False) if args.json else markdown(runs))
    passed = all(all(run['proofs'].values()) for run in runs) and mean(retention_deltas(runs)) >= 0
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
