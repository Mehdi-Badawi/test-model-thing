"""Compare conflict-masked LwF against the original eight-night baselines."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean

import mlx.core as mx

from tmt.runtime import checkpoint, lwf_8night_stress as stress, lwf_sleep_benchmark as replay, selective_lwf as selective
from tmt.runtime.regularization import log_probs, mean_teacher_kl
from tmt.runtime.regularization_benchmark import pretrain
from tmt.util.validation import require


BASELINES = (replay.ONLINE, replay.ROLLING, replay.DUAL, replay.DUAL_HYBRID,
             replay.FULL_CE, replay.FULL_KL, replay.FORMAT)
GRID = (
    selective.Mask(1.0, 0.5, 0.5),
    selective.Mask(1.0, 2.0, 1.0),
    selective.Mask(1.0, 8.0, 2.0),
    selective.Mask(0.25, 2.0, 1.0),
    selective.Mask(1.0, 0.5, 1.0, 'agreement'),
)
BOUNDARY = 4


class MeasuredRolling(replay.Arm):
    """Measure the original unit-weight loss at the logits used in each update."""

    def _learn_anchored(self, context, target, teachers) -> None:
        (teacher,) = (log_probs(teacher.logits(context)) for teacher in teachers)
        self.model.replay_prefix(context[:-1])
        _, (logits, _) = self.model.train_step(
            (context[-1], target, target == 256), logit_loss = lambda logits: {
                'anchor_kl': mean_teacher_kl(log_probs(logits), (teacher,)),
            },
        )
        student = log_probs(logits)
        p_student, p_teacher = mx.exp(student), mx.exp(teacher)
        ce = p_student.at[target].add(-1.0)
        kl = p_student - p_teacher
        values = mx.stack([kl[target], selective.target_conflict(student, teacher, target), mx.sum(ce * kl)])
        self.measurements.append((len(context), *values.tolist()))

    def train_night(self, *args, **kwargs):
        self.measurements = []
        return super().train_night(*args, **kwargs)

    def summary(self):
        by_position = {}
        for position in sorted({row[0] for row in self.measurements}):
            pressure, relative_pressure, alignment = zip(
                *(row[1:] for row in self.measurements if row[0] == position),
            )
            opposing = [ratio for ratio in relative_pressure if ratio > 0]
            by_position[position] = {
                'updates': len(pressure),
                'target_opposition_fraction': len(opposing) / len(pressure),
                'mean_positive_target_pressure': mean(max(0.0, value) for value in pressure),
                'opposition_at_least_ce': sum(value >= 1.0 for value in relative_pressure),
                'negative_gradient_dot_fraction': mean(value < 0 for value in alignment),
            }
        return by_position


def run_arm(arm, sequence, *, after = 0, until = stress.NIGHTS) -> list[dict]:
    scorecard = stress.Scorecard()
    require(0 <= after <= BOUNDARY and after < until <= stress.NIGHTS, 'invalid night range')
    # Through N4, the scorecard only needs the arrival history to rebuild its cohorts.
    for current in sequence[:after]:
        scorecard.score(arm.model, current)
    results = []
    for night in range(after + 1, until + 1):
        row = stress.run_night(arm, scorecard, sequence[night - 1], night)
        if isinstance(arm, MeasuredRolling):
            row['gradient_diagnostics'] = arm.summary()
        results.append(row)
    return results


def trial(base, seed: int, track: str, phase: str, frozen: dict | None = None) -> dict:
    sequence = stress.sessions(seed, track)
    baselines = []
    for name in BASELINES:
        arm_class = MeasuredRolling if phase == 'dev' and name == replay.ROLLING else replay.Arm
        baselines.extend(run_arm(arm_class(base, name, seed, stress.BALANCE), sequence))
    candidates = []
    for name in selective.ARMS:
        masks = GRID if phase == 'dev' else (frozen[name],)
        for mask in masks:
            arm = selective.Arm(base, name, seed, stress.BALANCE, mask)
            candidates.append({'arm': name, 'mask': asdict(mask), 'results': run_arm(arm, sequence)})
    return {'seed': seed, 'track': track, 'baselines': baselines, 'candidates': candidates}


def select(dev_rows: list[dict]) -> dict[str, selective.Mask]:
    expected = {(seed, track) for seed in replay.DEV_SEEDS for track in stress.TRACKS}
    pairs = {(row['seed'], row['track']) for row in dev_rows}
    require(len(dev_rows) == len(expected) and pairs == expected, 'selection requires the complete dev matrix')
    selected = {}
    for name in selective.ARMS:
        def rank(mask):
            final = {track: [] for track in stress.TRACKS}
            for row in dev_rows:
                matches = [candidate['results'][-1] for candidate in row['candidates']
                           if candidate['arm'] == name and candidate['mask'] == asdict(mask)]
                require(len(matches) == 1 and matches[0]['night'] == stress.NIGHTS, 'missing dev candidate')
                final[row['track']].append(matches[0])
            revision = final['revisions']
            disjoint = mean(row['latest_accuracy'] for row in final['disjoint'])
            latest = mean(row['latest_accuracy'] for row in revision)
            revised = mean(row['revision_latest_accuracy'] for row in revision)
            obsolete = mean(row['obsolete_reversal_rate'] for row in revision)
            unchanged = mean(mean(row['session_recall'][2:4]) for row in revision)
            if name == selective.HYBRID:
                return latest + disjoint + revised - obsolete, unchanged
            penalty = max(0.0, 0.9 - disjoint) + max(0.0, 0.9 - revised) + max(0.0, obsolete - 0.1)
            return latest - penalty, unchanged

        selected[name] = max(GRID, key = rank)
    return selected


def seed_trials(seed: int, *, phase: str, frozen: dict | None) -> list[dict]:
    base = pretrain(stress.ORIGIN.facts, seed)
    return [trial(base, seed, track, phase, frozen) for track in stress.TRACKS]


def frozen_dev(seed: int, track: str, name: str, mask: selective.Mask, *,
               save_night4: Path | None, resume: Path | None) -> dict:
    base = pretrain(stress.ORIGIN.facts, seed)
    arm = selective.Arm(base, name, seed, stress.BALANCE, mask)
    sequence = stress.sessions(seed, track)
    metadata = {'selective_lwf': json.dumps({
        'version': 1, 'seed': seed, 'track': track, 'arm': name, 'night': BOUNDARY, 'mask': asdict(mask),
    }, sort_keys = True)}
    if resume is not None:
        model, config = checkpoint.load(resume, expected_metadata = metadata)
        require(config == arm.model.config, 'checkpoint model configuration mismatch')
        require(model.optimizer.opt.step.item() == base.optimizer.opt.step.item() + BOUNDARY * replay.BUDGET,
                'checkpoint optimizer step does not match the requested night')
        arm.model = model
        if name == selective.HYBRID:
            arm.prior = model.consolidation.memory

    results = run_arm(arm, sequence, after = BOUNDARY if resume is not None else 0,
                      until = BOUNDARY if save_night4 is not None else stress.NIGHTS)
    if save_night4 is not None:
        model = arm.model
        checkpoint.save(save_night4, model, model.config, model.tokenizer.mergelist(), metadata = metadata)
    return {'seed': seed, 'track': track, 'arm': name, 'mask': asdict(mask), 'results': results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('phase', choices = ('dev', 'select', 'frozen-dev', 'held-out'))
    parser.add_argument('--seed', type = int, choices = replay.DEV_SEEDS)
    parser.add_argument('--dev-results', type = Path, nargs = '+')
    parser.add_argument('--jobs', type = int, default = 1)
    parser.add_argument('--arm', choices = selective.ARMS)
    parser.add_argument('--track', choices = stress.TRACKS)
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument('--save-night4', type = Path)
    boundary.add_argument('--resume', type = Path)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.seed is not None and args.phase not in ('dev', 'frozen-dev'):
        parser.error('--seed requires dev or frozen-dev')
    if args.phase != 'frozen-dev' and any((args.arm, args.track, args.save_night4, args.resume)):
        parser.error('--arm, --track, --save-night4 and --resume require frozen-dev')
    if args.phase == 'select':
        if not args.dev_results:
            parser.error('select requires --dev-results')
        selected = select([json.loads(line) for path in args.dev_results for line in path.read_text().splitlines()])
        replay.emit({name: asdict(mask) for name, mask in selected.items()})
        return
    if args.dev_results:
        parser.error('--dev-results requires select')

    frozen = None
    if args.phase in ('held-out', 'frozen-dev'):
        from tmt.runtime.selective_lwf_frozen import MASKS

        frozen = MASKS
    if args.phase == 'frozen-dev':
        if args.seed is None or args.arm is None or args.track is None:
            parser.error('frozen-dev requires --seed, --arm and --track')
        replay.emit(frozen_dev(args.seed, args.track, args.arm, frozen[args.arm],
                               save_night4 = args.save_night4, resume = args.resume))
        return
    if args.phase == 'held-out':
        seeds = replay.TEST_SEEDS
    else:
        seeds = (args.seed,) if args.seed is not None else replay.DEV_SEEDS
    run = partial(seed_trials, phase = args.phase, frozen = frozen)
    workers = min(args.jobs, len(seeds))
    if workers == 1:
        for seed in seeds:
            for row in run(seed):
                replay.emit(row)
    else:
        with ProcessPoolExecutor(workers, mp_context = multiprocessing.get_context('spawn')) as pool:
            for pair in pool.map(run, seeds):
                for row in pair:
                    replay.emit(row)


if __name__ == '__main__':
    main()
