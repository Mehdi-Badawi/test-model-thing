"""Wave 22 paired Wake-to-Sleep experiment for Host R's WSL CPU environment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import json
from math import log, sqrt
from multiprocessing import get_context
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
from time import perf_counter

import mlx.core as mx

from tmt.runtime import consolidation, three_tier_benchmark as bench
from tmt.runtime import titans_conflict_ablation as ablation
from tmt.runtime import titans_conflict_frozen as wave16
from tmt.runtime import titans_multisession as multisession
from tmt.util.validation import require


DEV = ablation.DEV
HELD_OUT = (667, 678, 689, 700, 711, 722, 733, 744)
PRIOR_SEED_MAX = 599
ENDPOINTS = (4, 8)
STEPS = bench.DEFAULT_SLEEP_STEPS
METRICS = ('wake', 'latest', 'revised', 'unchanged')
BASELINES = ('wave16', 'raw_wake', 'online')
ROOT = Path(__file__).resolve().parents[3]
T_CRITICAL_DF7 = 2.3646242515927844


@dataclass(frozen = True)
class Arm:
    direct: bool = True
    temperature: float = 1.0
    value_mass: float | None = None
    pooled: bool = False


ARMS = {
    'wave16': Arm(),
    'raw_wake': Arm(direct = False),
    'online': Arm(),
    'mass': Arm(value_mass = 0.99),
    'sharp_mass': Arm(temperature = 0.25, value_mass = 0.99),
    'pool_mass': Arm(value_mass = 0.99, pooled = True),
    'sharp_pool': Arm(temperature = 0.25, value_mass = 0.99, pooled = True),
    'harder_pool': Arm(temperature = 0.10, value_mass = 0.99, pooled = True),
}


def validate_seeds(split: str, seeds: tuple[int, ...]) -> None:
    require(split in ('dev', 'held-out'), 'unknown split')
    require(all(type(seed) is int for seed in seeds), 'seed IDs must be integers')
    if split == 'held-out':
        require(all(seed > PRIOR_SEED_MAX for seed in seeds), 'held-out seed overlaps the prior range <= 599')
    expected = DEV if split == 'dev' else HELD_OUT
    require(seeds == expected and len(set(seeds)) == len(seeds), f'{split} requires the fixed unique seed list')


def verify_freeze(freeze_commit: str, root: Path = ROOT) -> None:
    """Check live HEAD and the entire worktree using Windows PowerShell Git."""
    require(isinstance(freeze_commit, str) and re.fullmatch(r'[0-9a-f]{40}', freeze_commit),
            'held-out requires the full lowercase freeze commit SHA')
    command = f"""
        $head = git.exe rev-parse --verify HEAD
        if ($LASTEXITCODE -ne 0) {{ exit 3 }}
        if ($head -cne '{freeze_commit}') {{ exit 4 }}
        $changes = git.exe status --porcelain=v1 --untracked-files=all
        if ($LASTEXITCODE -ne 0) {{ exit 3 }}
        if ($changes) {{ exit 5 }}
        exit 0
    """
    result = subprocess.run(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
        cwd = root, capture_output = True, timeout = 30,
    )
    require(result.returncode != 4, 'freeze commit does not match HEAD')
    require(result.returncode != 5, 'freeze requires a clean worktree and index')
    require(result.returncode == 0, 'Windows Git could not verify the freeze')


def _log_probs(scores: mx.array) -> mx.array:
    return scores - mx.logsumexp(scores, axis = -1, keepdims = True)


def replay_targets(wake: mx.array, prior: ablation.PriorReads, conflict: mx.array, arm: Arm) -> mx.array:
    """Freeze full-vocabulary logits after calibrating and optionally pooling each entity."""
    scores = mx.array(wake)
    if arm.value_mass is not None:
        values = mx.array(bench.VALUES)
        other = mx.array([token for token in range(scores.shape[-1]) if token not in bench.VALUES])
        scores[..., values] = _log_probs(wake[..., values] / arm.temperature) + log(arm.value_mass)
        scores[..., other] = _log_probs(wake[..., other]) + log(1.0 - arm.value_mass)
    scores = ablation._mask(scores, prior, conflict)
    if arm.pooled:
        pooled = mx.logsumexp(_log_probs(scores), axis = 0, keepdims = True) - log(scores.shape[0])
        scores = mx.broadcast_to(pooled, scores.shape)
    return mx.stop_gradient(scores)


def _teacher_stats(scores: mx.array, labels: mx.array) -> dict:
    values = mx.array(bench.VALUES)
    joint = mx.exp(_log_probs(scores)[..., values])
    value_mass = mx.sum(joint, axis = -1)
    conditional = mx.softmax(scores[..., values], axis = -1)
    correct = (values == labels[..., None])
    return {
        'value_mass': mx.mean(value_mass).item(),
        'conditional_top_probability': mx.mean(mx.max(conditional, axis = -1)).item(),
        'observed_value_probability': mx.mean(mx.sum(mx.where(correct, joint, 0), axis = -1)).item(),
        'value_accuracy': 100 * mx.mean(values[mx.argmax(conditional, axis = -1)] == labels).item(),
    }


def _replay(model, data: ablation.Arrival, scores: mx.array, steps: int, *, online: bool) -> int:
    # Hard labels are the current stream arrivals in Online. Both objectives
    # see the same wrappers, update the same rows, and consume the same steps.
    targets = (data.observed,) * len(data.queries) if online else scores
    batches = tuple(consolidation.ReplayBatch(query, target) for query, target in zip(
        data.queries, targets, strict = True,
    ))
    return bench._fit(model, steps, batches, batches, trainable_tokens = tuple(data.keys.tolist()))


def run_night(source, seen, data: ablation.Arrival, arm_name: str, *, steps: int = STEPS):
    arm = ARMS[arm_name]
    model = bench._new_model(source, steps)
    probe = multisession.Probe.build(seen)
    before = consolidation.morning(model, probe.batch.query)
    conflict = data.prior.conflicts(wave16.MARGIN)
    wake, _ = ablation._wake(model, data, conflict, wave16.BETA, arm.direct)
    scores = replay_targets(wake, data.prior, conflict, arm)
    teacher = _teacher_stats(wake, data.observed)
    sleep_teacher = None if arm_name == 'online' else _teacher_stats(scores, data.observed)
    training_queries = mx.concatenate(data.queries)
    training_labels = mx.tile(data.observed, len(data.queries))
    replay_before = consolidation.morning(model, training_queries)
    updates = _replay(model, data, scores, steps, online = arm_name == 'online')
    after = consolidation.morning(model, probe.batch.query)
    drift = probe.drift(before, after, probe.prior)
    if probe.prior:
        indices = probe.indices(probe.prior)
        require(drift == 0.0 and mx.array_equal(before[indices], after[indices]).item(),
                'Sleep changed untouched prior logits')
    current = probe.sessions[f'S{len(seen)}']
    row = {
        'wake': ablation._wake_metrics(wake, data)['current'],
        'teacher': teacher, 'sleep_target': sleep_teacher,
        'replay_before': bench._metrics(replay_before, training_labels),
        'replay_after': bench._metrics(consolidation.morning(model, training_queries), training_labels),
        'current': probe.metrics(after, current), 'latest': probe.metrics(after, probe.latest),
        'untouched_drift': drift, 'untouched_facts': len(probe.prior), 'updates': updates,
    }
    for name in ('revised', 'unchanged'):
        indices = tuple(current.start + index for index in getattr(data, name))
        if indices:
            row[name] = probe.metrics(after, indices)
    return model, row


def _trial(seed: int, *, arm_names: tuple[str, ...]) -> dict:
    mx.set_default_device(mx.cpu)
    source, training, diagnostics, stream, data = ablation.prepare(seed, wave16.READ_WEIGHT, progress = _progress)
    results = {}
    for name in arm_names:
        model = source
        rows = []
        for night, arrival in enumerate(data, 1):
            model, row = run_night(model, stream[:night], arrival, name)
            rows.append(row)
        results[name] = rows
        _progress(f'seed {seed} {name} complete through N{len(rows)}')
    return {'pretraining': training, 'teacher_diagnostics': diagnostics, 'arms': results}


def select_dev(trials: dict) -> tuple[str, dict]:
    validate_seeds('dev', tuple(trials))
    scores = {
        arm: {
            metric: mean(trial['arms'][arm][night - 1][metric]['accuracy']
                         for trial in trials.values() for night in ENDPOINTS)
            for metric in ('latest', 'revised', 'unchanged')
        }
        for arm in ARMS if arm not in BASELINES
    }
    # The insertion order above is the final tie-break, favoring simpler arms.
    winner = max(scores, key = lambda arm: tuple(scores[arm].values()))
    return winner, scores


def paired_ci(deltas: list[float]) -> dict:
    require(len(deltas) == len(HELD_OUT), 'paired CI requires eight seed differences')
    estimate = mean(deltas)
    sd = stdev(deltas)
    half_width = T_CRITICAL_DF7 * sd / sqrt(len(deltas))
    return {'mean_pp': estimate, 'sd_pp': sd, 'low_pp': estimate - half_width, 'high_pp': estimate + half_width,
            'seed_deltas_pp': deltas}


def _summarize(trials: dict, arm_names: tuple[str, ...], selected: str, held_out: bool):
    def values(arm, night, metric):
        return [trial['arms'][arm][night - 1][metric]['accuracy'] for trial in trials.values()]

    result = {}
    for night in ENDPOINTS:
        row = {'means': {
            arm: {metric: mean(values(arm, night, metric)) for metric in (*METRICS, 'current')}
            for arm in arm_names
        }}
        if held_out:
            row['selected_contrasts'] = {
                control: {
                    metric: paired_ci([new - old for new, old in zip(
                        values(selected, night, metric), values(control, night, metric), strict = True,
                    )])
                    for metric in (*METRICS, 'current')
                }
                for control in ('online', 'wave16')
            }
        result[night] = row
    return result


def run(split: str, seeds: tuple[int, ...], freeze_commit: str | None) -> dict:
    validate_seeds(split, seeds)
    held_out = split == 'held-out'
    if held_out:
        verify_freeze(freeze_commit)
        from tmt.runtime.titans_wake_transfer_frozen import DEV_ARTIFACT_SHA256, SELECTED

        require(SELECTED in ARMS and SELECTED not in BASELINES, 'frozen calibration arm is invalid')
        require(re.fullmatch(r'[0-9a-f]{64}', DEV_ARTIFACT_SHA256), 'frozen development digest is invalid')
        arm_names = (*BASELINES, SELECTED)
    else:
        arm_names = tuple(ARMS)
    start = perf_counter()
    worker = partial(_trial, arm_names = arm_names)
    with ProcessPoolExecutor(max_workers = 3, mp_context = get_context('spawn')) as pool:
        trials = dict(zip(seeds, pool.map(worker, seeds), strict = True))
    if held_out:
        selected, selection_scores = SELECTED, None
        verify_freeze(freeze_commit)
    else:
        selected, selection_scores = select_dev(trials)
    return {
        'settings': {
            'split': split, 'seeds': seeds, 'freeze_commit': freeze_commit, 'selected': selected,
            'dev_artifact_sha256': DEV_ARTIFACT_SHA256 if held_out else None,
            'arms': {name: asdict(ARMS[name]) for name in arm_names},
            'nights': ablation.NIGHTS, 'slow_updates_per_night': STEPS, 'rows_per_update': 2 * bench.FACTS_PER_NIGHT,
            'pretrain_steps': bench.DEFAULT_PRETRAIN_STEPS, 'pretrain_batch': bench.DEFAULT_PRETRAIN_BATCH,
            'sleep_lr': bench.SLEEP_LR, 'beta': wave16.BETA, 'margin': wave16.MARGIN, 'mask_mass': ablation.MASK_MASS,
            'prior_seed_max': PRIOR_SEED_MAX, 'device': 'cpu', 'mlx_version': mx.__version__,
        },
        'selection_scores': selection_scores,
        'endpoints': _summarize(trials, arm_names, selected, held_out),
        'seeds': trials,
        'seconds': perf_counter() - start,
    }


def _progress(message):
    print(message, flush = True)


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('split', choices = ('dev', 'held-out'))
    parser.add_argument('output', type = Path)
    parser.add_argument('--freeze', help = 'full commit SHA for the clean frozen Windows checkout')
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(ROOT / 'runs'), 'artifact path must be under ignored runs/')
    require(not output.exists(), 'artifact already exists')
    require(args.split == 'held-out' or args.freeze is None, 'dev does not take a freeze commit')
    seeds = DEV if args.split == 'dev' else HELD_OUT
    report = run(args.split, seeds, args.freeze)
    output.parent.mkdir(parents = True, exist_ok = True)
    with output.open('x', encoding = 'utf-8') as artifact:
        json.dump(report, artifact, indent = 2, allow_nan = False)
        artifact.write('\n')
    _progress(f'wrote {output.name}')


if __name__ == '__main__':
    main()
