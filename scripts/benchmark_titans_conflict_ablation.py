"""Run the frozen Titans conflict experiment or the development selection sweep."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx

from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime import titans_conflict_ablation as ablation


HELD_OUT_WORKERS = 3


def _settings():
    from tmt.runtime.titans_conflict_frozen import BETA, MARGIN, MEMORY_TEACHER, READ_WEIGHT

    return BETA, MARGIN, MEMORY_TEACHER, READ_WEIGHT


def _run_trial(seed, prepared, threshold, betas, memory_teacher, progress):
    source, training, diagnostics, stream, data = prepared
    return {
        'pretraining': training, 'teacher_diagnostics': diagnostics,
        'detection': [ablation.detections(night, threshold) for night in data],
        'seen_ids': [ablation.detections(night, None) for night in data],
        'arms': ablation.run_seed(
            source, seed, stream, data, threshold, betas, steps = bench.DEFAULT_SLEEP_STEPS,
            memory_teacher = memory_teacher, progress = progress,
        ),
    }


def _held_trial(seed, *, beta, threshold, memory_teacher, weight):
    mx.set_default_device(mx.cpu)
    progress = partial(print, flush = True)
    prepared = ablation.prepare(seed, weight, progress = progress)
    return _run_trial(seed, prepared, threshold, (beta,), memory_teacher, progress)


def run(split: str, freeze: str | None, progress) -> dict:
    start = perf_counter()
    dev = split == 'dev'
    seeds = ablation.DEV if dev else ablation.HELD_OUT
    if dev:
        betas, thresholds, memory_teacher, weight = ablation.BETAS, ablation.THRESHOLDS, True, 0.0
        trials = {seed: ablation.prepare(seed, weight, progress = progress) for seed in seeds}
        threshold_scores = {
            candidate: ablation.detection_summary(
                ablation.detections(night, candidate) for _, _, _, _, data in trials.values() for night in data
            )
            for candidate in thresholds
        }
        threshold = max(thresholds, key = lambda candidate: (
            threshold_scores[candidate]['f1'], threshold_scores[candidate]['precision'], -candidate,
        ))
        results = {str(seed): _run_trial(seed, prepared, threshold, betas, memory_teacher, progress)
                   for seed, prepared in trials.items()}
    else:
        beta, threshold, memory_teacher, weight = _settings()
        betas = (beta,)
        worker = partial(_held_trial, beta = beta, threshold = threshold, memory_teacher = memory_teacher, weight = weight)
        with ProcessPoolExecutor(max_workers = HELD_OUT_WORKERS, mp_context = get_context('spawn')) as pool:
            results = dict(zip(map(str, seeds), pool.map(worker, seeds), strict = True))
        threshold_scores = {
            threshold: ablation.detection_summary(row for seed in results.values() for row in seed['detection']),
        }

    beta_scores = {}
    if dev:
        for beta in betas:
            beta_scores[beta] = mean(
                seed['arms'][f'{arm}/{beta:g}'][night][metric]['accuracy']
                - seed['arms'][control][night][metric]['accuracy']
                for seed in results.values() for night in (3, 7)
                for arm, control in (('erase_only', 'scoped_kl'), ('erase_and_mask', 'mask_only'))
                for metric in ('revised', 'unchanged')
            )
        beta = max(betas, key = lambda candidate: (beta_scores[candidate], -candidate))

    return {
        'settings': {
            'split': split, 'freeze': freeze, 'seeds': seeds, 'nights': ablation.NIGHTS,
            'sleep_steps': bench.DEFAULT_SLEEP_STEPS, 'pretrain_steps': bench.DEFAULT_PRETRAIN_STEPS,
            'pretrain_batch': bench.DEFAULT_PRETRAIN_BATCH, 'beta': beta, 'margin': threshold,
            'beta_candidates': betas, 'mask_mass': ablation.MASK_MASS,
            'memory_teacher': memory_teacher, 'memory_read_weight': weight,
            'mlx_version': mx.__version__, 'device': 'cpu',
        },
        'detection_by_threshold': threshold_scores,
        'beta_selection_scores': beta_scores,
        'seeds': results,
        'seconds': perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('split', choices = ('dev', 'held-out', 'dev-teacher'))
    parser.add_argument('output', type = Path)
    parser.add_argument('--freeze', help = 'Frozen code commit checked in the Windows checkout')
    args = parser.parse_args()
    if args.split == 'held-out' and (args.freeze is None or len(args.freeze) != 40
                                     or any(c not in '0123456789abcdef' for c in args.freeze)):
        parser.error('held-out requires the 40-character frozen code SHA')
    mx.set_default_device(mx.cpu)
    args.output.parent.mkdir(parents = True, exist_ok = True)

    def progress(message):
        print(message, flush = True)

    if args.split == 'dev-teacher':
        report = {}
        for seed in ablation.DEV:
            report[seed] = {}
            for weight in (0.0, 1.0):
                _, training, diagnostics, _, _ = ablation.prepare(seed, weight, progress = progress)
                report[seed][weight] = {'training': training, 'diagnostics': diagnostics}
    else:
        report = run(args.split, args.freeze, progress)
    with args.output.open('x', encoding = 'utf-8') as artifact:
        json.dump(report, artifact, indent = 2, allow_nan = False)
        artifact.write('\n')
    progress(f'wrote {args.output.name}')


if __name__ == '__main__':
    main()
