"""Run the dim-128 shift and four-night adapter routing benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from itertools import cycle
import json
import math
from pathlib import Path, PureWindowsPath
import random
from statistics import mean
import subprocess
import sys

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, modular_matrix as matrix, scaled_archs as scaled
from tmt.runtime.adapter_routing import KeySupport, RoutingConfig
from tmt.runtime.consolidation import ConsolidationConfig


DEV = (11, 22, 33)
HELD_OUT = (44, 55, 66, 77, 88)
ONLINE, REPLAY = scaled.ARMS[:2]
SLEEP = scaled.SLEEP_TOKEN
ALWAYS = 'Always-Attached Adapter'
SELF = 'Self-Routed Adapter'
ORACLE = 'Oracle-Routed Adapter'
DETACHED = matrix.DETACHED
ARMS = (ONLINE, REPLAY, SLEEP, ALWAYS, SELF, ORACLE, DETACHED)
UPDATES = scaled.SHIFT_UPDATES
BUDGET = UPDATES * scaled.BATCH * scaled.WIDTH
KEY_POSITION = scaled.WIDTH - 3
FROZEN_CONFIG = Path(__file__).with_name('routing_freeze.json')
DEV_CONFIGS = tuple(RoutingConfig(strength, full_support)
                    for strength in (0.25, 0.5, 0.75, 1.0) for full_support in (1, 16))
Route = Callable[[tuple[int, ...]], tuple[float, ...]]


@dataclass(frozen=True)
class Session:
    documents: tuple[bytes, ...]
    groups: dict[str, tuple[cl.Fact, ...]]


def shift(seed: int):
    corpus = scaled.make_corpus(seed)
    return corpus.base, (Session(corpus.shift, {name: getattr(corpus, name) for name in cl.PARTITIONS}),)


def four_nights(seed: int):
    """Seeded acquisitions and revisions across four consecutive nights."""
    rng = random.Random(seed)
    names = list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&*+-/@^_')
    rng.shuffle(names)
    codes = scaled.CHOICES

    def fresh(keys):
        values = list(codes * (len(keys) // len(codes)))
        rng.shuffle(values)
        return tuple(cl.Fact(key, value, codes[(codes.index(value) + 1) % len(codes)])
                     for key, value in zip(keys, values, strict=True))

    def documents(facts):
        rows = []
        for wrapper in ('Save', 'Read'):
            block = [f'{wrapper} code -> {fact.name}{fact.target}.'.encode('ascii') for fact in facts]
            rng.shuffle(block)
            rows.extend(block)
        return tuple(rows)

    unchanged = fresh(names[:16])
    revisable = fresh(names[16:32])
    base = documents(unchanged + revisable)
    latest = {}
    sessions = []
    offset = 0
    for index, prior_count in enumerate((8, 4, 2, 2)):
        prior = revisable[offset:offset + prior_count]
        offset += prior_count
        history = rng.sample(list(latest.values()), 8 - prior_count)
        updated = tuple(cl.Fact(fact.name, rng.choice(codes.replace(fact.target, '')), fact.target)
                        for fact in (*prior, *history))
        new = fresh(names[32 + index * 8:40 + index * 8])
        revised_keys = {fact.name for fact in updated}
        retained = tuple(fact for key, fact in latest.items() if key not in revised_keys)
        groups = {'unchanged': unchanged, 'new': new, 'updated': updated}
        if retained:
            groups['retained'] = retained
        sessions.append(Session(documents(new + updated), groups))
        latest.update((fact.name, fact) for fact in (*new, *updated))
    return base, tuple(sessions)


def observed_keys(window) -> tuple[int, ...]:
    """Extract the content field of each training record at the corpus boundary."""
    return tuple(row[KEY_POSITION] for row in window)


def score(model, session, adapter=None, *, route: Route | None = None, wrapper='Rave code -> '):
    scores, margins = {}, []
    for name, facts in session.groups.items():
        metrics, group_margins = scaled.score_facts(model, facts, adapter, route=route, wrapper=wrapper)
        scores.update({f'{name}_{metric}': value for metric, value in metrics.items()})
        if name == 'updated':
            margins = group_margins
    if not all(map(math.isfinite, (*scores.values(), *margins))):
        raise RuntimeError('non-finite routing benchmark metric')
    return scores, margins


def batches(documents):
    return tuple(scaled.batches(documents, stop=True))


def training(timed, *, replay_tokens=0):
    return {
        **matrix.optimizer_budget(timed.updates, timed.optimized_tokens, timed.updates, UPDATES, BUDGET),
        'wake_tokens': timed.wake_tokens, 'replay_tokens': replay_tokens,
    }


def run_workload(seed, base, sessions, configs, *, dev=False):
    """Share the exact warmup and independently evolve each training arm."""
    config = scaled.model_config('tmt0', scaled.LAYERS)
    checkpoint.seed(seed)
    frozen = Model(config)
    base_batches = batches(base)
    scaled.train(frozen, base_batches, scaled.WARMUP_UPDATES)
    state = frozen.trainable_parameters(), tree_map(lambda value: value, frozen.optimizer.opt.state)
    checkpoint_leaves = tree_flatten(state)
    adapter = cl.DecoderAdapter(frozen, matrix.RANK, seed)
    support = KeySupport()
    nights = []
    active = set()
    candidates = [[] for _ in configs]
    if not dev:
        online, replay = (Model(config) for _ in range(2))
        prior_wake = base[:len(base) // 2]
        wake_capacity = sum(map(len, prior_wake)) + sum(sum(map(len, session.documents)) // 2 for session in sessions)
        sleep_config = ConsolidationConfig(capacity=wake_capacity, sleep_steps=UPDATES, seed=seed)
        sleeper = Model({**config, 'batch_size': BUDGET // UPDATES, 'consolidation': asdict(sleep_config)})
        for worker in (online, replay, sleeper):
            cl.restore_training(worker, *state)
        prior_wake_tokens = sleeper.consolidation.wake_documents(sleeper, prior_wake)
        sleeper.consolidation.clear_fast()
        history = list(base)
    for night, session in enumerate(sessions, 1):
        before = score(frozen, session)
        incoming = batches(session.documents)
        adapter_training = training(scaled.train(
            frozen, incoming, UPDATES, adapter=adapter,
            observe=lambda current: support.observe(observed_keys(current)),
        ))
        active.update(ord(fact.name) for name in ('new', 'updated') for fact in session.groups[name])

        def oracle(keys):
            return tuple(float(key in active) for key in keys)

        after = score(frozen, session, adapter)
        oracle_after = score(frozen, session, adapter, route=oracle)
        for params, rows in zip(configs, candidates, strict=True):
            route = partial(support.alpha, config=params)
            routed = score(frozen, session, adapter, route=route)
            rows.append(cl.arm_result(adapter_training, *before, *routed))

        detached = score(frozen, session, adapter, route=lambda keys: (0.0,) * len(keys))
        current_leaves = tree_flatten((frozen.trainable_parameters(), frozen.optimizer.opt.state))
        if detached != before or any(
            path != initial_path or not mx.array_equal(value, initial).item()
            for (path, value), (initial_path, initial) in zip(current_leaves, checkpoint_leaves, strict=True)
        ):
            raise RuntimeError('zero routing changed the frozen warmup baseline')

        arms = {}
        if not dev:
            prior = history.copy()
            if len(sessions) > 1:
                random.Random((seed << 8) + night).shuffle(prior)
            replay_schedule = tuple(batch for pair in zip(cycle(incoming), batches(prior)) for batch in pair)
            for arm, worker, schedule in ((ONLINE, online, incoming), (REPLAY, replay, replay_schedule)):
                timed = scaled.train(worker, schedule, UPDATES)
                spent = training(timed, replay_tokens=BUDGET // 2 if arm == REPLAY else 0)
                arms[arm] = cl.arm_result(spent, *before, *score(worker, session))
            memory = sleeper.consolidation
            wake_tokens = memory.wake_documents(sleeper, session.documents[:len(session.documents) // 2])
            step = sleeper.optimizer.opt.state['step'].item()
            slept = memory.sleep(sleeper, batched=True)
            completed = sleeper.optimizer.opt.state['step'].item() - step
            if slept.steps != completed or not all(map(math.isfinite, (slept.loss, slept.teacher_kl, slept.anchor_kl))):
                raise RuntimeError('wake-to-sleep training failed')
            spent = training(scaled.TimedTraining(completed, completed * sleeper.batch_size, 0.0,
                                                 wake_tokens + prior_wake_tokens))
            arms[SLEEP] = cl.arm_result(spent, *before, *score(sleeper, session))
            prior_wake_tokens = 0
            history.extend(session.documents)
        arms.update({
            ALWAYS: cl.arm_result(adapter_training, *before, *after),
            SELF: candidates[0][-1],
            ORACLE: cl.arm_result(adapter_training, *before, *oracle_after),
            DETACHED: cl.arm_result(adapter_training, *before, *detached),
        })
        nights.append({'night': night, 'warmup': before[0], 'arms': arms})
    return {'nights': nights, 'candidates': candidates} if dev else {'nights': nights}


def run(seeds, configs, *, dev=False, progress=None):
    runs = {}
    with checkpoint.preserve_seed():
        for name, workload in (('shift', shift), ('four_nights', four_nights)):
            runs[name] = {}
            for seed in seeds:
                runs[name][seed] = run_workload(seed, *workload(seed), configs, dev=dev)
                if progress is not None:
                    progress(f'{name} seed {seed} complete')
    return runs


def select(runs):
    """Weight the two workloads equally when selecting on dev acquisition NLL."""
    trials = []
    for index, config in enumerate(DEV_CONFIGS):
        nll = {}
        for name, seeds in runs.items():
            nll[name] = mean(mean(
                row['after'][f'{group}_target_span_nll']
                for row in seed['candidates'][index]
                for group in ('new', 'updated', 'retained') if f'{group}_target_span_nll' in row['after']
            ) for seed in seeds.values())
        trials.append({**asdict(config), **nll, 'objective': mean(nll.values())})
    winner = min(trials, key=lambda row: row['objective'])
    return {'dev_seeds': DEV, 'routing': {key: winner[key] for key in asdict(DEV_CONFIGS[0])}, 'trials': trials}


def frozen_config(sha: str):
    """Require a clean checkout of the immutable freeze before held-out evaluation."""
    root = Path(__file__).resolve().parents[3]
    pointer = root / '.git'
    git_executable = 'git'
    if sys.platform == 'linux' and pointer.is_file():
        gitdir = pointer.read_text(encoding='utf-8').strip().removeprefix('gitdir: ')
        # Windows Git writes a drive-letter path in its worktree pointer on WSL.
        if PureWindowsPath(gitdir).drive:
            git_executable = 'git.exe'

    def git(*args):
        return subprocess.check_output((git_executable, *args), cwd=root, text=True).strip()

    if sha != git('rev-parse', 'HEAD') or git('status', '--porcelain'):
        raise ValueError('held-out evaluation requires the full freeze SHA at a clean HEAD')
    if not FROZEN_CONFIG.is_file():
        raise ValueError('freeze dev routing before evaluating held-out seeds')
    record = json.loads(FROZEN_CONFIG.read_text(encoding='utf-8'))
    if tuple(record['dev_seeds']) != DEV:
        raise ValueError('freeze must contain only the designated dev seeds')
    return RoutingConfig(**record['routing'])


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument('--dev', type=Path, metavar='FREEZE_CONFIG', help='write the selected dev-only routing config')
    split.add_argument('--held-out', metavar='FREEZE_SHA', help='evaluate from a clean checkout of the freeze SHA')
    parser.add_argument('--json', required=True, type=Path, help='write per-seed, per-night scores and budgets')
    args = parser.parse_args()

    def progress(message):
        print(message, file=sys.stderr, flush=True)

    if args.dev is not None:
        runs = run(DEV, DEV_CONFIGS, dev=True, progress=progress)
        record = select(runs)
        write_json(args.dev, record)
        report = {'seeds': DEV, **record, 'runs': runs}
    else:
        try:
            config = frozen_config(args.held_out)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        runs = run(HELD_OUT, (config,), progress=progress)
        report = {'seeds': HELD_OUT, 'freeze_sha': args.held_out, 'routing': asdict(config), 'runs': runs}
    write_json(args.json, report)
