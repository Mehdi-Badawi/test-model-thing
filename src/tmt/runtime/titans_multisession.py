"""Up to eight nights of synthetic consolidation with fresh morning state."""

from dataclasses import dataclass
from math import log
from pathlib import Path
import random

import mlx.core as mx

from tmt.model.model import Model
from tmt.model.blocks import TITANS_CHUNK_SIZES
from tmt.runtime import checkpoint, consolidation
from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime.titans_pretraining import pretrain
from tmt.util.validation import require, seed as validate_seed


NIGHTS = 4
MAX_NIGHTS = 8
SLEEP_STEPS = bench.DEFAULT_SLEEP_STEPS
SCOPED_ARMS = ('sleep_kl_scoped', 'sleep_kl_scoped_rolling_lwf')
ARMS = ('wake_reset', 'online', 'ce_replay', 'sleep_kl', 'sleep_kl_anchor', *SCOPED_ARMS, 'format_control')
SCENARIOS = ('disjoint', 'shared')
ROLLING_ANCHOR_WEIGHT = 0.10
CHECKPOINT_KEY = 'titans_multisession'
CHECKPOINT_VERSION = 2


def sessions(seed: int, nights: int = NIGHTS) -> dict[str, tuple[bench.Session, ...]]:
    require(type(nights) is int and 1 <= nights <= MAX_NIGHTS, 'invalid session count')
    rng = random.Random(seed + 90_000)
    pool = [key for split in ('development', 'test') for key in bench.SPLITS[split][0]]
    rng.shuffle(pool)
    disjoint = tuple(
        bench.session(rng, pool[start : start + bench.FACTS_PER_NIGHT])
        for start in range(0, NIGHTS * bench.FACTS_PER_NIGHT, bench.FACTS_PER_NIGHT)
    )
    if nights > NIGHTS:
        # These extra byte IDs never occur in pretraining, labels, distractors,
        # or held-out morning wrappers. Preserve the original four-night prefix.
        extra = [*pool[NIGHTS * bench.FACTS_PER_NIGHT:], *range(48, 64),
                 *range(216, 220), *range(224, 256), *range(24, 32)]
        rng.shuffle(extra)
        disjoint += tuple(
            bench.session(rng, extra[start : start + bench.FACTS_PER_NIGHT])
            for start in range(0, (nights - NIGHTS) * bench.FACTS_PER_NIGHT, bench.FACTS_PER_NIGHT)
        )
    seen = set(bench.SPLITS['train'][0])
    for records in disjoint:
        keys = {key for key, _ in records.facts}
        require(
            len(keys) == bench.FACTS_PER_NIGHT and seen.isdisjoint(keys),
            'disjoint sessions must have unique entity IDs outside pretraining',
        )
        seen.update(keys)
    shared = list(disjoint)
    # On N3, N5 and N7 revise half of the session two nights earlier, preserving
    # the disjoint arm's labels and presentation positions at every night.
    shifted = dict(zip(bench.VALUES, bench.VALUES[1:] + bench.VALUES[:1], strict = True))
    for index in range(2, len(shared), 2):
        previous, current = shared[index - 2], disjoint[index]
        revised = []
        for old_group, new_group in zip(previous.groups[:2], current.groups[:2], strict = True):
            key_by_value = {value: key for key, value in old_group}
            revised.append(tuple((key_by_value[shifted[value]], value) for _, value in new_group))
        shared[index] = bench.Session((*revised, *current.groups[2:]))
        original, updated = dict(previous.facts), dict(shared[index].facts)
        overlap = original.keys() & updated.keys()
        require(
            len(overlap) == bench.FACTS_PER_NIGHT // 2
            and all(original[key] != updated[key] for key in overlap),
            'shared odd nights must revise exactly half a session',
        )
    return {'disjoint': disjoint[:nights], 'shared': tuple(shared[:nights])}


def _batches(session: bench.Session, wrappers) -> tuple[consolidation.ReplayBatch, ...]:
    return tuple(bench.presentations(session, pairs)[0] for pairs in wrappers)


def _wake_metrics(replay, current: bench.Session, prior: tuple[bench.Session, ...]) -> dict:
    facts = current.facts
    logits = mx.stack([batch.targets for batch in replay])
    labels = mx.array([value for _, value in facts])
    result = {'current': bench._metrics(logits.flatten(0, 1), mx.tile(labels, len(replay)))}
    old_keys = {key for records in prior for key, _ in records.facts}
    overlap = [index for index, (key, _) in enumerate(facts) if key in old_keys]
    if overlap:
        indices = mx.array(overlap)
        result['revised'] = bench._metrics(logits[:, indices].flatten(0, 1), mx.tile(labels[indices], len(replay)))
    return result


def _rolling_targets(
    model: Model, replay: tuple[consolidation.ReplayBatch, ...],
    current: bench.Session, prior: tuple[bench.Session, ...],
) -> tuple[consolidation.ReplayBatch, ...]:
    prior_keys = {key for records in prior for key, _ in records.facts}
    shared = [index for index, (key, _) in enumerate(current.facts) if key in prior_keys]
    if not shared:
        return replay

    indices = mx.array(shared)
    targets = []
    for batch in replay:
        live = batch.targets[indices]
        anchor = consolidation.morning(model, batch.query[indices])
        # KL to this mixture has the same student gradient as the weighted sum
        # of the two teacher KLs. Keep both query batches and their row weights.
        log_live = live - mx.logsumexp(live, axis = -1, keepdims = True)
        log_anchor = anchor - mx.logsumexp(anchor, axis = -1, keepdims = True)
        logits = mx.array(batch.targets)
        logits[indices] = mx.logaddexp(
            log_live + log(1.0 - ROLLING_ANCHOR_WEIGHT), log_anchor + log(ROLLING_ANCHOR_WEIGHT),
        )
        targets.append(consolidation.ReplayBatch(batch.query, logits))
    return tuple(targets)


def _train(
    model: Model, arm: str, current: bench.Session, prior: tuple[bench.Session, ...],
    control: bench.Session, wrappers, noise_seed: int, wake_batch_size: int,
) -> dict | None:
    if arm == 'wake_reset':
        return _wake_metrics(bench._wake_cache(
            model, current, wrappers, noise_seed, batch_presentations = wake_batch_size,
        ), current, prior)

    if arm == 'online':
        for first, second in bench.replay_schedule(SLEEP_STEPS):
            first_batch, _ = bench.presentations(current, wrappers[first])
            second_batch, _ = bench.presentations(current, wrappers[second])
            consolidation.sleep_step(model, first_batch, second_batch)
        return None

    scope = None
    history = ()
    wake_metrics = None
    if arm == 'format_control':
        primary = _batches(prior[0] if prior else control, wrappers)
    elif arm == 'ce_replay':
        primary = _batches(current, wrappers)
        history = tuple(_batches(records, wrappers) for records in prior)
    else:
        primary = bench._wake_cache(model, current, wrappers, noise_seed, batch_presentations = wake_batch_size)
        wake_metrics = _wake_metrics(primary, current, prior)
        if arm == 'sleep_kl_anchor':
            history = tuple(
                tuple(consolidation.ReplayBatch(
                    batch.query, consolidation.morning(model, batch.query),
                ) for batch in _batches(records, wrappers))
                for records in prior
            )
        if arm in SCOPED_ARMS:
            scope = tuple(key for key, _ in current.facts)
        if arm == 'sleep_kl_scoped_rolling_lwf':
            primary = _rolling_targets(model, primary, current, prior)

    for step, (first, second) in enumerate(bench.replay_schedule(SLEEP_STEPS)):
        other = primary[second]
        if history:
            cycle, session_index = divmod(step, len(history))
            presentation = (cycle + bench.PRESENTATIONS // 2) % bench.PRESENTATIONS
            other = history[session_index][presentation]
        consolidation.sleep_step(model, primary[first], other, trainable_tokens = scope)
    return wake_metrics


@dataclass(frozen = True)
class Probe:
    batch: consolidation.ReplayBatch
    sessions: dict[str, range]
    latest: list[int]
    prior: list[int]
    revisions: tuple[list[int], list[int]]

    @classmethod
    def build(cls, seen: tuple[bench.Session, ...]) -> 'Probe':
        facts = tuple(fact for records in seen for fact in records.facts)
        rows = [(*wrapper, key) for key, _ in facts for wrapper in bench.MORNING_WRAPPERS]
        labels = [value for _, value in facts for _ in bench.MORNING_WRAPPERS]
        groups = {
            f'S{index + 1}': range(index * bench.FACTS_PER_NIGHT, (index + 1) * bench.FACTS_PER_NIGHT)
            for index in range(len(seen))
        }
        first, latest = {}, {}
        for index, (entity, _) in enumerate(facts):
            first.setdefault(entity, index)
            latest[entity] = index
        current_start = len(facts) - bench.FACTS_PER_NIGHT
        retained = [index for index in latest.values() if index < current_start]
        old, new = [], []
        for entity, index in latest.items():
            if first[entity] != index:
                old.append(first[entity])
                new.append(index)
        return cls(
            consolidation.ReplayBatch(mx.array(rows), mx.array(labels)),
            groups, list(latest.values()), retained, (old, new),
        )

    @staticmethod
    def indices(facts) -> mx.array:
        count = len(bench.MORNING_WRAPPERS)
        return (mx.array(list(facts))[:, None] * count + mx.arange(count)).reshape(-1)

    def metrics(self, logits: mx.array, facts) -> dict:
        indices = self.indices(facts)
        return bench._metrics(logits[indices], self.batch.targets[indices])

    def drift(self, before: mx.array, after: mx.array, facts) -> float | None:
        if not facts:
            return None
        indices = self.indices(facts)
        return mx.max(mx.abs(after[indices] - before[indices])).item()


def _night(
    source: Model, arm: str, seen: tuple[bench.Session, ...], seed: int, *, wake_batch_size: int = 1,
) -> tuple[Model, dict]:
    night = len(seen)
    probe = Probe.build(seen)
    # Each night starts a fresh 64-step schedule and carries only the previous
    # slow parameters. Wake state is local to its presentation.
    model = bench._new_model(source, SLEEP_STEPS)
    before = consolidation.morning(model, probe.batch.query)
    wrappers = bench.training_wrappers(seed + 100_000 + night)
    control = bench.session(random.Random(seed + 120_000), bench.SPLITS['train'][0])
    wake = _train(model, arm, seen[-1], seen[:-1], control, wrappers,
                  seed + 130_000 + night * bench.PRESENTATIONS, wake_batch_size)
    updates = model.optimizer.opt.step.item()
    require(updates == (0 if arm == 'wake_reset' else SLEEP_STEPS), 'slow update budget mismatch')
    after = consolidation.morning(model, probe.batch.query)
    unchanged_drift = probe.drift(before, after, probe.prior)
    if arm in SCOPED_ARMS:
        # A revised entity is inside the update scope. Only untouched prior
        # entities have a structural guarantee of exact logit equality.
        require(unchanged_drift in (None, 0.0), 'scoped Sleep changed untouched prior logits')

    current = probe.sessions[f'S{night}']
    row = {
        'updates': updates,
        'wake_on_train_wrappers': wake,
        'sessions': {name: probe.metrics(after, facts) for name, facts in probe.sessions.items()},
        'current_before': probe.metrics(before, current),
        'latest': probe.metrics(after, probe.latest),
        'unchanged_prior': probe.metrics(after, probe.prior) if probe.prior else None,
        'unchanged_prior_before': probe.metrics(before, probe.prior) if probe.prior else None,
        'unchanged_prior_logit_drift': unchanged_drift,
    }
    old, new = probe.revisions
    if old:
        row['revision'] = {
            'old_before': probe.metrics(before, old),
            'old_after': probe.metrics(after, old),
            'new_before': probe.metrics(before, new),
            'new_after': probe.metrics(after, new),
            'logit_drift': probe.drift(before, after, old),
        }
    return model, row


def _restore(path: Path, identity: list, through_night: int) -> tuple[Model, list]:
    model, config = checkpoint.load(path)
    state = config.get(CHECKPOINT_KEY)
    require(isinstance(state, dict) and state.get('identity') == tuple(identity), 'checkpoint protocol mismatch')
    history = state.get('history')
    require(isinstance(history, tuple) and 0 < len(history) <= through_night, 'checkpoint night mismatch')
    updates = 0 if identity[-1] == 'wake_reset' else SLEEP_STEPS
    require(model.optimizer.opt.step.item() == updates and all(
        isinstance(row, dict) and row.get('updates') == updates
        and set(row.get('sessions', {})) == {f'S{index + 1}' for index in range(night)}
        for night, row in enumerate(history, 1)
    ), 'checkpoint update budget or history mismatch')
    return model, list(history)


def _summarize(rows: list[dict]) -> dict:
    result = {}
    for name, value in rows[0].items():
        if value is None:
            result[name] = None
        elif isinstance(value, dict):
            result[name] = _summarize([row[name] for row in rows])
        else:
            result[name] = bench.summary([row[name] for row in rows])
    return result


def run(
    seeds = bench.SEEDS, *, pretrain_steps: int = bench.DEFAULT_PRETRAIN_STEPS,
    batch_size: int = bench.DEFAULT_PRETRAIN_BATCH, through_night: int = NIGHTS,
    directory: Path | None = None, resume: bool = False, arms = ARMS, progress = None,
    dim: int = 32, chunk_size: int = 8, wake_batch_size: int = 1, checkpoint_chunks: bool = False,
) -> dict:
    for name, value in (('pretrain steps', pretrain_steps), ('batch size', batch_size)):
        require(type(value) is int and value > 0, f'{name} must be a positive integer')
    require(type(through_night) is int and 1 <= through_night <= MAX_NIGHTS, 'invalid final night')
    require(type(dim) is int and dim > 0, 'dim must be a positive integer')
    require(type(chunk_size) is int and chunk_size in TITANS_CHUNK_SIZES, 'invalid chunk size')
    require(type(wake_batch_size) is int and wake_batch_size in (1, 2, 4, 8), 'invalid wake batch size')
    require(type(checkpoint_chunks) is bool, 'checkpoint_chunks must be a bool')
    require(bool(seeds) and len(set(seeds)) == len(seeds), 'seeds must be nonempty and unique')
    require(arms and set(arms) <= set(ARMS) and len(set(arms)) == len(arms), 'invalid or repeated benchmark arms')
    for seed in seeds:
        validate_seed(seed)
    require(not resume or directory is not None, '--resume requires --checkpoint-dir')
    if directory is not None:
        if resume:
            require(directory.is_dir(), 'resume checkpoint directory does not exist')
        else:
            directory.mkdir(parents = True, exist_ok = True)
            require(not any(directory.iterdir()), 'use --resume or an empty checkpoint directory')

    results = {}
    for seed in seeds:
        source = None
        results[str(seed)] = {}
        for scenario, stream in sessions(seed, through_night).items():
            scenario_results = {}
            results[str(seed)][scenario] = scenario_results
            for arm in arms:
                identity = [CHECKPOINT_VERSION, seed, pretrain_steps, batch_size, dim, chunk_size,
                            wake_batch_size, checkpoint_chunks, scenario, arm]
                path = directory / f'{seed}-{scenario}-{arm}.safetensors' if directory is not None else None
                if resume and path is not None and path.exists():
                    model, history = _restore(path, identity, through_night)
                else:
                    if source is None:
                        source, _ = pretrain(seed, 'clip', pretrain_steps, batch_size,
                                             dim = dim, chunk_size = chunk_size, checkpoint_chunks = checkpoint_chunks)
                        if progress:
                            progress(f'seed {seed} clipped pretraining complete')
                    model, history = source, []
                for night in range(len(history) + 1, through_night + 1):
                    model, row = _night(model, arm, stream[:night], seed, wake_batch_size = wake_batch_size)
                    history.append(row)
                    if path is not None:
                        config = {**model.config, CHECKPOINT_KEY: {'identity': identity, 'history': history}}
                        checkpoint.save(path, model, config, None)
                    if progress:
                        progress(f'seed {seed} {scenario} {arm} N{night}: {row["updates"]} slow updates')
                scenario_results[arm] = history

    return {
        'settings': {
            'seeds': list(seeds), 'pretrain_variant': 'clip', 'pretrain_steps': pretrain_steps,
            'batch_size': batch_size, 'through_night': through_night, 'slow_updates_per_night': SLEEP_STEPS,
            'dim': dim, 'chunk_size': chunk_size,
            'wake_batch_size': wake_batch_size,
            'checkpoint_chunks': checkpoint_chunks,
            'rows_per_update': 2 * bench.FACTS_PER_NIGHT, 'facts_per_session': bench.FACTS_PER_NIGHT,
            'distractors': bench.DISTRACTORS, 'morning_wrappers': bench.MORNING_WRAPPERS,
            'rolling_lwf_anchor_weight': ROLLING_ANCHOR_WEIGHT if SCOPED_ARMS[1] in arms else None,
        },
        'seeds': results,
        'summary': {
            scenario: {
                arm: [_summarize([result[scenario][arm][night] for result in results.values()])
                      for night in range(through_night)]
                for arm in arms
            }
            for scenario in SCENARIOS
        },
    }
