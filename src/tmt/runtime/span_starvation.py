"""D#49 Wave 25: non-saturating hard-span recurrence starvation benchmark.

Task (one token carries one key-value binding, so a token-keyed memory can bind it):

    [stream ........ (k,v) ........ distractors ........ ?k] -> v

* pair token  = key * values + value        (latest binding of a key wins)
* filler      = neutral byte, never bound
* query token = QUERY0 + key, answer token = ANSWER0 + value
* `span` tokens of distractors sit between the target binding and the query.
  Distractors are pair tokens for *other* keys with probability `density` (this
  is the overwrite / interference load) and fillers otherwise. Before the
  target, an older binding of the same key is forced in (a stale value that the
  memory must overwrite).

Training is full BPTT through the repo's own blocks (batched with `mx.vmap`),
because the native one-token `train_step` cannot assign credit across a span.
Live recall is compared with recall after zeroing the persistent memory state
just before the query token ("reset M").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

import tmt.util.validation as validation
from tmt.model.model import Model
from tmt.runtime.checkpoint import DEFAULT_CONFIG, preserve_seed, seed as seed_all

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (7201, 7212, 7223, 7234, 7245)

FILLER0, QUERY0, ANSWER0 = 128, 160, 192
VOCAB = 257

# task

@dataclass(frozen=True)
class Task:
    # calibrated on the dev seeds (11, 22, 33) so that base gdn@1.0 lands in the 50-82% band
    keys: int = 8
    values: int = 8
    fillers: int = 32
    density: float = 0.125
    spans: tuple[int, ...] = (32, 64, 96)
    lead: int = 8

    def __post_init__(self) -> None:
        validation.require(self.keys >= 2 and self.values >= 2, 'task needs at least 2 keys and 2 values')
        validation.require(self.keys * self.values <= FILLER0, 'pair tokens must stay below the filler range')
        validation.require(1 <= self.fillers <= QUERY0 - FILLER0, 'too many filler tokens')
        validation.require(self.keys <= ANSWER0 - QUERY0, 'too many query tokens')
        validation.require(self.values <= 256 - ANSWER0, 'too many answer tokens')
        validation.require(0.0 <= self.density <= 1.0, 'density must be in [0, 1]')
        validation.require(len(self.spans) > 0 and all(span >= 1 for span in self.spans), 'spans must be positive')
        validation.require(self.lead >= 1, 'lead must be positive')

    @property
    def length(self) -> int: return self.lead + max(self.spans) + 2

    @property
    def chance(self) -> float: return 1.0 / self.values

def make_episode(rng: random.Random, task: Task, span: int) -> tuple[list[int], int, int]:
    """Returns (tokens, answer_token, stale_answer_token or -1)."""

    validation.require(span in task.spans, 'span is not part of the task')

    length = task.length
    query = length - 1
    target = query - span - 1

    key, value = rng.randrange(task.keys), rng.randrange(task.values)
    tokens = [0] * length

    for index in range(length):
        if rng.random() < task.density:
            other = rng.randrange(task.keys)
            while index > target and other == key: other = rng.randrange(task.keys)
            tokens[index] = other * task.values + rng.randrange(task.values)
        else:
            tokens[index] = FILLER0 + rng.randrange(task.fillers)

    # an older, different binding of the same key that the memory must overwrite
    old = rng.randrange(target)
    other = (value + 1 + rng.randrange(task.values - 1)) % task.values
    tokens[old] = key * task.values + other

    tokens[target] = key * task.values + value
    tokens[query] = QUERY0 + key

    stale = -1
    for index in range(target - 1, -1, -1):
        token = tokens[index]
        if token < task.keys * task.values and token // task.values == key:
            stale_value = token % task.values
            stale = ANSWER0 + stale_value if stale_value != value else -1
            break

    return tokens, ANSWER0 + value, stale

def make_batch(rng: random.Random, task: Task, spans: list[int]) -> tuple[mx.array, mx.array, mx.array]:
    rows = [make_episode(rng, task, span) for span in spans]
    return (
        mx.array([row[0] for row in rows], dtype = mx.int32),
        mx.array([row[1] for row in rows], dtype = mx.int32),
        mx.array([row[2] for row in rows], dtype = mx.int32),
    )

def latest_binding(tokens: list[int], task: Task, key: int) -> int | None:
    """Reference answer: value of the last pair token that binds `key` before the query."""

    answer = None
    for token in tokens[:-1]:
        if token < task.keys * task.values and token // task.values == key: answer = token % task.values
    return answer

# variants

@dataclass(frozen=True)
class Variant:
    name: str
    block: str
    mix: float = 1.0

VARIANTS: dict[str, Variant] = {variant.name: variant for variant in (
    Variant('tmt0', 'tmt0'),
    Variant('gdn@0.125', 'gdn', 0.125),
    Variant('gdn@0.5', 'gdn', 0.5),
    Variant('gdn@1.0', 'gdn', 1.0),
    Variant('gdn@0.125+smt', 'gdn_smt', 0.125),
    Variant('gdn@0.5+smt', 'gdn_smt', 0.5),
    Variant('gdn@1.0+smt', 'gdn_smt', 1.0),
    Variant('gdn@0.5+cms', 'gdn_cms', 0.5),
)}

# persistent memory state ("M") per block, split into local and global parts
LOCAL_MEMORY: dict[str, tuple[str, ...]] = {
    'tmt0': ('states',), 'gdn': ('memory',), 'gdn_smt': ('memory',), 'gdn_cms': ('memory',),
}
GLOBAL_MEMORY: dict[str, tuple[str, ...]] = {
    'tmt0': (), 'gdn': (), 'gdn_smt': ('titans_M', 'titans_S'), 'gdn_cms': ('cms_states',),
}

@dataclass(frozen=True)
class Protocol:
    """Everything that defines a run. Hashed into every result."""

    task: Task = Task()
    heads: int = 2
    rank: int = 8
    smt_rank: int = 8
    cms_rank: int = 4
    spread: int = 256
    anchor_dim: int = 40            # dim of the gdn variants; the others are matched to its parameter count
    steps: int = 1000
    batch: int = 32
    lr: float = 3e-3
    warmup: int = 40
    clip: float = 1.0
    eval_episodes: int = 192
    max_spread: float = 0.05

    def digest(self) -> str: return hashlib.sha256(json.dumps(asdict(self), sort_keys = True).encode()).hexdigest()

PROTOCOL = Protocol()

def model_config(variant: Variant, dim: int, protocol: Protocol) -> dict[str, Any]:
    return {
        **DEFAULT_CONFIG,
        'block': variant.block, 'loss': 'ceonly', 'layers': 1, 'dim': dim,
        'spread': protocol.spread, 'heads': protocol.heads, 'rank': protocol.rank,
        'smt_rank': protocol.smt_rank, 'cms_rank': protocol.cms_rank, 'mix': variant.mix,
    }

def build_model(variant: Variant, dim: int, protocol: Protocol, seed: int) -> Model:
    with preserve_seed():
        seed_all(seed)
        return Model(model_config(variant, dim, protocol))

def match_dims(protocol: Protocol, names: list[str] | None = None) -> dict[str, tuple[int, int]]:
    """dim and parameter count per variant, the gdn anchor fixing the target count."""

    anchor = build_model(VARIANTS['gdn@1.0'], protocol.anchor_dim, protocol, 0).count()
    matched = {}

    for name in names or list(VARIANTS):
        variant = VARIANTS[name]
        count = lambda dim: build_model(variant, dim, protocol, 0).count()

        # the count grows with dim: bisect for the first dim at or above the anchor
        low, high = 8, 128
        while low < high:
            middle = (low + high) // 2
            if count(middle) >= anchor: high = middle
            else: low = middle + 1

        best = min((abs(count(dim) - anchor), dim) for dim in {max(8, low - 1), low})[1]
        matched[name] = (best, count(best))

    counts = [count for _, count in matched.values()]
    spread = (max(counts) - min(counts)) / min(counts)
    validation.require(spread <= protocol.max_spread, f'parameter spread {spread:.3%} exceeds {protocol.max_spread:.0%}')
    return matched

def parameter_spread(matched: dict[str, tuple[int, int]]) -> float:
    counts = [count for _, count in matched.values()]
    return (max(counts) - min(counts)) / min(counts)

# batched functional forward (BPTT)

def zero_states(model: Model, batch: int) -> list[dict[str, mx.array]]:
    return [
        {field: mx.zeros((batch, *getattr(block, field).shape), dtype = getattr(block, field).dtype)
         for field in block.statefields}
        for block in model.blocks
    ]

def restore_zero_states(model: Model) -> None:
    for block in model.blocks:
        for field in block.statefields: setattr(block, field, mx.zeros_like(getattr(block, field)))

def make_step(model: Model):
    """vmapped one-token step: (tokens (B,), states) -> (x (B, dim), states, telemetry)."""

    def single(token: mx.array, states: list[dict[str, mx.array]]):
        enc = x = model.encoder(token)
        carried, local, remote = [], mx.zeros_like(enc), mx.zeros_like(enc)

        for block, fields in zip(model.blocks, states):
            for name, value in fields.items(): setattr(block, name, value)

            before = x
            x, new, aux = block({'enc': enc, 'x': x}, mx.zeros_like(block.probe()))
            carried.append(new)

            local = aux.get('local_read', x - before)
            remote = aux.get('global_read', mx.zeros_like(enc))

        return x, carried, (mx.sqrt(mx.sum(local * local)), mx.sqrt(mx.sum(remote * remote)))

    return mx.vmap(single, in_axes = (0, 0))

def forward_prefix(model: Model, step, tokens: mx.array, flush: int = 16) -> list[dict[str, mx.array]]:
    states = zero_states(model, tokens.shape[0])
    for index in range(tokens.shape[1] - 1):
        _, states, _ = step(tokens[:, index], states)
        if flush and (index + 1) % flush == 0: mx.eval(states)
    return states

def final_logits(model: Model, step, tokens: mx.array, states):
    x, _, norms = step(tokens[:, -1], states)
    return model.decoder.decode(x), norms

def loss_and_accuracy(model: Model, step, tokens: mx.array, answers: mx.array):
    logits, _ = final_logits(model, step, tokens, forward_prefix(model, step, tokens, flush = 0))
    loss = mx.mean(nn.losses.cross_entropy(logits, answers))
    return loss, mx.mean((mx.argmax(logits, axis = -1) == answers).astype(mx.float32))

# evaluation

def zero_fields(states: list[dict[str, mx.array]], fields: tuple[str, ...]) -> list[dict[str, mx.array]]:
    return [{name: (mx.zeros_like(value) if name in fields else value) for name, value in block.items()} for block in states]

def evaluate(model: Model, task: Task, variant: Variant, seed: int, episodes: int, tag: str = 'eval') -> dict[str, Any]:
    step = make_step(model)
    local, remote = LOCAL_MEMORY[variant.block], GLOBAL_MEMORY[variant.block]

    conditions = {
        'live': (),
        'reset_all': local + remote,
        'reset_local': local,
        'reset_global': remote,
    }
    if not remote: conditions.pop('reset_global')

    result: dict[str, Any] = {}
    for span in task.spans:
        rng = random.Random(f'{seed}:{tag}:{span}')
        tokens, answers, stale = make_batch(rng, task, [span] * episodes)

        states = forward_prefix(model, step, tokens)
        mx.eval(states)

        row: dict[str, Any] = {}
        for name, fields in conditions.items():
            logits, (local_norm, remote_norm) = final_logits(model, step, tokens, zero_fields(states, fields))
            predicted = mx.argmax(logits, axis = -1)

            row[name] = float(mx.mean((predicted == answers).astype(mx.float32)).item())
            if name == 'live':
                row['stale_rate'] = float(mx.mean((predicted == stale).astype(mx.float32)).item())
                row['local_norm'] = float(mx.mean(local_norm).item())
                row['global_norm'] = float(mx.mean(remote_norm).item())

        row['gap'] = row['live'] - row['reset_all']
        result[str(span)] = row

    restore_zero_states(model)
    return result

# training

def learning_rate(protocol: Protocol):
    def schedule(step: mx.array) -> mx.array:
        warm = mx.minimum((step.astype(mx.float32) + 1.0) / protocol.warmup, 1.0)
        progress = mx.clip(step.astype(mx.float32) / protocol.steps, 0.0, 1.0)
        return protocol.lr * warm * (0.1 + 0.9 * 0.5 * (1.0 + mx.cos(math.pi * progress)))
    return schedule

def run_variant(variant: Variant, seed: int, protocol: Protocol = PROTOCOL, dim: int | None = None, log = None) -> dict[str, Any]:
    started = time.time()
    if dim is None: dim = match_dims(protocol, [variant.name])[variant.name][0]

    model = build_model(variant, dim, protocol, seed)
    step = make_step(model)
    optimizer = opt.AdamW(learning_rate = learning_rate(protocol), weight_decay = 0.01)

    def objective(tokens, answers):
        return loss_and_accuracy(model, step, tokens, answers)

    grad = nn.value_and_grad(model, objective)
    rng = random.Random(f'{seed}:train')

    trace = []
    for index in range(protocol.steps):
        spans = [rng.choice(protocol.task.spans) for _ in range(protocol.batch)]
        tokens, answers, _ = make_batch(rng, protocol.task, spans)

        (loss, accuracy), grads = grad(tokens, answers)
        grads, _ = opt.clip_grad_norm(grads, protocol.clip)
        optimizer.update(model, grads)
        restore_zero_states(model)
        mx.eval(model.parameters(), optimizer.state, loss, accuracy)

        value = float(loss.item())
        validation.require(math.isfinite(value), f'training loss is not finite at step {index}')
        trace.append((value, float(accuracy.item())))

        if log is not None and (index + 1) % 50 == 0:
            recent = trace[-50:]
            log(f'{variant.name} seed {seed} step {index + 1}/{protocol.steps} '
                f'loss {sum(r[0] for r in recent) / 50:.3f} acc {sum(r[1] for r in recent) / 50:.3f} '
                f'{time.time() - started:.0f}s')

    spans = evaluate(model, protocol.task, variant, seed, protocol.eval_episodes)

    return {
        'variant': variant.name, 'seed': seed, 'dim': dim, 'params': model.count(),
        'steps': protocol.steps, 'batch': protocol.batch, 'tokens': protocol.steps * protocol.batch * protocol.task.length,
        'protocol': protocol.digest(), 'wall_seconds': time.time() - started,
        'final_loss': sum(r[0] for r in trace[-50:]) / len(trace[-50:]),
        'final_train_accuracy': sum(r[1] for r in trace[-50:]) / len(trace[-50:]),
        'spans': spans,
    }

# statistics

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny: d = tiny
    d = 1.0 / d
    h = d

    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15: break

    return h

def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0

    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0): return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b

def t_cdf(t: float, df: int) -> float:
    tail = 0.5 * _incomplete_beta(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail

def t_quantile(probability: float, df: int) -> float:
    validation.require(0.0 < probability < 1.0, 'probability must be in (0, 1)')
    low, high = -1e3, 1e3
    for _ in range(200):
        mid = (low + high) / 2.0
        if t_cdf(mid, df) < probability: low = mid
        else: high = mid
    return (low + high) / 2.0

def paired_t(diffs: list[float], alpha: float = 0.05) -> dict[str, float]:
    n = len(diffs)
    validation.require(n >= 2, 'a paired t-test needs at least 2 pairs')

    mean = sum(diffs) / n
    var = sum((value - mean) ** 2 for value in diffs) / (n - 1)
    se = math.sqrt(var / n)

    if se == 0.0:
        p = 1.0 if mean == 0.0 else 0.0
        t = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    else:
        t = mean / se
        p = 2.0 * (1.0 - t_cdf(abs(t), n - 1))

    half = t_quantile(1.0 - alpha / 2.0, n - 1) * se
    return {'n': n, 'mean': mean, 'sd': math.sqrt(var), 'se': se, 't': t, 'p': p, 'lo': mean - half, 'hi': mean + half}

def holm(diffs_by_name: dict[str, list[float]], alpha: float = 0.05) -> dict[str, dict[str, float]]:
    """Holm step-down on paired t-tests with intervals consistent with the decisions.

    Hypothesis of rank r (ascending p) is rejected iff every p_(j) <= alpha/(m-j+1)
    for j <= r. Its interval is two-sided at level 1 - alpha/(m - r' + 1), where r'
    is r while hypotheses are still being rejected and the first failing rank after
    that, so the interval excludes zero exactly when Holm rejects.
    """

    names = list(diffs_by_name)
    stats = {name: paired_t(diffs_by_name[name], alpha) for name in names}
    order = sorted(names, key = lambda name: stats[name]['p'])
    m = len(order)

    running, failed_at = 0.0, None
    for rank, name in enumerate(order, start = 1):
        running = max(running, min(1.0, (m - rank + 1) * stats[name]['p']))
        stats[name]['p_holm'] = running

        if failed_at is None and stats[name]['p'] > alpha / (m - rank + 1): failed_at = rank
        level_rank = rank if failed_at is None else failed_at

        adjusted = paired_t(diffs_by_name[name], alpha / (m - level_rank + 1))
        stats[name].update({'ci_lo': adjusted['lo'], 'ci_hi': adjusted['hi'], 'ci_alpha': alpha / (m - level_rank + 1)})
        stats[name]['reject'] = failed_at is None

    return stats

# guards

def check_seeds(mode: str, seeds: list[int] | tuple[int, ...]) -> None:
    validation.require(mode in ('dev', 'heldout'), f'unknown mode {mode!r}')
    validation.require(not set(DEV_SEEDS) & set(HELDOUT_SEEDS), 'dev and held-out seeds overlap')

    if mode == 'dev':
        validation.require(not set(seeds) & set(HELDOUT_SEEDS), 'held-out seeds are not allowed in dev mode')
        validation.require(set(seeds) <= set(DEV_SEEDS), 'dev mode only runs the dev seeds')
    else:
        validation.require(set(seeds) == set(HELDOUT_SEEDS) and len(seeds) == len(HELDOUT_SEEDS), 'held-out mode needs exactly the held-out seeds')

def check_worker_seed(mode: str, seed: int) -> None:
    """A worker runs one seed: dev seeds in dev mode, held-out seeds in held-out mode."""

    validation.require(mode in ('dev', 'heldout'), f'unknown mode {mode!r}')
    allowed = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    validation.require(seed in allowed, f'seed {seed} is not a {mode} seed')

def claim_attempt(path: Path, payload: dict[str, Any]) -> None:
    """Create the attempt marker exclusively. A second held-out attempt is refused."""

    path.parent.mkdir(parents = True, exist_ok = True)
    try: descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: raise ValueError(f'attempt marker {path} already exists: held-out runs once') from None

    with os.fdopen(descriptor, 'w', encoding = 'utf-8') as file: json.dump(payload, file, sort_keys = True, indent = 2)

# one marker for the whole wave, whatever --out says, so a second out directory cannot be a second attempt
ATTEMPT_MARKER = Path('runs') / 'wave25-heldout-attempt.json'

def claim_or_resume(marker: Path, payload: dict[str, Any]) -> bool:
    """Claim the held-out attempt, or resume it. Returns True for a resume.

    A resume (a crashed worker, say) must match the claim exactly: same commit,
    protocol, seeds, variants and output directory. Completed jobs are never rerun.
    """

    try: claim_attempt(marker, payload)
    except ValueError:
        claimed = json.loads(marker.read_text(encoding = 'utf-8'))
        if claimed != payload: raise ValueError(f'attempt marker {marker} holds a different claim: held-out runs once') from None
        return True

    return False

def check_frozen(freeze_sha: str, freeze_digest: str) -> str:
    """The code and tests on disk must hash to the digest recorded at the freeze commit.

    This needs no git (a worktree mounted into WSL cannot run git). The digest
    ignores line endings, so it equals the digest of the committed blobs.
    """

    validation.require(len(freeze_sha) == 40 and all(char in '0123456789abcdef' for char in freeze_sha), 'freeze sha must be a full commit hash')
    actual = digests()['overall']
    validation.require(actual == freeze_digest, f'src/ and test/ hash to {actual}, not the freeze digest {freeze_digest}')
    return freeze_sha

def sha256_file(path: Path) -> str:
    # git stores text with LF endings; hash the same bytes whatever the checkout does
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()

# command line

def result_path(out: Path, name: str, seed: int) -> Path: return out / f'{name.replace("@", "_").replace("+", "_")}__{seed}.json'

def worker(args: argparse.Namespace) -> None:
    mode, out = args.mode, Path(args.out)
    check_worker_seed(mode, args.seed)
    if mode == 'heldout': validation.require(ATTEMPT_MARKER.exists(), 'held-out worker needs a claimed attempt')

    path = result_path(out, args.variant, args.seed)
    validation.require(not path.exists(), f'{path} already exists')

    log = lambda message: print(message, file = sys.stderr, flush = True)
    result = run_variant(VARIANTS[args.variant], args.seed, PROTOCOL, log = log)
    result['mode'] = mode

    out.mkdir(parents = True, exist_ok = True)
    with open(path, 'x', encoding = 'utf-8') as file: json.dump(result, file, sort_keys = True, indent = 2)

def launch(args: argparse.Namespace) -> None:
    mode, out = args.mode, Path(args.out)
    seeds = [int(seed) for seed in args.seeds]
    names = args.variants or list(VARIANTS)

    check_seeds(mode, seeds)
    for name in names: validation.key_exists(name, VARIANTS)

    if mode == 'heldout':
        validation.require(args.freeze_sha and args.freeze_digest, 'held-out mode needs --freeze-sha and --freeze-digest')
        head = check_frozen(args.freeze_sha, args.freeze_digest)
        claim_or_resume(ATTEMPT_MARKER, {
            'freeze_sha': head, 'freeze_digest': args.freeze_digest, 'protocol': PROTOCOL.digest(), 'seeds': sorted(seeds), 'variants': sorted(names), 'out': str(out),
        })

    out.mkdir(parents = True, exist_ok = True)
    jobs = [(name, seed) for seed in seeds for name in names if not result_path(out, name, seed).exists()]

    running: list[tuple[subprocess.Popen, tuple[str, int]]] = []
    while jobs or running:
        while jobs and len(running) < args.workers:
            name, seed = jobs.pop(0)
            log = open(out / f'{result_path(out, name, seed).stem}.log', 'w', encoding = 'utf-8')
            running.append((subprocess.Popen(
                [sys.executable, '-m', 'tmt.runtime.span_starvation', 'worker', '--mode', mode, '--out', str(out),
                 '--variant', name, '--seed', str(seed)],
                stdout = log, stderr = log
            ), (name, seed)))

        time.sleep(2.0)
        for entry in list(running):
            code = entry[0].poll()
            if code is None: continue
            running.remove(entry)
            print(f'{entry[1]} exit {code}', flush = True)

def collect(out: Path) -> dict[str, dict[int, dict[str, Any]]]:
    results: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted(out.glob('*__*.json')):
        row = json.loads(path.read_text(encoding = 'utf-8'))
        results.setdefault(row['variant'], {})[row['seed']] = row
    return results

def metric(row: dict[str, Any], key: str, spans: list[str] | None = None) -> float:
    chosen = spans or list(row['spans'])
    return sum(row['spans'][span][key] for span in chosen) / len(chosen)

CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ('mix 0.5 vs 1.0 (gdn)', 'gdn@0.5', 'gdn@1.0'),
    ('mix 0.125 vs 1.0 (gdn)', 'gdn@0.125', 'gdn@1.0'),
    ('tmt0 vs gdn@1.0', 'tmt0', 'gdn@1.0'),
    ('+SMT vs gdn (mix 0.5)', 'gdn@0.5+smt', 'gdn@0.5'),
    ('+CMS-FFN vs gdn (mix 0.5)', 'gdn@0.5+cms', 'gdn@0.5'),
    ('+SMT vs +CMS-FFN (mix 0.5)', 'gdn@0.5+smt', 'gdn@0.5+cms'),
    ('+SMT mix 1.0 vs 0.125', 'gdn@1.0+smt', 'gdn@0.125+smt'),
)

TELEMETRY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    ('Titans read norm, +SMT mix 1.0 vs 0.125', 'gdn@1.0+smt', 'gdn@0.125+smt', 'global_norm'),
    ('Titans read norm, +SMT mix 0.5 vs 0.125', 'gdn@0.5+smt', 'gdn@0.125+smt', 'global_norm'),
    ('local residual norm, +SMT mix 1.0 vs 0.125', 'gdn@1.0+smt', 'gdn@0.125+smt', 'local_norm'),
    ('local residual norm, +SMT mix 0.5 vs 0.125', 'gdn@0.5+smt', 'gdn@0.125+smt', 'local_norm'),
    ('local residual norm, gdn mix 1.0 vs 0.125', 'gdn@1.0', 'gdn@0.125', 'local_norm'),
)

def summarize(results: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    spans = sorted({span for rows in results.values() for row in rows.values() for span in row['spans']}, key = int)

    table = {}
    for name, rows in results.items():
        seeds = sorted(rows)
        entry: dict[str, Any] = {'seeds': seeds, 'dim': rows[seeds[0]]['dim'], 'params': rows[seeds[0]]['params']}
        for key in ('live', 'reset_all', 'gap', 'stale_rate', 'local_norm', 'global_norm'):
            entry[key] = {span: [rows[seed]['spans'][span].get(key) for seed in seeds] for span in spans}
            entry[key]['mean'] = [metric(rows[seed], key) for seed in seeds]
        table[name] = entry

    def paired(first: str, second: str, key: str) -> list[float] | None:
        if first not in results or second not in results: return None
        common = sorted(set(results[first]) & set(results[second]))
        if len(common) < 2: return None
        return [metric(results[first][seed], key) - metric(results[second][seed], key) for seed in common]

    families: dict[str, Any] = {}
    for family, key in (('live recall', 'live'), ('live - reset M gap', 'gap')):
        diffs = {label: paired(first, second, key) for label, first, second in CONTRASTS}
        families[family] = holm({label: values for label, values in diffs.items() if values is not None})

    diffs = {label: paired(first, second, key) for label, first, second, key in TELEMETRY_CONTRASTS}
    families['telemetry norms'] = holm({label: values for label, values in diffs.items() if values is not None})

    counts = [entry['params'] for entry in table.values()]
    return {
        'spans': spans, 'variants': table, 'families': families,
        'parameter_spread': (max(counts) - min(counts)) / min(counts) if counts else None,
    }

def mean_sd(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, sd

def render_markdown(summary: dict[str, Any]) -> str:
    """Tables for the write-up, straight from the summary so no number is copied by hand."""

    spans = summary['spans']
    pct = lambda values: '{:.1f} ± {:.1f}'.format(*(100 * part for part in mean_sd(values)))
    lines = []

    lines += ['| variant | dim | params | ' + ' | '.join(f'live @{span}' for span in spans) + ' | live (mean) | reset M (mean) | live − reset M |',
              '|---|---|---|' + '---|' * (len(spans) + 3)]
    for name, entry in summary['variants'].items():
        cells = [pct(entry['live'][span]) for span in spans]
        lines.append(f"| `{name}` | {entry['dim']} | {entry['params']} | " + ' | '.join(cells)
                     + f" | {pct(entry['live']['mean'])} | {pct(entry['reset_all']['mean'])} | {pct(entry['gap']['mean'])} |")

    lines += ['', '| variant | stale-value rate | local residual norm | Titans read norm |', '|---|---|---|---|']
    for name, entry in summary['variants'].items():
        norm = lambda key: '{:.2f} ± {:.2f}'.format(*mean_sd(entry[key]['mean']))
        lines.append(f"| `{name}` | {pct(entry['stale_rate']['mean'])} | {norm('local_norm')} | {norm('global_norm')} |")

    for family, rows in summary['families'].items():
        scale, unit = (1.0, '') if family == 'telemetry norms' else (100.0, ' pp')
        lines += ['', f'**{family}** (paired Student-t over seeds, Holm step-down)', '',
                  '| contrast | mean diff | Holm CI | raw p | Holm p | reject |', '|---|---|---|---|---|---|']
        for label, row in sorted(rows.items(), key = lambda item: item[1]['p']):
            lines.append(
                f"| {label} | {scale * row['mean']:+.2f}{unit} | [{scale * row['ci_lo']:+.2f}, {scale * row['ci_hi']:+.2f}] "
                f"| {row['p']:.4f} | {row['p_holm']:.4f} | {'yes' if row['reject'] else 'no'} |"
            )

    return '\n'.join(lines)

def source_files(root: Path = Path('.')) -> list[str]:
    """Every source and test file, as POSIX paths from `root`. Caches and bytecode are not source."""

    found = []
    for top in ('src', 'test'):
        for path in sorted((root / top).rglob('*')):
            parts = path.relative_to(root).parts
            if path.is_file() and '__pycache__' not in parts and path.suffix != '.pyc' and not any(part.endswith('.egg-info') for part in parts):
                found.append('/'.join(parts))
    return found

def digests(artifacts: Path | None = None) -> dict[str, Any]:
    """SHA-256 of every file in src/ and test/ plus an overall digest, and of the artifacts."""

    files = {path: sha256_file(Path(path)) for path in source_files()}
    overall = hashlib.sha256(''.join(f'{path} {digest}\n' for path, digest in files.items()).encode()).hexdigest()

    result: dict[str, Any] = {'files': files, 'overall': overall}
    if artifacts is not None:
        result['artifacts'] = {path.name: sha256_file(path) for path in sorted(artifacts.iterdir()) if path.is_file()}

    return result

def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    summary = summarize(collect(out))
    (out / 'summary.json').write_text(json.dumps(summary, sort_keys = True, indent = 2), encoding = 'utf-8')
    (out / 'summary.md').write_text(render_markdown(summary), encoding = 'utf-8')
    print(render_markdown(summary))

def digest_command(args: argparse.Namespace) -> None:
    print(json.dumps(digests(Path(args.artifacts) if args.artifacts else None), sort_keys = True, indent = 2))

def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog = 'span_starvation')
    sub = parser.add_subparsers(dest = 'command', required = True)

    for name in ('worker', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--mode', choices = ('dev', 'heldout'), required = True)
        p.add_argument('--out', required = True)

    sub.choices['worker'].add_argument('--variant', required = True)
    sub.choices['worker'].add_argument('--seed', type = int, required = True)

    sub.choices['run'].add_argument('--variants', nargs = '*')
    sub.choices['run'].add_argument('--seeds', nargs = '+', required = True)
    sub.choices['run'].add_argument('--workers', type = int, default = 3)
    sub.choices['run'].add_argument('--freeze-sha')
    sub.choices['run'].add_argument('--freeze-digest')

    sub.add_parser('report').add_argument('--out', required = True)
    sub.add_parser('digest').add_argument('--artifacts')
    sub.add_parser('dims')
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    match args.command:
        case 'worker': worker(args)
        case 'run': launch(args)
        case 'report': report(args)
        case 'digest': digest_command(args)
        case 'dims':
            matched = match_dims(PROTOCOL)
            print(json.dumps({'dims': matched, 'spread': parameter_spread(matched)}, indent = 2))

if __name__ == '__main__': main()
