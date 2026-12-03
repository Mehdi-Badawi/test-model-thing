"""Wave 33 CPU simulation of Byzantine activation transfers in local-CE pipelines."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import random
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import mlx.core as mx
import mlx.optimizers as opt
import mlx.utils as util

from tmt.model.hybrid import build_stack_model
from tmt.runtime import d51_k_scaling_hnet as d51
from tmt.runtime import i48_benchmark as i48
from tmt.runtime import w26_benchmark as w26
from tmt.runtime import w30_salience_kv_pipeline as w30
from tmt.runtime.w31_d47_zk_bound_benchmark import wilson

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (41101, 41112, 41123, 41134, 41145, 41156, 41167, 41178)
ROOT = Path('/var/tmp/tmt-w33-d51-d47-pipe-byz')
LOCK = ROOT / 'held_out.lock'
HELDOUT_OUTPUT = ROOT / 'held_out.json'
REPO = Path(__file__).resolve().parents[3]
BASE = '5c7bf9d4d5a3d3ab2034c2e25145582a6347a8ec'
FREEZE_FILES = (
    'src/tmt/runtime/w33_pipeline_activation_byzantine.py',
    'scripts/w33_pipeline_byzantine_run.py',
    'test/runtime/test_w33_pipeline_byzantine.py',
    'docs/w33-d51-d47-pipeline-activation-byzantine-prereg.md',
)
PARTITIONS = ((2, 1, 2, 3), (1, 1, 2, 4))
HP = w30.W30Hyperparams(updates=120, eval_per_span=48, eval_prose_docs=24)
MICROBATCH = 4
SCALE = 1 << 20
ATTACKS = ('sign_flip', 'scale_10x', 'stealth_0.2x', 'post_commit_equivocation')
AUDIT_RATES = {
    'unverified_chain': 0.0,
    'commit_only': 0.0,
    'full_stage_reexec': 1.0,
    'spotcheck_p0.10': 0.10,
    'spotcheck_p0.25': 0.25,
    'spotcheck_p0.50': 0.50,
}
UNVERIFIED = 'unverified_chain'
FULL = 'full_stage_reexec'
METRICS = ('prose_bpb', 'recall_span16', 'recall_span48', 'recall_span80')


def quantize(hidden: mx.array) -> mx.array:
    """Round float32-scaled activations to signed int64 on a nominal 2^-20 grid."""
    scaled = mx.round(hidden.astype(mx.float32) * SCALE)
    maximum = float(mx.max(mx.abs(scaled)).item())
    if not math.isfinite(maximum) or maximum >= 2**59:
        raise ValueError('non-finite or out-of-range activation')
    return scaled.astype(mx.int64)


def commitment(context: bytes, wire: mx.array) -> bytes:
    if sys.byteorder != 'little':
        raise ValueError('activation wire encoding requires a little-endian host')
    digest = hashlib.sha256(b'tmt/w33/activation/v1\0')
    digest.update(struct.pack('<II', len(context), wire.ndim))
    digest.update(context)
    digest.update(struct.pack(f'<{wire.ndim}I', *wire.shape))
    mx.eval(wire)
    digest.update(bytes(memoryview(wire)))
    return digest.digest()


def poison(attack: str, wire: mx.array) -> mx.array:
    if attack in ('sign_flip', 'post_commit_equivocation'):
        return -wire
    if attack == 'scale_10x':
        return wire * 10
    if attack == 'stealth_0.2x':
        flat = wire.reshape(-1)
        order = mx.argsort(-mx.abs(flat))
        energy = mx.cumsum((flat[order].astype(mx.float32) / SCALE) ** 2)
        end = int(mx.sum(energy < 0.2 * energy[-1]).item()) + 1
        flip = mx.zeros(flat.shape, dtype=mx.bool_)
        flip[order[:end]] = True
        return mx.where(flip, -flat, flat).reshape(wire.shape)
    raise ValueError(f'unknown attack {attack!r}')


def stage_forward(model, bounds, stage, hidden, enc, grid):
    start, stop = bounds[stage]
    for block in model.blocks[start:stop]:
        hidden = w30.forward_block_batched(block, hidden, enc, *grid)
    return hidden


def _receive(hidden, enc):
    return mx.stop_gradient(hidden), mx.stop_gradient(enc)


def _verify_upstream_gradients(loss_from_upstream, upstream, location):
    gradients = mx.grad(loss_from_upstream)(upstream)
    for stage, tree in enumerate(gradients):
        zeros = [mx.all(grad == 0) for _, grad in util.tree_flatten(tree)]
        if not mx.all(mx.stack(zeros)).item():
            raise ValueError(f'nonzero or non-finite upstream parameter gradient from stage {stage} at {location}')


def _require_finite(tree, description, location):
    finite = [mx.all(mx.isfinite(array)) for _, array in util.tree_flatten(tree)]
    if not mx.all(mx.stack(finite)).item():
        raise ValueError(f'non-finite {description} at {location}')


def train(model, config, bounds, partition, batches, seed):
    """Update each stage independently with frozen previous-step upstream parameters."""
    stages = len(bounds)
    replica = build_stack_model(config, model_seed=seed)
    previous = model.trainable_parameters()
    mx.random.seed(seed + 10007 + stages * 131)
    heads = [d51.LocalCEHead(config['dim'], vocab=model.aux['vocab']) for _ in bounds[:-1]]
    optimizers = [opt.AdamW(learning_rate=w30._make_lr_schedule(HP)) for _ in bounds]
    head_params = sum(array.size for head in heads for _, array in util.tree_flatten(head.parameters()))
    maximum = 0.0
    checked_steps = checked_paths = 0

    for batch in batches:
        ids, targets, weights, _ = i48._pad_batch(batch)
        replica.update(previous)
        stale_params = d51._split_k_stage_params(replica, partition)
        previous = model.trainable_parameters()
        stale = w30.forward_staged_batched(replica, ids, partition, stop_after_stage=stages - 2)
        enc = stale['enc']
        mx.eval(enc, stale['stage_outputs'])
        grid = d51._causal_grid(ids.shape[1], enc.dtype)
        stage_params = d51._split_k_stage_params(model, partition)
        new_stages = []

        for stage, (start, stop) in enumerate(bounds):
            location = f'seed {seed}, step {checked_steps}, stage {stage}'
            head = heads[stage] if stage < stages - 1 else model.decoder
            bundle = {'stage': stage_params[stage]}
            if stage < stages - 1:
                bundle['head'] = head.trainable_parameters()

            def loss_fn(params, incoming, encoder_skip):
                local = params['stage']
                for block, block_params in zip(model.blocks[start:stop], local['blocks'], strict=True):
                    block.update(block_params)
                if stage == 0:
                    model.encoder.update(local['encoder'])
                    local_enc = model.encoder.embed(ids)
                    hidden = local_enc
                else:
                    hidden, local_enc = _receive(incoming, encoder_skip)
                features = stage_forward(model, bounds, stage, hidden, local_enc, grid)
                if stage == stages - 1:
                    head.update(local['decoder'])
                    logits = head.decode(features)
                else:
                    head.update(params['head'])
                    logits = head(features)
                return d51._weighted_ce(logits, targets, weights)

            _require_finite(bundle, 'own-stage parameters', location)
            if stage == 0:
                loss, gradients = mx.value_and_grad(loss_fn)(bundle, enc, enc)
            else:
                upstream = [
                    {'stage': params, 'head': upstream_head.trainable_parameters()}
                    for params, upstream_head in zip(stale_params[:stage], heads[:stage], strict=True)
                ]

                def loss_from_upstream(traced):
                    # Build the incoming tensors inside the transform using the actual stale parameters.
                    replay_params = [entry['stage'] for entry in traced] + stale_params[stage:]
                    replica.update(d51._merge_k_stage_params(replay_params))
                    for upstream_head, entry in zip(heads[:stage], traced, strict=True):
                        upstream_head.update(entry['head'])
                    replay = w30.forward_staged_batched(replica, ids, partition, stop_after_stage=stage - 1)
                    return loss_fn(bundle, replay['stage_outputs'][-1], replay['enc'])

                try:
                    _verify_upstream_gradients(loss_from_upstream, upstream, location)
                finally:
                    replica.update(d51._merge_k_stage_params(stale_params))
                    for upstream_head, entry in zip(heads[:stage], upstream, strict=True):
                        upstream_head.update(entry['head'])

                incoming = stale['stage_outputs'][stage - 1]
                loss, (gradients, grad_in, grad_skip) = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(
                    bundle, incoming, enc
                )
                cross = float(mx.maximum(mx.max(mx.abs(grad_in)), mx.max(mx.abs(grad_skip))).item())
                if cross != 0.0:
                    raise ValueError(f'cross-stage gradient at seed {seed}, step {checked_steps}, stage {stage}: {cross}')
                maximum = max(maximum, cross)
                checked_paths += 2

            _require_finite({'loss': loss, 'gradients': gradients}, 'own-stage loss or gradient', location)
            updated = optimizers[stage].apply_gradients(i48._clip_grads(gradients, HP.grad_clip), bundle)
            _require_finite(updated, 'updated own-stage parameters', location)
            new_stages.append(updated['stage'])
            if stage < stages - 1:
                head.update(updated['head'])
            mx.eval(loss, updated, optimizers[stage].state)

        model.update(d51._merge_k_stage_params(new_stages))
        checked_steps += 1
    return {'steps': checked_steps, 'checked_paths': checked_paths, 'max_abs_cross_grad': maximum,
            'local_ce_params': int(head_params)}


def stage_constraints(batch: int, length: int, dim: int, blocks: int, *, embedding: bool) -> int:
    """Forward-only analytic scan count under the gate model documented in the prereg."""
    tokens = batch * length
    # Zero initial recurrent state. The first token needs no recurrent multiply.
    scan = batch * (length - 1) * dim
    norm = 6 * tokens * dim + 3 * tokens  # square, standardize, affine, rsqrt
    projection = tokens * dim * (dim + 1)  # dense multiplies and output rescale
    nonlinear = 3 * (dim + tokens * dim)  # decay sigmoid and SiLU
    inputs = tokens * dim if embedding else 0
    output_range_checks = tokens * dim
    return inputs + blocks * (2 * scan + norm + projection + nonlinear) + output_range_checks


@dataclass
class TransferCounts:
    attacked: int = 0
    detected: int = 0
    honest: int = 0
    false_rejections: int = 0
    commitment_rejections: int = 0
    audit_rejections: int = 0
    audits: int = 0
    audited_attacks: int = 0
    replica_checks: int = 0
    replica_drift: int = 0
    replica_scalars: int = 0
    recovery_reexecs: int = 0


def verified_wire(context, honest, attack, mechanism, draw, reexecute, counts):
    """Simulate sender submission and receiver decisions in protocol order."""
    equivocation = attack == 'post_commit_equivocation'
    claimed = poison(attack, honest) if attack and not equivocation else honest
    counts.attacked += int(attack is not None)
    counts.honest += int(attack is None)
    if mechanism == UNVERIFIED:
        return poison(attack, honest) if equivocation else claimed

    digest = commitment(context, claimed)
    sent = poison(attack, honest) if equivocation else claimed
    rejected = digest != commitment(context, sent)
    coin = draw()  # independent receiver randomness after binding and delivery
    if rejected:
        counts.commitment_rejections += 1
        counts.recovery_reexecs += 1
        replacement = reexecute()
    elif coin < AUDIT_RATES[mechanism]:
        counts.audits += 1
        counts.audited_attacks += int(attack is not None)
        replacement = reexecute()
        rejected = not bool(mx.array_equal(sent, replacement).item())
        counts.audit_rejections += int(rejected)
        if attack is None:
            counts.replica_checks += 1
            counts.replica_drift += int(rejected)
            counts.replica_scalars += sent.size
    if rejected:
        counts.detected += int(attack is not None)
        counts.false_rejections += int(attack is None)
        return replacement
    return sent


def _pad(rows):
    length = max(map(len, rows))
    return mx.array([list(row) + [0] * (length - len(row)) for row in rows], dtype=mx.int32)


def _eval_batches(datasets):
    for span in HP.eval_spans:
        probes = datasets['eval_assoc'][span]
        for offset in range(0, len(probes), MICROBATCH):
            chunk = probes[offset:offset + MICROBATCH]
            prompts = [prompt for _, prompt, _ in chunk]
            answers = [i48.ANSWER_CHARS.index(answer) for _, _, answer in chunk]
            yield f'recall_span{span}', _pad(prompts), [len(prompt) - 1 for prompt in prompts], answers
    docs = datasets['eval_prose']
    for offset in range(0, len(docs), MICROBATCH):
        chunk = docs[offset:offset + MICROBATCH]
        yield 'prose_bpb', _pad([doc[:-1] for doc in chunk]), [len(doc) - 1 for doc in chunk], [
            doc[1:] for doc in chunk
        ]


def scenario(model, replica, bounds, batches, cell, seed, mechanism, attack):
    # Reset per scenario so increasingly large p checks nested sets of messages.
    rng = random.Random(f'w33/audit/{seed}/{cell}')
    counts = [TransferCounts() for _ in bounds[:-1]]
    totals = Counter()
    sizes = Counter()
    gates = [0] * len(counts)
    elapsed = 0.0

    for index, (metric, ids, positions, targets) in enumerate(batches):
        before = time.perf_counter()
        enc = model.encoder.embed(ids)
        grid = d51._causal_grid(ids.shape[1], enc.dtype)
        hidden = enc
        for stage, stage_counts in enumerate(counts):
            raw = stage_forward(model, bounds, stage, hidden, enc, grid)
            honest = quantize(raw)
            selected = attack if stage == index % len(counts) else None
            context = f'{seed}/{cell}/{index}/{stage}'.encode()

            def reexecute():
                if stage == 0:
                    replica_enc = replica.encoder.embed(ids)
                    return quantize(stage_forward(replica, bounds, stage, replica_enc, replica_enc, grid))
                # Verify this stage on its received input, including any undetected upstream corruption.
                return quantize(stage_forward(replica, bounds, stage, hidden, enc, grid))

            wire = verified_wire(context, honest, selected, mechanism, rng.random, reexecute, stage_counts)
            hidden, _ = _receive(wire.astype(mx.float32) / SCALE, enc)
        final = stage_forward(model, bounds, len(counts), hidden, enc, grid)
        logits = model.decoder.decode(final)
        mx.eval(logits)
        elapsed += time.perf_counter() - before

        rows = mx.arange(ids.shape[0])
        if metric == 'prose_bpb':
            labels = _pad(targets)
            times = mx.arange(ids.shape[1])
            mask = times[None, :] < mx.array(positions)[:, None]
            nll = mx.logsumexp(logits, axis=-1) - logits[rows[:, None], times[None, :], labels]
            totals[metric] += float(mx.sum(mx.where(mask, nll, 0.0)).item()) / math.log(2)
            sizes[metric] += sum(positions)
        else:
            options = logits[rows, mx.array(positions)][:, mx.array(i48.ANSWER_TOKENS)]
            totals[metric] += int(mx.sum(mx.argmax(options, axis=-1) == mx.array(targets)).item())
            sizes[metric] += len(positions)
        if mechanism == FULL and attack is None:
            for stage, (start, stop) in enumerate(bounds[:-1]):
                gates[stage] += stage_constraints(*ids.shape, enc.shape[-1], stop - start, embedding=stage == 0)

    return {
        'metrics': {metric: totals[metric] / sizes[metric] for metric in METRICS},
        'forward_sec': elapsed,
        'counts': [asdict(row) for row in counts],
        'stage_constraint_totals': gates,
    }


def _run_cell(job):
    seed, backbone, partition, config = job
    cell = f'{backbone}/{"-".join(map(str, partition))}'
    model = build_stack_model(config, model_seed=seed)
    bounds = d51._partition_bounds(partition, len(model.blocks))
    if config['block_stack'][:bounds[-1][0]] != ('tmt0',) * bounds[-1][0]:
        raise ValueError('analytic upstream count requires only TMT0 blocks')
    datasets = w26.build_seed_datasets(seed, HP)
    train_stats = train(model, config, bounds, partition, datasets['batches'], seed)
    replica = build_stack_model(config, model_seed=seed)
    replica.update(model.trainable_parameters())
    mx.eval(replica.trainable_parameters())
    batches = list(_eval_batches(datasets))
    trials = [(attack, mechanism) for attack in ('clean', *ATTACKS) for mechanism in AUDIT_RATES]
    random.Random(f'w33/order/{seed}/{cell}').shuffle(trials)
    arms = {attack: {} for attack in ('clean', *ATTACKS)}
    for attack, mechanism in trials:
        arms[attack][mechanism] = scenario(
            model, replica, bounds, batches, cell, seed, mechanism, None if attack == 'clean' else attack,
        )
    clean = arms['clean'][UNVERIFIED]['metrics']
    for attack, mechanisms in arms.items():
        baseline = mechanisms[UNVERIFIED]
        for result in mechanisms.values():
            result['wall_ratio'] = result['forward_sec'] / baseline['forward_sec']
            result['delta_from_clean'] = {
                metric: result['metrics'][metric] - clean[metric] for metric in METRICS
            }
        if attack == 'clean' and any(result['metrics'] != clean for result in mechanisms.values()):
            raise ValueError(f'honest arm changed downstream metrics for {seed}/{cell}')
        if mechanisms[FULL]['metrics'] != clean:
            raise ValueError(f'full reexecution failed to recover clean output for {seed}/{cell}/{attack}')
        if attack != 'clean':
            for mechanism, result in mechanisms.items():
                attempted = sum(row['attacked'] for row in result['counts'])
                caught = sum(row['detected'] for row in result['counts'])
                audited = sum(row['audited_attacks'] for row in result['counts'])
                expected = (attempted if attack == 'post_commit_equivocation' and mechanism != UNVERIFIED
                            else audited)
                if attempted != len(batches) or caught != expected:
                    raise ValueError(f'unexpected detection count for {seed}/{cell}/{attack}/{mechanism}')

    counts = [row for mechanisms in arms.values() for result in mechanisms.values() for row in result['counts']]
    if any(row['replica_drift'] for row in counts):
        raise ValueError(f'honest replica drift for {seed}/{cell}')
    full_clean = arms['clean'][FULL]['counts']
    if any(row['replica_checks'] != len(batches) for row in full_clean):
        raise ValueError(f'incomplete full-reexecution parity coverage for {seed}/{cell}')
    print(f'seed={seed} {cell} {train_stats["steps"]} steps; {len(batches)} evaluation microbatches', flush=True)
    return {
        'seed': seed, 'cell': cell, 'backbone': backbone, 'partition': partition, 'dim': config['dim'],
        'backbone_params': d51._count_trainable_params(model), 'train': train_stats,
        'eval_microbatches': len(batches), 'arms': arms,
    }


def summarize(cells, seeds):
    rows = []
    rate_rows = []
    for cell in sorted({entry['cell'] for entry in cells}):
        runs = {entry['seed']: entry for entry in cells if entry['cell'] == cell}
        for attack in ('clean', *ATTACKS):
            for mechanism in AUDIT_RATES:
                results = [runs[seed]['arms'][attack][mechanism] for seed in seeds]
                counts = Counter()
                for result in results:
                    for boundary in result['counts']:
                        counts.update(boundary)
                rate_rows.append({
                    'cell': cell, 'attack': attack, 'mechanism': mechanism, **counts,
                    'wilson99': wilson(counts['detected'], counts['attacked']) if counts['attacked'] else None,
                    'wall_ratio': fmean(result['wall_ratio'] for result in results),
                    'metrics': {metric: fmean(result['metrics'][metric] for result in results) for metric in METRICS},
                })
                if attack == 'clean':
                    continue
                control = (('clean', UNVERIFIED) if mechanism == UNVERIFIED else (attack, UNVERIFIED))
                for metric in METRICS:
                    baseline = [runs[seed]['arms'][control[0]][control[1]]['metrics'][metric] for seed in seeds]
                    rows.append({
                        'cell': cell, 'attack': attack, 'mechanism': mechanism, 'metric': metric,
                        **i48.paired_t_summary([result['metrics'][metric] for result in results], baseline),
                    })

    for metric in METRICS:
        group = [dict(row) for row in rows if row['metric'] == metric]
        adjusted = i48.holm_bonferroni(group)
        original = [row for row in rows if row['metric'] == metric]
        for row, adj in zip(original, adjusted, strict=True):
            row['p_holm_metric'] = adj['p_holm']
    for row, adj in zip(rows, i48.holm_bonferroni([dict(row) for row in rows]), strict=True):
        row['p_holm_pooled'] = adj['p_holm']
    return {'rates': rate_rows, 'contrasts': rows}


def _spread(counts):
    return (max(counts) - min(counts)) / min(counts)


def validate_paths(mode, raw_output, raw_lock):
    if str(raw_lock) != str(LOCK) or LOCK.resolve() != LOCK or LOCK.is_symlink():
        raise ValueError(f'lock must be the canonical path {LOCK}')
    if raw_output is None:
        raise ValueError('output must be specified')
    output = Path(raw_output)
    if (output.parent != ROOT or output.suffix != '.json'
            or output.resolve() != output or output.is_symlink()):
        raise ValueError(f'output must be a canonical JSON path directly inside {ROOT}')
    if (mode in ('held_out', 'report')) != (output == HELDOUT_OUTPUT):
        raise ValueError(f'{HELDOUT_OUTPUT} is reserved for held_out and report')
    return output


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire_lock(seeds, freeze_sha):
    fd = os.open(LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'created_unix': time.time(), 'seeds': seeds, 'freeze_sha': freeze_sha}, handle)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    sync_directory(LOCK.parent)


def _git(*args):
    proc = subprocess.run(
        ['git', '-c', 'core.autocrlf=true', '-c', 'core.filemode=false', *args],
        cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if proc.returncode:
        raise ValueError(f'cannot verify freeze with git {args[0]}: {proc.stderr.strip()}')
    return proc.stdout.strip()


def _held_out_nice(workers, freeze_sha, output, lock):
    if freeze_sha != BASE:
        raise ValueError(f'held_out requires the pinned freeze SHA {BASE}')
    target = validate_paths('held_out', output, lock)
    if type(workers) is not int or workers != 4 or not hasattr(os, 'nice') or (nice := os.nice(0)) < 10:
        raise ValueError('held_out requires 4 workers and nice -n 10 or higher')
    parents = _git('rev-list', '--parents', '-n', '1', 'HEAD').split()
    if (parents[1:] != [BASE] or _git('diff', '--name-only', BASE, parents[0], '--', *FREEZE_FILES)
            or _git('status', '--porcelain', '--untracked-files=all')):
        raise ValueError('held_out requires a clean checkout with HEAD^ == BASE and intact frozen files')
    if target.exists():
        raise FileExistsError(f'output already exists at {target}')
    return nice


def run(mode, workers, freeze_sha=None, *, output=None, lock=None):
    if mode not in ('dev', 'held_out'):
        raise ValueError(f'unknown experiment mode {mode!r}')
    seeds = DEV_SEEDS
    nice = None
    if mode == 'held_out':
        nice = _held_out_nice(workers, freeze_sha, output, lock)
        seeds = HELDOUT_SEEDS
        ROOT.mkdir(parents=True, exist_ok=True)
        acquire_lock(seeds, freeze_sha)
    configs = w30.build_backbone_configs(HP)
    jobs = [(seed, backbone, partition, config) for seed in seeds
            for backbone, config in configs.items() for partition in PARTITIONS]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        cells = list(pool.map(_run_cell, jobs))
    backbone = [cell['backbone_params'] for cell in cells]
    heads = [cell['train']['local_ce_params'] for cell in cells]
    if _spread(backbone) > 0.02:
        raise ValueError('actual backbone parameter spread exceeds 2%')
    return {
        'mode': mode, 'seeds': seeds, 'workers': workers, 'nice': nice, 'freeze_sha': freeze_sha,
        'hyperparams': asdict(HP),
        'wall_sec': time.perf_counter() - started, 'backbone_spread': _spread(backbone),
        'head_spread': _spread(heads), 'trainable_spread': _spread([a + b for a, b in zip(backbone, heads)]),
        'cells': cells, 'summary': summarize(cells, seeds),
    }
