"""Wave 30 benchmark, using Wave 29 data, model sizes and training budget."""

from __future__ import annotations

import concurrent.futures as futures
import json
import multiprocessing
import os
import re
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.runtime.w29_kv_swa_benchmark as w29
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.ops import get_dispatch_stats, probe_device, reset_dispatch_stats
from tmt.runtime.i48_benchmark import ANSWER_TOKENS, holm_bonferroni, paired_t_summary

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (28201, 28212, 28223, 28234, 28245)
SHAPES = tuple((b, t) for t in (64, 128, 192) for b in (1, 8, 32))
DENSE, DENSE_COMPILED, EAGER, FIXED, COMPILED = (
    'dense_swa_generic_mlx', 'dense_swa_compiled_chunked', 'w29_eager_ref', 'fixed_buf_generic', 'fixed_buf_compiled',
)
MICRO_ARMS = (DENSE, DENSE_COMPILED, EAGER, FIXED, COMPILED)
MODEL_ARMS = (DENSE, EAGER, COMPILED)
HELDOUT_OUTPUT = Path('runs/held_out_w30_d51_d52.json')
HELDOUT_LOCK = HELDOUT_OUTPUT.with_suffix('.lock')
HP = w29.Hyperparams()
Mode = Literal['dev', 'held_out']


def verify_cohort(mode: Mode, seeds: tuple[int, ...]) -> None:
    validation.require(set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS), 'Wave 30 cohorts overlap')
    validation.require(set(HELDOUT_SEEDS).isdisjoint(w29.HELDOUT_SEEDS), 'Wave 29 and 30 held-out cohorts overlap')
    validation.require(mode in ('dev', 'held_out'), f'invalid mode {mode!r}')
    expected = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    validation.require(seeds == expected, f'{mode} requires exact cohort {expected}')


def acquire_heldout_lock(path: Path, freeze: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as lock:
        json.dump({'pid': os.getpid(), 'seeds': HELDOUT_SEEDS, 'freeze': freeze}, lock)
        lock.write('\n')
        lock.flush()
        os.fsync(lock.fileno())


def _arm_config(arm, configs):
    dense = arm in (DENSE, DENSE_COMPILED)
    config = dict(configs[w29.BASE_ARM if dense else w29.SALIENCE_MS_ARM])
    if arm in (FIXED, COMPILED):
        config['kv_fixed_buffer'] = True
    return config


def _set_kv_compiled(model) -> None:
    # Isolate the KV operator in Suite B. Trace scans and the LM head use Wave 29.
    model.blocks[-1]._ops_backend = 'compiled_chunked'


def _stream_runner(block, x, arm):
    """Time synchronized per-token transitions with identical per-lane inputs."""
    reset = block.snapshot()
    initial = {name: value for name, value in reset.items() if name != 'readout'}
    if x.shape[0] > 1:
        initial = {name: mx.broadcast_to(value, (x.shape[0], *value.shape)) for name, value in initial.items()}
    tokens = tuple(x[:, t] if x.shape[0] > 1 else x[0, t] for t in range(x.shape[1]))
    probe = mx.zeros_like(tokens[0])
    mx.eval(initial, tokens, probe)

    def eager(x_t, probe_t, state):
        for name, value in state.items():
            setattr(block, name, value)
        pred, updated, _ = block({'x': x_t}, probe_t)
        return pred, {name: updated[name] for name in initial}

    mapped_eager = eager if x.shape[0] == 1 else mx.vmap(eager)
    params = block._step_params() if arm in (FIXED, COMPILED) else None

    def run():
        state = initial
        projected = ()
        for token in tokens:
            if params is None:
                pred, state = mapped_eager(token, probe, state)
                if x.shape[0] > 1:
                    # A vmap trace may leave arrays held by the module. Restore the
                    # concrete fields before evaluating or entering another trace.
                    for name, value in reset.items():
                        setattr(block, name, value)
            else:
                (pred, state, _), projected = block._fixed_transition(token, probe, state, params, projected)
            mx.eval(pred, state, projected)
        return pred

    return run, sum(a.nbytes for a in initial.values()) + probe.nbytes


def _memory(run):
    mx.reset_peak_memory()
    baseline = mx.get_active_memory()
    run()
    peak = mx.get_peak_memory()
    return {'baseline': baseline, 'peak': peak, 'incremental_peak': max(0, peak - baseline)}


def _measure(run, count, repeats=3):
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - start)
    return count / statistics.median(seconds)


def microbench(seed, shapes=SHAPES):
    configs = w29.build_arm_configs(HP, (w29.BASE_ARM, w29.SALIENCE_MS_ARM))
    configs[w29.BASE_ARM]['dim'] = configs[w29.SALIENCE_MS_ARM]['dim']
    dim = configs[w29.SALIENCE_MS_ARM]['dim']
    rows = []
    reset_dispatch_stats()
    for batch, length in shapes:
        mx.random.seed(seed)
        x = mx.random.normal((batch, length, dim))
        ids = mx.random.randint(0, 256, (batch, length))
        mx.eval(x, ids)
        shift = (seed + batch + length) % len(MICRO_ARMS)
        for arm in MICRO_ARMS[shift:] + MICRO_ARMS[:shift]:
            config = _arm_config(arm, configs)
            config.update(layers=1, block_stack=(config['block_stack'][-1],), block=config['block_stack'][-1])
            if arm == DENSE_COMPILED:
                config['ops_backend'] = 'compiled_chunked'
            model = build_stack_model(config, model_seed=seed)
            if arm == COMPILED:
                _set_kv_compiled(model)
            step, state_bytes = _stream_runner(model.blocks[0], x, arm)

            def forward():
                mx.eval(model.forward_batched(ids))

            step()
            model.reset()
            forward()
            step_peak = _memory(step)
            model.reset()
            forward_peak = _memory(forward)
            step_rate = _measure(step, batch * length)
            model.reset()
            batch_rate = _measure(forward, batch * length)
            is_kv = arm in (EAGER, FIXED, COMPILED)
            projection_bytes = 0
            if arm in (FIXED, COMPILED):
                inner = HP.swa_heads * HP.swa_head_dim
                projection_bytes = 4 * (batch * (dim + inner + HP.swa_window * (2 * inner + 1)) + 4 * dim * inner)
            dense_keys = HP.swa_window + 15 if arm == DENSE_COMPILED else length
            rows.append({
                'seed': seed, 'b': batch, 't': length, 'arm': arm,
                'step_tok_s': step_rate, 'batch_tok_s': batch_rate,
                'step_memory': step_peak, 'batch_memory': forward_peak,
                'step_persistent_bytes': state_bytes + projection_bytes,
                'batch_attention_elements': batch * length * (HP.swa_window + HP.kv_slots) * HP.swa_heads
                if is_kv else batch * length * dense_keys * HP.swa_heads,
                'batch_rank_elements': batch * length * length if is_kv else 0,
            })
    return rows, get_dispatch_stats()


def _streaming_parity(model, datasets):
    deltas = []
    correct = []
    choices = mx.array(ANSWER_TOKENS)

    def prediction(logits):
        return mx.argmax(logits[choices]).item(), mx.argmax(logits).item()

    for episodes in datasets['eval_assoc'].values():
        _, prompt, _ = episodes[0]
        model.reset()
        ids = mx.array(list(prompt), dtype=mx.int32)
        batched = w29.forward_logits(model, ids[None])[0]
        for t, token in enumerate(ids):
            logits, _ = model.step(token, frozen=True)[1]
            deltas.append(mx.max(mx.abs(logits - batched[t])).item())
        correct.append(prediction(logits) == prediction(batched[-1]))
    model.reset()
    return {'max_abs_logit_delta': max(deltas), 'matching_choice_exact': sum(correct), 'episodes': len(correct)}


def _run_model(arm, seed, configs, datasets, hp):
    config = _arm_config(arm, configs)
    model = build_stack_model(config, model_seed=seed)
    if arm == COMPILED:
        _set_kv_compiled(model)
    reset_dispatch_stats()
    # Count warmup as the first update, using the same training budget in every arm.
    _, first_count = w29.train_update(model, datasets['batches'][0], grad_clip=hp.grad_clip)
    train_tokens = 0
    start = time.perf_counter()
    for batch in datasets['batches'][1:]:
        _, count = w29.train_update(model, batch, grad_clip=hp.grad_clip)
        train_tokens += count
    train_time = time.perf_counter() - start
    metrics = {}
    for span, episodes in datasets['eval_assoc'].items():
        result = w29.evaluate_probes(model, episodes, span)
        metrics[f'recall_{span}'] = result['choice_acc']
    metrics['recall_beyond'] = statistics.mean(metrics[f'recall_{s}'] for s in (48, 80, 128))
    parity = _streaming_parity(model, datasets)
    start = time.perf_counter()
    prose = benchmark.bpb_score(model, datasets['eval_prose'])['full']
    metrics['stream_tok_s'] = prose['targets'] / (time.perf_counter() - start)
    metrics['prose_bpb'] = prose['bpb']
    metrics['train_tok_s'] = train_tokens / train_time
    return {
        'seed': seed, 'arm': arm, 'metrics': metrics, 'parity': parity, 'params': model.count(),
        'tokens': train_tokens + first_count, 'updates': len(datasets['batches']), 'train_seconds': train_time,
        'dispatch': get_dispatch_stats(),
    }


def run_seed(seed, mode, part_path):
    hp = HP if mode == 'held_out' else replace(HP, updates=16, eval_per_span=16, eval_prose_docs=2)
    configs = w29.build_arm_configs(hp, (w29.BASE_ARM, w29.SALIENCE_MS_ARM))
    print(f'{seed} Suite A started', flush=True)
    micro, dispatch = microbench(seed)
    datasets = w29.build_seed_datasets(seed, hp)
    arms = {}
    shift = (DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS).index(seed) % len(MODEL_ARMS)
    for arm in MODEL_ARMS[shift:] + MODEL_ARMS[:shift]:
        print(f'{seed} {arm} training started', flush=True)
        row = _run_model(arm, seed, configs, datasets, hp)
        arms[arm] = row
        partial = {'seed': seed, 'micro': micro, 'arms': arms, 'micro_dispatch': dispatch}
        checkpoint.write_atomic_text(part_path, json.dumps(partial, indent=2) + '\n')
        print(f'{seed} {arm} {row["metrics"]}', flush=True)
    validation.require(len({(r['tokens'], r['updates']) for r in arms.values()}) == 1, 'training budgets diverged')
    return partial


def paired_results(rows):
    out = {}
    cases = ((COMPILED, EAGER), (COMPILED, DENSE), (EAGER, DENSE))
    for metric in rows[0]['arms'][EAGER]['metrics']:
        tests = []
        for a, b in cases:
            one = [row['arms'][a]['metrics'][metric] for row in rows]
            two = [row['arms'][b]['metrics'][metric] for row in rows]
            tests.append({'a': a, 'b': b, **paired_t_summary(one, two)})
        adjusted = holm_bonferroni(tests)
        out[metric] = [{k: v for k, v in test.items() if not k.startswith('holm_')} for test in adjusted]
    return out


def run(mode: Mode, *, workers: int, freeze: str | None = None):
    seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    verify_cohort(mode, seeds)
    validation.require(workers == 2, 'Wave 30 requires two workers')
    validation.require(os.nice(0) == 10, 'launch with nice -n 10')
    device = probe_device()
    validation.require(device.device_type == 'cpu' and device.compile_available, 'Wave 30 requires MLX CPU compile')
    output = Path('runs/dev_w30_d51_d52.json')
    if mode == 'held_out':
        validation.require(freeze is not None and re.fullmatch('[0-9a-f]{40}', freeze) is not None, 'provide the full freeze SHA')
        output = HELDOUT_OUTPUT
        validation.require(not output.exists(), 'Wave 30 held-out artifact already exists')
        acquire_heldout_lock(HELDOUT_LOCK, freeze)
    start = time.perf_counter()
    with futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(run_seed, seed, mode, output.with_suffix(f'.{seed}.json')) for seed in seeds]
        rows = [job.result() for job in jobs]
    payload = {
        'wave': 30, 'mode': mode, 'freeze': freeze, 'seeds': seeds, 'workers': workers,
        'nice': os.nice(0), 'wall_seconds': time.perf_counter() - start,
        'heldout_hyperparameters': asdict(HP), 'device': asdict(device), 'rows': rows, 'paired': paired_results(rows),
    }
    checkpoint.write_json(output, payload, exclusive=(mode == 'held_out'))
