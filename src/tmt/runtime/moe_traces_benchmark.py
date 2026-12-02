"""Small, synthetic BPE MoE trace study; held-out execution requires a clean freeze.

This is a small synthetic experiment, not a language model leaderboard.
Stateful training uses truncated gradients at window boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time

import mlx.core as mx

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint, coherence, metal_temporal_wiki as wiki, temporal_wiki_data as data

DEV = (11, 22, 33)
HELD = (2201, 2212, 2223)
_HELD_PERMIT = object()
DENSE = ('tmt0', 'tmt1', 'gdn', 'cms')
VARIANTS = (('moe_trace', 'tmt0'), ('moe_trace_cms', 'tmt0'),
            ('moe_trace', 'gdn'), ('moe_trace_cms', 'gdn'))
# Router settings were selected on development data in v1 and retained here.
SELECTED = (1.3, 0.001)
DIM = 256
BATCH = 16
WIDTH = 8
UPDATES = 128
DEV_BUDGETS = (8, 128, 256, 512)
CODE_TRAIN = (
    'def double(value):\n    return value * 2\n',
    'def first(items):\n    return items[0]\n',
    'def positive(value):\n    return value > 0\n',
    'def add_one(value):\n    return value + 1\n',
    'def last(items):\n    return items[-1]\n',
    'def total(a, b):\n    return a + b\n',
)
CODE_TEST = (
    ('def triple(value):\n', '    return value * 3\n'),
    ('def subtract(a, b):\n', '    return a - b\n'),
    ('def is_zero(value):\n', '    return value == 0\n'),
)
HELD_PROSE = (
    'A quiet librarian catalogued a fragile volume before the evening rain began.',
    'Beyond the garden, lanterns illuminated a narrow path between the trees.',
    'Several travelers paused to share their stories around the kitchen table.',
)
HELD_CODE = (
    ('def halve(number):\n', '    return number / 2\n'),
    ('def multiply(left, right):\n', '    return left * right\n'),
    ('def is_even(number):\n', '    return number % 2 == 0\n'),
)
TRAIN = tuple(s.encode() for s in (*data.BACKGROUND_PROSE, *CODE_TRAIN))


def tokenizer():
    return BPE(data.train_bpe(TRAIN, 32))


def model_config(block, dim=DIM, **overrides):
    return {**checkpoint.DEFAULT_CONFIG, 'block': block, 'dim': dim, 'layers': 1,
            'spread': 16, 'loss': 'ceonly', 'batch_size': BATCH, 'seq_len': WIDTH,
            'lr': (1000, 2000, 0.001), **overrides}


def parameter_counts(model):
    total = model.count()
    if model.config['block'] not in ('moe_trace', 'moe_trace_cms'):
        return {'total': total, 'active': total}
    inactive = 0
    for block in model.blocks:
        core = block.core
        names = ('write', 'read', 'decay') if core.kind == 'tmt0' else ('key', 'value', 'query', 'read', 'decay', 'beta')
        inactive += sum(getattr(core, name).size for name in names) * (core.experts - core.top_k) // core.experts
    return {'total': total, 'active': total - inactive}


def make_model(block, seed, merges, **options):
    checkpoint.seed(seed)
    return Model(model_config(block, **options), merges)


def match_width(block, target, merges):
    """Find nearest dense FFN width, including the special single-matrix width."""
    base = make_model(block, 11, merges, ffn_dim=1).count()
    estimate = max(1, round((target - base) / (2 * DIM)) + 1)
    candidates = {1, DIM, *range(max(1, estimate - 2), estimate + 3)}
    scored = []
    for width in candidates:
        model = make_model(block, 11, merges, ffn_dim=width)
        scored.append((abs(model.count() - target), width, model.count()))
        del model
    _, width, count = min(scored)
    return width, count


def train(model, seed, *, updates=None):
    rng = random.Random(seed)
    tokens = [model.tokenizer.encode(doc) for doc in TRAIN]
    windows = [(row[i:i + WIDTH], (row[1:] + [256])[i:i + WIDTH])
               for row in tokens for i in range(0, len(row), WIDTH)]
    if not windows:
        raise ValueError('training corpus is empty')
    for _ in range(UPDATES if updates is None else updates):
        rows = [rng.choice(windows) for _ in range(BATCH)]
        loss, _ = model.train_window([source for source, _ in rows], [target for _, target in rows],
                                     reset=(True,) * BATCH, check_finite=True)
    mx.eval(loss)
    return float(loss.item())


def prose_bpb(model, documents=data.UNSEEN_PROSE):
    nll = 0.0
    byte_count = 0
    for text in documents:
        ids = model.tokenizer.encode(text.encode())
        model.reset()
        for start in range(0, len(ids) - 1, WIDTH):
            source, target = ids[start:start + WIDTH], ids[start + 1:start + WIDTH + 1]
            _, logits = model.rollout_window([source], reset=start == 0, fast=False)
            logits = logits[0, :len(target)]
            expected = mx.array(target)
            nll += mx.sum(mx.logsumexp(logits, axis=-1) - logits[mx.arange(len(target)), expected]).item()
            byte_count += sum(len(model.tokenizer.decode(token)) for token in target)
    return nll / (math.log(2) * byte_count)


def generate(model, prompt, key, sampled, max_tokens=24):
    tokens = model.tokenizer.encode(prompt.encode())
    model.reset()
    logits = None
    for start in range(0, len(tokens), WIDTH):
        _, output = model.rollout_window([tokens[start:start + WIDTH]], reset=start == 0, fast=False)
        logits = output[0, -1]
    if logits is None:
        raise ValueError('prompt must be nonempty')
    generated = []
    for _ in range(max_tokens):
        if sampled:
            key, subkey = mx.random.split(key)
            token = int(mx.random.categorical(logits / 0.8, key=subkey).item())
        else:
            token = int(mx.argmax(logits).item())
        if token == 256:
            break
        generated.append(token)
        _, output = model.rollout_window([[token]], fast=False)
        logits = output[0, 0]
    return b''.join(model.tokenizer.decode(token) for token in generated).decode('utf-8', errors='replace')


def generation_metrics(model, seed, cases=CODE_TEST, prose_prompt='The artist '):
    result = {}
    keys = mx.random.split(mx.random.key(seed), num=len(cases) + 1)
    for sampled, label in ((False, 'greedy'), (True, 'sampled')):
        completions = [(prompt, expected, generate(model, prompt, keys[i], sampled))
                       for i, (prompt, expected) in enumerate(cases)]
        text = generate(model, prose_prompt, keys[-1], sampled)
        result[label] = {'code': coherence.completion_scores(completions),
                         'code_indentation_rate': sum(coherence.valid_indentation(p + g) for p, _, g in completions) / len(completions),
                         'code_balanced_rate': sum(coherence.balanced_delimiters(p + g) for p, _, g in completions) / len(completions),
                         'balanced': coherence.balanced_delimiters(text),
                         'indentation_valid': coherence.valid_indentation(text),
                         'repetition_loop': coherence.repetition_loop(text),
                         'distinct_1': coherence.distinct_n(text, 1),
                         'distinct_2': coherence.distinct_n(text, 2),
                         'prose': text, 'completions': [item[2] for item in completions]}
    return result


def process_sample():
    result = subprocess.check_output(['ps', '-Ao', 'pid=,args=,pcpu='], text=True)
    samples = []
    for line in result.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            pid, name, cpu = parts[0], Path(parts[1]).name, parts[-1]
            if any(term in name.lower() for term in ('python', 'metal')):
                module = re.search(r'(?:^|\s)-m\s+([A-Za-z0-9_.]+)', ' '.join(parts[1:-1]))
                samples.append({'pid': int(pid), 'command': name, 'cpu_pct': float(cpu),
                                'module': module.group(1) if module else None,
                                'self': int(pid) == os.getpid()})
    return samples


def throughput(model):
    result = {}
    for batch in (1, 16, 64):
        rows = [[65] * WIDTH for _ in range(batch)]
        model.rollout_window(rows, reset=True, fast=False)
        mx.reset_peak_memory()
        start = time.perf_counter()
        for _ in range(3):
            _, logits = model.rollout_window(rows, reset=True, fast=False)
            mx.eval(logits)
        elapsed = time.perf_counter() - start
        result[str(batch)] = {'tokens_per_second': 3 * batch * WIDTH / elapsed,
                              'peak_mlx_bytes': mx.get_peak_memory(), 'seconds': elapsed}
    return result


def routing(model, documents=data.UNSEEN_PROSE):
    if model.config['block'] not in ('moe_trace', 'moe_trace_cms'):
        return None
    # Sample the actual trained router on the same held-out prose inputs.
    model.reset()
    ids = model.tokenizer.encode(documents[0].encode())
    load_sum = mx.zeros((8,))
    for start in range(0, len(ids), WIDTH):
        part = ids[start:start + WIDTH]
        enc = model.encoder(mx.array([part]))
        from tmt.model.block_base import Window
        window = Window([part], (False,), mx.ones((1, 1), dtype=mx.bool_), mx.array([len(part)]),
                        mx.ones((1, len(part)), dtype=mx.bool_))
        _, state, aux = model.blocks[0].forward_window({'x': enc, 'enc': enc}, model.blocks[0].probe(), window)
        model.blocks[0].commit(state, {})
        load_sum = load_sum + mx.sum(aux['routing_load'], axis=0)
    load = load_sum / len(ids)
    values = load.tolist()
    entropy = -sum(p * math.log(p) for p in values if p > 0) / math.log(8)
    return {'load': values, 'normalized_entropy': entropy, 'dead_experts': sum(p == 0 for p in values)}


def run_one(block, seed, merges, *, heldout=False, _permit=None, **options):
    if seed not in (HELD if heldout else DEV) or (heldout and _permit is not _HELD_PERMIT):
        raise ValueError('seed or held-out authorization does not match experiment phase')
    model = make_model(block, seed, merges, **options)
    documents, cases = (HELD_PROSE, HELD_CODE) if heldout else (data.UNSEEN_PROSE, CODE_TEST)
    samples = []
    sample_errors = []
    stopped = threading.Event()
    start = time.monotonic()
    def sample_processes():
        while not stopped.is_set():
            try:
                samples.append({'elapsed_seconds': time.monotonic() - start, 'processes': process_sample()})
            except Exception as error:
                sample_errors.append(str(error))
                return
            stopped.wait(2.0)
    worker = threading.Thread(target=sample_processes, daemon=True)
    worker.start()
    try:
        last_loss = train(model, seed)
        result = {'block': block, 'config': model.config, 'parameters': parameter_counts(model),
                  'last_training_loss': last_loss, 'prose_bpb': prose_bpb(model, documents),
                  'routing': routing(model, documents),
                  'generation': generation_metrics(model, seed, cases, 'Across the ' if heldout else 'The artist '),
                  'throughput': throughput(model)}
    finally:
        stopped.set()
        worker.join()
    if sample_errors or not samples:
        raise RuntimeError('competing-process sampling failed')
    samples.append({'elapsed_seconds': time.monotonic() - start, 'processes': process_sample()})
    result['process_samples'] = samples
    del model
    mx.clear_cache()
    return result


def paired_ci(treatment, baseline):
    """Paired mean difference and 95% Student-t interval for three seeds."""
    if len(treatment) != 3 or len(baseline) != 3:
        raise ValueError('paired interval requires three pairs')
    differences = [a - b for a, b in zip(treatment, baseline, strict=True)]
    mean = sum(differences) / 3
    sd = math.sqrt(sum((value - mean) ** 2 for value in differences) / 2)
    half = 4.302652729911275 * sd / math.sqrt(3)
    return {'mean_difference': mean, 'ci95': [mean - half, mean + half], 'n': 3}


def dev_calibration():
    """Compare the old and candidate budgets on development data only."""
    merges = tokenizer().mergelist()
    results = []
    for updates in DEV_BUDGETS:
        for seed in DEV:
            model = make_model('moe_trace', seed, merges, router_temperature=SELECTED[0], router_aux=SELECTED[1])
            train(model, seed, updates=updates)
            results.append({'updates': updates, 'seed': seed, 'prose_bpb': prose_bpb(model),
                            'generation': generation_metrics(model, seed)})
            del model
            mx.clear_cache()
    return results


def dimension_check():
    """Short dim-512 inference check; this is not a matched quality study."""
    merges = tokenizer().mergelist()
    rows = []
    variants = [(name, {}) for name in DENSE] + [(block, {'expert_kind': kind}) for block, kind in VARIANTS]
    for name, options in variants:
        model = make_model(name, DEV[0], merges, dim=512, **options)
        results = {}
        for batch in (1, 16, 64):
            tokens = [[65, 66]] * batch
            model.rollout_window(tokens, reset=True, fast=False)
            mx.reset_peak_memory()
            start = time.perf_counter()
            _, output = model.rollout_window(tokens, reset=True, fast=False)
            mx.eval(output)
            elapsed = time.perf_counter() - start
            if not bool(mx.all(mx.isfinite(output)).item()):
                raise RuntimeError('nonfinite dim-512 output')
            results[str(batch)] = {'tokens_per_second': 2 * batch / elapsed,
                                   'peak_mlx_bytes': mx.get_peak_memory()}
        rows.append({'block': name, 'options': options, 'parameters': parameter_counts(model),
                     'throughput': results, 'processes': process_sample()})
        del model
        mx.clear_cache()
    return rows


def study(seed, merges, *, heldout=False, _permit=None):
    if seed not in (HELD if heldout else DEV) or (heldout and _permit is not _HELD_PERMIT):
        raise ValueError('seed or held-out authorization does not match experiment phase')
    for block, kind in VARIANTS:
        moe = run_one(block, seed, merges, heldout=heldout, _permit=_permit, expert_kind=kind,
                      router_temperature=SELECTED[0], router_aux=SELECTED[1])
        key = f'{block}:{kind}'
        moe['label'] = key
        yield moe
        for mode in ('active', 'total'):
            target = moe['parameters'][mode]
            for baseline in DENSE:
                width, actual = match_width(baseline, target, merges)
                dense = run_one(baseline, seed, merges, heldout=heldout, _permit=_permit, ffn_dim=width)
                dense.update(label=f'{key}:{mode}:{baseline}', match={'mode': mode, 'target': target,
                                                                      'actual': actual, 'ffn_dim': width})
                yield dense


def run_development(seed):
    if seed not in DEV:
        raise ValueError('development accepts only dev seeds')
    return list(study(seed, tokenizer().mergelist()))


def heldout(freeze, output):
    if len(freeze) != 40 or any(c not in '0123456789abcdef' for c in freeze):
        raise ValueError('freeze must be an exact full commit SHA')
    wiki.check_freeze(freeze)
    if subprocess.run(['git', 'check-ignore', '-q', str(output)], check=False).returncode:
        raise ValueError('output must be ignored by git')
    if output.exists():
        raise FileExistsError(output)
    common = Path(subprocess.check_output(['git', 'rev-parse', '--git-common-dir'], text=True).strip())
    marker = common / 'moe-traces-2201-2212-2223.started'
    output.parent.mkdir(parents=True, exist_ok=True)
    with marker.open('x') as file:
        file.write(freeze + '\n')
        file.flush()
        os.fsync(file.fileno())
    try:
        with output.open('x') as file:
            for seed in HELD:
                for result in study(seed, tokenizer().mergelist(), heldout=True, _permit=_HELD_PERMIT):
                    file.write(json.dumps({'seed': seed, 'freeze': freeze, **result}, allow_nan=False) + '\n')
                    file.flush()
                    os.fsync(file.fileno())
                    print(f"{seed} {result['label']}", file=sys.stderr, flush=True)
    finally:
        wiki.check_freeze(freeze)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('calibrate', 'rehearsal', 'check512', 'heldout'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--freeze')
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    if args.mode == 'heldout':
        if not args.freeze:
            parser.error('heldout requires --freeze')
        digest = heldout(args.freeze, args.output)
        print(json.dumps({'sha256': digest}))
        return
    if args.freeze:
        parser.error('--freeze is only valid for heldout')
    if subprocess.run(['git', 'check-ignore', '-q', str(args.output)], check=False).returncode:
        parser.error('output must be ignored by git')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == 'calibrate':
        data_ = dev_calibration()
    elif args.mode == 'check512':
        data_ = dimension_check()
    else:
        data_ = run_development(DEV[0])
    with args.output.open('x') as file:
        json.dump(data_, file, allow_nan=False, indent=2)
    print(json.dumps({'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
