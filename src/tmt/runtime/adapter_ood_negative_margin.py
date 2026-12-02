"""Wave 24 CPU experiment: IDF/background-suppressed two-stage OOD rejection and
fact-position-weighted multi-token adapter recall closure.

Part A scores contextual byte-key queries with token-level late interaction
(MaxSim), optional IDF weights from the enrolled and background keys, a background
penalty and a top-1 minus top-2 slot margin, behind an optional first-stage floor.
Part B trains a frozen-trunk routed readout on revised multi-byte facts with the
loss up-weighted at the answer position, and compares it at a matched update and
target budget with Online and Selective Conflict-Masked LwF.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import adapter_ood_margin as base
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_adapter_recall as recall
from tmt.runtime import metal_matrix as matrix, metal_ood as ood, scaled_archs as scaled

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (6601, 6612, 6623)
# Largest held-out seed found in any ref of this repository before this wave.
PRIOR_SEED_MAX = 6245
DIM = 256
SLOTS, KEY_WIDTH = base.SLOTS, base.KEY_WIDTH
SAVE, READ, JITTER = base.SAVE, base.READ, base.JITTER
NEAR, NEGATIVES = base.NEAR, base.NEGATIVES
SOURCES = ('final', 'flat', 'idf')
BG_WEIGHTS = (0., .5, 1.)
MARGIN_WEIGHTS = (0., .5, 1.)
STAGE1_TPR = .995
TARGET_TPR = base.TARGET_TPR
MACRO = ('near_collision', 'trained_ood', 'untrained_bytes')
UPDATES = 32
RANK = 32
CHOICES = tuple(b'1234')
# Equal three-candidate grids for the two baselines; the adapter grid is 3 weights x 2 rates.
ONLINE_LRS = (.0015, .003, .006)
LWF_GRID = ((.0015, .25), (.003, 1.), (.006, 4.))
ADAPTER_GRID = tuple(product((1., 8., 32.), (.003, .006)))
T_CRITICAL = {1: 12.706204736174698, 2: 4.302652729911275, 3: 3.182446305284263,
              4: 2.7764451051977987, 5: 2.5705818366147395, 6: 2.4469118487916462}


class Wave24Rule(NamedTuple):
    source: str
    bg_weight: float
    margin_weight: float
    two_stage: bool
    stage1: float
    threshold: float

    def score(self, probe):
        top1 = probe[f'{self.source}_top1']
        return (top1 - self.bg_weight * probe[f'{self.source}_bg']
                + self.margin_weight * (top1 - probe[f'{self.source}_top2']))

    def accepts(self, probe):
        return probe[f'{self.source}_top1'] >= self.stage1 and self.score(probe) >= self.threshold


# Selected from the complete development matrix on seeds 11, 22 and 33.
# SHA-256 of that matrix: 30665afe12becb977ca5d0fbbbed4bb67bdf0c3157bb04d7c8913d69ca3fbd04
FROZEN = {
    'new_contextual': Wave24Rule('final', 1.0, 0.0, True, 0.868790328502655, -0.007993519306182861),
    'control_contextual': Wave24Rule('final', 0.0, 0.0, False, -2.0, 0.8693578839302063),
    'new_read': Wave24Rule('idf', 1.0, 0.0, True, 0.9514443278312683, 0.008335649967193604),
    'control_read': Wave24Rule('final', 0.0, 0.0, False, -2.0, 0.9871507287025452),
}
# Adapter (fact weight, learning rate), Online (learning rate, unused teacher weight) and
# Selective LwF (learning rate, teacher weight), selected on development seeds by mean
# forced updated-Read recall, then Read retention.
RECALL = {'adapter': (8.0, 0.003), 'online': (0.006, 0.0), 'lwf': (0.003, 1.0)}


def slot_of(rule, probe):
    return probe[f'{getattr(rule, "source", "final")}_slot']


def proto_of(rule, probe):
    return probe[f'{getattr(rule, "source", "final")}_proto']


def validate_seeds(phase, seeds):
    if phase == 'heldout':
        if any(seed <= PRIOR_SEED_MAX for seed in seeds):
            raise ValueError(f'held-out seeds must exceed {PRIOR_SEED_MAX}')
        expected = HELDOUT_SEEDS
    elif phase == 'dev':
        expected = DEV_SEEDS
    else:
        raise ValueError('unknown evaluation phase')
    if tuple(seeds) != expected:
        raise ValueError(f'{phase} requires exactly the declared seeds in order')


def claim_attempt(path, freeze):
    """Create the single-attempt marker exclusively; a second held-out attempt is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError('a held-out attempt was already claimed for this wave') from error
    with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(f'{freeze}\n')


class TokenRouter(base.ContextRouter):
    """ContextRouter plus per-byte contrast vectors, late interaction and IDF weights."""

    def __init__(self, model, slots, rows, negatives, threshold=base.COSINE_FLOOR):
        super().__init__(model, slots, rows, negatives, threshold=threshold)
        self.proto_tokens = self.token_vectors(rows)
        self.bg_tokens = self.token_vectors(negatives)
        documents = [set(row[-KEY_WIDTH - 1:-1]) for row in (*rows, *negatives)]
        counts = Counter(byte for document in documents for byte in document)
        n = len(documents)
        self.idf = mx.array([math.log((n + 1) / (counts.get(b, 0) + 1)) + 1. for b in range(256)])
        mx.eval(self.proto_tokens, self.bg_tokens, self.idf)

    def token_vectors(self, rows):
        starts = [len(row) - KEY_WIDTH - 1 for row in rows]
        if any(start < 0 for start in starts):
            raise ValueError('row must include a seven-byte key and one-byte answer')
        neutral = [row[:-KEY_WIDTH - 1] + b'?' * KEY_WIDTH + row[-1:] for row in rows]
        features, _ = self.model.rollout_window(rows, reset=True, fast=False)
        background, _ = self.model.rollout_window(neutral, reset=True, fast=False)
        lanes = mx.arange(len(rows))[:, None]
        positions = mx.array(starts)[:, None] + mx.arange(KEY_WIDTH)
        vectors = features[lanes, positions] - background[lanes, positions]
        return vectors / mx.maximum(mx.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    def embed(self, rows):
        return self.token_vectors(rows)[:, -1]

    @staticmethod
    def late_interaction(tokens, bank, weights):
        b, n = tokens.shape[0], bank.shape[0]
        sims = (tokens.reshape(b * KEY_WIDTH, -1) @ bank.reshape(n * KEY_WIDTH, -1).T)
        sims = mx.clip(sims.reshape(b, KEY_WIDTH, n, KEY_WIDTH), -1., 1.)
        best = mx.max(sims, axis=3)
        return mx.sum(best * weights[:, :, None], axis=1) / mx.sum(weights, axis=1)[:, None]

    def scores(self, rows):
        tokens = self.token_vectors(rows)
        final = tokens[:, -1]
        query_bytes = mx.array([list(row[-KEY_WIDTH - 1:-1]) for row in rows])
        flat = mx.ones(query_bytes.shape)
        matrices = {
            'final': (mx.clip(final @ self.prototypes.T, -1., 1.),
                      mx.max(mx.clip(final @ self.negatives.T, -1., 1.), axis=1)),
        }
        for name, weights in (('flat', flat), ('idf', self.idf[query_bytes])):
            matrices[name] = (self.late_interaction(tokens, self.proto_tokens, weights),
                              mx.max(self.late_interaction(tokens, self.bg_tokens, weights), axis=1))
        fields = {}
        for name, (similarity, background) in matrices.items():
            top1 = mx.max(similarity, axis=1)
            proto = mx.argmax(similarity, axis=1)
            slot = self.assignments[proto]
            other = self.assignments[None, :] != slot[:, None]
            # -2 is below any cosine; it is reached only if every prototype shares one slot.
            top2 = mx.max(mx.where(other, similarity, -2.), axis=1)
            fields[name] = {'top1': top1.tolist(), 'bg': background.tolist(), 'top2': top2.tolist(),
                            'proto': proto.tolist(), 'slot': slot.tolist()}
        result = []
        for i in range(len(rows)):
            probe = {f'{name}_{key}': values[key][i] for name, values in fields.items() for key in values}
            final_ = fields['final']
            probe.update(cosine=final_['top1'][i], background_cosine=final_['bg'][i],
                         background_margin=final_['top1'][i] - final_['bg'][i],
                         prototype=final_['proto'][i], slot=final_['slot'][i])
            result.append(probe)
        return result


def rotate(code):
    """The revised answer for a one-byte code in the cyclic 1-2-3-4 alphabet."""
    return ord('1') + (code - ord('1') + 1) % len(CHOICES)


def probe_rows(groups, router):
    expected = router.assignments.tolist()
    regimes = [('enrolled_exact', 'enrolled', SAVE), ('enrolled', 'enrolled', READ),
               ('enrolled_jitter', 'enrolled', JITTER)]
    regimes.extend((name + suffix, name, prefix)
                   for name in NEGATIVES for suffix, prefix in (('', READ), ('_jitter', JITTER)))
    probes = []
    for regime, group, prefix in regimes:
        rows = [entity.row(prefix) for entity in groups[group]]
        for i, (row, scores) in enumerate(zip(rows, router.scores(rows), strict=True)):
            enrolled = group == 'enrolled'
            old = row[-1]
            probes.append({
                'regime': regime, 'row_hex': row.hex(), **scores,
                'margin_to_0.99': scores['cosine'] - base.COSINE_FLOOR,
                'expected_prototype': i if enrolled else None,
                'expected_slot': expected[i] if enrolled else None,
                'old_code': old,
                # Revised answer for enrolled keys; near-collision keys share the original's old code.
                'expected_code': (rotate(old) if enrolled else None if group == 'untrained_bytes' else old),
                'leak_code': rotate(old) if group in NEAR else None,
            })
    return probes


def parts(regime):
    template = 'jitter' if regime.endswith('_jitter') else 'save' if regime == 'enrolled_exact' else 'read'
    name = regime.removesuffix('_jitter')
    return ('enrolled' if name == 'enrolled_exact' else name), template


def member_indices(probes, name):
    """Indices of probes in a group, with an optional @read, @jitter or @save template suffix."""
    group, _, template = name.partition('@')
    result = []
    for i, probe in enumerate(probes):
        base_name, tpl = parts(probe['regime'])
        if group == 'near_collision':
            ok = base_name in NEAR
        elif group == 'all_ood':
            ok = probe['expected_slot'] is None
        elif group == 'retained':
            ok = base_name in ('background', 'trained_ood')
        else:
            ok = base_name == group
        # Without a suffix a group pools Read and paraphrase; Save rows are enrollment only.
        if ok and (tpl == template if template else tpl != 'save'):
            result.append(i)
    return result


def members(probes, name):
    return [probes[i] for i in member_indices(probes, name)]


def positives_for(probes, name):
    template = name.partition('@')[2]
    return members(probes, f'enrolled@{template}' if template else 'enrolled')


def threshold_at(values, tpr):
    return sorted(values, reverse=True)[math.ceil(tpr * len(values)) - 1]


def fit(positives, source, bg_weight, margin_weight, two_stage):
    """Fit a rule so the cascade reaches the target true-positive rate on the positives."""
    draft = Wave24Rule(source, bg_weight, margin_weight, two_stage, -2., 0.)
    stage1 = threshold_at([p[f'{source}_top1'] for p in positives], STAGE1_TPR) if two_stage else -2.
    need = math.ceil(TARGET_TPR * len(positives))
    passing = [draft.score(p) for p in positives if p[f'{source}_top1'] >= stage1]
    if len(passing) < need:
        raise ValueError('first stage rejects too many positives for the target rate')
    return draft._replace(stage1=stage1, threshold=sorted(passing, reverse=True)[need - 1])


def operating_point(probes, rule):
    active = [p for p in probes if rule.accepts(p)]
    return {
        'total': len(probes), 'active': len(active),
        'correct_slot': sum(slot_of(rule, p) == p['expected_slot'] for p in active),
        'correct_prototype': sum(proto_of(rule, p) == p['expected_prototype'] for p in active),
        'cosine_floor_crossings': sum(p['cosine'] >= base.COSINE_FLOOR for p in probes),
    }


def report_names():
    groups = ('near_collision', 'trained_ood', 'untrained_bytes', 'background', 'all_ood', *NEAR)
    names = ['enrolled', 'enrolled@read', 'enrolled@jitter']
    for group in groups:
        names.extend((group, f'{group}@read', f'{group}@jitter'))
    return tuple(names)


def summarize_arms(probes, rules):
    result = {}
    for label, rule in rules.items():
        arm = {}
        for name in report_names():
            rows = members(probes, name)
            report = {'operating': operating_point(rows, rule)}
            if not name.startswith('enrolled'):
                matched = positives_for(probes, name)
                report['ranking'] = base.ranking_metrics([rule.score(p) for p in matched],
                                                         [rule.score(p) for p in rows])
            arm[name] = report
        result[label] = arm
    return result


def calibrate(dev_runs):
    """Select one rule per operating point from the full development matrix."""
    if [run['seed'] for run in dev_runs] != list(DEV_SEEDS):
        raise ValueError('calibration requires the complete ordered development matrix')
    probes = [p for run in dev_runs for p in run['probes']]
    selected, sweep = {}, {}
    for point, template in (('contextual', ''), ('read', '@read')):
        positives = positives_for(probes, 'enrolled' + template)
        negatives = {name: members(probes, name + template) for name in MACRO}
        table = []
        for source, bg, margin, two_stage in product(SOURCES, BG_WEIGHTS, MARGIN_WEIGHTS, (False, True)):
            rule = fit(positives, source, bg, margin, two_stage)
            rates = {name: sum(rule.accepts(p) for p in rows) / len(rows) for name, rows in negatives.items()}
            stats = operating_point(positives, rule)
            table.append({'rule': rule._asdict(), 'macro_fpr': sum(rates.values()) / len(rates),
                          'fpr': rates, 'enrolled': stats})
        control = fit(positives, 'final', 0., 0., False)
        best = min(table, key=lambda row: (
            row['macro_fpr'], -row['enrolled']['correct_slot'], row['rule']['two_stage'],
            row['rule']['bg_weight'] + row['rule']['margin_weight'], SOURCES.index(row['rule']['source']),
        ))
        selected[f'new_{point}'] = Wave24Rule(**best['rule'])
        selected[f'control_{point}'] = control
        sweep[point] = table
    return selected, sweep


def make_rules(frozen):
    return {'raw': base.RAW, 'wave22': base.CALIBRATION[DIM], **frozen}


def paired_ci(values):
    n = len(values)
    if n - 1 not in T_CRITICAL:
        raise ValueError('unsupported number of paired observations')
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.
    half = T_CRITICAL[n - 1] * sd / math.sqrt(n)
    return {'n': n, 'mean': mean, 'sd': sd, 'ci95': [mean - half, mean + half], 'values': list(values)}


def weighted_losses(losses, position, weight):
    """Up-weight the answer position and renormalize to preserve the total token weight."""
    weights = mx.where(mx.arange(losses.shape[1]) == position, weight, 1.)
    return losses * weights * (losses.shape[1] / mx.sum(weights))


class KeyAdapter(nn.Module):
    """Gated low-rank readout on the contrast between the key and a neutral key span."""

    def __init__(self, model, seed, rank, lr):
        super().__init__()
        self.readout = recall.LowRank(SLOTS, model.config['dim'], model.aux['vocab'], rank, seed, 'zero')
        self._optimizer = optim.AdamW(learning_rate=lr)
        self.steps = 0
        mx.eval(self.parameters())

    def train_step(self, logits, contrast, gates, target, weight):
        dest = mx.array(target)
        position = dest.shape[1] - 2

        def objective():
            output = logits + self.readout(contrast, gates)
            losses = mx.logsumexp(output, axis=-1) - mx.take_along_axis(output, dest[..., None], axis=-1)[..., 0]
            return ood.active_slot_loss(weighted_losses(losses, position, weight), gates)

        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite adapter loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)
        self.steps += 1


def contrast_features(model, rows):
    neutral = [row[:-KEY_WIDTH - 1] + b'?' * KEY_WIDTH + row[-1:] for row in rows]
    features, logits = model.rollout_window(rows, reset=True, fast=False)
    background, _ = model.rollout_window(neutral, reset=True, fast=False)
    return features - background, logits


def build_cache(model, probes):
    """Cache frozen-base logits and contrast features, grouped by row length."""
    rows = [bytes.fromhex(p['row_hex']) for p in probes]
    by_length = {}
    for i, row in enumerate(rows):
        by_length.setdefault(len(row), []).append(i)
    cache = {}
    for length, index in by_length.items():
        contrast, logits = [], []
        for offset in range(0, len(index), scaled.BATCH):
            chunk = [rows[i] for i in index[offset:offset + scaled.BATCH]]
            c, l = contrast_features(model, chunk)
            mx.eval(c, l)
            contrast.append(c)
            logits.append(l)
        cache[length] = {'index': index, 'contrast': mx.concatenate(contrast), 'logits': mx.concatenate(logits)}
    return cache


def predicted_codes(logits, length):
    scores = logits[:, length - 2][:, mx.array(CHOICES)]
    return mx.array(CHOICES)[mx.argmax(scores, axis=-1)].tolist()


def base_predictions(cache, count):
    result = [None] * count
    for length, entry in cache.items():
        for i, code in zip(entry['index'], predicted_codes(entry['logits'], length), strict=True):
            result[i] = code
    return result


def adapter_predictions(adapter, cache, count):
    """Predicted code for every probe if its gate were forced onto each slot."""
    result = [None] * count
    for length, entry in cache.items():
        columns = []
        for slot in range(SLOTS):
            gates = mx.broadcast_to((mx.arange(SLOTS) == slot).astype(mx.float32)[None],
                                    (entry['logits'].shape[0], SLOTS))
            columns.append(predicted_codes(entry['logits'] + adapter.readout(entry['contrast'], gates), length))
        for position, i in enumerate(entry['index']):
            result[i] = [column[position] for column in columns]
    return result


def model_predictions(model, probes):
    rows = [bytes.fromhex(p['row_hex']) for p in probes]
    by_length = {}
    for i, row in enumerate(rows):
        by_length.setdefault(len(row), []).append(i)
    result = [None] * len(rows)
    for length, index in by_length.items():
        for offset in range(0, len(index), scaled.BATCH):
            chunk = index[offset:offset + scaled.BATCH]
            _, logits = model.rollout_window([rows[i] for i in chunk], reset=True, fast=False)
            for i, code in zip(chunk, predicted_codes(logits, length), strict=True):
                result[i] = code
    return result


def revised_rows(groups):
    return [base.Entity(e.key, bytes([rotate(e.code[0])])).row(SAVE) for e in groups['enrolled']]


def audit_gates(adapter, cache, probes, rules):
    """Unactivated rows must receive exactly zero residual; forced rows must change logits."""
    unactivated, forced = {name: 0 for name in rules}, 0.
    for length, entry in cache.items():
        batch = [probes[i] for i in entry['index']]
        slots = mx.array([p['expected_slot'] if p['expected_slot'] is not None else 0 for p in batch])
        gates = (slots[:, None] == mx.arange(SLOTS)).astype(mx.float32)
        forced = max(forced, mx.max(mx.abs(adapter.readout(entry['contrast'], gates))).item())
        for name, rule in rules.items():
            on = [rule.accepts(p) for p in batch]
            chosen = mx.array([slot_of(rule, p) if active else -1 for p, active in zip(batch, on, strict=True)])
            gate = (chosen[:, None] == mx.arange(SLOTS)).astype(mx.float32)
            residual = adapter.readout(entry['contrast'], gate)
            inactive = mx.where(gate.any(axis=1)[:, None, None], 0., residual)
            if mx.max(mx.abs(inactive)).item() != 0.:
                raise RuntimeError('unactivated live adapter changed logits')
            unactivated[name] += on.count(False)
    if not math.isfinite(forced) or forced <= 0.:
        raise RuntimeError('active adapter failed to change logits')
    return {'checked_unactivated': unactivated, 'forced_active_max_abs_residual': forced}


def train_adapter(model, router, groups, cache_rows, seed, weight, lr):
    schedule = tuple(scaled.batches(revised_rows(groups), stop=True))
    adapter = KeyAdapter(model, seed, RANK, lr)
    for step in range(UPDATES):
        batch = step % len(schedule)
        current, target = schedule[batch]
        contrast, logits = cache_rows[batch]
        offset = batch * scaled.BATCH
        slots = router.assignments[offset:offset + scaled.BATCH]
        gates = (slots[:, None] == mx.arange(SLOTS)).astype(mx.float32)
        adapter.train_step(logits, contrast, gates, target, weight)
    if adapter.steps != UPDATES:
        raise RuntimeError('adapter update budget mismatch')
    return adapter


def train_baseline(model, initial, groups, seed, method, lr, weight):
    cl.restore_training(model, *initial)
    model.optimizer.config = {**model.config, 'lr': (10000, 20000, lr)}
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    shift = tuple(revised_rows(groups))
    corpus = SimpleNamespace(shift=shift, base=())
    step = model.optimizer.opt.state['step'].item()
    training = matrix.train_method(model, state, corpus, seed, method, UPDATES, None, lwf_weight=weight)
    observed = model.optimizer.opt.state['step'].item() - step
    if observed != UPDATES or training['optimized_tokens'] != UPDATES * scaled.BATCH * scaled.WIDTH:
        raise RuntimeError('optimizer update/target budget mismatch')
    actual = model.optimizer.opt.learning_rate.item()
    if abs(actual - lr) > 1e-7:
        raise RuntimeError('baseline learning rate did not match the chosen candidate')
    training.update(observed_optimizer_updates=observed, observed_learning_rate=actual)
    return training


def arm_plan(phase):
    if phase == 'dev':
        return {'adapter': ADAPTER_GRID, 'online': tuple((lr, 0.) for lr in ONLINE_LRS), 'lwf': LWF_GRID}
    if RECALL is None:
        raise RuntimeError('the development recall configuration has not been frozen')
    weight, rate = RECALL['adapter']
    return {'adapter': ((1., rate), (weight, rate)) if weight != 1. else ((1., rate),),
            'online': (RECALL['online'],), 'lwf': (RECALL['lwf'],)}


def arm_label(kind, lr, weight):
    return {'adapter': f'adapter w={weight:g} lr={lr:g}', 'online': f'online lr={lr:g}',
            'lwf': f'lwf lr={lr:g} weight={weight:g}'}[kind]


def _run(seed, phase, rules):
    started = perf_counter()
    checkpoint.seed(seed)
    groups = base.entities(seed)
    model = Model(matrix.config('tmt0', DIM))
    warmup = base.train_base(model, groups, seed)
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(initial[0])
    mx.eval(reference.parameters())
    router = TokenRouter(model, SLOTS, [e.row(SAVE) for e in groups['enrolled']],
                         [e.row(SAVE) for e in groups['background']])
    probes = probe_rows(groups, router)
    cache = build_cache(model, probes)
    base_pred = base_predictions(cache, len(probes))
    schedule = tuple(scaled.batches(revised_rows(groups), stop=True))
    cache_rows = [contrast_features(model, [bytes(row) for row in current]) for current, _ in schedule]
    mx.eval([x for pair in cache_rows for x in pair])
    plan = arm_plan(phase)
    arms, audits = {}, {}
    for weight, lr in plan['adapter']:
        adapter = train_adapter(model, router, groups, cache_rows, seed, weight, lr)
        label = arm_label('adapter', lr, weight)
        audits[label] = audit_gates(adapter, cache, probes, {k: v for k, v in rules.items()})
        count = sum(v.size for _, v in tree_flatten(adapter.trainable_parameters()))
        arms[label] = {'kind': 'adapter', 'fact_weight': weight, 'lr': lr, 'adapter_parameters': count,
                       'optimizer_updates': adapter.steps,
                       'presented_targets': adapter.steps * scaled.BATCH * scaled.WIDTH,
                       'pred_by_slot': adapter_predictions(adapter, cache, len(probes))}
    detached = ood.assert_detached(model, reference, [bytes.fromhex(p['row_hex']) for p in probes])
    for kind, method in (('online', 'Online'), ('lwf', 'Selective Conflict-Masked LwF')):
        for lr, weight in plan[kind]:
            training = train_baseline(model, initial, groups, seed, method, lr, weight if kind == 'lwf' else 1.)
            arms[arm_label(kind, lr, weight)] = {
                'kind': kind, 'lr': lr, 'lwf_weight': weight if kind == 'lwf' else None,
                'training': training, 'pred': model_predictions(model, probes)}
    cl.restore_training(model, *initial)
    return {'seed': seed, 'warmup': warmup, 'probes': probes, 'base_pred': base_pred, 'arms_recall': arms,
            'isolation': {'detach_max_abs_logit_difference': detached, 'checked_detached': len(probes),
                          'adapters': audits},
            'model_parameters': model.count(), 'wall_seconds': perf_counter() - started}


def gate_for(rule):
    return lambda p: slot_of(rule, p) if rule.accepts(p) else None


def forced_gate(p):
    return p['expected_slot']


def final_predictions(entry, base_pred, probes, gate):
    if entry['kind'] != 'adapter':
        return entry['pred']
    result = []
    for i, p in enumerate(probes):
        slot = gate(p)
        result.append(base_pred[i] if slot is None else entry['pred_by_slot'][i][slot])
    return result


def recall_names():
    return ('enrolled@save', 'enrolled@read', 'enrolled@jitter', 'near_collision', 'near_collision@read',
            'near_collision@jitter', 'retained@read', 'retained@jitter', 'background@read',
            'trained_ood@read', 'untrained_bytes')


def recall_metrics(probes, base_pred, predicted):
    result = {}
    for name in recall_names():
        chosen = member_indices(probes, name)
        result[name] = {
            'n': len(chosen),
            'correct': sum(predicted[i] == probes[i]['expected_code'] for i in chosen),
            'correct_old': sum(predicted[i] == probes[i]['old_code'] for i in chosen),
            'leak_new': sum(probes[i]['leak_code'] is not None and predicted[i] == probes[i]['leak_code']
                            for i in chosen),
            'changed_vs_base': sum(predicted[i] != base_pred[i] for i in chosen),
        }
    return result


def summarize_recall(run, rules):
    """Post-hoc gating: adapters are scored under each gate, ungated baselines once."""
    probes, base_pred = run['probes'], run['base_pred']
    gates = {'forced': forced_gate, **{name: gate_for(rule) for name, rule in rules.items()}}
    arms = run['arms_recall']
    return {
        'base': recall_metrics(probes, base_pred, base_pred),
        'ungated': {label: recall_metrics(probes, base_pred, entry['pred'])
                    for label, entry in arms.items() if entry['kind'] != 'adapter'},
        'gates': {name: {label: recall_metrics(probes, base_pred, final_predictions(entry, base_pred, probes, gate))
                         for label, entry in arms.items() if entry['kind'] == 'adapter'}
                  for name, gate in gates.items()},
    }


def arm_metrics(summary, label, gate):
    return summary['gates'][gate][label] if label in summary['gates'][gate] else summary['ungated'][label]


def select_recall(dev_runs):
    """Choose each arm's setting by mean forced updated-Read recall, then Read retention."""
    scores = {}
    for run in dev_runs:
        summary = summarize_recall(run, {})
        for label in run['arms_recall']:
            metrics = arm_metrics(summary, label, 'forced')
            updated = metrics['enrolled@read']['correct'] / metrics['enrolled@read']['n']
            kept = metrics['retained@read']['correct'] / metrics['retained@read']['n']
            scores.setdefault(label, []).append((updated, kept))
    kinds = {label: entry['kind'] for label, entry in dev_runs[0]['arms_recall'].items()}
    config = {label: dev_runs[0]['arms_recall'][label] for label in kinds}
    chosen = {}
    for kind in ('adapter', 'online', 'lwf'):
        candidates = [label for label in kinds if kinds[label] == kind]
        if not candidates:
            continue

        def key(label):
            updated = sum(s[0] for s in scores[label]) / len(scores[label])
            kept = sum(s[1] for s in scores[label]) / len(scores[label])
            entry = config[label]
            return (-updated, -kept, entry.get('fact_weight') or 0., entry['lr'])

        best = min(candidates, key=key)
        entry = config[best]
        chosen[kind] = ((entry['fact_weight'], entry['lr']) if kind == 'adapter'
                        else (entry['lr'], entry['lwf_weight'] if kind == 'lwf' else 0.))
        chosen[kind + '_label'] = best
    table = {label: {'mean_updated_read_forced': sum(s[0] for s in v) / len(v),
                     'mean_retained_read': sum(s[1] for s in v) / len(v)} for label, v in scores.items()}
    return chosen, table


def metric(summary, regime, key):
    value = summary[regime]
    if 'ranking' in value and key in value['ranking']:
        return value['ranking'][key]
    operating = value['operating']
    if key == 'active_rate':
        return operating['active'] / operating['total']
    if key == 'correct_slot_rate':
        return operating['correct_slot'] / operating['total']
    raise KeyError(key)


def analysis(runs):
    """Paired Student-t intervals over seeds for the declared comparisons."""
    paired = {'rejector': {}, 'recall': {}}
    comparisons = [('new_contextual', 'wave22'), ('new_contextual', 'control_contextual'),
                   ('new_contextual', 'raw'), ('new_read', 'control_read'), ('new_read', 'raw')]
    for new, old in comparisons:
        entry = {}
        for regime in ('near_collision', 'trained_ood', 'untrained_bytes'):
            for key in ('active_rate', 'auroc', 'auprc_average_precision', 'fpr_at_99_tpr'):
                entry[f'{regime}.{key}'] = paired_ci([
                    metric(run['arms'][new], regime, key) - metric(run['arms'][old], regime, key)
                    for run in runs])
        for regime in ('enrolled@read', 'enrolled@jitter'):
            for key in ('active_rate', 'correct_slot_rate'):
                entry[f'{regime}.{key}'] = paired_ci([
                    metric(run['arms'][new], regime, key) - metric(run['arms'][old], regime, key)
                    for run in runs])
        paired['rejector'][f'{new} - {old}'] = entry
    labels = list(runs[0]['arms_recall'])
    adapters = [label for label in labels if label.startswith('adapter')]
    control, selected = adapters[0], adapters[-1]
    others = [label for label in labels if not label.startswith('adapter')]
    for gate in ('forced', 'new_read', 'new_contextual'):
        entry = {}
        for other in (*others, *([control] if control != selected else [])):
            for name, key in (('enrolled@read', 'correct'), ('enrolled@jitter', 'correct'),
                              ('retained@read', 'correct'), ('near_collision', 'leak_new')):
                values = []
                for run in runs:
                    a = arm_metrics(run['recall'], selected, gate)[name]
                    b = arm_metrics(run['recall'], other, gate)[name]
                    values.append(a[key] / a['n'] - b[key] / b['n'])
                entry[f'{selected} - {other} :: {name}.{key}'] = paired_ci(values)
        paired['recall'][gate] = entry
    return paired


def _evaluate_job(job):
    phase, seed, rules = job
    with checkpoint.preserve_seed(), mx.stream(mx.cpu):
        result = _run(seed, phase, rules)
    print(f'{phase} seed={seed} {result["wall_seconds"]:.2f}s', flush=True)
    return result


def evaluate(phase, seeds, freeze=None, *, workers=1, attempt=None):
    validate_seeds(phase, seeds)
    if workers < 1:
        raise ValueError('worker count must be positive')
    if phase == 'heldout':
        if FROZEN is None or RECALL is None:
            raise RuntimeError('the development calibration has not been frozen')
        base.verify_freeze(freeze)
        if attempt is None:
            raise ValueError('held-out evaluation requires an attempt marker path')
        claim_attempt(attempt, freeze)
    elif freeze is not None:
        raise ValueError('development cannot specify a freeze')
    try:
        audit_rules = make_rules(FROZEN) if phase == 'heldout' else {'raw': base.RAW, 'wave22': base.CALIBRATION[DIM]}
        jobs = [(phase, seed, audit_rules) for seed in seeds]
        if workers == 1:
            runs = list(map(_evaluate_job, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
                runs = list(pool.map(_evaluate_job, jobs))
        sweep = recall_table = chosen = None
        if phase == 'dev':
            selected, sweep = calibrate(runs)
            chosen, recall_table = select_recall(runs)
            frozen = selected
        else:
            frozen = FROZEN
        rules = make_rules(frozen)
        for run in runs:
            run['arms'] = summarize_arms(run['probes'], rules)
            run['recall'] = summarize_recall(run, rules)
        result_paired = analysis(runs)
    finally:
        if phase == 'heldout':
            base.verify_freeze(freeze)
    return {
        'phase': phase, 'freeze_commit': freeze, 'device': str(mx.cpu), 'mlx_version': mx.__version__,
        'dim': DIM, 'seeds': seeds, 'workers': workers,
        'rules': {name: rule._asdict() for name, rule in rules.items()},
        'recall_selection': chosen, 'recall_dev_table': recall_table, 'dev_sweep': sweep,
        'runs': runs, 'paired': result_paired,
        'pooled': summarize_arms([p for run in runs for p in run['probes']], rules),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'heldout'))
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--freeze')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    output = args.output.resolve()
    if not output.is_relative_to(root / 'runs'):
        parser.error('output must be under the repository runs/ directory')
    if output.exists():
        parser.error('output already exists')
    result = evaluate(args.phase, args.seeds, args.freeze, workers=args.workers,
                      attempt=root / 'runs' / 'wave24-heldout.attempt')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')


if __name__ == '__main__':
    main()
