"""Wave 59 protocol and evidence for dense-LM and memory-bottleneck label-free recall."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import stat
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tmt.model.w59_dense_lm_mem_bottleneck import (
    ARMS, DENSE, DIM, LAMBDA_DENSE, LAMBDA_MEM, MEM, ORACLE, PRIMARY, PURE, SLOT_VALUE_DIM,
    SPARSE, VOCAB, TokenModel, training_loss,
)
from tmt.model.w56_bpe_reshead_zero_pos_cue_symmetry import (
    KEY_DIM, KEY_START, SLOTS, STOP, parameter_count,
)
from tmt.runtime.checkpoint import preserve_seed
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary, student_t_critical
from tmt.runtime.w56_bpe_reshead_zero_pos_cue_symmetry import (
    ALPHA, BANDS, BAND_BOUNDS, BEYOND, BINDING_MARKER, BINDINGS, FILLER, FULL_CONTEXT_READERS,
    HELDOUT_WORKERS, KEYS, KEY_BLIND_EPISODES, KEY_BLIND_FIT_EPISODES,
    MAX_BYTES, MAX_CUTOFF_KEY_BLIND, MAX_KEY_BLIND, MAX_LAG, MAX_NATS, MAX_RECORDED_SECONDS,
    MIN_LAG, NOISE, OVERWRITE_METRICS, POSITION_READERS, PROSE_SOURCES, QUERY,
    RECALL_EVAL_BATCH, RECALL_METRICS, STREAM_TOKENS, VALUES, JournalError,
    Settings, Tokenizer, _array_bytes, _balanced_grid, _baseline_prose, _bpe_info, _check_disjoint,
    _corpus_bytes, _corpus_manifest, _count, _digest, _exclusive, _json, _lstat_scan, _metric,
    _numeric, _paragraphs, _predictions, _prose, _prose_overlap, _raw_path, _reader_hits,
    _reader_name, _record_tokens, _resolved_budget, _scoring_inputs, _sha, _sync_directory, _valid_rate,
    _validate_baseline, _verify_heldout_corpus, _view, _write_all, band_of, decode_json, ensure_root,
    fit_bpe, preflight_output, student_t_tail, verify_reserved_tokens, write_json_excl,
)
from tmt.util.validation import ValidationError, require


BASE = 'e58ef9e9729b2bb5854ba57b4555a02e0a243709'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w59-dense-lm-mem-bottleneck-held-out')
LOCK = ROOT / 'held_out_w59.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
DEV_ROOT = Path('/var/tmp/tmt-w59-dense-lm-mem-bottleneck')
CONTROLS = DEV_ROOT / 'controls.json'
DEVELOPMENT = DEV_ROOT / 'dev.json'
CALIBRATION = DEV_ROOT / 'calibration.json'
REPORT = 'docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md'
PREREG = 'docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck-prereg.md'
MODEL = 'src/tmt/model/w59_dense_lm_mem_bottleneck.py'
RUNTIME = 'src/tmt/runtime/w59_dense_lm_mem_bottleneck.py'
RUNNER = 'scripts/run_w59_dense_lm_mem_bottleneck.py'
TEST = 'test/runtime/test_w59_dense_lm_mem_bottleneck.py'
FREEZE_FILES = (MODEL, RUNTIME, RUNNER, TEST, PREREG)
POST_FREEZE_EVIDENCE = frozenset((REPORT, RUNNER, RUNTIME, TEST))
HELDOUT_SEEDS = (9997001, 9997012, 9997023, 9997034, 9997045, 9997056, 9997067, 9997078)
DEV_SEEDS = (9997101, 9997112, 9997123)
CONTROL_SEEDS = (9997201, 9997212, 9997223)
KNOWN_SEEDS = (*DEV_SEEDS, *CONTROL_SEEDS, *HELDOUT_SEEDS)
KEY_BLIND_SEEDS = (9997301, 9997312)
MAX_WALL_SECONDS = 2400.0
MAX_UPDATES = 900
SETTINGS = Settings(updates=MAX_UPDATES, max_wall_seconds=MAX_WALL_SECONDS)
CALIBRATION_GRID = (0.25, 0.5, 1.0)
REGISTERED_WEIGHTS = (LAMBDA_DENSE, LAMBDA_MEM)
MAX_JOURNAL_ROWS = len(HELDOUT_SEEDS) * len(ARMS) + 1
MAX_JOURNAL_LINE = 16 * 1024
MAX_JOURNAL_DEPTH = 8
MAX_JOURNAL_BYTES = MAX_JOURNAL_ROWS * MAX_JOURNAL_LINE
TERMINATOR = ord('.')
WRITE_WIDTH = 4
CUTOFF_BAYES = Fraction(24641794055970, 88788342977927)
CONTRASTS = (
    (DENSE, SPARSE), (MEM, SPARSE), (PRIMARY, DENSE), (PRIMARY, MEM), (PRIMARY, SPARSE),
    (PRIMARY, PURE), (SPARSE, PURE), (ORACLE, PRIMARY), (ORACLE, SPARSE),
)
FAMILIES = {'recall': (*RECALL_METRICS, *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
READER_KINDS = dict(zip(ARMS, ('none', 'soft_hadamard', 'soft_hadamard', 'soft_hadamard',
                              'soft_hadamard', 'oracle_inplace'), strict=True))
HEAD_KINDS = {arm: 'untied' if arm == PURE else 'reshead' for arm in ARMS}


def _binding_ends(rng, cap=MAX_LAG):
    """Uniform sample over nonoverlapping quartets, expressed as value coordinates."""
    low = QUERY - cap
    stride = WRITE_WIDTH - 1
    free = cap - MIN_LAG + 1 - stride * (BINDINGS - 1)
    compressed = sorted(rng.sample(range(free), BINDINGS))
    return [low + position + stride * index for index, position in enumerate(compressed)]


def episode(rng, answer, overwrite, *, queried=None, tokens_only=False, cap=MAX_LAG):
    """Generate one exchangeable all-colon episode.

    Twelve bindings occupy uniformly sampled non-overlapping quartets. A uniform shuffle assigns the eight
    keys plus four revised duplicates to the quartets, and the eight latest values hold each value twice.
    No stride, anchor or delimiter reveals which key is queried.
    """
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    if queried is None:
        queried = rng.choice(KEYS)
    others = [key for key in KEYS if key != queried]
    revised = [*rng.sample(others, 3), queried] if overwrite else rng.sample(others, 4)
    labels = [*KEYS, *revised]
    rng.shuffle(labels)
    ends = _binding_ends(rng, cap)
    remaining = [value for value in range(len(VALUES)) if value != answer]
    pool = [answer, *remaining, *remaining]
    rng.shuffle(pool)
    values = {queried: answer, **{key: pool.pop() for key in others}}
    # A repeated key's second occurrence is its latest write.
    current = dict(zip(labels, ends, strict=True))
    records, latest, stale = {}, [], -1
    for position, label in zip(ends, labels, strict=True):
        if position == current[label]:
            records[position] = (label, BINDING_MARKER, VALUES[values[label]])
            latest.append(position)
        else:
            old = rng.choice([value for value in range(len(VALUES)) if value != values[label]])
            records[position] = (label, BINDING_MARKER, VALUES[old])
            if label == queried:
                stale = old
    occupied = {QUERY - 1, QUERY}
    for position, binding in records.items():
        occupied.update(range(position - 2, position + 2))
        tokens[position - 2:position + 2] = bytes((*binding, TERMINATOR))
    for position in rng.sample([i for i in range(QUERY) if i not in occupied], NOISE):
        tokens[position] = rng.choice(VALUES)
    tokens[QUERY - 1:QUERY + 1] = bytes((queried, BINDING_MARKER))
    if tokens_only:
        return list(tokens)
    supports = sorted(records)
    return list(tokens), supports, supports.index(current[queried]), sorted(latest), stale


@lru_cache(maxsize=1)
def _verified_execution_freeze(freeze):
    verify_freeze_commit(freeze)


@lru_cache(maxsize=24)
def _evaluation_set(seed, episodes):
    if seed in HELDOUT_SEEDS:
        _verified_execution_freeze(recover_freeze()['freeze'])
    rng = random.Random(f'w59:recall-eval:{seed}')
    tokens, labels, stale, lags = [], [], [], []
    for key, answer, revised in _balanced_grid(rng, episodes):
        row, supports, address, _, old = episode(rng, answer, revised, queried=key)
        tokens.append(row)
        labels.append(answer)
        stale.append(old)
        lags.append(QUERY - supports[address])
    return tuple(tokens), tuple(labels), tuple(stale), tuple(lags)


def _evaluation_batches(seed, episodes):
    tokens, labels, stale, lags = _evaluation_set(seed, episodes)
    return mx.array(list(tokens)), mx.array(list(labels)), mx.array(list(stale)), lags


@lru_cache(maxsize=24)
def eval_totals(seed, episodes):
    """Per-band (episodes, revised episodes) for the registered evaluation set."""
    _, _, stale, lags = _evaluation_set(seed, episodes)
    totals = {band: [0, 0] for band in BANDS}
    for lag, old in zip(lags, stale, strict=True):
        band = band_of(lag)
        require(band is not None, 'evaluation lag outside the registered bands')
        totals[band][0] += 1
        totals[band][1] += old >= 0
    return {band: tuple(total) for band, total in totals.items()}


def _recall(model, seed, episodes):
    tokens, labels, old, lags = _evaluation_batches(seed, episodes)
    choices = mx.array(list(VALUES))
    hits = {band: [0, 0, 0, 0] for band in BANDS}
    for start in range(0, len(tokens), RECALL_EVAL_BATCH):
        batch = slice(start, start + RECALL_EVAL_BATCH)
        logits = model.decode(model.features(tokens[batch])[:, -1])[:, choices]
        predicted = mx.argmax(logits, axis=-1)
        revised = old[batch] >= 0
        right = predicted == labels[batch]
        index = mx.arange(logits.shape[0])
        latest_logit = logits[index, labels[batch]]
        stale_logit = logits[index, mx.maximum(old[batch], 0)]
        wins = (latest_logit > stale_logit) | ((latest_logit == stale_logit) & (labels[batch] < old[batch]))
        flags = mx.stack([right, revised & right, revised & (predicted == old[batch]), revised & wins]).tolist()
        for offset, lag in enumerate(lags[batch]):
            for slot, flag in enumerate(flags):
                hits[band_of(lag)][slot] += flag[offset]
    totals = eval_totals(seed, episodes)
    counts = {}
    for band in BANDS:
        counts[band] = _count(hits[band][0], totals[band][0])
        for name, value in zip(OVERWRITE_METRICS, hits[band][1:], strict=True):
            counts[f'{band}/{name}'] = _count(value, totals[band][1])
    counts['beyond_window'] = _count(sum(counts[band]['correct'] for band in BEYOND),
                                     sum(totals[band][0] for band in BEYOND))
    for name in OVERWRITE_METRICS:
        counts[name] = _count(sum(counts[f'{band}/{name}']['correct'] for band in BANDS),
                              sum(totals[band][1] for band in BANDS))
    return counts


def _stream(model, tokens):
    require(len(tokens) >= STREAM_TOKENS, 'prose corpus is too short for the registered stream')
    tokens = mx.array(tokens[:STREAM_TOKENS])
    state = model.initial_state()
    logits, warmup_state = model.step(tokens[0], state)
    mx.eval(logits, warmup_state)
    started = time.perf_counter()
    attention_peak = recurrent_peak = 0
    for position in range(STREAM_TOKENS):
        logits, state = model.step(tokens[position], state)
        mx.eval(logits, state)
        attention_peak = max(attention_peak, _array_bytes(state[2]))
        recurrent_peak = max(recurrent_peak, _array_bytes(state[:2]))
    seconds = time.perf_counter() - started
    used = model.attention.used_slots(state[2]) if slots_of(model._arm) else 0
    return {'tokens': STREAM_TOKENS, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


def slots_of(arm):
    return 0 if arm == PURE else SLOTS


def _state_budget(arm):
    depth, rank = (2, 7) if arm == PURE else (1, 5)
    recurrent = 4 * (DIM + depth * rank ** 2)
    if arm != PURE:
        return 4 * (DIM + SLOTS * (KEY_DIM + SLOT_VALUE_DIM + 1) + (2 if arm == ORACLE else 0)), recurrent
    return 0, recurrent


@lru_cache(maxsize=len(ARMS))
def _model_counts(arm):
    with preserve_seed():
        model = TokenModel(arm)
        return parameter_count(model), parameter_count(model, backbone_only=True)


def gates_from_counts(totals, backbones):
    require(len(totals) == len(backbones) == len(ARMS) and min(totals) > 0 and min(backbones) > 0,
            'all six arm parameter counts are required')
    require(len(set(totals[1:])) == 1, 'the five slot arms must share one parameter count')
    require(len(set(backbones[1:])) == 1, 'the five slot arms must share one backbone parameter count')
    associative = {arm: _state_budget(arm)[0] for arm in ARMS}
    require(max(associative.values()) <= 1536, 'associative state exceeds 1536 bytes')
    return {
        'associative_bytes': associative,
        'baseline_vs_pure_reduction': 1 - totals[1] / totals[0],
        'reshead_backbone_spread': (max(backbones[1:]) - min(backbones[1:])) / min(backbones[1:]),
    }


def _control(model, seed, episodes):
    counts = _recall(model, seed, episodes)
    _validate_counts(counts, seed, episodes)
    return counts


def registered_decisions(rows, arms, families):
    """Apply the registered joint thresholds to paired eight-seed results."""
    paired = {(item['arm'], item['baseline'], item['metric']): item
              for family in families.values() for item in family}
    collapses = {arm: sum(_metric(row, 'beyond_window') < 0.40
                          for row in rows if row['arm'] == arm) for arm in arms}
    upper = {}
    decisions = {
        'recall_pass': arms[PRIMARY]['beyond_window'] >= 0.65,
        'collapse_pass': collapses[PRIMARY] <= 2,
    }
    for comparator in (PURE, SPARSE):
        recall = paired[PRIMARY, comparator, 'beyond_window']
        prose = paired[PRIMARY, comparator, 'prose_bpb']
        upper[comparator] = prose['mean_diff'] + student_t_critical(0.20, prose['df']) * prose['se_diff']
        decisions[f'recall_vs_{comparator}'] = recall['mean_diff'] > 0 and recall['p_holm'] < ALPHA
        decisions[f'prose_vs_{comparator}'] = upper[comparator] <= 0.05
    return {
        **decisions, 'primary_pass': all(decisions.values()), 'collapse_counts': collapses,
        'primary_prose_ucb90': upper,
        'oracle_recall_gap': paired[ORACLE, PRIMARY, 'beyond_window']['mean_diff'],
    }


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(TokenModel(arm), seed, SETTINGS.eval_episodes)}


def _run_arm(job):
    seed, arm, settings, merges, train, corpus, deadline, weights = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = TokenModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, settings.eval_episodes)
    tokenizer = Tokenizer(merges)
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    objective = (lambda m, r, t, p, c, th: training_loss(m, r, t, p, c, th, weights=weights))
    loss_and_grad = nn.value_and_grad(model, objective)
    training = random.Random(f'w59:recall-train:{seed}')
    prose_rng = random.Random(f'w59:prose-train:{seed}')
    prose = [tokens for tokens in (_record_tokens(tokenizer, record) for record in train)
             if len(tokens) > settings.prose_window + 1]
    require(len(prose) > 0, 'no training record is long enough for the prose window')
    train_started = time.perf_counter()
    for update in range(settings.updates):
        require(time.perf_counter() < deadline, 'Wave 59 run exceeded its wall cap')
        targets = [training.randrange(len(VALUES)) for _ in range(settings.recall_batch)]
        cap = MAX_LAG
        teacher = None
        if arm == ORACLE:
            examples = [episode(training, target, bool(training.getrandbits(1)), cap=cap)
                        for target in targets]
            recall, supports, address, _, _ = zip(*examples, strict=True)
            slots = [[tokens[index - 2] - KEY_START if index in positions else -1
                      for index in range(len(tokens))] for tokens, positions in zip(recall, supports, strict=True)]
            teacher = (mx.array(slots), mx.array(supports), mx.array(address))
        else:
            recall = [episode(training, target, bool(training.getrandbits(1)), tokens_only=True, cap=cap)
                      for target in targets]
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(line[start:start + settings.prose_window + 1])
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array(targets), mx.array(excerpts), choices, teacher)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    corpus_tokens, corpus_bytes = _scoring_inputs(tokenizer, corpus)
    stream = _stream(model, [token for tokens in corpus_tokens for token in tokens if token != STOP])
    used = stream.pop('bank_slots_used')
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.eval_episodes), 'prose': _prose(model, corpus_tokens, corpus_bytes),
           'stream': stream, 'train_seconds': train_seconds, 'last_loss': loss.item(), 'weights': list(weights),
           'bank': {'capacity': slots_of(arm), 'used': used},
           'reader': {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'untrained': control}
    row['wall_seconds'] = time.perf_counter() - started
    return row


def _key_blind_set(label, episodes):
    rng = random.Random(f'w59:key-blind:{KEY_BLIND_SEEDS[label]}')
    rows = []
    for key, answer, revised in _balanced_grid(rng, episodes):
        tokens, supports, address, _, _ = episode(rng, answer, revised, queried=key)
        view = _view(tokens[:QUERY - 1])
        # Predict from colon locations alone. Each coordinate supplies a four-way bucket
        # through a fixed residues map. Fit picks a coordinate, never inspecting any value.
        colon_only = [position % len(VALUES) for position in supports]
        eligible = view['eligible']
        preferred = max(range(len(VALUES)), key=eligible.count)
        rows.append((colon_only + _predictions(view), answer, QUERY - supports[address],
                     len(eligible), eligible.count(preferred), preferred))
    return rows


def key_blind_control(episodes=KEY_BLIND_EPISODES, fit_episodes=KEY_BLIND_FIT_EPISODES):
    """Cap key-blind predictors on fresh episodes, choosing each predictor on a disjoint fit set."""
    fit, test = _key_blind_set(0, fit_episodes), _key_blind_set(1, episodes)
    scopes = {'overall': lambda lag: True, 'beyond_window': lambda lag: lag > BAND_BOUNDS['in_window']}
    # The Bayes rate conditional on the beyond-window subset is separate from
    # the held-out accuracy of the registered empirical readers.
    result = {'episodes': episodes, 'fit_episodes': fit_episodes,
              'given_beyond_membership_bayes_rate': sum(row[4] for row in test) / sum(row[3] for row in test)}
    colon_only = tuple(('colon-residue', index) for index in range(BINDINGS))
    all_readers = (*colon_only, *FULL_CONTEXT_READERS)
    families = {'position_only': (0, BINDINGS),
                'position_then_value': (BINDINGS, BINDINGS + len(POSITION_READERS)),
                'full_context': (0, len(all_readers))}
    for family, (lo, hi) in families.items():
        outcome = {}
        for scope, keep in scopes.items():
            fit_hits, _ = _reader_hits(fit, keep)
            test_hits, total = _reader_hits(test, keep)
            best = max(range(lo, hi), key=lambda index: (fit_hits[index], -index))
            outcome[scope] = {'reader': _reader_name(all_readers[best]), 'correct': test_hits[best], 'total': total,
                              'rate': test_hits[best] / total}
        result[family] = outcome
    return result


@lru_cache(maxsize=1)
def exact_pigeonhole_floor():
    """Integrate the number of eligible latest bindings over positions and duplicate assignments."""
    free = MAX_LAG - MIN_LAG + 1 - (WRITE_WIDTH - 1) * (BINDINGS - 1)
    all_layouts = math.comb(free, BINDINGS)

    def at_least(count):
        if count == 0:
            return all_layouts
        if count > BINDINGS:
            return 0
        # In compressed coordinates the count-th value must be strictly beyond lag 24.
        left = min(free, MAX_LAG - BAND_BOUNDS['in_window'] - (WRITE_WIDTH - 1) * (count - 1))
        return sum(math.comb(left, early) * math.comb(free - left, BINDINGS - early)
                   for early in range(count, BINDINGS + 1))

    numerator, denominator = Fraction(0), Fraction(0)
    labels = (*KEYS, *KEYS[:4])
    for early in range(BINDINGS + 1):
        layouts = at_least(early) - at_least(early + 1)
        for indices in combinations(range(BINDINGS), early):
            keys = [labels[index] for index in indices]
            eligible = sum(keys.count(key) == labels.count(key) for key in KEYS)
            weight = Fraction(layouts, math.comb(BINDINGS, early))
            numerator += weight * ((eligible + len(VALUES) - 1) // len(VALUES))
            denominator += weight * eligible
    return numerator / denominator


def cutoff_control(episodes=KEY_BLIND_EPISODES):
    """Score the key-blind predictor optimized for the declared beyond-window subset.

    This predictor always chooses the modal value among keys with eligible latest
    positions. It needs the cutoff but receives neither the query key nor the
    membership of an individual episode.
    """
    rows = _key_blind_set(1, episodes)
    scoped = [row for row in rows if row[2] > BAND_BOUNDS['in_window']]
    eligible_total = sum(row[3] for row in rows)
    return {
        'overall': _count(sum(row[1] == row[5] for row in rows), len(rows)),
        'beyond_window': _count(sum(row[1] == row[5] for row in scoped), len(scoped)),
        'conditional_bayes_rate': sum(row[4] for row in rows) / eligible_total,
        'exact_pigeonhole_floor': str(exact_pigeonhole_floor()),
        'conditional_pigeonhole_floor': sum((row[3] + len(VALUES) - 1) // len(VALUES)
                                            for row in rows) / eligible_total,
    }


def _verify_key_blind(record):
    require(isinstance(record, dict) and record.keys() == {'episodes', 'fit_episodes', 'position_only', 'position_then_value', 'full_context',
                'given_beyond_membership_bayes_rate'}
            and type(record['episodes']) is int and record['episodes'] >= KEY_BLIND_EPISODES
            and type(record['fit_episodes']) is int and record['fit_episodes'] >= KEY_BLIND_FIT_EPISODES
            and _numeric(record['given_beyond_membership_bayes_rate'])
            and 0.25 <= record['given_beyond_membership_bayes_rate'] <= 1,
            'invalid key-blind control evidence')
    for family in ('position_only', 'position_then_value', 'full_context'):
        outcome = record[family]
        require(isinstance(outcome, dict) and outcome.keys() == {'overall', 'beyond_window'}, 'invalid key-blind control family')
        for scope, entry in outcome.items():
            require(isinstance(entry, dict) and entry.keys() == {'reader', 'correct', 'total', 'rate'}
                    and isinstance(entry['reader'], str) and type(entry['correct']) is int
                    and type(entry['total']) is int and 0 <= entry['correct'] <= entry['total'] <= record['episodes']
                    and entry['total'] > 0 and entry['rate'] == entry['correct'] / entry['total']
                    and (scope == 'beyond_window' or entry['total'] == record['episodes']),
                    'invalid key-blind control counts')
            require(entry['rate'] <= MAX_KEY_BLIND, f'key-blind {family} predictor exceeds 30% {scope} accuracy')


def _verify_cutoff_control(record, fitted):
    require(isinstance(record, dict) and record.keys() == {
        'overall', 'beyond_window', 'conditional_bayes_rate', 'conditional_pigeonhole_floor', 'exact_pigeonhole_floor',
    }, 'invalid cutoff-aware control evidence')
    totals = {scope: value['total'] for scope, value in fitted['full_context'].items()}
    require(all(_valid_rate(record[scope], total) for scope, total in totals.items()),
            'invalid cutoff-aware control counts')
    floor, bayes = (record[key] for key in ('conditional_pigeonhole_floor', 'conditional_bayes_rate'))
    require(_numeric(floor) and _numeric(bayes) and 0.25 <= floor <= bayes <= 1
            and bayes == fitted['given_beyond_membership_bayes_rate'],
            'invalid cutoff-aware control bounds')
    require(exact_pigeonhole_floor() == CUTOFF_BAYES and record['exact_pigeonhole_floor'] == str(CUTOFF_BAYES),
            'invalid exact pigeonhole floor')
    require(record['beyond_window']['rate'] <= MAX_CUTOFF_KEY_BLIND,
            'cutoff-aware predictor exceeds 35% beyond_window accuracy')


def _verify_registered_controls(controls):
    require(isinstance(controls, dict) and controls.keys() == {'key_blind', 'cutoff_control'},
            'invalid registered key-blind controls')
    _verify_key_blind(controls['key_blind'])
    _verify_cutoff_control(controls['cutoff_control'], controls['key_blind'])


def _read_prose(split, *, freeze=None, audit=False):
    """Read pinned documents after the execution lock, or verify a completed journal."""
    if split == 'held_out':
        pin = recover_freeze()
        require(pin['freeze'] == freeze and (audit or pin['pid'] == os.getpid()),
                'held-out prose requires the acquired freeze lock')
    documents = {}
    for path in PROSE_SOURCES[split]:
        text = _git('show', f'{BASE}:{path}')
        text = re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*', '', text)
        records = []
        for paragraph in re.split(r'\n\s*\n', text):
            if not paragraph or not paragraph[0].isalpha():
                continue
            paragraph = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', paragraph)
            paragraph = ' '.join(paragraph.replace('`', '').replace('**', '').split())
            if len(paragraph.encode('utf-8')) >= 64 and paragraph[-1:] in '.!?':
                records.append(paragraph)
        require(bool(records), f'no prose records in {path}')
        documents[path] = tuple(records)
    return documents


def _heldout_prose(freeze, train, dev, *, audit=False):
    candidates = _read_prose('held_out', freeze=freeze, audit=audit)
    prior = [record.casefold().encode('utf-8') for record in (*_paragraphs(train), *_paragraphs(dev))]
    filtered = {path: tuple(record for record in records if not _prose_overlap(record, prior))
                for path, records in candidates.items()}
    require(len(filtered) == 2 and all(filtered.values()), 'held-out prose needs two disjoint documents')
    _check_disjoint(filtered, train, dev)
    excluded = len(_paragraphs(candidates)) - len(_paragraphs(filtered))
    return filtered, excluded


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=True)
    _resolved_budget(path)
    return path


def acquire_lock(path, freeze, control_sha, dev_sha):
    require(_sha(freeze) and _digest(control_sha) and _digest(dev_sha), 'invalid execution lock digests')
    path = _raw_path(os.fspath(path))
    _resolved_budget(path)
    _lstat_scan(path, new=False)
    ensure_root(path.parent)
    fd = _exclusive(path)
    try:
        _write_all(fd, _json({'freeze': freeze, 'pid': os.getpid(), 'seeds': HELDOUT_SEEDS,
                              'controls_sha256': control_sha, 'dev_sha256': dev_sha}))
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(path.parent)


def recover_freeze():
    try:
        ensure_root(ROOT)
        _lstat_scan(LOCK, new=False)
        with LOCK.open('rb') as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid(),
                    'execution lock must be owned by the effective user with mode 0600')
            raw = stream.read(MAX_JOURNAL_LINE + 1)
        require(len(raw) <= MAX_JOURNAL_LINE, 'execution lock exceeds byte bounds')
        pin = decode_json(raw)
    except (ValidationError, ValueError, OSError, OverflowError, RecursionError) as exc:
        raise JournalError('cannot read the execution lock') from exc
    if not (isinstance(pin, dict) and pin.keys() == {'freeze', 'pid', 'seeds', 'controls_sha256', 'dev_sha256'}
            and _sha(pin['freeze']) and _digest(pin['controls_sha256']) and _digest(pin['dev_sha256'])
            and type(pin['pid']) is int and 0 < pin['pid'] <= 4194304
            and isinstance(pin['seeds'], list) and all(type(seed) is int for seed in pin['seeds'])
            and tuple(pin['seeds']) == HELDOUT_SEEDS and _json(pin) == raw):
        raise JournalError('invalid execution lock')
    return pin


def _git(*args):
    git = shutil.which('git')
    require(git is not None, 'git executable unavailable for freeze verification')
    result = subprocess.run([git, *args], cwd=REPO, capture_output=True, encoding='utf-8')
    require(result.returncode == 0, f'git {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def verify_freeze_commit(freeze):
    """The freeze is a real direct child of the pinned base that adds exactly the five registered files."""
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', freeze).split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
    require(actual == {f'A\t{name}' for name in FREEZE_FILES}, 'freeze must contain exactly the five registered additions')


def verify_freeze(freeze):
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', 'HEAD').split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    verify_freeze_commit(freeze)
    require(not _git('status', '--porcelain', '--untracked-files=all'), 'freeze checkout must be clean')


def _validate_counts(counts, seed, episodes):
    require(type(seed) is int and seed in KNOWN_SEEDS and type(episodes) is int and episodes > 0,
            'invalid journal recall seed or episode count')
    totals = eval_totals(seed, episodes)
    expected = {}
    for band in BANDS:
        expected[band] = totals[band][0]
        expected.update({f'{band}/{name}': totals[band][1] for name in OVERWRITE_METRICS})
    expected['beyond_window'] = sum(totals[band][0] for band in BEYOND)
    expected.update({name: sum(totals[band][1] for band in BANDS) for name in OVERWRITE_METRICS})
    require(isinstance(counts, dict) and counts.keys() == expected.keys()
            and all(_valid_rate(counts[name], total) for name, total in expected.items()),
            'invalid journal recall counts or rate')
    for band in BANDS:
        n, revised = totals[band]
        hits = counts[band]['correct']
        latest, stale, pair = (counts[f'{band}/{name}']['correct'] for name in OVERWRITE_METRICS)
        require(latest <= pair <= revised - stale and stale <= min(revised - latest, n - hits)
                and max(0, hits - (n - revised)) <= latest <= min(hits, revised),
                'inconsistent lag band and overwrite counts')
    require(counts['beyond_window']['correct'] == sum(counts[band]['correct'] for band in BEYOND),
            'inconsistent pooled beyond-window counts')
    require(all(counts[name]['correct'] == sum(counts[f'{band}/{name}']['correct'] for band in BANDS)
                for name in OVERWRITE_METRICS), 'inconsistent pooled overwrite counts')


def _validate_row(row, settings, *, mode, freeze, expected_bytes, weights=REGISTERED_WEIGHTS):
    fields = {'status', 'mode', 'freeze', 'arm', 'seed', 'params', 'backbone_params', 'bank', 'reader',
              'counts', 'untrained', 'prose', 'stream', 'train_seconds', 'wall_seconds', 'last_loss', 'baselines', 'weights'}
    require(isinstance(row, dict) and row.keys() == fields, 'invalid journal row schema')
    require(row['status'] == 'complete' and row['mode'] == mode and row['freeze'] == freeze,
            'invalid journal status, mode or freeze')
    arm = row['arm']
    require(isinstance(arm, str) and arm in ARMS and type(row['seed']) is int, 'invalid journal seed or arm')
    params = row['params'], row['backbone_params']
    require(all(type(value) is int for value in params) and params == _model_counts(arm),
            'invalid journal parameter counts for fresh model')
    capacity = slots_of(arm)
    bank = row['bank']
    require(isinstance(bank, dict) and bank.keys() == {'capacity', 'used'}
            and all(type(value) is int for value in bank.values())
            and bank['capacity'] == capacity
            and (0 <= bank['used'] <= capacity if arm == ORACLE else bank['used'] == capacity),
            'invalid journal bank slot counts')
    require(row['reader'] == {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'invalid journal reader kind')
    require(isinstance(row['weights'], list) and _json(row['weights']) == _json(list(weights)),
            'journal objective weights differ from the registered scalars')
    _validate_counts(row['counts'], row['seed'], settings.eval_episodes)
    _validate_counts(row['untrained'], row['seed'], settings.eval_episodes)
    _validate_baseline(row['baselines'])
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES
            and row['baselines']['bytes'] == expected_bytes, 'inconsistent baseline bytes')
    prose = row['prose']
    require(isinstance(prose, dict) and prose.keys() == {'bytes', 'nll_nats'}
            and type(prose['bytes']) is int and 0 < prose['bytes'] <= MAX_BYTES and prose['bytes'] == expected_bytes
            and _numeric(prose['nll_nats']) and 0 <= prose['nll_nats'] < MAX_NATS
            and prose['nll_nats'] <= 1000 * expected_bytes,
            'invalid journal prose totals')
    stream = row['stream']
    require(isinstance(stream, dict) and stream.keys() == {
        'tokens', 'seconds', 'attention_peak_bytes', 'recurrent_peak_bytes',
    } and type(stream['tokens']) is int and stream['tokens'] == STREAM_TOKENS
            and type(stream['seconds']) is float
            and sys.float_info.min <= stream['seconds'] <= MAX_RECORDED_SECONDS,
            'invalid journal streaming counts')
    require(math.isfinite(STREAM_TOKENS / stream['seconds']), 'invalid journal streaming throughput')
    attention, recurrent = _state_budget(arm)
    require(all(type(stream[key]) is int and stream[key] == expected for key, expected in (
        ('attention_peak_bytes', attention), ('recurrent_peak_bytes', recurrent)
    )), 'invalid journal state byte counts')
    require(_numeric(row['last_loss']) and 0 < row['last_loss'] < MAX_NATS
            and all(type(row[key]) is float and sys.float_info.min <= row[key] <= MAX_RECORDED_SECONDS
                    for key in ('train_seconds', 'wall_seconds'))
            and row['wall_seconds'] >= row['train_seconds'] + stream['seconds'], 'invalid journal loss or timing')


def _paired_with_stable_tail(left, right):
    result = paired_t_summary(left, right, alpha=ALPHA)
    result['p_raw'] = student_t_tail(result['t_stat'], result['df'])
    return result


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None):
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES, 'invalid expected prose byte count')
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    else:
        require(tuple(seeds) == DEV_SEEDS, 'development statistics require the three registered dev seeds')
    require(_sha(freeze) if held_out else freeze is None, 'invalid journal freeze')
    for row in rows:
        _validate_row(row, settings, mode='held_out' if held_out else 'dev',
                      freeze=freeze, expected_bytes=expected_bytes)
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    cells = {(row['seed'], row['arm']): row for row in rows}
    require(set(cells) == expected and len(rows) == len(expected), 'journal is missing or duplicating seed/arm cells')
    arms = {}
    for arm in ARMS:
        group = [cells[seed, arm] for seed in seeds]
        arms[arm] = {name: group[0][name] for name in ('params', 'backbone_params')}
        arms[arm].update({name: sum(_metric(row, name) for row in group) / len(group)
                          for name in (*FAMILIES['recall'], 'prose_bpb')})
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        require(math.isfinite(arms[arm]['stream_tok_s']), 'invalid aggregate streaming throughput')
        for field in ('attention_peak_bytes', 'recurrent_peak_bytes'):
            arms[arm][field] = max(row['stream'][field] for row in group)
        arms[arm]['untrained_max'] = max(
            row['untrained'][name]['correct'] / row['untrained'][name]['total'] for row in group
            for name in RECALL_METRICS
        )
    budgets = gates_from_counts([arms[arm]['params'] for arm in ARMS],
                                [arms[arm]['backbone_params'] for arm in ARMS])
    tests = {}
    if held_out:
        for family, metrics in FAMILIES.items():
            tests[family] = holm_bonferroni([
                {'arm': arm, 'baseline': baseline, 'metric': metric, **_paired_with_stable_tail(
                    [_metric(cells[seed, arm], metric) for seed in seeds],
                    [_metric(cells[seed, baseline], metric) for seed in seeds],
                )} for metric in metrics for arm, baseline in CONTRASTS
            ], alpha=ALPHA)
    summary = {'arms': arms, 'parameter_gates': budgets, 'families': tests}
    if held_out:
        summary['decisions'] = registered_decisions(rows, arms, tests)
    return summary


def read_journal(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_JOURNAL_BYTES:
        raise JournalError('journal exceeds byte bounds or has no records')
    lines = data.splitlines()
    if len(lines) > MAX_JOURNAL_ROWS or any(len(line) > MAX_JOURNAL_LINE for line in lines):
        raise JournalError('journal exceeds record bounds')
    try:
        rows = [decode_json(line) for line in lines]
        pending = [(row, 1) for row in rows]
        while pending:
            node, depth = pending.pop()
            if depth > MAX_JOURNAL_DEPTH:
                raise JournalError('journal exceeds nesting bounds')
            if isinstance(node, dict):
                pending.extend((child, depth + 1) for child in node.values())
            elif isinstance(node, list):
                pending.extend((child, depth + 1) for child in node)
        canonical = b''.join(_json(row) for row in rows)
    except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
        raise JournalError('journal must contain valid finite JSON lines') from exc
    if canonical != data or not rows or not all(isinstance(row, dict) for row in rows):
        raise JournalError('journal must contain canonical JSON objects')
    return rows


def _read_journal_file():
    _resolved_budget(JOURNAL)
    try:
        _lstat_scan(JOURNAL, new=False)
        with JOURNAL.open('rb') as stream:
            data = stream.read(MAX_JOURNAL_BYTES + 1)
        if len(data) > MAX_JOURNAL_BYTES:
            raise JournalError('journal exceeds byte bounds')
        return data
    except OSError as exc:
        raise JournalError('cannot read the held-out journal') from exc


def _verify_run_manifest(metadata, rows, baseline, freeze):
    wall = metadata['wall_seconds']
    require(type(wall) is float and sys.float_info.min <= wall <= MAX_WALL_SECONDS
            and wall >= max(row['wall_seconds'] for row in rows)
            and wall >= math.fsum(row['wall_seconds'] for row in rows) / HELDOUT_WORKERS,
            'invalid journal wall_seconds')
    projected = metadata['projected_wall_seconds']
    require(_numeric(projected) and 0 < projected <= MAX_WALL_SECONDS, 'invalid projected_wall_seconds')
    require(all(_digest(metadata[key]) for key in ('training_prose_sha256', 'scoring_prose_sha256')),
            'invalid journal corpus SHAs')
    train, dev = map(_read_prose, ('train', 'dev'))
    corpus, excluded = _heldout_prose(freeze, train, dev, audit=True)
    require(len(train) == 8 and len(corpus) == 2, 'invalid training or scoring document count')
    training, scoring = map(_paragraphs, (train, corpus))
    tokenizer = Tokenizer(fit_bpe(training))
    verify_reserved_tokens(tokenizer)
    bpe = _bpe_info(tokenizer, train, scoring)
    _verify_heldout_corpus(scoring, excluded, bpe)
    expected = {
        'bpe': bpe,
        'training_prose_sha256': hashlib.sha256(_corpus_bytes(training)).hexdigest(),
        'scoring_prose_sha256': hashlib.sha256(_corpus_bytes(scoring)).hexdigest(),
        'scoring_prose_records': len(scoring),
        'overlapping_scoring_records_excluded': excluded,
        'training_documents': _corpus_manifest(train),
        'scoring_documents': _corpus_manifest(corpus),
    }
    require(all(_json(metadata[key]) == _json(value) for key, value in expected.items()),
            'journal corpus SHAs or record counts differ from the pinned corpus')
    require(_json(baseline) == _json(_baseline_prose(training, scoring)),
            'journal prose baselines differ from the pinned corpus')


def _verify_prereg_pins(freeze, pin, controls):
    _verify_registered_controls(controls)
    prereg = _git('show', f'{freeze}:{PREREG}')
    digests = {'Controls': pin['controls_sha256'], 'Dev': pin['dev_sha256']}
    for kind, expected in digests.items():
        pins = re.findall(rf'(?m)^(?:- )?{kind} LF SHA-256 `([0-9a-f]{{64}})`$', prereg)
        require(pins == [expected], 'preregistration at the freeze does not pin the locked evidence digests')


def audit_journal(*, evidence=False, verify_published=True):
    """Verify the locked journal. Any stray fault is reported as a JournalError."""
    if type(verify_published) is not bool:
        raise TypeError('verify_published must be a bool')
    try:
        return _audit_journal(evidence=evidence, verify_published=verify_published)
    except JournalError:
        raise
    except ValidationError as exc:
        raise JournalError(str(exc)) from exc
    except (ArithmeticError, AttributeError, IndexError, KeyError, LookupError, OSError, RecursionError,
            TypeError, ValueError, UnicodeError) as exc:
        raise JournalError(f'journal audit failed with {type(exc).__name__}') from exc


def _audit_journal(*, evidence=False, verify_published=True):
    if type(verify_published) is not bool:
        raise TypeError('verify_published must be a bool')
    pin = recover_freeze()
    freeze = pin['freeze']
    verify_freeze_commit(freeze)
    raw = _read_journal_file()
    records = read_journal(raw)
    require(len(records) == MAX_JOURNAL_ROWS, 'journal is missing or duplicating registered records')
    *rows, trailer = records
    require(trailer.keys() == {'run_metadata'} and isinstance(trailer['run_metadata'], dict),
            'journal is missing run metadata')
    metadata = trailer['run_metadata']
    require(metadata.keys() == {
        'baselines', 'training_prose_sha256', 'mode', 'freeze', 'workers', 'seeds', 'settings', 'wall_seconds',
        'scoring_prose_sha256', 'scoring_prose_records', 'overlapping_scoring_records_excluded',
        'controls_sha256', 'dev_sha256', 'training_documents', 'scoring_documents', 'bpe', 'registered_controls',
        'projected_wall_seconds', 'weights',
    } and rows, 'invalid journal run metadata')
    _verify_prereg_pins(freeze, pin, metadata['registered_controls'])
    baseline = rows[0].get('baselines')
    _validate_baseline(baseline)
    require(all(row.get('baselines') == baseline for row in rows), 'inconsistent journal prose baselines')
    require(metadata['mode'] == 'held_out' and metadata['freeze'] == freeze
            and _json(metadata['seeds']) == _json(HELDOUT_SEEDS)
            and type(metadata['workers']) is int and metadata['workers'] == HELDOUT_WORKERS
            and _json(metadata['settings']) == _json(asdict(SETTINGS))
            and metadata['controls_sha256'] == pin['controls_sha256']
            and metadata['dev_sha256'] == pin['dev_sha256']
            and _json(metadata['baselines']) == _json(baseline)
            and _json(metadata['weights']) == _json(list(REGISTERED_WEIGHTS)), 'journal metadata differs from pinned run')
    require(all(isinstance(row.get('wall_seconds'), float) and
                sys.float_info.min <= row['wall_seconds'] <= MAX_RECORDED_SECONDS for row in rows),
            'invalid journal row wall_seconds')
    _verify_run_manifest(metadata, rows, baseline, freeze)
    if evidence:
        _verify_archived_dev(pin, metadata)
    summary = summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline['bytes'], freeze=freeze)
    _resolved_budget(OUTPUT)
    _lstat_scan(OUTPUT, new=False)
    try:
        with OUTPUT.open('rb') as stream:
            published_bytes = stream.read(4 * MAX_JOURNAL_BYTES + 1)
        require(len(published_bytes) <= 4 * MAX_JOURNAL_BYTES, 'held-out payload exceeds byte bounds')
        published = decode_json(published_bytes)
        if not isinstance(published, dict) or _json(published) != published_bytes:
            raise JournalError('the held-out payload is not canonical JSON')
    except (ValidationError, OSError, ValueError, OverflowError, RecursionError) as exc:
        raise JournalError('cannot read the held-out payload') from exc
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    reconstructed = dict(metadata, rows=ordered, summary=summary, journal_sha256=hashlib.sha256(raw).hexdigest())
    require(_json(reconstructed) == published_bytes, 'held-out payload differs from pinned journal')
    if verify_published:
        _verify_report_digests(freeze, reconstructed['journal_sha256'], hashlib.sha256(published_bytes).hexdigest())
    return (ordered, published) if evidence else summary


def _verify_report_digests(freeze, journal_digest, payload_digest):
    head = _git('rev-parse', 'HEAD')
    _git('merge-base', '--is-ancestor', freeze, head)
    require(_git('diff', '--name-only', freeze, head, '--', PREREG, MODEL) == '',
            'frozen preregistration or model changed after the freeze')
    changed = set(_git('diff', '--name-only', '--no-renames', freeze, head).split())
    require(REPORT in changed, 'published evidence requires a report commit after the freeze')
    require(changed <= POST_FREEZE_EVIDENCE,
            'post-freeze changes must be limited to the report, runner, runtime, and test')
    report = _git('show', f'{head}:{REPORT}')
    for field, expected in (('journal_sha256', journal_digest), ('payload_sha256', payload_digest)):
        pins = re.findall(rf'(?m)^- {field} `([0-9a-f]{{64}})`$', report)
        require(pins == [expected], f'published {field} differs from the locked evidence')


def _verify_archived_dev(pin, metadata):
    controls, control_sha = _read_artifact(os.fspath(CONTROLS))
    development, dev_sha = _read_artifact(os.fspath(DEVELOPMENT))
    require(control_sha == pin['controls_sha256'] and dev_sha == pin['dev_sha256'],
            'archived controls or development digest differs from the execution lock')
    require(metadata['registered_controls'] == {key: controls[key] for key in ('key_blind', 'cutoff_control')},
            'archived key-blind evidence differs from the pinned controls')
    _control_cells(controls)
    gates = _verify_dev_evidence(development, control_sha, SETTINGS)
    require(gates['predicted_held_out_seconds'] == metadata['projected_wall_seconds'],
            'journal projection differs from the frozen development timings')


def _read_artifact(raw):
    path = _raw_path(raw)
    require(not path.is_relative_to(ROOT), 'pre-freeze evidence must be outside the held-out root')
    _lstat_scan(path, new=False)
    try:
        with path.open('rb') as stream:
            data = stream.read(MAX_JOURNAL_BYTES + 1)
        require(len(data) <= MAX_JOURNAL_BYTES, 'evidence artifact exceeds byte bounds')
        value = decode_json(data)
        if not isinstance(value, dict) or _json(value) != data:
            raise JournalError('noncanonical evidence artifact')
    except (ValidationError, OSError, ValueError, OverflowError, RecursionError) as exc:
        raise JournalError('invalid evidence artifact') from exc
    return value, hashlib.sha256(data).hexdigest()


def _control_cells(payload):
    expected = {('control', seed, arm) for seed in CONTROL_SEEDS for arm in ARMS}
    require(isinstance(payload, dict) and payload.keys() == {'rows', 'max_rate', 'key_blind', 'cutoff_control'},
            'invalid control evidence')
    rows = payload['rows']
    require(isinstance(rows, list), 'invalid control evidence')
    cells = {}
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {'mode', 'seed', 'arm', 'untrained'}
                and isinstance(row['mode'], str) and isinstance(row['arm'], str) and type(row['seed']) is int,
                'invalid control evidence row')
        key = (row['mode'], row['seed'], row['arm'])
        require(key in expected and key not in cells, 'unexpected or duplicate control cell')
        _validate_counts(row['untrained'], row['seed'], SETTINGS.eval_episodes)
        cells[key] = row['untrained']
    require(cells.keys() == expected, 'all 18 development untrained cells are required')
    maximum = max(counts[name]['rate'] for counts in cells.values() for name in RECALL_METRICS)
    require(payload.get('max_rate') == maximum, 'control maximum differs from counts')
    require(maximum < 0.45, 'untrained control exceeds the 45% sanity ceiling')
    _verify_registered_controls({key: payload[key] for key in ('key_blind', 'cutoff_control')})
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 59 requires --workers 2 under nice -n 10')
    ensure_root(output.parent)
    controls = {'key_blind': key_blind_control(), 'cutoff_control': cutoff_control()}
    _verify_registered_controls(controls)
    jobs = [('control', seed, arm) for seed in CONTROL_SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][name]['rate'] for row in rows for name in RECALL_METRICS)
    payload = {'rows': rows, 'max_rate': maximum, **controls}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
    return maximum


def run_calibration(workers, raw_output, grid=CALIBRATION_GRID):
    """Development-only objective-weight sweep of the primary arm on the three dev seeds.

    Every cell is recorded. Held-out evidence never reads this artifact and uses the frozen scalar pair.
    """
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'calibration requires a JSON output outside the held-out root')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 59 requires --workers 2 under nice -n 10')
    ensure_root(output.parent)
    train, dev = _read_prose('train'), _read_prose('dev')
    _check_disjoint(dev, train)
    training_records, scoring_records = _paragraphs(train), _paragraphs(dev)
    tokenizer = Tokenizer(fit_bpe(training_records))
    verify_reserved_tokens(tokenizer)
    started = time.perf_counter()
    deadline = started + 6 * 3600.0
    pairs = [(dense, memory) for dense in grid for memory in grid]
    jobs = [(seed, PRIMARY, SETTINGS, tokenizer.merges, training_records, scoring_records, deadline, pair)
            for pair in pairs for seed in DEV_SEEDS]
    cells = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for row in pool.map(_run_arm, jobs):
            cells.append({'weights': row['weights'], 'seed': row['seed'], 'counts': row['counts'],
                          'prose': row['prose'], 'last_loss': row['last_loss'],
                          'wall_seconds': row['wall_seconds']})
            print(f"calibrate {row['seed']}/{row['weights']} {_metric(row, 'beyond_window'):.2%} "
                  f"{row['wall_seconds']:.2f}s", flush=True)
    table = []
    for pair in pairs:
        group = [cell for cell in cells if cell['weights'] == list(pair)]
        table.append({'weights': list(pair),
                      'beyond_window': math.fsum(_metric(cell, 'beyond_window') for cell in group) / len(group),
                      'prose_bpb': math.fsum(_metric(cell, 'prose_bpb') for cell in group) / len(group),
                      'per_seed': [_metric(cell, 'beyond_window') for cell in group]})
    best = max(table, key=lambda entry: (entry['beyond_window'], -entry['prose_bpb']))
    payload = {'mode': 'calibrate', 'seeds': list(DEV_SEEDS), 'grid': list(grid), 'settings': asdict(SETTINGS),
               'cells': cells, 'table': table, 'selected': best['weights'],
               'wall_seconds': time.perf_counter() - started}
    write_json_excl(output, payload, temporary=temporary)
    return best


def dev_gates(rows, summary, baseline):
    """Pre-freeze gates: finite training and a projected 48-cell wall time within the cap."""
    require(len(rows) == len(DEV_SEEDS) * len(ARMS)
            and {(row['seed'], row['arm']) for row in rows} == {(seed, arm) for seed in DEV_SEEDS for arm in ARMS},
            'development calibration requires all six arms on all three dev seeds')
    by_arm = {arm: math.fsum(row['wall_seconds'] for row in rows if row['arm'] == arm) / len(DEV_SEEDS)
              for arm in ARMS}
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    seconds = max(loads)
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bigram = baseline['bigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    return {'finite_pass': all(math.isfinite(row['last_loss']) and row['last_loss'] > 0 for row in rows),
            'beyond_window': {arm: metrics['beyond_window'] for arm, metrics in summary['arms'].items()},
            'prose_gain_bpb': {arm: unigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()},
            'bigram_gain_bpb': {arm: bigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()},
            'predicted_held_out_seconds': seconds,
            'budget_pass': 0 < seconds <= MAX_WALL_SECONDS}


def _open_journal():
    ensure_root(ROOT)
    _lstat_scan(JOURNAL, new=True)
    return _exclusive(JOURNAL)


def _verify_dev_evidence(development, control_sha, settings):
    wall = development.get('wall_seconds')
    require(_numeric(wall) and 0 < wall <= MAX_WALL_SECONDS, 'invalid development wall_seconds')
    require(development.get('mode') == 'dev' and development.get('seeds') == list(DEV_SEEDS)
            and _json(development.get('settings')) == _json(asdict(settings))
            and development.get('controls_sha256') == control_sha
            and _json(development.get('weights')) == _json(list(REGISTERED_WEIGHTS))
            and type(development.get('workers')) is int and development['workers'] == HELDOUT_WORKERS,
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS, settings, held_out=False, expected_bytes=baseline['bytes'])
    require(all(row['baselines'] == baseline
                for row in rows), 'development evidence disagrees with baselines')
    gates = dev_gates(rows, summary, baseline)
    require(development.get('summary') == summary and _json(development.get('dev_gates')) == _json(gates),
            'development evidence differs from its recomputed summary and gates')
    require(gates['finite_pass'], 'development evidence must have finite training losses')
    require(gates['budget_pass'], 'development evidence must pass the registered runtime budget')
    return gates


def _build_payload(mode, freeze, workers, seeds, settings, wall_seconds, rows, summary,
                   baseline, journal, train, corpus, scoring_records, excluded, control_sha, bpe, dev_sha=None, *, registered_controls=None, projected_wall_seconds=None):
    require((_sha(freeze) and isinstance(journal, bytes)) if mode == 'held_out'
            else mode == 'dev' and freeze is None and journal is None, 'invalid payload freeze')
    require(type(wall_seconds) is float and 0 < wall_seconds <= min(settings.max_wall_seconds, MAX_WALL_SECONDS),
            'invalid payload wall_seconds')
    if mode == 'held_out':
        require(_numeric(projected_wall_seconds) and 0 < projected_wall_seconds <= MAX_WALL_SECONDS,
                'invalid payload projected_wall_seconds')
    train_sha = hashlib.sha256(_corpus_bytes(_paragraphs(train))).hexdigest()
    score_sha = hashlib.sha256(_corpus_bytes(scoring_records)).hexdigest()
    journal_sha = hashlib.sha256(journal).hexdigest() if journal is not None else None
    require(all(_digest(value) for value in (train_sha, score_sha, control_sha))
            and (_digest(journal_sha) and _digest(dev_sha) if mode == 'held_out' else dev_sha is None),
            'invalid payload SHA-256')
    result = {'bpe': bpe, 'baselines': baseline, 'training_prose_sha256': train_sha,
              'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': wall_seconds,
              'journal_sha256': journal_sha,
              'scoring_prose_sha256': score_sha,
              'scoring_prose_records': len(scoring_records), 'overlapping_scoring_records_excluded': excluded,
              'rows': rows, 'summary': summary, 'controls_sha256': control_sha,
              'training_documents': _corpus_manifest(train), 'scoring_documents': _corpus_manifest(corpus),
              'weights': list(REGISTERED_WEIGHTS)}
    if mode == 'dev':
        result['dev_gates'] = dev_gates(rows, summary, baseline)
        require(result['dev_gates']['budget_pass'], 'development projects a held-out run above the wall cap')
    else:
        result['dev_sha256'] = dev_sha
        result['registered_controls'] = registered_controls
        result['projected_wall_seconds'] = projected_wall_seconds
    return result


def run_benchmark(mode, workers, raw_output, *, controls, dev_artifact=None,
                  lock=None, freeze=None, settings=SETTINGS):
    started = time.perf_counter()
    deadline = started + min(settings.max_wall_seconds, MAX_WALL_SECONDS)
    require(mode in ('dev', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    held_out = mode == 'held_out'
    row_mode = 'held_out' if held_out else 'dev'
    require(output.suffix == '.json', 'output must be a JSON file')
    if held_out:
        require(output == OUTPUT, f'held-out output must be {OUTPUT}')
    else:
        require(not output.is_relative_to(ROOT), f'{ROOT} is reserved for the held-out run')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 59 requires --workers 2 under nice -n 10')
    evidence, control_sha = _read_artifact(controls)
    _control_cells(evidence)
    dev_sha = projected = None
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        ensure_root(ROOT, create=True)
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS,
                'held-out settings must match preregistration')
        verify_freeze(freeze)
        require(Path(controls) == CONTROLS and _raw_path(dev_artifact) == DEVELOPMENT,
                'held-out execution requires the registered development artifacts')
        development, dev_sha = _read_artifact(dev_artifact)
        registered_controls = {key: evidence[key] for key in ('key_blind', 'cutoff_control')}
        _verify_prereg_pins(freeze, {'controls_sha256': control_sha, 'dev_sha256': dev_sha}, registered_controls)
        gates = _verify_dev_evidence(development, control_sha, settings)
        projected = gates['predicted_held_out_seconds']
        seeds = HELDOUT_SEEDS
    else:
        require(all(value is None for value in (lock, freeze, dev_artifact)),
                'development accepts no freeze, lock or evidence artifacts')
        require(type(settings.updates) is int and 0 < settings.updates <= MAX_UPDATES
                and settings == replace(SETTINGS, updates=settings.updates), 'invalid development settings')
        ensure_root(output.parent)
        seeds = DEV_SEEDS
    counts = [_model_counts(arm) for arm in ARMS]
    gates_from_counts(*(list(column) for column in zip(*counts, strict=True)))
    train = _read_prose('train')
    dev = _read_prose('dev')
    _check_disjoint(dev, train)
    training_records = _paragraphs(train)
    tokenizer = Tokenizer(fit_bpe(training_records))
    verify_reserved_tokens(tokenizer)
    if held_out:
        acquire_lock(pinned_lock, freeze, control_sha, dev_sha)
        corpus, excluded = _heldout_prose(freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    scoring_records = _paragraphs(corpus)
    baseline = _baseline_prose(training_records, scoring_records)
    bpe = _bpe_info(tokenizer, train, scoring_records)
    if held_out:
        require(len(train) == 8 and len(corpus) == 2, 'invalid training or scoring document count')
        _verify_heldout_corpus(scoring_records, excluded, bpe)
    jobs = [(seed, arm, settings, tokenizer.merges, training_records, scoring_records,
             deadline, REGISTERED_WEIGHTS)
            for seed in seeds for arm in ARMS]
    rows = []
    fd = _open_journal() if held_out else None
    try:
        if fd is not None:
            _sync_directory(ROOT)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_run_arm, job) for job in jobs]
            try:
                for future in as_completed(futures, timeout=max(0.0, deadline - time.perf_counter())):
                    row = future.result()
                    row.update(mode=row_mode, freeze=freeze, status='complete', baselines=baseline)
                    _validate_row(row, settings, mode=row_mode, freeze=freeze, expected_bytes=baseline['bytes'])
                    rows.append(row)
                    if fd is not None:
                        _write_all(fd, _json(row))
                        os.fsync(fd)
                    print(f"{mode} {row['seed']}/{row['arm']} {row['wall_seconds']:.2f}s", flush=True)
            except BaseException:
                terminate = getattr(pool, 'terminate_workers', None)
                if terminate is not None:
                    terminate()
                raise
            finally:
                for future in futures:
                    future.cancel()
        journal = _read_journal_file() if held_out else None
        if journal is not None:
            reloaded = read_journal(journal)
            require(reloaded == rows, 'journal differs from completed cells')
            rows = reloaded
        rows.sort(key=lambda row: (row['seed'], ARMS.index(row['arm'])))
        summary = summarize(rows, seeds, settings, held_out=held_out,
                            expected_bytes=baseline['bytes'], freeze=freeze)
        result = _build_payload(
            mode, freeze, workers, seeds, settings, time.perf_counter() - started,
            rows, summary, baseline, journal, train, corpus, scoring_records, excluded, control_sha, bpe, dev_sha,
            registered_controls=registered_controls if held_out else None,
            projected_wall_seconds=projected,
        )
        require(0 < result['wall_seconds'] <= MAX_WALL_SECONDS and time.perf_counter() <= deadline,
                'Wave 59 run exceeded its wall cap')
        if fd is not None:
            metadata = {key: value for key, value in result.items() if key not in ('rows', 'summary', 'journal_sha256')}
            trailer = _json({'run_metadata': metadata})
            _write_all(fd, trailer)
            os.fsync(fd)
            require(_read_journal_file() == journal + trailer, 'journal differs from completed run')
            result['journal_sha256'] = hashlib.sha256(journal + trailer).hexdigest()
        if time.perf_counter() > deadline:
            if fd is not None:
                os.ftruncate(fd, len(journal))
                os.fsync(fd)
            raise ValidationError('Wave 59 run exceeded its wall cap before output publication')
        write_json_excl(output, result, temporary=temporary)
        if time.perf_counter() > deadline:
            output.unlink(missing_ok=True)
            if fd is not None:
                os.ftruncate(fd, len(journal))
                os.fsync(fd)
            raise ValidationError('Wave 59 run exceeded its wall cap during output publication')
    finally:
        if fd is not None:
            os.close(fd)
    return result
