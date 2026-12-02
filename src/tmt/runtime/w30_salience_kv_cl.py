from __future__ import annotations

import json
import math
import os
import random
import struct
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.runtime.w29_kv_swa_benchmark as w29
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.model.model import Model, Optimizer
from tmt.model.salience_kv import MODE_SALIENCE, SalienceKVSWABlock
from tmt.runtime.i48_benchmark import _pad_batch, _weighted_example, _clip_grads, holm_bonferroni, paired_t_summary
from tmt.runtime.w28_benchmark import CHANCE, SPANS

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (28101, 28112, 28123, 28134, 28145)

BYTE_CAP = 25_000  # serialized replay + anchor budget shared by every replay arm
RECORD_HEADER_BYTES = 8
N_DOMAINS = 4

BASE_MODEL = 'tmt0_multiscalex3+swa'
SALIENCE_MODEL = 'tmt0_multiscalex3+swa+salience_kv'

POLICY_ZERO = 'online_zero_replay'
POLICY_UNIFORM = 'uniform_ce_replay_25kb'
POLICY_ANCHOR = 'salience_gate_kl_anchor_25kb'
POLICY_FROZEN = 'frozen_gate_replay_25kb'

# arm name -> (model arm in the Wave 29 registry, continual-learning policy)
ARM_SPECS: dict[str, tuple[str, str]] = {
    f'{BASE_MODEL} :: {POLICY_ZERO}': (BASE_MODEL, POLICY_ZERO),
    f'{BASE_MODEL} :: {POLICY_UNIFORM}': (BASE_MODEL, POLICY_UNIFORM),
    f'{SALIENCE_MODEL} :: {POLICY_ZERO}': (SALIENCE_MODEL, POLICY_ZERO),
    f'{SALIENCE_MODEL} :: {POLICY_UNIFORM}': (SALIENCE_MODEL, POLICY_UNIFORM),
    f'{SALIENCE_MODEL} :: {POLICY_ANCHOR}': (SALIENCE_MODEL, POLICY_ANCHOR),
    f'{SALIENCE_MODEL} :: {POLICY_FROZEN}': (SALIENCE_MODEL, POLICY_FROZEN),
}
ARM_ORDER: tuple[str, ...] = tuple(ARM_SPECS)
DENSE_ZERO, DENSE_UNIFORM, SAL_ZERO, SAL_UNIFORM, SAL_ANCHOR, SAL_FROZEN = ARM_ORDER

REPLAY_POLICIES = (POLICY_UNIFORM, POLICY_ANCHOR, POLICY_FROZEN)

# the write-gate scorer ("salience_proj" in the task text) = the `sal_cur` + `sal_prev` linears of `SalienceKVSWABlock`
SCORER_MODULES: tuple[str, ...] = ('sal_cur', 'sal_prev')

# (arm_a, arm_b), each reported as `a - b`; the first six are the preregistered primary contrasts
COMPARISONS: tuple[tuple[str, str], ...] = (
    (SAL_ZERO, DENSE_ZERO),
    (SAL_UNIFORM, DENSE_UNIFORM),
    (SAL_UNIFORM, SAL_ZERO),
    (SAL_ANCHOR, SAL_UNIFORM),
    (SAL_FROZEN, SAL_UNIFORM),
    (SAL_ANCHOR, SAL_FROZEN),
    (DENSE_UNIFORM, DENSE_ZERO),
    (SAL_ANCHOR, DENSE_UNIFORM),
)

HOLM_METRICS: tuple[str, ...] = (
    'prior_r16',
    'prior_r48',
    'prior_r80',
    'prior_r128',
    'prior_beyond',
    'd1_r16',
    'd1_beyond',
    'cur_r16',
    'cur_beyond',
    'forgetting_beyond',
    'prior_bpb',
    'cur_bpb',
    'train_tokens_per_sec',
    'eval_tokens_per_sec',
)
CHANCE_METRICS: tuple[str, ...] = ('prior_beyond', 'd1_beyond', 'cur_beyond')

# preregistered thresholds (see docs/w30-i48-d52-salience-kv-cl-consolidation-prereg.md)
CRITERION_ALPHA = 0.05
CRITERION_FORGET_MIN = 0.10  # zero-replay SalienceKV must lose >= 10 pp of beyond-window recall on D1-D3 for "forgetting" to be real
CRITERION_PRIOR_MIN = 0.60
CRITERION_CUR_R16_MIN = 0.90
CRITERION_PLASTICITY_MARGIN = 0.10  # protector may trail uniform replay on D4 beyond-window recall by at most 10 pp
CRITERION_BPB_MARGIN = 0.10

@dataclass(frozen = True)
class Hyperparams:
    base_dim: int = 56
    swa_window: int = 24
    swa_heads: int = 4
    swa_head_dim: int = 8
    kv_slots: int = 16
    lr: float = 5e-3
    lr_later: float = 2e-3
    updates_first: int = 600
    updates_later: int = 200
    batch_mult: int = 8
    train_span_min: int = 8
    train_span_max: int = 128
    curriculum_frac: float = 0.4
    train_queries: int = 4
    assoc_pairs: int = 4
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 3
    grad_clip: float = 2.0
    lead_max: int = 7  # random 0..lead_max-byte lead-in so no span lands on a fixed absolute-position lattice
    eval_spans: tuple[int, ...] = SPANS
    eval_per_span: int = 96
    eval_prose_docs: int = 6
    eval_prose_sentences: int = 4
    replay_cap: int = BYTE_CAP
    replay_batch: int = 8
    replay_prose_every: int = 4  # every 4th stored record is a prose document, the rest are association episodes
    anchor_positions: int = 6
    anchor_topk: int = 4
    lambda_gate: float = 0.05
    lambda_kl: float = 0.5
    gate_probe_span: int = 48
    gate_probe_n: int = 48
    max_param_spread: float = 0.02

# Domains (pairwise disjoint key alphabets, value alphabets, separators, filler and prose vocabularies)

@dataclass(frozen = True)
class Domain:
    name: str
    keys: tuple[str, ...]
    sep: str
    filler: tuple[str, ...]
    adjs: tuple[str, ...]
    nouns: tuple[str, ...]
    verbs: tuple[str, ...]
    places: tuple[str, ...]
    values: tuple[str, ...] = ('1', '2', '3', '4')

_DOMAINS: tuple[Domain, ...] = (
    Domain(
        'harbor', ('A', 'B', 'C', 'D'), ';',
        ('the', 'calm', 'wind', 'moved', 'soft', 'leaf', 'over', 'gray', 'hill', 'near', 'blue', 'dock', 'warm', 'rain', 'fell', 'slow'),
        ('small', 'quiet', 'silver', 'wooden', 'narrow', 'steady', 'warm', 'bright'),
        ('boat', 'train', 'lantern', 'ferry', 'barge', 'crew', 'beacon', 'compass'),
        ('crossed', 'reached', 'passed', 'followed', 'cleared', 'tracked'),
        ('the calm lake', 'the dark shore', 'the stone pier', 'the wide bay', 'the old bridge', 'the blue channel', 'the fog ridge', 'the gray dock'),
    ),
    Domain(
        'foundry', ('K', 'L', 'M', 'N'), ',',
        ('bolt', 'nut', 'rod', 'pin', 'cog', 'rim', 'rig', 'jig', 'ore', 'tin', 'ash', 'vat'),
        ('heavy', 'rusty', 'oiled', 'sharp', 'coiled', 'bolted', 'molten', 'cast'),
        ('piston', 'valve', 'gear', 'lathe', 'press', 'crane', 'forge', 'cable'),
        ('turned', 'lifted', 'ground', 'sealed', 'drove', 'cut'),
        ('the iron hall', 'the steel yard', 'the coal bay', 'the tool shed', 'the weld line', 'the press room', 'the cast floor', 'the tin works'),
    ),
    Domain(
        'garden', ('#', '$', '%', '&'), ':',
        ('moss', 'dew', 'fern', 'leaf', 'seed', 'root', 'bud', 'vine', 'bee', 'sun', 'pod', 'sap'),
        ('green', 'mossy', 'dewy', 'tender', 'wild', 'leafy', 'sunlit', 'fragrant'),
        ('fern', 'tulip', 'sparrow', 'beetle', 'willow', 'clover', 'orchid', 'thistle'),
        ('bloomed', 'climbed', 'rustled', 'sprouted', 'swayed', 'drifted'),
        ('the long hedge', 'the rose bed', 'the stone path', 'the herb patch', 'the pond edge', 'the orchard row', 'the shade glen', 'the green wall'),
    ),
    Domain(
        'kitchen', ('@', '~', '^', '*'), '|',
        ('salt', 'oil', 'herb', 'flour', 'egg', 'rice', 'bean', 'corn', 'milk', 'pea', 'fig', 'ham'),
        ('sweet', 'salty', 'crisp', 'creamy', 'spiced', 'golden', 'tangy', 'smoky'),
        ('soup', 'loaf', 'sauce', 'pie', 'stew', 'tart', 'broth', 'salad'),
        ('simmered', 'baked', 'cooled', 'rose', 'browned', 'set'),
        ('the hot stove', 'the clay oven', 'the wood table', 'the cold shelf', 'the copper pan', 'the tin tray', 'the pantry', 'the stone sink'),
    ),
)

# each domain answers from its own 4-symbol value alphabet, so the write gate cannot reuse one global "value token" detector
DOMAIN_VALUES: tuple[tuple[str, ...], ...] = (('1', '2', '3', '4'), ('5', '6', '7', '8'), ('(', ')', '[', ']'), ('<', '>', '=', '+'))
DOMAINS: tuple[Domain, ...] = tuple(replace(dom, values = vals) for dom, vals in zip(_DOMAINS, DOMAIN_VALUES))

# Guards

def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked: validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')
    validation.require(set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & set(HELDOUT_SEEDS))
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(checked == HELDOUT_SEEDS, f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}')
    return checked

def acquire_heldout_lock(path: Path) -> Path:
    """Create the single-attempt lock with `O_EXCL`. A second attempt fails even after a crash."""

    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise validation.ValidationError(f'single-attempt held-out lock already exists at {path}') from error

    with os.fdopen(fd, 'w') as handle:
        json.dump({'pid': os.getpid(), 'seeds': list(HELDOUT_SEEDS), 'created_unix': time.time()}, handle)
        handle.write('\n')
    return path

# Parameter matching (dense SWA vs SalienceKV, within `max_param_spread`)

def build_configs(hp: Hyperparams) -> dict[str, Any]:
    """Return `{model arm: Config}` for the two model families, parameter-matched with the Wave 29 search."""

    base = w29.Hyperparams(
        base_dim = hp.base_dim, swa_window = hp.swa_window, swa_heads = hp.swa_heads, swa_head_dim = hp.swa_head_dim,
        kv_slots = hp.kv_slots, updates = hp.updates_first, lr = hp.lr, max_param_spread = hp.max_param_spread,
    )
    return w29.build_arm_configs(base, (BASE_MODEL, SALIENCE_MODEL))

def arm_param_counts(configs: dict[str, Any]) -> dict[str, int]:
    return {arm: w29.estimate_params(configs[ARM_SPECS[arm][0]]) for arm in ARM_ORDER}

# Domain data

def _filler(rng: random.Random, words: Sequence[str], length: int) -> str:
    if length <= 0: return ''

    parts: list[str] = []
    while len(' '.join(parts)) < length: parts.append(rng.choice(words))
    return ' '.join(parts)[:length]

def max_after(span: int, pairs: int) -> int:
    return max(0, min(pairs - 1, (span - 3) // 3))

def span_layout(rng: random.Random, dom: Domain, span: int, pairs: int, query: int | None = None, value: str | None = None, lead_max: int = 0):
    """Bind `pairs` domain keys; the queried value sits exactly `span` tokens before the query-key token.

    Returns `(prefix, keys, vals, queried_index)` where `prefix = lead + bindings + filler + '?'`; the distance from the queried
    value token to the final key token (the answer position) is exactly `span` (the lead only shifts absolute positions).
    """

    validation.require(pairs == len(dom.keys), 'pairs must equal the domain key count')
    validation.require(span >= 3, 'span must be >= 3')

    vals = [rng.choice(dom.values) for _ in range(pairs)]
    q = rng.randrange(pairs) if query is None else query % pairs
    if value is not None: vals[q] = value

    keys = list(dom.keys)
    if query is None: rng.shuffle(keys)
    else:  # evaluation: the queried key is exactly balanced against the answer (query index `i // 4`, answer `i % 4`); the other keys are shuffled
        rest = [k for i, k in enumerate(dom.keys) if i != q]
        rng.shuffle(rest)
        keys = rest[:q] + [dom.keys[q]] + rest[q:]

    after = rng.randint(0, max_after(span, pairs))
    others = [i for i in range(pairs) if i != q]
    rng.shuffle(others)
    order = others[:len(others) - after] + [q] + others[len(others) - after:]

    fill = span - 3 - 3 * after
    lead = _filler(rng, dom.filler, rng.randint(0, lead_max)) if lead_max > 0 else ''
    prefix = lead + ''.join(f'{keys[i]}{vals[i]}{dom.sep}' for i in order) + _filler(rng, dom.filler, fill) + '?'
    return prefix, keys, vals, q

def generate_span_episode(rng: random.Random, dom: Domain, span: int, pairs: int, query: int | None, value: str | None, lead_max: int) -> tuple[bytes, bytes, str]:
    prefix, keys, vals, q = span_layout(rng, dom, span, pairs, query, value, lead_max)
    prompt = f'{prefix}{keys[q]}'
    return (prompt + vals[q]).encode('ascii'), prompt.encode('ascii'), vals[q]

def generate_span_train(rng: random.Random, dom: Domain, span: int, pairs: int, queries: int, lead_max: int) -> tuple[bytes, tuple[int, ...]]:
    prefix, keys, vals, q = span_layout(rng, dom, span, pairs, None, None, lead_max)
    seq = prefix + keys[q]
    answers = [len(seq) - 1]
    seq += f'{vals[q]}{dom.sep}'

    rest = [i for i in range(pairs) if i != q]
    rng.shuffle(rest)
    for i in rest[:max(0, queries - 1)]:
        seq += f'?{keys[i]}'
        answers.append(len(seq) - 1)
        seq += f'{vals[i]}{dom.sep}'
    return seq.encode('ascii'), tuple(answers)

def generate_prose(rng: random.Random, dom: Domain, split: Literal['train', 'eval'], sentences: int) -> bytes:
    """Compact domain prose; train/eval sentence combinations are strictly disjoint (`(a + n + v + p) % 4 == 0` is eval)."""

    parts: list[str] = []
    for _ in range(sentences):
        while True:
            ia, inoun, iv, ip = rng.randrange(len(dom.adjs)), rng.randrange(len(dom.nouns)), rng.randrange(len(dom.verbs)), rng.randrange(len(dom.places))
            if (split == 'eval') == ((ia + inoun + iv + ip) % 4 == 0):
                parts.append(f'The {dom.adjs[ia]} {dom.nouns[inoun]} {dom.verbs[iv]} {dom.places[ip]}.')
                break
    return (' '.join(parts) + '\n').encode('ascii')

def build_domain_data(seed: int, d: int, hp: Hyperparams) -> dict[str, Any]:
    """Raw per-domain training stream and held-out evaluation probes (same data for every arm of a seed)."""

    validation.seed(seed)
    dom = DOMAINS[d]
    rng_train = random.Random(seed * 1000003 + 100 * d + 1)
    rng_prose = random.Random(seed * 1000003 + 100 * d + 2)
    rng_eval = random.Random(seed * 1000003 + 100 * d + 3)

    updates = hp.updates_first if d == 0 else hp.updates_later
    assoc: list[list[tuple[bytes, tuple[int, ...]]]] = []
    prose: list[list[bytes]] = []
    for step in range(updates):
        if hp.curriculum_frac > 0.0:
            progress = min(1.0, step / max(1.0, hp.curriculum_frac * updates))
            top = int(round(hp.train_span_min + progress * (hp.train_span_max - hp.train_span_min)))
        else: top = hp.train_span_max

        assoc.append([
            generate_span_train(rng_train, dom, rng_train.randint(hp.train_span_min, top), hp.assoc_pairs, hp.train_queries, hp.lead_max)
            for _ in range(hp.batch_mult)
        ])
        prose.append([generate_prose(rng_prose, dom, 'train', hp.prose_train_sentences) for _ in range(hp.batch_mult)])

    eval_assoc: dict[int, list[tuple[bytes, bytes, str]]] = {}
    for span in hp.eval_spans:
        rng_span = random.Random(seed * 1000003 + 1000 * (d + 1) + span)
        eval_assoc[span] = [
            generate_span_episode(rng_span, dom, span, hp.assoc_pairs, (i // 4) % hp.assoc_pairs, dom.values[i % 4], hp.lead_max)
            for i in range(hp.eval_per_span)
        ]
    eval_prose = [generate_prose(rng_eval, dom, 'eval', hp.eval_prose_sentences) for _ in range(hp.eval_prose_docs)]
    return {'assoc': assoc, 'prose': prose, 'eval_assoc': eval_assoc, 'eval_prose': eval_prose}

def build_seed_data(seed: int, hp: Hyperparams) -> list[dict[str, Any]]:
    return [build_domain_data(seed, d, hp) for d in range(N_DOMAINS)]

# Replay buffer with exact serialized-byte accounting (anchors are charged inside the same cap)

def anchor_bytes(n_inputs: int, n_positions: int, topk: int) -> int:
    """Exact cache bytes of one record's anchor: fp16 gate scale + one int8 gate logit per input token
    + per anchored position `topk` x (uint16 token id + int8 relative logit).
    The anchored positions themselves are a deterministic function of the record and are not stored."""

    return 2 + n_inputs + n_positions * topk * 3

def anchor_position_list(n_inputs: int, answers: Sequence[int], count: int) -> tuple[int, ...]:
    """Answer positions first, then evenly spaced context positions, `count` in total (fewer for very short records)."""

    chosen = [p for p in sorted(set(answers)) if 0 <= p < n_inputs][:count]
    extra = count - len(chosen)
    if extra > 0 and n_inputs > 0:
        taken = set(chosen)
        for k in range(extra):
            p = min(n_inputs - 1, int((k + 1) * n_inputs / (extra + 1)))
            while p in taken and p + 1 < n_inputs: p += 1
            if p not in taken: chosen.append(p), taken.add(p)
    return tuple(sorted(chosen))

@dataclass
class Anchor:
    gate_q: list[int]
    gate_scale: float
    out_ids: list[list[int]]
    out_q: list[list[int]]  # relative teacher logit quantized in tenths below the top-1 logit, 0..127

    def nbytes(self) -> int:
        return 2 + len(self.gate_q) + sum(len(ids) * 3 for ids in self.out_ids)

@dataclass
class Record:
    domain: int
    kind: str  # 'assoc' | 'prose'
    seq: bytes
    answers: tuple[int, ...]
    anchor: Anchor | None = None

    def nbytes(self) -> int:
        return RECORD_HEADER_BYTES + len(self.seq) + 2 * len(self.answers) + (self.anchor.nbytes() if self.anchor is not None else 0)

def planned_bytes(seq: bytes, answers: Sequence[int], hp: Hyperparams, with_anchor: bool) -> int:
    """Serialized size of a record before its anchor is computed (the anchor size is a pure function of the lengths)."""

    n_in = len(seq) - 1
    base = RECORD_HEADER_BYTES + len(seq) + 2 * len(answers)
    if not with_anchor: return base
    return base + anchor_bytes(n_in, len(anchor_position_list(n_in, answers, hp.anchor_positions)), hp.anchor_topk)

class ReplayBuffer:
    def __init__(self, cap: int = BYTE_CAP) -> None:
        validation.positive(cap, 'replay cap')
        self.cap = int(cap)
        self.by_domain: dict[int, list[Record]] = {}

    @property
    def records(self) -> list[Record]:
        return [r for recs in self.by_domain.values() for r in recs]

    def bytes_used(self, domain: int | None = None) -> int:
        recs = self.records if domain is None else self.by_domain.get(domain, [])
        return sum(r.nbytes() for r in recs)

    def add(self, record: Record) -> None:
        cost = record.nbytes()
        validation.require(self.bytes_used() + cost <= self.cap, f'replay budget exceeded: {self.bytes_used()} + {cost} > {self.cap} bytes')
        self.by_domain.setdefault(record.domain, []).append(record)

    def trim_to_share(self, n_domains: int) -> None:
        """Uniform split: every stored domain keeps a prefix of its records within `cap // n_domains` bytes."""

        share = self.cap // n_domains
        for domain, recs in self.by_domain.items():
            kept: list[Record] = []
            used = 0
            for r in recs:
                if used + r.nbytes() > share: break
                kept.append(r)
                used += r.nbytes()
            self.by_domain[domain] = kept

    def sample(self, rng: random.Random, n: int) -> list[Record]:
        recs = self.records
        if not recs: return []
        return [recs[rng.randrange(len(recs))] for _ in range(n)]

    def stats(self) -> dict[str, Any]:
        recs = self.records
        return {
            'bytes_used': self.bytes_used(),
            'bytes_cap': self.cap,
            'records': len(recs),
            'unique_records': len({(r.domain, r.seq) for r in recs}),
            'answer_facts': sum(len(r.answers) for r in recs if r.kind == 'assoc'),
            'anchor_bytes': sum(r.anchor.nbytes() for r in recs if r.anchor is not None),
            'records_per_domain': {str(d): len(v) for d, v in sorted(self.by_domain.items())},
        }

def candidate_records(domain: int, data: dict[str, Any], rng: random.Random, hp: Hyperparams) -> list[Record]:
    """Deterministic shuffled candidate order for one domain: `replay_prose_every - 1` association episodes per prose document."""

    assoc = [(seq, ans) for batch in data['assoc'] for seq, ans in batch]
    prose = [doc for batch in data['prose'] for doc in batch]
    rng.shuffle(assoc)
    rng.shuffle(prose)

    out: list[Record] = []
    ia = ip = 0
    n = max(len(assoc) + len(prose), 1)
    for k in range(n):
        if hp.replay_prose_every > 0 and k % hp.replay_prose_every == hp.replay_prose_every - 1:
            if ip < len(prose): out.append(Record(domain, 'prose', prose[ip], ()))
            ip += 1
        elif ia < len(assoc):
            out.append(Record(domain, 'assoc', assoc[ia][0], assoc[ia][1]))
            ia += 1
    return out

def fill_domain_share(buffer: ReplayBuffer, domain: int, candidates: Sequence[Record], n_domains: int, hp: Hyperparams, with_anchor: bool) -> list[Record]:
    """Pick the longest candidate prefix whose planned (anchor-inclusive) bytes fit this domain's uniform share."""

    share = buffer.cap // n_domains
    chosen: list[Record] = []
    used = 0
    for rec in candidates:
        cost = planned_bytes(rec.seq, rec.answers, hp, with_anchor)
        if used + cost > share: break
        chosen.append(rec)
        used += cost
    return chosen

# Anchors (teacher = the model at the end of the stage that produced the record)

def _fp16(x: float) -> float: return struct.unpack('<e', struct.pack('<e', float(x)))[0]

def block_gate(block: SalienceKVSWABlock, hidden: mx.array) -> mx.array:
    """Write-gate (salience) logits `(B, T)` of a `SalienceKVSWABlock` for its input `hidden (B, T, dim)`."""

    bsz = int(hidden.shape[0])
    normed = block.norm(hidden)
    normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
    return block.salience(normed, normed_prev)

def salience_block(model: Model) -> SalienceKVSWABlock | None:
    for block in reversed(model.blocks):
        if isinstance(block, SalienceKVSWABlock): return block
    return None

def attach_anchors(model: Model, records: Sequence[Record], hp: Hyperparams, chunk: int = 16) -> None:
    """Compute and attach teacher gate + top-k output anchors (requires a `salience_kv` block)."""

    validation.require(salience_block(model) is not None, 'anchors require a salience_kv block')
    for start in range(0, len(records), chunk):
        part = records[start:start + chunk]
        max_len = max(len(r.seq) - 1 for r in part)
        rows = [list(r.seq[:-1]) + [0] * (max_len - (len(r.seq) - 1)) for r in part]
        capture: list[tuple[SalienceKVSWABlock, mx.array]] = []
        logits = w29.forward_logits(model, mx.array(rows, dtype = mx.int32), capture)
        gate = block_gate(capture[-1][0], capture[-1][1])
        mx.eval(logits, gate)
        gate_list = gate.tolist()

        for b, rec in enumerate(part):
            n_in = len(rec.seq) - 1
            g = gate_list[b][:n_in]
            scale = _fp16(max(max(abs(v) for v in g), 1e-6) / 127.0)
            gate_q = [max(-127, min(127, int(round(v / scale)))) for v in g]

            positions = anchor_position_list(n_in, rec.answers, hp.anchor_positions)
            sel = logits[b, mx.array(positions, dtype = mx.int32)]  # (A, V)
            order = mx.argsort(-sel, axis = -1)[:, :hp.anchor_topk]
            top = mx.take_along_axis(sel, order, axis = -1)
            mx.eval(order, top)
            ids, vals = order.tolist(), top.tolist()
            out_q = [[min(127, int(round((row[0] - v) * 10.0))) for v in row] for row in vals]
            rec.anchor = Anchor(gate_q, scale, ids, out_q)

# Training

def zero_frozen_grads(grads: dict[str, Any], frozen: Sequence[str] = SCORER_MODULES) -> dict[str, Any]:
    """Zero the gradient of every parameter under a frozen scorer module (defensive; frozen modules also leave `trainable_parameters`)."""

    from mlx import utils

    def mask(path: str, g: mx.array) -> mx.array:
        return mx.zeros_like(g) if any(f'.{name}.' in f'.{path}.' for name in frozen) else g

    flat = utils.tree_flatten(grads)
    return utils.tree_unflatten([(k, mask(k, v)) for k, v in flat])

def freeze_scorer(model: Model) -> None:
    block = salience_block(model)
    validation.require(block is not None, 'freeze requires a salience_kv block')
    for name in SCORER_MODULES: getattr(block, name).freeze()

def scorer_vector(model: Model) -> list[float] | None:
    block = salience_block(model)
    if block is None or block.mode != MODE_SALIENCE: return None
    flat = mx.concatenate([block.sal_cur.weight.reshape(-1), block.sal_cur.bias.reshape(-1), block.sal_prev.weight.reshape(-1)])
    mx.eval(flat)
    return [float(v) for v in flat.tolist()]

def weighted(rec: Record, hp: Hyperparams) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    return _weighted_example(rec.seq, rec.answers, hp.context_loss_weight)

def anchor_arrays(anchored: Sequence[tuple[int, Record]], seq_len: int, bsz: int, hp: Hyperparams) -> dict[str, mx.array] | None:
    if not anchored: return None

    target = [[0.0] * seq_len for _ in range(bsz)]
    mask = [[0.0] * seq_len for _ in range(bsz)]
    out_b: list[int] = []
    out_t: list[int] = []
    out_ids: list[list[int]] = []
    out_teacher: list[list[float]] = []
    for row, rec in anchored:
        a = rec.anchor
        assert a is not None
        for t, q in enumerate(a.gate_q):
            target[row][t] = q * a.gate_scale
            mask[row][t] = 1.0
        positions = anchor_position_list(len(rec.seq) - 1, rec.answers, hp.anchor_positions)
        for pos, ids, qs in zip(positions, a.out_ids, a.out_q):
            out_b.append(row)
            out_t.append(pos)
            out_ids.append(ids)
            out_teacher.append([-q / 10.0 for q in qs])
    return {
        'gate_target': mx.array(target, dtype = mx.float32), 'gate_mask': mx.array(mask, dtype = mx.float32),
        'out_b': mx.array(out_b, dtype = mx.int32), 'out_t': mx.array(out_t, dtype = mx.int32),
        'out_ids': mx.array(out_ids, dtype = mx.int32), 'out_teacher': mx.array(out_teacher, dtype = mx.float32),
    }

def train_step(
    model: Model,
    examples: Sequence[Any],
    anchored: Sequence[tuple[int, Record]],
    hp: Hyperparams,
    *,
    use_anchor: bool,
    frozen: bool,
) -> tuple[float, int]:
    """One vectorized BPTT update: weighted CE over current + replay examples (+ gate/KL anchors on anchored replay rows)."""

    in_ids, tgt_ids, weights, token_count = _pad_batch(examples)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    arrays = anchor_arrays(anchored, seq_len, bsz, hp) if use_anchor else None
    params = model.trainable_parameters()

    def loss_fn(current_params):
        model.update(current_params)
        capture: list[tuple[SalienceKVSWABlock, mx.array]] = []
        logits = w29.forward_logits(model, in_ids, capture)
        nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, tgt_ids]
        loss = mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)
        if arrays is None: return loss

        gate = block_gate(capture[-1][0], capture[-1][1])
        gate_loss = mx.sum(((gate - arrays['gate_target']) ** 2) * arrays['gate_mask']) / mx.maximum(mx.sum(arrays['gate_mask']), 1.0)

        picked = logits[arrays['out_b'], arrays['out_t']]  # (P, V)
        gathered = mx.take_along_axis(picked, arrays['out_ids'], axis = -1)
        log_student = gathered - mx.logsumexp(gathered, axis = -1, keepdims = True)
        teacher = mx.softmax(arrays['out_teacher'], axis = -1)
        kl = mx.mean(mx.sum(teacher * (mx.log(teacher + 1e-9) - log_student), axis = -1))
        return loss + hp.lambda_gate * gate_loss + hp.lambda_kl * kl

    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    if frozen: grads = zero_frozen_grads(grads)

    model.optimizer.apply(model, _clip_grads(grads, hp.grad_clip))
    mx.eval(loss)
    return float(loss.item()), token_count

def stage_optimizer(model: Model, updates: int, lr: float) -> Optimizer:
    lower = max(1, int(updates * 0.70))
    return Optimizer({**model.config, 'lr': (lower, max(lower + 1, updates), lr)}, model.aux)

# Evaluation

def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float('nan')

def evaluate_probes(model: Model, probes: Sequence[tuple[bytes, bytes, str]], span: int, dom: Domain) -> dict[str, float]:
    """4-choice recall among the domain's own value symbols (argmax restricted to them), plus the memory-bank hit rate."""

    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    capture: list[tuple[SalienceKVSWABlock, mx.array]] = []
    logits = w29.forward_logits(model, mx.array(rows, dtype = mx.int32), capture)
    last = mx.array([len(prompt) - 1 for _, prompt, _ in probes], dtype = mx.int32)
    at_answer = logits[mx.arange(len(probes), dtype = mx.int32), last]  # (N, V)
    choice = mx.argmax(at_answer[:, mx.array([ord(c) for c in dom.values], dtype = mx.int32)], axis = -1)
    mx.eval(choice)
    hits = [dom.values[int(c)] == answer for c, (_, _, answer) in zip(choice.tolist(), probes)]
    result = {'choice_acc': sum(hits) / len(probes)}
    if capture:
        result['bank_hit'] = float(mx.mean(w29.bank_hits(capture[-1][0], capture[-1][1], last, last - span).astype(mx.float32)).item())
    return result

def evaluate_domain(model: Model, data: dict[str, Any], hp: Hyperparams, dom: Domain) -> dict[str, Any]:
    recall: dict[str, float] = {}
    hit: dict[str, float] = {}
    for span in hp.eval_spans:
        result = evaluate_probes(model, data['eval_assoc'][span], span, dom)
        recall[str(span)] = result['choice_acc']
        if 'bank_hit' in result: hit[str(span)] = result['bank_hit']

    t0 = time.perf_counter()
    bpb = float(benchmark.bpb_score(model, data['eval_prose'])['full']['bpb'])
    return {'recall': recall, 'bank_hit': hit, 'bpb': bpb, 'bpb_sec': max(time.perf_counter() - t0, 1e-9), 'bpb_bytes': sum(len(doc) for doc in data['eval_prose'])}

def gate_probe_prompts(data: dict[str, Any], hp: Hyperparams) -> list[bytes]:
    return [prompt for _, prompt, _ in data['eval_assoc'][hp.gate_probe_span][:hp.gate_probe_n]]

def gate_scores(model: Model, prompts: Sequence[bytes]) -> list[float] | None:
    """Write-gate logits of every token of the fixed D1 probe prompts (deterministic order), or `None` without a salience block."""

    if salience_block(model) is None: return None

    max_len = max(len(p) for p in prompts)
    rows = [list(p) + [0] * (max_len - len(p)) for p in prompts]
    capture: list[tuple[SalienceKVSWABlock, mx.array]] = []
    w29.forward_logits(model, mx.array(rows, dtype = mx.int32), capture)
    gate = block_gate(capture[-1][0], capture[-1][1])
    mx.eval(gate)
    g = gate.tolist()
    return [v for p, row in zip(prompts, g) for v in row[:len(p)]]

def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key = lambda i: values[i])
    ranks = [0.0] * len(values)
    for r, i in enumerate(order): ranks[i] = float(r)
    return ranks

def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    ma, mb = _mean(a), _mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 0.0 else float('nan')

def gate_drift(ref_vec: Sequence[float], cur_vec: Sequence[float], ref_scores: Sequence[float], cur_scores: Sequence[float]) -> dict[str, float]:
    """Scorer weight cosine / relative L2 drift and probe-gate rank correlation / quantile (1-Wasserstein) shift versus the D1 snapshot."""

    cos = pearson_free_cosine(ref_vec, cur_vec)
    ref_norm = math.sqrt(sum(v * v for v in ref_vec))
    diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref_vec, cur_vec)))
    spearman = pearson(_ranks(ref_scores), _ranks(cur_scores))

    sa, sb = sorted(ref_scores), sorted(cur_scores)
    n = len(sa)
    qs = [min(n - 1, int(p * (n - 1) / 99.0)) for p in range(100)]
    spread = math.sqrt(sum((v - _mean(sa)) ** 2 for v in sa) / n) or 1.0
    w1 = _mean([abs(sa[i] - sb[i]) for i in qs]) / spread
    return {
        'weight_cosine': cos,
        'weight_rel_l2': diff / ref_norm if ref_norm > 0.0 else float('nan'),
        'gate_rank_corr': spearman,
        'gate_rank_drift': 1.0 - spearman if spearman == spearman else float('nan'),
        'gate_w1_shift': w1,
        'gate_mean_shift': _mean(sb) - _mean(sa),
    }

def pearson_free_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return num / den if den > 0.0 else float('nan')

# Single arm + seed

def run_arm_seed(arm: str, config: Any, seed: int, data: list[dict[str, Any]], hp: Hyperparams) -> dict[str, Any]:
    model_arm, policy = ARM_SPECS[arm]
    is_salience = model_arm == SALIENCE_MODEL
    use_replay = policy in REPLAY_POLICIES
    use_anchor = policy == POLICY_ANCHOR
    model = build_stack_model(config, model_seed = seed)
    param_count = model.count()

    buffer = ReplayBuffer(hp.replay_cap)
    rng_replay = random.Random(seed * 1000003 + 7)
    rng_buffer = random.Random(seed * 1000003 + 8)

    tokens = 0
    train_sec = 0.0
    losses: list[float] = []
    stages: list[dict[str, Any]] = []
    gate_ref: tuple[list[float], list[float]] | None = None
    probes = gate_probe_prompts(data[0], hp)
    peak_bytes = 0

    for d in range(N_DOMAINS):
        updates = hp.updates_first if d == 0 else hp.updates_later
        if policy == POLICY_FROZEN and d == 1: freeze_scorer(model)
        model.optimizer = stage_optimizer(model, updates, hp.lr if d == 0 else hp.lr_later)
        trainable_after_freeze = model.count()

        t0 = time.perf_counter()
        for u in range(updates):
            current = [_weighted_example(seq, ans, hp.context_loss_weight) for seq, ans in data[d]['assoc'][u]]
            current += [_weighted_example(doc, (), 1.0) for doc in data[d]['prose'][u]]

            replayed = buffer.sample(rng_replay, hp.replay_batch) if use_replay else []
            examples = current + [weighted(r, hp) for r in replayed]
            anchored = [(len(current) + i, r) for i, r in enumerate(replayed) if r.anchor is not None]
            loss, n_tok = train_step(model, examples, anchored, hp, use_anchor = use_anchor, frozen = policy == POLICY_FROZEN and d >= 1)
            losses.append(loss)
            tokens += n_tok
        train_sec += time.perf_counter() - t0

        domains_eval = [evaluate_domain(model, data[k], hp, DOMAINS[k]) for k in range(N_DOMAINS)]

        vec = scorer_vector(model)
        scores = gate_scores(model, probes)
        drift: dict[str, float] | None = None
        if vec is not None and scores is not None:
            if d == 0: gate_ref = (vec, scores)
            elif gate_ref is not None: drift = gate_drift(gate_ref[0], vec, gate_ref[1], scores)

        if use_replay and d < N_DOMAINS - 1:
            n_seen = d + 1
            buffer.trim_to_share(n_seen)
            candidates = candidate_records(d, data[d], rng_buffer, hp)
            chosen = fill_domain_share(buffer, d, candidates, n_seen, hp, use_anchor)
            if use_anchor: attach_anchors(model, chosen, hp)
            for rec in chosen: buffer.add(rec)
            peak_bytes = max(peak_bytes, buffer.bytes_used())

        stages.append({
            'stage': d + 1, 'trainable_params': trainable_after_freeze, 'domains': domains_eval, 'gate_drift': drift,
            'replay': buffer.stats() if use_replay else None,
        })
        print(
            f"[seed={seed} arm={arm:62s} stage=D{d + 1}] "
            + ' | '.join(f"D{k + 1} r16={domains_eval[k]['recall']['16'] * 100:3.0f} bey={_mean([domains_eval[k]['recall'][str(s)] for s in hp.eval_spans if s > hp.swa_window]) * 100:3.0f} bpb={domains_eval[k]['bpb']:.2f}" for k in range(d + 1))
            + f" bytes={buffer.bytes_used()}",
            flush = True,
        )

    metrics = final_metrics(stages, hp, tokens, train_sec, losses, peak_bytes)
    return {
        'arm': arm, 'seed': seed, 'model_arm': model_arm, 'policy': policy, 'dim': config['dim'], 'block_stack': list(config['block_stack']),
        'param_count': param_count, 'is_salience': is_salience, 'train_tokens_total': tokens, 'metrics': metrics, 'stages': stages,
    }

def beyond_of(rec: dict[str, Any], spans: Sequence[int], window: int) -> float:
    return _mean([rec['recall'][str(s)] for s in spans if s > window])

def final_metrics(stages: list[dict[str, Any]], hp: Hyperparams, tokens: int, train_sec: float, losses: list[float], peak_bytes: int) -> dict[str, float]:
    spans = [s for s in hp.eval_spans if s > hp.swa_window]
    final = stages[-1]['domains']
    prior, cur = final[:N_DOMAINS - 1], final[N_DOMAINS - 1]
    nan = float('nan')

    m: dict[str, float] = {}
    for s in spans: m[f'prior_r{s}'] = _mean([p['recall'][str(s)] for p in prior])
    m['prior_r16'] = _mean([p['recall']['16'] for p in prior])
    m['prior_beyond'] = _mean([_mean([p['recall'][str(s)] for s in spans]) for p in prior])
    m['d1_r16'] = final[0]['recall']['16']
    m['d1_beyond'] = beyond_of(final[0], hp.eval_spans, hp.swa_window)
    for s in spans: m[f'd1_r{s}'] = final[0]['recall'][str(s)]
    m['cur_r16'] = cur['recall']['16']
    m['cur_beyond'] = beyond_of(cur, hp.eval_spans, hp.swa_window)
    for s in spans: m[f'cur_r{s}'] = cur['recall'][str(s)]

    # forgetting: beyond-window recall right after learning domain k minus after D4, over D1-D3 (positive = forgot)
    f_beyond = [beyond_of(stages[k]['domains'][k], hp.eval_spans, hp.swa_window) - beyond_of(final[k], hp.eval_spans, hp.swa_window) for k in range(N_DOMAINS - 1)]
    f_r16 = [stages[k]['domains'][k]['recall']['16'] - final[k]['recall']['16'] for k in range(N_DOMAINS - 1)]
    m['forgetting_beyond'] = _mean(f_beyond)
    m['forgetting_r16'] = _mean(f_r16)
    m['d1_forgetting_beyond'] = f_beyond[0]
    m['prior_bpb'] = _mean([p['bpb'] for p in prior])
    m['d1_bpb'] = final[0]['bpb']
    m['cur_bpb'] = cur['bpb']

    hits = [p['bank_hit'] for p in prior]
    m['prior_bank_hit_beyond'] = _mean([h[str(s)] for h in hits for s in spans if str(s) in h]) if hits and hits[0] else nan
    m['cur_bank_hit_beyond'] = _mean([cur['bank_hit'][str(s)] for s in spans if str(s) in cur['bank_hit']]) if cur['bank_hit'] else nan

    drift = stages[-1].get('gate_drift')
    for key in ('weight_cosine', 'weight_rel_l2', 'gate_rank_corr', 'gate_rank_drift', 'gate_w1_shift', 'gate_mean_shift'):
        m[f'gate_{key}' if not key.startswith('gate_') else key] = drift[key] if drift else nan

    replay = stages[-2]['replay'] if len(stages) >= 2 else None  # buffer that trained D4 = the one built after D3
    m['replay_bytes_used'] = float(replay['bytes_used']) if replay else 0.0
    m['replay_records'] = float(replay['records']) if replay else 0.0
    m['replay_unique_records'] = float(replay['unique_records']) if replay else 0.0
    m['replay_answer_facts'] = float(replay['answer_facts']) if replay else 0.0
    m['replay_anchor_bytes'] = float(replay['anchor_bytes']) if replay else 0.0
    m['replay_bytes_peak'] = float(peak_bytes)

    bpb_bytes = sum(d['bpb_bytes'] for st in stages for d in st['domains'])
    bpb_sec = sum(d['bpb_sec'] for st in stages for d in st['domains'])
    m['train_tokens_per_sec'] = tokens / max(train_sec, 1e-9)
    m['eval_tokens_per_sec'] = bpb_bytes / max(bpb_sec, 1e-9)
    m['train_sec'] = train_sec
    m['final_loss'] = float(sum(losses[-10:]) / max(1, len(losses[-10:])))
    return m

def _run_seed_worker(args: tuple[int, dict[str, Any], Hyperparams, tuple[str, ...]]) -> list[dict[str, Any]]:
    seed, configs, hp, arms = args
    data = build_seed_data(seed, hp)
    return [run_arm_seed(arm, configs[ARM_SPECS[arm][0]], seed, data, hp) for arm in arms]

# Statistics + preregistered criterion

def _finite(values: Sequence[float]) -> bool: return all(v == v and abs(v) != float('inf') for v in values)

def summarize(runs: list[dict[str, Any]], seeds: Sequence[int], arms: Sequence[str]) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    for row in runs: by_arm[row['arm']][row['seed']] = row

    names = list(runs[0]['metrics'])
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'dim': ordered[0]['dim'], 'block_stack': ordered[0]['block_stack'], 'param_count': ordered[0]['param_count'],
            'train_tokens_total': _mean([r['train_tokens_total'] for r in ordered]), 'metrics': {},
        }
        for name in names:
            vals = [row['metrics'][name] for row in ordered]
            if not _finite(vals):
                stats['metrics'][name] = {'mean': float('nan'), 'sd': float('nan'), 'values': vals}
                continue
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    paired: dict[str, list[dict[str, Any]]] = {}
    vs_chance: dict[str, list[dict[str, Any]]] = {}
    forget_vs_zero: list[dict[str, Any]] = []
    if len(seeds) >= 2:
        for metric in (m for m in HOLM_METRICS if m in names):
            family = []
            for a, b in COMPARISONS:
                if a not in by_arm or b not in by_arm: continue
                va, vb = [by_arm[a][s]['metrics'][metric] for s in seeds], [by_arm[b][s]['metrics'][metric] for s in seeds]
                if not (_finite(va) and _finite(vb)): continue
                summary = paired_t_summary(va, vb)
                summary.update({'comparison': f'{a} - {b}', 'arm_a': a, 'arm_b': b, 'metric': metric})
                family.append(summary)
            paired[metric] = holm_bonferroni(family)

        for metric in CHANCE_METRICS:
            family = []
            for arm in arms:
                summary = paired_t_summary([by_arm[arm][s]['metrics'][metric] for s in seeds], [CHANCE] * len(seeds))
                summary.update({'comparison': f'{arm} - chance', 'arm_a': arm, 'arm_b': 'chance', 'metric': metric})
                family.append(summary)
            vs_chance[metric] = holm_bonferroni(family)

        for arm in arms:  # does each arm forget at all? forgetting_beyond vs 0 (Holm over arms)
            summary = paired_t_summary([by_arm[arm][s]['metrics']['forgetting_beyond'] for s in seeds], [0.0] * len(seeds))
            summary.update({'comparison': f'{arm} - 0', 'arm_a': arm, 'arm_b': 'zero', 'metric': 'forgetting_beyond'})
            forget_vs_zero.append(summary)
        forget_vs_zero = holm_bonferroni(forget_vs_zero)

    counts = {arm: arm_summaries[arm]['param_count'] for arm in arms}
    summary_out = {
        'seeds': list(seeds), 'param_counts': counts,
        'param_spread': (max(counts.values()) - min(counts.values())) / float(min(counts.values())),
        'arms': arm_summaries, 'paired_holm': paired, 'vs_chance_holm': vs_chance, 'forgetting_vs_zero_holm': forget_vs_zero,
    }
    summary_out['criterion'] = evaluate_criterion({'arms': arm_summaries, 'paired_holm': paired, 'forgetting_vs_zero_holm': forget_vs_zero})
    return summary_out

def evaluate_criterion(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Preregistered verdicts (all six arms required).

    `forgetting_confirmed`: zero-replay SalienceKV loses >= 10 pp of D1-D3 beyond-window recall between the end of each domain and
    D4, and the 95% paired CI of that loss excludes 0 (`ci95_low > 0`).

    A protector `P in {salience_gate_kl_anchor, frozen_gate_replay}` is `protects` iff ALL hold versus `salience_kv :: uniform_ce_replay_25kb`:
    1. prior-domain (D1-D3) beyond-window recall is higher with Holm-adjusted `p < 0.05` and a positive mean difference;
    2. its prior-domain beyond-window recall exceeds 60%;
    3. plasticity not blocked: D4 beyond-window recall >= uniform replay's - 10 pp and D4 in-window @16 >= 90%;
    4. prior-domain prose BPB <= uniform replay's + 0.10;
    5. serialized replay (records + anchors) <= 25,000 B.
    """

    arms, holm = summary['arms'], summary['paired_holm']
    if any(a not in arms for a in ARM_ORDER) or 'prior_beyond' not in holm: return None

    def contrast(metric: str, a: str, b: str) -> dict[str, Any] | None:
        return next((row for row in holm.get(metric, []) if row['arm_a'] == a and row['arm_b'] == b), None)

    def mean(arm: str, metric: str) -> float: return arms[arm]['metrics'][metric]['mean']

    forget = next(row for row in summary['forgetting_vs_zero_holm'] if row['arm_a'] == SAL_ZERO)
    forgetting = {
        'forgetting_beyond_mean': mean(SAL_ZERO, 'forgetting_beyond'), 'ci95_low': forget['ci95_low'], 'ci95_high': forget['ci95_high'],
        'p_holm': forget['p_holm'], 'confirmed': mean(SAL_ZERO, 'forgetting_beyond') >= CRITERION_FORGET_MIN and forget['ci95_low'] > 0.0,
    }

    verdicts: dict[str, Any] = {}
    for arm in (SAL_ANCHOR, SAL_FROZEN):
        vs_uniform = contrast('prior_beyond', arm, SAL_UNIFORM)
        checks = {
            'prior_beyond_beats_uniform_holm': vs_uniform is not None and vs_uniform['mean_diff'] > 0.0 and vs_uniform['p_holm'] < CRITERION_ALPHA,
            'prior_beyond_above_60': mean(arm, 'prior_beyond') > CRITERION_PRIOR_MIN,
            'plasticity_beyond_not_blocked': mean(arm, 'cur_beyond') >= mean(SAL_UNIFORM, 'cur_beyond') - CRITERION_PLASTICITY_MARGIN,
            'plasticity_in_window_at_least_90': mean(arm, 'cur_r16') >= CRITERION_CUR_R16_MIN,
            'prior_bpb_not_collapsed': mean(arm, 'prior_bpb') <= mean(SAL_UNIFORM, 'prior_bpb') + CRITERION_BPB_MARGIN,
            'bytes_within_cap': arms[arm]['metrics']['replay_bytes_peak']['mean'] <= BYTE_CAP and max(arms[arm]['metrics']['replay_bytes_peak']['values']) <= BYTE_CAP,
        }
        verdicts[arm] = {
            'checks': checks, 'passes': all(checks.values()), 'prior_beyond_mean': mean(arm, 'prior_beyond'), 'cur_beyond_mean': mean(arm, 'cur_beyond'),
            'diff_vs_uniform': vs_uniform['mean_diff'] if vs_uniform else float('nan'), 'p_holm_vs_uniform': vs_uniform['p_holm'] if vs_uniform else float('nan'),
        }
    return {'forgetting': forgetting, 'arms': verdicts, 'protects': any(v['passes'] for v in verdicts.values())}

# Driver

def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: Hyperparams = Hyperparams(),
    workers: int = 1,
    arms: Sequence[str] = ARM_ORDER,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked = verify_seed_split(seeds, mode)
    arms = tuple(arms)
    validation.require(all(a in ARM_SPECS for a in arms), f'unknown arm in {arms}')
    validation.positive(workers, 'workers')
    validation.require(hp.replay_cap <= BYTE_CAP, f'replay cap {hp.replay_cap} exceeds the {BYTE_CAP} B budget')
    if mode == 'held_out': validation.require(arms == ARM_ORDER, 'held-out mode requires all arms')

    dest = Path(output_path)
    configs = build_configs(hp)  # parity gate before the lock

    if mode == 'held_out':
        validation.require(not dest.exists(), f'single-attempt held-out guard: output artifact already exists at {dest}')
        acquire_heldout_lock(lock_path if lock_path is not None else dest.with_suffix('.lock'))
    dest.parent.mkdir(parents = True, exist_ok = True)

    t_start = time.perf_counter()
    jobs = [(seed, configs, hp, arms) for seed in checked]
    runs: list[dict[str, Any]] = []
    if workers == 1 or len(jobs) == 1:
        for job in jobs: runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for rows in pool.map(_run_seed_worker, jobs): runs.extend(rows)

    payload = {
        'wave': 30,
        'issue': 'I#48xD#52xCL',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'domains': [{'name': d.name, 'keys': list(d.keys), 'sep': d.sep} for d in DOMAINS],
        'configs': {m: {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()} for m, cfg in configs.items()},
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summarize(runs, checked, arms),
        'runs': runs,
    }
    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload

def format_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    head = f"{'arm':96s} {'params':>7s} {'pr16':>6s} {'prBey':>6s} {'d1Bey':>6s} {'cur16':>6s} {'curBey':>6s} {'forget':>6s} {'prBPB':>6s} {'bytes':>6s}"
    lines = [f"mode={payload['mode']} seeds={payload['seeds']} spread={payload['summary']['param_spread'] * 100:.2f}% wall={payload['wall_sec']:.1f}s", head]
    for arm, info in arms.items():
        m = info['metrics']
        lines.append(
            f"{arm:96s} {info['param_count']:7d} {m['prior_r16']['mean'] * 100:5.1f}% {m['prior_beyond']['mean'] * 100:5.1f}% {m['d1_beyond']['mean'] * 100:5.1f}% "
            f"{m['cur_r16']['mean'] * 100:5.1f}% {m['cur_beyond']['mean'] * 100:5.1f}% {m['forgetting_beyond']['mean'] * 100:5.1f}% {m['prior_bpb']['mean']:6.3f} {m['replay_bytes_peak']['mean']:6.0f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    d = Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 30 I#48 x D#52 SalienceKV continual-learning consolidation benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--arms', nargs = '+', default = list(ARM_ORDER))
    parser.add_argument('--workers', type = int, default = 1)
    for name in ('lr', 'lr_later', 'lambda_gate', 'lambda_kl', 'context_loss_weight'):
        parser.add_argument(f'--{name.replace("_", "-")}', type = float, default = getattr(d, name))
    for name in ('updates_first', 'updates_later', 'replay_batch', 'anchor_positions', 'anchor_topk', 'eval_per_span', 'base_dim'):
        parser.add_argument(f'--{name.replace("_", "-")}', type = int, default = getattr(d, name))
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS)
    if args.mode == 'held_out':
        hp = d  # frozen defaults only
    else:
        hp = replace(d, **{k: getattr(args, k) for k in (
            'lr', 'lr_later', 'lambda_gate', 'lambda_kl', 'context_loss_weight', 'updates_first', 'updates_later',
            'replay_batch', 'anchor_positions', 'anchor_topk', 'eval_per_span', 'base_dim',
        )})

    payload = run_benchmark(mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers, arms = tuple(args.arms))
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
