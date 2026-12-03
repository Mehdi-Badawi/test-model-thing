"""Wave 39 D#41 BPE long-horizon tying arms.

Four BPE `tmt0` stacks share depth, width, data, and merges. Untied weights
keep a separate output matrix. Full tying drops that matrix so the block stack
holds the majority of parameters. The decoupled arm scales the tied backward
pass and adds a low-rank output residual. Partial tying keeps an untied prefix.
"""

from __future__ import annotations

import collections
import functools
import random
from typing import Any, Sequence

import tmt.util.validation as validation

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (
    7841001, 7841012, 7841023, 7841034, 7841045, 7841056, 7841067, 7841078,
)

ARMS: tuple[str, ...] = (
    'untied',
    'tied_full',
    'tied_decoupled_lowrank_scale',
    'partial_vocab_tied',
)

# Frozen after the dev-seed timing probe. Five checkpoints, last one is the
# training budget. Width 48 and depth 8 flip the majority from the untied
# embedding side to the tied block stack at vocab 305 (48 merges).
DIM: int = 48
LAYERS: int = 8
SPREAD: int = 16
BPE_MERGES: int = 48
BPE_MAX_PIECE: int = 8
SEQ_LEN: int = 16
BATCH: int = 8
CHECKPOINTS: tuple[int, ...] = (20, 80, 320, 1280, 4000)
LR: float = 3.0e-3
GRAD_CLIP: float = 1.0
DECOUPLE_ALPHA: float = 0.25
DECOUPLE_RANK: int = 4
DECOUPLE_INIT: float = 0.05
PARTIAL_PREFIX: int = 128
EVAL_DOCS: int = 12
ROLLOUT_NEW: int = 24
BPE_CORPUS_SEED: int = 2026041
BPE_CORPUS_DOCS: int = 240

SUBJECTS: tuple[str, ...] = ('Ada', 'Ben', 'Cy', 'Dee')
VERBS: tuple[str, ...] = ('saw', 'held', 'moved', 'kept')
OBJECTS: tuple[str, ...] = ('box', 'lamp', 'key', 'map')
PLACES: tuple[str, ...] = ('lab', 'hall', 'dock', 'yard')

PROMPTS: tuple[bytes, ...] = (
    b'Ada saw the ',
    b'Ben (held the ',
    b'Cy moved the ',
    b'Dee (kept the ',
)


def verify_seed_cohorts() -> None:
    validation.require(len(HELDOUT_SEEDS) == 8, 'held-out cohort must have 8 seeds')
    validation.require(len(DEV_SEEDS) == 3, 'dev cohort must have 3 seeds')
    validation.require(len(set(HELDOUT_SEEDS)) == 8, 'held-out seeds must be unique')
    validation.require(set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS), 'dev and held-out seeds overlap')


def sentence(rng: random.Random, nonce: int) -> bytes:
    subject = SUBJECTS[rng.randrange(len(SUBJECTS))]
    verb = VERBS[rng.randrange(len(VERBS))]
    obj = OBJECTS[rng.randrange(len(OBJECTS))]
    place = PLACES[rng.randrange(len(PLACES))]
    if rng.randrange(2) == 0:
        text = f'{subject} ({verb} the {obj}) in the {place}. {nonce:06d}\n'
    else:
        text = f'{subject} {verb} the {obj} in the {place}. {nonce:06d}\n'
    return text.encode('ascii')


def eval_documents(seed: int, count: int = EVAL_DOCS) -> tuple[bytes, ...]:
    validation.instance(seed, int, 'eval seed')
    validation.require(not isinstance(seed, bool), 'eval seed cannot be boolean')
    rng = random.Random(seed + 1_000_003)
    docs = [sentence(rng, 2_000_000 + index) for index in range(count)]
    return tuple(docs)


def iter_train_sentences(seed: int):
    rng = random.Random(seed + 17)
    nonce = 0
    while True:
        yield sentence(rng, nonce)
        nonce += 1


@functools.lru_cache(maxsize = 1)
def bpe_corpus() -> tuple[bytes, ...]:
    rng = random.Random(BPE_CORPUS_SEED)
    return tuple(sentence(rng, 3_000_000 + index) for index in range(BPE_CORPUS_DOCS))


@functools.lru_cache(maxsize = 1)
def learn_bpe_merges() -> tuple[tuple[int, int], ...]:
    """Learn a fixed merge list from the corpus seed, never from a benchmark seed."""

    seqs = [list(doc) for doc in bpe_corpus()]
    lengths: dict[int, int] = {byte: 1 for byte in range(256)}
    merges: list[tuple[int, int]] = []

    def allowed(left: int, right: int) -> bool:
        if left == 256 or right == 256:
            return False
        return lengths[left] + lengths[right] <= BPE_MAX_PIECE

    for _ in range(BPE_MERGES):
        counts: collections.Counter[tuple[int, int]] = collections.Counter()
        for seq in seqs:
            for left, right in zip(seq, seq[1:]):
                if allowed(left, right):
                    counts[(left, right)] += 1
        if not counts:
            break
        pair = max(counts, key = lambda item: (counts[item], -item[0], -item[1]))
        if counts[pair] < 2:
            break
        new_id = 257 + len(merges)
        merges.append(pair)
        lengths[new_id] = lengths[pair[0]] + lengths[pair[1]]
        for index, seq in enumerate(seqs):
            out: list[int] = []
            cursor = 0
            while cursor < len(seq):
                if cursor + 1 < len(seq) and seq[cursor] == pair[0] and seq[cursor + 1] == pair[1]:
                    out.append(new_id)
                    cursor += 2
                else:
                    out.append(seq[cursor])
                    cursor += 1
            seqs[index] = out

    validation.require(
        len(merges) == BPE_MERGES,
        f'expected {BPE_MERGES} BPE merges, learned {len(merges)}',
    )
    return tuple(merges)


def vocab_size(merges: Sequence[tuple[int, int]] | None = None) -> int:
    learned = learn_bpe_merges() if merges is None else merges
    return 257 + len(learned)


def base_config() -> dict[str, Any]:
    stack = tuple(['tmt0'] * LAYERS)
    updates = CHECKPOINTS[-1]
    return {
        'dim': DIM,
        'layers': LAYERS,
        'spread': SPREAD,
        'block': 'tmt0',
        'block_stack': stack,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': (max(1, int(updates * 0.7)), updates, LR),
        'batch_size': BATCH,
        'seq_len': SEQ_LEN,
    }


def arm_config(arm: str) -> dict[str, Any]:
    validation.require(arm in ARMS, f'unknown Wave 39 arm {arm!r}')
    config = base_config()
    if arm == 'untied':
        config['tie_weights'] = False
        return config
    config['tie_weights'] = True
    if arm == 'tied_full':
        config['tied_head_mode'] = 'plain'
        return config
    if arm == 'tied_decoupled_lowrank_scale':
        config['tied_head_mode'] = 'grad_decoupled'
        config['tied_head_alpha'] = DECOUPLE_ALPHA
        config['tied_head_rank'] = DECOUPLE_RANK
        config['tied_head_init_scale'] = DECOUPLE_INIT
        return config
    config['tied_head_mode'] = 'partial_vocab'
    config['untied_vocab_prefix'] = PARTIAL_PREFIX
    return config


def estimated_shares(arm: str, merges: Sequence[tuple[int, int]] | None = None) -> dict[str, float | int]:
    from tmt.model.hybrid import estimate_stack_params

    config = arm_config(arm)
    vocab = vocab_size(merges)
    total = estimate_stack_params(config, vocab = vocab)
    embed = vocab * int(config['dim'])
    if not config['tie_weights']:
        head = vocab * int(config['dim']) + vocab
    else:
        mode = str(config.get('tied_head_mode', 'plain'))
        if mode == 'plain':
            head = 0
        elif mode == 'grad_decoupled':
            rank = int(config['tied_head_rank'])
            head = vocab + 2 * int(config['dim']) * rank
        elif mode == 'partial_vocab':
            head = int(config['untied_vocab_prefix']) * int(config['dim'])
        else:
            raise validation.ValidationError(f'unhandled tied mode {mode!r}')
    block = total - embed - head
    validation.require(block > 0, f'{arm} block count must be positive')
    return {
        'arm': arm,
        'vocab': vocab,
        'total': total,
        'embed': embed,
        'head': head,
        'block': block,
        'embed_share': embed / float(total),
        'head_share': head / float(total),
        'block_share': block / float(total),
        'embedding_side_share': (embed + head) / float(total),
    }
