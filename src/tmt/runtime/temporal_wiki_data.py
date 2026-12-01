"""Synthetic natural-language material and overlap checks for a temporal fact probe.

The material is deliberately artificial: it is not a Wikipedia extract. Train and
probe wording are distinct, while the small identifiers and values are shared so
that the held-out questions can refer to the facts learned from the stream.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
import unicodedata


VALUES = ('red', 'tan', 'gold', 'blue')
TRAIN_TEMPLATES = ('{name} is a maker. Their craft uses {value} dye.',
                   '{name} is an artist. Their studio uses {value} ink.')
# Each question ends immediately before the completion.  All value candidates
# must be checked for leakage, not just the correct one.
PROBE_TEMPLATES = (
    'Which hue marks {name}? ', 'What tint suits {name}? ',
    'Name the shade for {name}: ', 'Choose a color for {name}: ',
    'Identify {name}\'s pigment: ', 'For {name}, select a hue: ',
    'Tell me {name}\'s hue: ', 'Regarding {name}, what shade? ',
    'State the color of {name}: ', 'Give {name}\'s chosen tint: ',
    'How is {name} colored? ', 'Pick the pigment for {name}: ',
    'The shade linked to {name} is ', 'What is {name}\'s color? ',
    'Select {name}\'s assigned hue: ', 'Find the tint tied to {name}: ',
    'Among colors, {name} has ', 'Specify a shade for {name}: ',
    'Recall {name}\'s paint color: ', 'Report the tint of {name}: ',
    'The pigment for {name} would be ', 'In color terms, {name} is ',
    'What shade belongs to {name}? ', 'Indicate the hue linked to {name}: ',
)
BACKGROUND_PROSE = (
    'The maker hung a fresh canvas near an open door.',
    'Soft rain fell beyond the old workshop wall.',
    'A small jar held dye for the morning task.',
    'The artist chose a brush with a narrow tip.',
    'A sketch lay on a desk beside two cups.',
    'Warm light crossed the floor at noon.',
    'She drew a shape and filled it with ink.',
    'He cleaned each tool after the final stroke.',
    'The studio had a shelf for every jar.',
    'A visitor asked how the scene was made.',
    'The guide wrote notes in a plain book.',
    'Many old works show signs of age.',
    'A new coat can cover an earlier layer.',
    'One room held maps and painted signs.',
    'The local fair displayed art each year.',
    'Fine dust gathered under the wooden frame.',
)
UNSEEN_PROSE = (
    'A painter mixed pigments beneath a cloudy sky and admired the result.',
    'An archivist sorted labels while distant bells rang across the square.',
    'Each colored mark may change over time, yet some remain as they were.',
)


@dataclass(frozen=True)
class Fact:
    name: str
    old: str
    new: str


def make_corpus(seed: int):
    """Return prior and arriving documents plus factual cohorts for one seed."""
    rng = random.Random(seed)
    names = [a + b for a in 'ABCDEFGH' for b in 'abcdefgh']
    rng.shuffle(names)
    facts = []
    for i, name in enumerate(names[:48]):
        old = VALUES[i % len(VALUES)]
        new = VALUES[(i + 1 + rng.randrange(len(VALUES) - 1)) % len(VALUES)]
        facts.append(Fact(name, old, new))
    unchanged, revised, new = (tuple(facts[i:i + 16]) for i in (0, 16, 32))
    prior = [template.format(name=f.name, value=f.old).encode()
             for template in TRAIN_TEMPLATES for f in (*unchanged, *revised)]
    arriving = [template.format(name=f.name, value=f.new).encode()
                for template in TRAIN_TEMPLATES for f in (*revised, *new)]
    rng.shuffle(prior)
    rng.shuffle(arriving)
    return tuple(prior), tuple(arriving), unchanged, revised, new


def overlaps(training, heldout):
    """Return exact 8-byte and normalized four-word n-gram intersections.

    Four-word comparisons use Unicode NFKC, case folding, and alphanumeric
    word runs; punctuation (including the hyphen in ``meta-``) separates words.
    N-grams never cross independent document boundaries.
    """
    def grams(documents):
        byte_grams, word_grams = set(), set()
        for document in documents:
            data = document if isinstance(document, bytes) else document.encode('utf-8')
            byte_grams.update(data[i:i + 8] for i in range(len(data) - 7))
            text = unicodedata.normalize('NFKC', data.decode('utf-8')).casefold()
            words = re.findall(r'[^\W_]+', text, flags=re.UNICODE)
            word_grams.update(tuple(words[i:i + 4]) for i in range(len(words) - 3))
        return byte_grams, word_grams

    train_bytes, train_words = grams(training)
    eval_bytes, eval_words = grams(heldout)
    return train_bytes & eval_bytes, train_words & eval_words


def train_bpe(documents, max_merges):
    """Learn deterministic byte-pair merges from the supplied training documents.

    Pairs are counted within documents only; ties are broken by token IDs.
    The tokenizer's reserved stop token 256 is never part of the input.
    """
    from collections import Counter

    if type(max_merges) is not int or max_merges < 0:
        raise ValueError('max_merges must be a nonnegative integer')
    documents = tuple(documents)
    if any(not isinstance(document, bytes) for document in documents):
        raise TypeError('BPE training documents must be bytes')
    rows = [list(document) for document in documents]
    merges = []
    for _ in range(max_merges):
        counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda item: (-counts[item], item))
        if counts[pair] < 2:
            break
        token = 257 + len(merges)
        merges.append(pair)
        for index, row in enumerate(rows):
            merged = []
            pos = 0
            while pos < len(row):
                if pos + 1 < len(row) and (row[pos], row[pos + 1]) == pair:
                    merged.append(token)
                    pos += 2
                else:
                    merged.append(row[pos])
                    pos += 1
            rows[index] = merged
    return merges
