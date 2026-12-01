"""Disjoint wording for the Strong-T0 synthetic temporal-fact experiment.

These are synthetic examples, not Wikipedia.  The split is by wording, not by
entity: facts necessarily refer to the same entities across all four groups.
"""
from __future__ import annotations

from itertools import combinations

from tmt.runtime import temporal_wiki_data as base

BACKGROUND = (
    'Raindrops patter beyond the workshop.',
    'An easel stands near a window.',
    'Brushes rest inside ceramic jars.',
    'Artists sketch beneath warm sunlight.',
)
UNSEEN_PROSE = ('Quiet clouds drift over distant hills.',
                'Visitors arrange old maps beside blue glass.',
                'Small lanterns glow after sunset.')
TRAIN = ('{name} paints with {value} pigment.',
         '{name} favors {value} for artwork.')
DEV = ('Which shade belongs to {name}? {value}',
       'Tell {name}’s hue: {value}')
HELD_OUT = ('For {name}, pick its color: {value}',
            '{name} has what tint? {value}')


def make_corpus(seed: int):
    """Construct the stream using the existing deterministic cohort assignment."""
    _, _, unchanged, revised, new = base.make_corpus(seed)
    prior = tuple(t.format(name=f.name, value=f.old).encode() for t in TRAIN
                  for f in (*unchanged, *revised))
    arriving = tuple(t.format(name=f.name, value=f.new).encode() for t in TRAIN
                     for f in (*revised, *new))
    return prior, arriving, unchanged, revised, new


def probe_documents(templates, names):
    """Expand every possible candidate, including incorrect answers."""
    return tuple(t.format(name=n, value=v) for t in templates
                 for n in names for v in base.VALUES)


def validate_disjoint():
    """Validate all possible identifiers and candidates, not just one seed."""
    names = tuple(a + b for a in 'ABCDEFGH' for b in 'abcdefgh')
    groups = (BACKGROUND, probe_documents(TRAIN, names),
              probe_documents(DEV, names), probe_documents(HELD_OUT, names), UNSEEN_PROSE)
    for (i, left), (j, right) in combinations(enumerate(groups), 2):
        byte_overlap, word_overlap = base.overlaps(left, right)
        if byte_overlap or word_overlap:
            raise ValueError(f'wording groups {i} and {j} overlap: '
                             f'{len(byte_overlap)} byte and {len(word_overlap)} word n-grams')
