"""Deterministic fictional gazetteer snapshots for the BPE benchmark."""

from collections import Counter
from dataclasses import dataclass
from random import Random
import re

from tmt.model.tokenizers import BPE as BPETokenizer


NAMES = tuple(stem + ending for stem in ('Bel', 'Cor', 'Del', 'Mar', 'Sel')
              for ending in ('avan', 'edor', 'imar', 'ovan'))
VALUES = (' amber', ' copper', ' glass', ' ivory', ' silver')
TRAIN = ('The emblem of{} is', 'The register gives the emblem of{} as')
PROBES = ('The official emblem of{} is', 'According to the register, the emblem of{} is')
PROSE = (
    'Market stalls line the quay beside a narrow stone bridge.',
    'The town council meets in a hall overlooking the harbor.',
    'Visitors reach the district by a road along the river.',
    'Local artisans display their work in the public square.',
)
STOP = 256


def fit_tokenizer() -> BPETokenizer:
    """Fit byte-pair merges on an unpaired, seed-independent reference lexicon."""
    glossary = tuple(f' {name}' for name in NAMES) + VALUES
    fragments = [part for template in TRAIN for part in template.split('{}')]
    words = [word for fragment in fragments for word in re.findall(r' ?[A-Za-z]+', fragment)]
    # Keep the punctuation boundary explicit. Weight glossary entries so every
    # subject and answer fits one token for exact slot-matched controls.
    samples = [(tuple(s.encode()), 8) for s in glossary] + [(tuple(s.encode()), 1) for s in words]
    merges = []
    while True:
        counts = Counter()
        for row, weight in samples:
            for pair in zip(row, row[1:]):
                counts[pair] += weight
        if not counts:
            return BPETokenizer(merges)
        pair = min(counts, key=lambda key: (-counts[key], key))
        token = STOP + 1 + len(merges)
        merges.append(pair)
        merged = []
        for row, weight in samples:
            output = []
            position = 0
            while position < len(row):
                if row[position:position + 2] == pair:
                    output.append(token)
                    position += 2
                else:
                    output.append(row[position])
                    position += 1
            merged.append((tuple(output), weight))
        samples = merged


def prompt(tokenizer, template, name):
    return tuple(tokenizer.encode(template.format(f' {name}').encode()))


@dataclass(frozen=True)
class Article:
    name: str
    template: int
    tokens: tuple[int, ...]  # Input lane. The final target is EOS.
    answer: int

    @property
    def targets(self):
        return (*self.tokens[1:], STOP)


@dataclass(frozen=True)
class Wiki:
    stable: tuple[str, ...]
    revised: tuple[str, ...]
    snapshots: tuple[dict[str, int], ...]
    arrivals: tuple[tuple[Article, ...], ...]
    controls: tuple[tuple[Article, ...], ...]


def make_wiki(seed: int, tokenizer: BPETokenizer) -> Wiki:
    rng = Random(seed)
    names = rng.sample(NAMES, len(NAMES))
    stable, revised = tuple(names[:10]), tuple(names[10:])
    values = [token for (token,) in (tokenizer.encode(value.encode()) for value in VALUES)]
    fixed = dict(zip(stable, rng.sample(values * 2, len(stable)), strict=True))
    original = rng.sample(list(range(len(values))) * 2, len(revised))
    # Independent phase-wide nonzero offsets preserve a balanced answer
    # histogram and ensure each revised entity has three distinct values.
    offsets = (0, *rng.sample(range(1, len(values)), 2))
    snapshots = tuple({**fixed, **dict(zip(
        revised, (values[(value + offset) % len(values)] for value in original), strict=True,
    ))} for offset in offsets)

    def articles(names, snapshot, template):
        result = []
        for name in names:
            context = TRAIN[template].format(f' {name}').encode()
            answer = snapshot[name]
            tokens = tuple(tokenizer.encode(context + tokenizer.decode(answer) + b'.'))
            if tokens[-2:] != (answer, ord('.')):
                raise RuntimeError('tokenizer merged across the answer span')
            result.append(Article(name, template, tokens, answer))
        return tuple(result)

    arrivals, controls = [], []
    for stage, snapshot in enumerate(snapshots):
        for_stage, for_control = [], []
        for template in range(len(TRAIN)):
            names = tuple(snapshot) if stage == 0 else revised
            incoming = articles(rng.sample(names, len(names)), snapshot, template)
            for_stage.extend(incoming)
            if stage:
                matches = {value: iter(rng.sample([name for name in stable if fixed[name] == value], 2))
                           for value in values}
                for_control.extend(articles([next(matches[row.answer]) for row in incoming], fixed, template))
        arrivals.append(tuple(for_stage))
        controls.append(tuple(for_control))
    return Wiki(stable, revised, snapshots, tuple(arrivals), tuple(controls))
