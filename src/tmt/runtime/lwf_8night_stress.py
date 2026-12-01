"""Run the fixed eight-night scoped-fact stress test and emit one JSON row per seed and track."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from statistics import mean
from typing import NamedTuple

from tmt.model.model import Model
from tmt.runtime import lwf_sleep_benchmark as replay
from tmt.runtime.lwf_sleep_frozen import BETA_ANCHOR, TEMPERATURE
from tmt.runtime.regularization_benchmark import (
    WRAPPER, clauses, fact_margins, format_probability, pretrain, scoped_stream,
)


SCOPES = b'BCDEFGHI'
NIGHTS = len(SCOPES)
ORIGIN = replay.Session(b'A', clauses(b'abcdefgh'))
ARMS = (replay.ONLINE, replay.ROLLING, replay.PLAIN, replay.DUAL, replay.DUAL_HYBRID,
        replay.FULL_CE, replay.FULL_KL, replay.FORMAT)
TRACKS = ('disjoint', 'revisions')
BALANCE = replay.Balance(BETA_ANCHOR, TEMPERATURE)


class Fact(NamedTuple):
    scope: bytes
    key: int
    value: int

    @property
    def identity(self) -> tuple[bytes, int]:
        return self.scope, self.key


def sessions(seed: int, track: str) -> tuple[tuple[Fact, ...], ...]:
    rng = random.Random(seed)
    reserved = {*ORIGIN.scope, *SCOPES, *b'01:=.', WRAPPER, *(key for key, _ in ORIGIN.facts)}
    subjects = [key for key in range(33, 127) if key not in reserved]
    rng.shuffle(subjects)

    result = []
    for index, scope in enumerate(SCOPES):
        labels = list(b'0011')
        rng.shuffle(labels)
        second_half = list(b'0011')
        rng.shuffle(second_half)
        labels.extend(second_half)
        facts = tuple(Fact(bytes((scope,)), key, value)
                      for key, value in zip(subjects[index * 8:index * 8 + 8], labels, strict = True))
        if track == 'revisions' and index in (4, 5):
            # Reuse the complete prompt identity so both versions compete for the same query.
            revised = tuple(Fact(scope, key, ord('0') + ord('1') - value)
                            for scope, key, value in result[index - 4][:4])
            facts = (*revised, *facts[4:])
        result.append(facts)
    return tuple(result)


class Scorecard:
    """Score facts by introduction session and track revisions learned at their first boundary."""

    def __init__(self) -> None:
        self.cohorts: list[list[tuple[bytes, int]]] = []
        self.latest: dict[tuple[bytes, int], Fact] = {}
        self.revised: set[tuple[bytes, int]] = set()
        self.learned: set[tuple[tuple[bytes, int], int]] = set()

    def score(self, model: Model, current: tuple[Fact, ...]) -> dict:
        cohort = []
        revised_now = set()
        for fact in current:
            key = fact.identity
            if key in self.latest:
                revised_now.add(key)
            else:
                cohort.append(key)
            self.latest[key] = fact
        self.cohorts.append(cohort)
        self.revised.update(revised_now)

        margins = {identity: fact_margins(model, key, value, scope)
                   for identity, (scope, key, value) in self.latest.items()}

        def accuracy(keys) -> float:
            return mean(margin > 0 for key in keys for margin in margins[key])

        recall = [accuracy(keys) for keys in self.cohorts]
        self.learned.update((key, delimiter) for key in revised_now
                            for delimiter, margin in enumerate(margins[key]) if margin > 0)
        reverted = sum(margins[key][delimiter] < 0 for key, delimiter in self.learned)
        return {
            'session_recall': recall,
            'prior_recall': mean(recall[:-1]) if len(recall) > 1 else None,
            'current_recall': accuracy(fact.identity for fact in current),
            'latest_accuracy': accuracy(self.latest),
            'revision_latest_accuracy': accuracy(self.revised) if self.revised else None,
            'obsolete_reversal_rate': mean(margin < 0 for key in self.revised for margin in margins[key])
            if self.revised else None,
            'learned_revision_probes': len(self.learned),
            'reverted_revision_probes': reverted,
            'format_confidence': mean(format_probability(model, [(key, value)], scope)
                                      for scope, key, value in self.latest.values()),
        }


def run_night(arm: replay.Arm, scorecard: Scorecard, current: tuple[Fact, ...], night: int) -> dict:
    arrivals = scoped_stream(list(current), 4, arm.seed + (night - 1) * 100)
    training = arm.train_night(ORIGIN, arrivals, night, retain = night < NIGHTS)
    return {'arm': arm.name, 'night': night, **asdict(training), **scorecard.score(arm.model, current)}


def trial(base: Model, seed: int, track: str) -> dict:
    sequence = sessions(seed, track)
    results = []
    for name in ARMS:
        arm = replay.Arm(base, name, seed, BALANCE)
        scorecard = Scorecard()
        for night, current in enumerate(sequence, 1):
            results.append(run_night(arm, scorecard, current, night))
    return {'seed': seed, 'track': track, 'hybrid_balance': asdict(BALANCE), 'results': results}


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('phase', choices = ('dev', 'held-out'))
    seeds = replay.DEV_SEEDS if parser.parse_args().phase == 'dev' else replay.TEST_SEEDS
    for seed in seeds:
        base = pretrain(ORIGIN.facts, seed)
        for track in TRACKS:
            replay.emit(trial(base, seed, track))


if __name__ == '__main__':
    main()
