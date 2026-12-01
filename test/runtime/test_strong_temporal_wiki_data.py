"""The wording partition must hold over all names and candidate answers."""
from itertools import combinations

import pytest

from tmt.runtime import strong_temporal_wiki_data as data
from tmt.runtime import temporal_wiki_data as base


def test_all_wording_groups_are_disjoint():
    names = tuple(a + b for a in 'ABCDEFGH' for b in 'abcdefgh')
    groups = (data.BACKGROUND, *(data.probe_documents(t, names)
                                for t in (data.TRAIN, data.DEV, data.HELD_OUT)), data.UNSEEN_PROSE)
    for left, right in combinations(groups, 2):
        assert base.overlaps(left, right) == (set(), set())
    data.validate_disjoint()


@pytest.mark.parametrize('seed', (11, 22, 33, 44, 55))
def test_stream_cohorts_and_templates(seed):
    prior, arriving, unchanged, revised, new = data.make_corpus(seed)
    assert len(prior) == len(arriving) == 64
    assert len({f.name for f in (*unchanged, *revised, *new)}) == 48
    assert all(f.old != f.new for f in revised)
    assert set(prior) == {t.format(name=f.name, value=f.old).encode()
                          for t in data.TRAIN for f in (*unchanged, *revised)}
    assert set(arriving) == {t.format(name=f.name, value=f.new).encode()
                             for t in data.TRAIN for f in (*revised, *new)}


def test_validation_rejects_cross_split_leakage(monkeypatch):
    monkeypatch.setattr(data, 'HELD_OUT', data.DEV)
    with pytest.raises(ValueError, match='overlap'):
        data.validate_disjoint()
