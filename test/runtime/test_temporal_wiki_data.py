"""Leakage checks for the synthetic temporal-fact material."""
import pytest

from tmt.runtime import temporal_wiki_data as data


def test_probe_and_prose_have_no_training_ngrams():
    # Exhaust the identifier/value space, including wrong answer candidates.
    names = [a + b for a in 'ABCDEFGH' for b in 'abcdefgh']
    training = [template.format(name=name, value=value)
                for template in data.TRAIN_TEMPLATES for name in names for value in data.VALUES]
    probes = [template.format(name=name) + value
              for template in data.PROBE_TEMPLATES for name in names for value in data.VALUES]
    assert len(data.PROBE_TEMPLATES) == len(set(data.PROBE_TEMPLATES)) == 24
    assert data.overlaps((*training, *data.BACKGROUND_PROSE), (*probes, *data.UNSEEN_PROSE)) == (set(), set())


@pytest.mark.parametrize('seed', (11, 22, 99, 110, 121))
def test_temporal_cohorts_are_disjoint_and_revision_changes_value(seed):
    prior, arriving, unchanged, revised, new = data.make_corpus(seed)
    groups = [set(f.name for f in cohort) for cohort in (unchanged, revised, new)]
    assert len(set.union(*groups)) == sum(map(len, groups)) == 48
    assert all(f.old != f.new for f in revised)
    assert len(prior) == len(arriving) == 64
    training = {template.format(name=name, value=value).encode()
                for template in data.TRAIN_TEMPLATES
                for name in (f.name for f in (*unchanged, *revised, *new))
                for value in data.VALUES}
    assert set((*prior, *arriving)) <= training


def test_overlap_check_detects_raw_bytes_and_normalized_words():
    byte_overlap, word_overlap = data.overlaps(
        [b'abc12345678xyz', 'META- colored marks change over time'],
        [b'--12345678--', 'meta colored marks change OVER time'],
    )
    assert b'12345678' in byte_overlap
    assert ('meta', 'colored', 'marks', 'change') in word_overlap
    assert ('marks', 'change', 'over', 'time') in word_overlap


def test_bpe_trains_on_documents_without_crossing_boundaries():
    from tmt.model.tokenizers import BPE

    documents = [b'abab', b'abab', b'c', b'd']
    merges = data.train_bpe(documents, 20)
    assert merges == [(ord('a'), ord('b')), (257, 257)]
    tokenizer = BPE(merges)
    for document in documents:
        assert b''.join(tokenizer.decode(token) for token in tokenizer.encode(document)) == document
    assert data.train_bpe([b'a', b'b', b'a', b'b'], 5) == []
    assert data.train_bpe(documents, 0) == []
    with pytest.raises(ValueError):
        data.train_bpe(documents, -1)
    with pytest.raises(TypeError):
        data.train_bpe(['not bytes'], 1)
