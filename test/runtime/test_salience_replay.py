import random

import mlx.core as mx
import pytest

from tmt.runtime.salience_replay import SalienceReplay, mean_surprisal


def test_surprisal_and_replay_are_invariant_to_full_vocabulary_relabeling():
    # Include the BPE vocabulary, including its reserved stop ID, in the permutation.
    vocab = 321
    logits = mx.sin(mx.arange(3 * vocab, dtype=mx.float32).reshape(3, vocab) * 0.037)
    permutation = list(range(vocab))  # maps each old ID to its new ID
    random.Random(42).shuffle(permutation)
    inverse = [permutation.index(i) for i in range(vocab)]
    relabeled_logits = logits[:, mx.array(inverse)]
    rows = [(0, 256, 1), (257, 1, 320), (320, 3, 2), (3, 257, 0)]
    memories = (SalienceReplay(2, 11), SalienceReplay(2, 11))
    for row in rows:
        mapped = tuple(permutation[token] for token in row)
        original = mean_surprisal(logits, mx.array(row)).item()
        relabeled = mean_surprisal(relabeled_logits, mx.array(mapped)).item()
        assert original == pytest.approx(relabeled, abs=1e-6)
        memories[0].observe(row, original)
        memories[1].observe(mapped, relabeled)
    assert [tuple(permutation[t] for t in item) for item, _ in memories[0].items] == [tuple(item) for item, _ in memories[1].items]
    for _ in range(10):
        assert tuple(permutation[t] for t in memories[0].sample()) == memories[1].sample()


def test_buffer_retains_only_observations_and_refreshes_duplicate():
    memory = SalienceReplay(2, 1)
    memory.observe((1, 2), 3)
    memory.observe((2, 3), 2)
    memory.observe((1, 2), 1)
    memory.observe((3, 4), 1.5)
    assert [tuple(item) for item, _ in memory.items] == [(3, 4), (2, 3)]
    assert memory.resident_bytes() > 0
    with pytest.raises(ValueError):
        memory.observe((1,), float('nan'))
    with pytest.raises(ValueError):
        SalienceReplay(0, 1)


def test_packed_buffer_is_compact_against_actual_ce_replay():
    import sys
    from tmt.runtime import strong_temporal_wiki_calibrate as calibration, strong_temporal_wiki_data as data

    for seed in (11, 22):
        prior, *_ = data.make_corpus(seed)
        tokenizer = calibration.make_tokenizer(prior)
        memory = SalienceReplay(4, seed)
        for i, doc in enumerate(prior):
            memory.observe(tokenizer.encode(doc), i)
        ce_resident = sys.getsizeof(prior) + sum(map(sys.getsizeof, prior))
        assert memory.resident_bytes() < 0.75 * ce_resident
