from tmt.runtime import metal_eight_night as experiment, scaled_archs as scaled


def test_revision_schedule_tracks_previous_and_cycles():
    original = scaled.make_corpus(11)
    nights = [experiment.night_corpus(original, 11, i) for i in range(8)]
    for i, night in enumerate(nights):
        assert len(night.base) == len(night.shift) == 64
        for j, fact in enumerate(night.updated):
            old = original.updated[j].alternative if i == 0 else nights[i - 1].updated[j].target
            assert fact.alternative == old
            assert fact.target != old
            assert any(f'{fact.name}{old}.'.encode() in doc for doc in night.base)
            assert any(f'{fact.name}{fact.target}.'.encode() in doc for doc in night.shift)
    assert [f.target for f in nights[0].updated] == [f.target for f in nights[4].updated]
