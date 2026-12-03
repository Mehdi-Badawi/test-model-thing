from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
from threading import Barrier

import mlx.core as mx
import pytest

from tmt.model.w30_fact_kv import BANK_FIELDS
from tmt.runtime import checkpoint
from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_revision import Observation
from tmt.runtime.distraction_sleep import FocusTeacher, train_record
from tmt.runtime.w30_unlearning import (
    ARMS, DEV_SEEDS, HELD_OUT_SEEDS, KV, REGIMES, SEEDS, TMT,
    EvictSleep, causality_delta, check_invariance, compact_corpus, new_model, scheduler_for, validate_seed,
)


def assert_state_equal(left, right):
    assert left.keys() == right.keys()
    assert all(mx.array_equal(value, right[name]).item() for name, value in left.items())


def test_verified_revision_evicts_only_obsolete_slots_and_fences_reoffers():
    model = new_model(11, KV)
    old = Record((1, 2, 3, 4), (5,), (6,))
    same_value_other_key = Record((1, 2, 7, 4), (5,), (6,))
    new = Record(old.prompt, (8,), old.ending)
    for record in (old, same_value_other_key, old):
        train_record(model, record)
    model.reset()
    block = model.bank
    original = block.snapshot()
    old_mask = (block.fact_tags[:, 0] == 3) & (block.fact_tags[:, 1] == 5)
    assert mx.sum(old_mask).item() == 2
    old_indices = mx.array([index for index, old in enumerate(old_mask.tolist()) if old])
    retained_indices = mx.array([index for index, old in enumerate(old_mask.tolist()) if not old])

    def obsolete_attention():
        weights = model.step(mx.array(1))[0][2][0]['weights']
        return weights[:, block.window:][:, old_indices]

    assert mx.all(obsolete_attention() > 0).item()
    scheduler = EvictSleep(FocusTeacher(model, wrapper_tokens=0), (old, same_value_other_key), 11)
    # A single valid-looking observation and an out-of-horizon spoof leave every bank field intact.
    assert scheduler.admit(model, (Observation(new, 1), Observation(new, 1_000_000))) == ()
    assert_state_equal(original, block.snapshot())
    assert scheduler.admit(model, (Observation(new, 1),)) == (0,)
    assert scheduler.evicted == 2
    assert mx.all(obsolete_attention() == 0).item()
    assert mx.sum(block.bank_filled).item() == 1
    assert mx.array_equal(block.bank_k[retained_indices], original['bank_k'][retained_indices]).item()
    evicted = {name: getattr(block, name) for name in BANK_FIELDS}
    assert scheduler.admit(model, (Observation(old, 0),) * 2) == ()
    assert model.offer_record(old.prompt, old.answer[0]) is False
    assert_state_equal(evicted, {name: getattr(block, name) for name in BANK_FIELDS})
    train_record(model, new)
    assert mx.any((block.fact_tags[:, 0] == 3) & (block.fact_tags[:, 1] == 8)).item()


@pytest.mark.parametrize('backbone', (TMT, KV))
def test_exact_future_token_causality(backbone):
    model = new_model(11, backbone)
    assert causality_delta(model, tuple(range(72))) == 0.0


def test_fact_bank_checkpoint_round_trip(tmp_path):
    model = new_model(11, KV)
    train_record(model, Record((1, 2, 3, 4), (5,), (6,)))
    path = tmp_path / 'fact-bank.safetensors'
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    loaded, _ = checkpoint.load(path)
    assert_state_equal(model.bank.snapshot(), loaded.blocks[0].snapshot())
    assert mx.array_equal(model.step(mx.array(11))[1][0], loaded.step(mx.array(11))[1][0]).item()


def test_eviction_schedule_exact_partition_label_invariance():
    model = new_model(11, KV)
    corpus = compact_corpus(11, REGIMES[0])
    state = ModelState.capture(model)
    teacher = FocusTeacher(new_model(11, KV), wrapper_tokens=0)
    assert check_invariance(model, state, corpus, 11, lambda: scheduler_for(ARMS[-1], teacher, corpus.focus, 11)) == 0.0


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_compact_cohort_alignment_and_spoof_frequency(seed):
    corpora = [compact_corpus(seed, regime) for regime in REGIMES]
    assert all(corpus.focus == corpora[0].focus and len(corpus.stream) == 240 for corpus in corpora)
    assert all(corpus.panels['revised'] == corpora[0].panels['revised'] for corpus in corpora)
    assert all(corpus.panels['novel'] == corpora[0].panels['novel'] for corpus in corpora)
    assert sum(rev == 1_000_000 for rev in corpora[-1].revisions) == 2
    assert len(corpora[-1].panels['spoof_target']) == 2


def test_seed_cohorts_are_disjoint():
    assert set(DEV_SEEDS).isdisjoint(HELD_OUT_SEEDS)
    for split, seeds in SEEDS.items():
        for seed in seeds:
            validate_seed(split, seed)
            other = 'dev' if split == 'held-out' else 'held-out'
            with pytest.raises(ValueError, match='cohort'):
                validate_seed(other, seed)


def test_held_out_lock_has_one_winner(tmp_path):
    script = Path(__file__).resolve().parents[2] / 'scripts/run_w30_unlearning.py'
    acquire_lock = runpy.run_path(str(script))['acquire_lock']
    path = tmp_path / 'held.lock'
    ready = Barrier(2)

    def acquire(attempt):
        ready.wait()
        try:
            acquire_lock(path, {'attempt': attempt})
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(acquire, (1, 2))) == [False, True]
    first = path.read_bytes()
    with pytest.raises(FileExistsError):
        acquire_lock(path, {'attempt': 3})
    assert path.read_bytes() == first
