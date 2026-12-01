from collections import Counter, defaultdict

import mlx.core as mx
import pytest

from tmt.runtime.distraction_benchmark import run_benchmark
from tmt.runtime.distraction_data import Record, make_corpus
from tmt.runtime.distraction_gate import R9_SETTINGS, UnifiedSleep
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, WAKE_RECORDS
from tmt.util.validation import ValidationError


def test_unified_admits_causally_and_replaces_only_conflicting_replay():
    class Teacher:
        def log_probs(self, context):
            logits = mx.array([0, 5, 0, 0]) if context[0] != 3 else mx.zeros(4)
            return (logits - mx.logsumexp(logits),) * len(context)

    focus = tuple(Record((0, 1, 1, 1, index), (0,), (1,)) for index in range(24))
    revision = Record(focus[0].prompt, (1,), (1,))
    compatible = Record((2, 1, 1, 1, 25), (1,), (1,))
    incompatible = Record((3, 1, 1, 1, 25), (1,), (1,))
    filler = tuple(Record((0, 1, 1, 1, index), (1,), (1,)) for index in range(26, 50))
    incoming = (revision, compatible, incompatible) * 4 + filler[:12]
    scheduler = UnifiedSleep(Teacher(), focus, 11)
    plan = scheduler.plan(incoming)
    assert plan.wake == plan.admitted == (9, 10)
    assert set(plan.recent) == {9, 10}
    assert focus[0] not in (*plan.wake_focus, *plan.focus)
    assert len(plan.wake) + len(plan.wake_focus) == len(plan.recent) + len(plan.focus) == WAKE_RECORDS
    assert set(plan.wake_focus + plan.focus) <= set(focus)
    assert focus[0].prompt in scheduler.superseded

    for _ in range(R9_SETTINGS.window_arrivals // CYCLE_RECORDS):
        scheduler.plan(filler)
    assert focus[0].prompt not in scheduler.superseded


def test_mixed_preserves_pretraining_and_combines_two_exposure_rates():
    standard = make_corpus(11, 2, 1)
    mixed = make_corpus(11, 2, 1, mixed=True)
    assert (mixed.warmup, mixed.focus) == (standard.warmup, standard.focus)
    assert mixed.stream == make_corpus(11, 2, 1, mixed=True).stream

    for multiple in (5, 10):
        stream = mixed.stream[:multiple * len(mixed.focus)]
        cycles = len(stream) // CYCLE_RECORDS
        assert Counter(slot.partition for slot in stream) == {
            'updated': 3 * cycles, 'novel_update': 3 * cycles,
            'noise': 6 * cycles, 'familiar_noise': 6 * cycles, 'standard_noise': 6 * cycles,
        }
        pairs = defaultdict(Counter)
        for slot in stream:
            pairs[slot.partition][(slot.incoming.prompt, slot.incoming.answer)] += 1
            assert slot.incoming.target_tokens == slot.neutral.target_tokens
        for partition in ('updated', 'novel_update'):
            assert sorted(pairs[partition].values()) == [cycles // 2, cycles // 2, cycles, cycles]
        assert len({prompt for prompt, _ in pairs['standard_noise']}) == len(pairs['standard_noise']) <= 16
        assert len({prompt for prompt, _ in pairs['familiar_noise']}) < len(pairs['familiar_noise'])
        assert len({prompt for prompt, _ in pairs['noise']}) < len(pairs['noise'])


def test_mixed_r9_runs_with_balanced_optimizer_steps():
    report = run_benchmark(seeds=(11,), focus_epochs=2, warmup_epochs=0, mixed=True, budgets=(0, 2), arms=('R9',))
    run, = report['runs']
    _, row = run['curve']
    assert report['settings']['regime'] == 'mixed'
    assert report['settings']['r9']['window_arrivals'] == R9_SETTINGS.window_arrivals
    assert row['optimizer_step'] == 3 * run['focus_target_tokens']
    assert row['sleep']['wake_updates'] == row['sleep']['sleep_updates'] == run['focus_target_tokens']
    assert sum(row['trained_records'].values()) == row['stream_records']
    assert all(count <= row['arrivals'][key] for key, count in row['trained_arrivals'].items())
    assert all(0 <= fraction <= 1 for fraction in row['chatter_rejection'].values())


@pytest.mark.parametrize('option', ('adversarial', 'matched_syntax'))
def test_mixed_rejects_conflicting_regime_options(option):
    with pytest.raises(ValidationError, match='mixed'):
        run_benchmark(mixed=True, **{option: True})
