from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tmt.runtime import consolidation, three_tier_benchmark as bench
from tmt.runtime import titans_conflict_ablation as ablation
from tmt.runtime import titans_conflict_frozen as wave16
from tmt.runtime import titans_multisession as multisession
from tmt.runtime import titans_wake_transfer as transfer
from tmt.util.validation import ValidationError


def test_calibration_preserves_unmasked_ranks_and_pools_frozen_targets_by_entity():
    logits = mx.zeros((2, 2, 256))
    logits[0, :, 220] = mx.array([2.0, 1.0])
    logits[1, :, 221] = mx.array([1.0, 2.0])
    prior = ablation.PriorReads(mx.zeros((2, 2, 4)), mx.array([True, False]),
                                 mx.array([220, 220]), mx.zeros(2))
    conflict = mx.array([True, False])
    values = mx.array(bench.VALUES)

    raw = transfer.replay_targets(logits, prior, conflict, transfer.ARMS['wave16'])
    assert mx.array_equal(raw, mx.stack([ablation._mask(row, prior, conflict) for row in logits])).item()
    sharp = transfer.replay_targets(logits, prior, mx.zeros_like(conflict), transfer.ARMS['sharp_mass'])
    assert mx.array_equal(mx.argmax(sharp[..., values], axis = -1),
                          mx.argmax(logits[..., values], axis = -1)).item()
    assert mx.allclose(mx.sum(mx.softmax(sharp, axis = -1)[..., values], axis = -1), mx.array(0.99)).item()
    masked = transfer.replay_targets(logits, prior, conflict, transfer.ARMS['sharp_mass'])
    assert mx.exp(masked[0, 0, 220] - sharp[0, 0, 220]).item() == pytest.approx(ablation.MASK_MASS)
    assert mx.array_equal(masked[:, 1], sharp[:, 1]).item()

    def pooled(scores):
        return transfer.replay_targets(scores, prior, conflict, transfer.ARMS['sharp_pool'])

    probabilities = mx.softmax(pooled(logits), axis = -1)
    expected = mx.mean(mx.softmax(masked, axis = -1), axis = 0)
    assert mx.allclose(probabilities, mx.broadcast_to(expected, probabilities.shape)).item()
    assert not mx.array_equal(probabilities[:, 0], probabilities[:, 1]).item()
    assert mx.all(mx.grad(lambda scores: mx.sum(pooled(scores)))(logits) == 0).item()


def test_wave16_arm_matches_original_and_scoped_replay_isolates_untouched_prior(model_init):
    source = model_init({
        'dim': 32, 'layers': 1, 'block': 'titans', 'loss': 'ceonly',
        'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
    })
    stream = ablation.sessions(transfer.DEV[0])[:2]
    _, arrival = ablation.arrivals(source, stream, transfer.DEV[0])
    original, original_row = ablation._night(source, stream, arrival, wave16.MARGIN, wave16.BETA,
                                              True, 2, wave16.MEMORY_TEACHER)
    baseline, baseline_row = transfer.run_night(source, stream, arrival, 'wave16', steps = 2)
    for name in ('latest', 'current', 'revised', 'unchanged'):
        assert original_row[name] == baseline_row[name]
    assert original_row['wake']['current'] == baseline_row['wake']
    assert mx.array_equal(original.encoder.embed.weight, baseline.encoder.embed.weight).item()

    probe = multisession.Probe.build(stream)
    before = consolidation.morning(source, probe.batch.query)
    for arm in ('sharp_pool', 'raw_wake', 'online'):
        model, row = transfer.run_night(source, stream, arrival, arm, steps = 2)
        after = consolidation.morning(model, probe.batch.query)
        prior_rows = probe.indices(probe.prior)
        active_rows = probe.indices(probe.sessions['S2'])
        assert row['updates'] == 2 and row['untouched_facts'] == 8 and row['untouched_drift'] == 0.0
        assert mx.array_equal(before[prior_rows], after[prior_rows]).item()
        assert not mx.array_equal(before[active_rows], after[active_rows]).item()


@pytest.mark.parametrize('old_seed', [11, 88, 599])
def test_held_out_rejects_old_seed_before_freeze_or_training(old_seed, monkeypatch, forbid_call):
    monkeypatch.setattr(transfer, 'verify_freeze', forbid_call)
    monkeypatch.setattr(transfer, '_trial', forbid_call)
    with pytest.raises(ValidationError, match = 'overlaps the prior range'):
        transfer.run('held-out', (old_seed, *transfer.HELD_OUT[1:]), 'a' * 40)


def test_seed_lists_are_fixed_unique_and_disjoint():
    transfer.validate_seeds('dev', transfer.DEV)
    transfer.validate_seeds('held-out', transfer.HELD_OUT)
    assert len(transfer.HELD_OUT) == len(set(transfer.HELD_OUT)) == 8
    assert min(transfer.HELD_OUT) > transfer.PRIOR_SEED_MAX
    assert set(transfer.DEV).isdisjoint(transfer.HELD_OUT)
    with pytest.raises(ValidationError, match = 'fixed unique seed list'):
        transfer.validate_seeds('held-out', (667,) * 8)
    with pytest.raises(ValidationError, match = 'fixed unique seed list'):
        transfer.validate_seeds('dev', transfer.HELD_OUT[:3])


@pytest.mark.parametrize(('status', 'message'), [
    (0, None), (3, 'could not verify'), (4, 'does not match HEAD'), (5, 'clean worktree'),
])
def test_verify_freeze_checks_windows_git_head_and_full_status(monkeypatch, status, message):
    root = Path('checkout')
    sha = '1a' * 20

    def windows_git(args, **kwargs):
        assert args[:4] == ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command']
        assert f"$head -cne '{sha}'" in args[-1]
        assert 'git.exe rev-parse --verify HEAD' in args[-1]
        assert 'git.exe status --porcelain=v1 --untracked-files=all' in args[-1]
        assert kwargs['cwd'] == root
        return SimpleNamespace(returncode = status)

    monkeypatch.setattr(transfer.subprocess, 'run', windows_git)
    if message is None:
        transfer.verify_freeze(sha, root)
    else:
        with pytest.raises(ValidationError, match = message):
            transfer.verify_freeze(sha, root)


@pytest.mark.parametrize('sha', [None, 'a' * 39, 'G' * 40])
def test_verify_freeze_rejects_invalid_sha_without_subprocess(sha, monkeypatch, forbid_call):
    monkeypatch.setattr(transfer.subprocess, 'run', forbid_call)
    with pytest.raises(ValidationError, match = 'full lowercase freeze commit'):
        transfer.verify_freeze(sha)


def test_paired_ci_uses_sample_variance_across_eight_seed_differences():
    ci = transfer.paired_ci(list(range(8)))
    assert ci['mean_pp'] == 3.5
    assert ci['sd_pp'] == pytest.approx(6 ** 0.5)
    assert (ci['low_pp'], ci['high_pp']) == pytest.approx((1.4521753, 5.5478247))
    constant = transfer.paired_ci([0.0] * 8)
    assert constant['low_pp'] == constant['high_pp'] == 0.0
