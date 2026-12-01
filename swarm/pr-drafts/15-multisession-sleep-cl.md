> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/multisession-sleep-cl` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ab5e16b8755227271c9d2c6608acec5396cde747`
> - **Cross-Family Audit Verdict:** **APPROVE** (`gemini-4-hydrogen`, 0 Critical / 0 High / 0 Medium, 1 Low doc-snippet cleanup note)

# PR Title: Add multi-session (4-night) continual learning benchmark and Night-2 resume verification

## Summary
- Extends wake-to-sleep consolidation (`consolidation.py`) and adds a deterministic 4-session (`S1..S4`) sequential continual-learning benchmark (`python -m tmt.runtime.multisession`) testing retention, forward plasticity, backward transfer, forgetting, punctuation confidence, and stop/resume parity under matched `64` slow-update budgets per night.
- Evaluates five arms across `3` seeds (`11, 22, 33`) on a hard `scoped_overlap` stream where sessions share surface wrappers:
  - `Online`, `CE Replay`, `Sleep Uniform KL`, `Sleep Surprise-Gated KL`, and `FormatControl` (restricted strictly to Session 1 with constant `reservoir_seen=64`, `reservoir_size=64` across `N1..N4` so `S2..S4` never leak).
- Verifies exact checkpoint/resume determinism: stopping after Night 2 and resuming at Session 3 matches uninterrupted 4-night runs across all `60` evaluations (`15` arm×seed runs × `4` nights).

## Diff Scope vs `experiments`
- 9 files changed (`+1329/-12`) across `README.md`, `src/tmt/model/`, `src/tmt/runtime/`, and `test/runtime/`. `LICENSE.md` untouched (MIT). Zero `runs/` artifacts or checkpoints committed.

## Verification
- **Full Pytest Suite:** `106 passed in 40.62s` (independent CPU audit).
- **Independent Audit Benchmark Reproduction (`seeds=[11, 22, 33]`, exact `64` slow updates/night):**

| Arm | S1–S3 retention (%) | S4 plasticity (%) | S1 @ Night 4 (%) | Notes |
|---|---:|---:|---:|---|
| Online | `48.61 +/- 2.41` | `95.83 +/- 7.22` | `14.58` | Severe earlier-session forgetting |
| CE Replay | **`62.50 +/- 3.61`** | `68.75 +/- 6.25` | **`62.50`** | Best S1–S3 retention under sliding reservoir |
| Sleep Uniform KL | `60.42 +/- 5.51` | `62.50 +/- 21.65` | `54.17` | Surpasses Online by `+11.81 pp` |
| Sleep Surprise-Gated KL | `58.33 +/- 10.42` | `68.75 +/- 10.83` | `45.83` | Ties CE Replay on S4 plasticity |
| FormatControl | `50.69 +/- 3.18` | `33.33 +/- 13.01` | `100.00 +/- 0.00` | Zero S2–S4 leakage verified |

- **Transparent Multi-Night Finding:** Unlike 2-session `scoped_overlap` (where `Sleep Uniform KL` Pareto-dominated `CE Replay`), multi-session drift over 4 nights slightly favors `CE Replay` (`62.50%`) over sliding-reservoir `Sleep KL` (`58.33%–60.42%`), motivating follow-up work on session-stratified buffers and origin-anchored consolidation targets.

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Low — Cleanup before opening upstream)* Remove the environment-specific reproduction snippet from `README.md` (`L143–L148`) and replace with generic `python -m pytest` / `python -m tmt.runtime.multisession` commands.
