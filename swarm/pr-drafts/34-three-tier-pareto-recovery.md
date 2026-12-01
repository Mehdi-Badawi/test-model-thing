> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-pareto-recovery` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/three-tier-heldout-validation` `091ac29`)*
> - **Commit SHA:** `fdfdf6c07e046c207d946e727d548b5fbf426aec` *(freeze commit `26c55605106f08c90704d800117d42689c5e3555` strictly precedes the report with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 2 Medium framing & design-confound notes / 2 Low)

# PR Title: Benchmark balanced CE replay splits and Prior-Anchor KL consolidation for 3-tier recovery

## Summary
- Evaluates balanced CE replay splits (`94/34`, `80/48`, `76/52`, `72/56`) alongside Prior-Anchor KL + live-`M` wake-teacher distillation (`94/34`, `72/56`) selected strictly on dev seeds `(11, 22, 33)` from 98 candidates, frozen at commit `26c55605106f08c90704d800117d42689c5e3555`, and evaluated on 7 held-out seeds `(44, 55, 66, 77, 88, 99, 111)` under exact `128` slow updates and identical label-free Two-Stage Recovery online gating (`75.00 ± 4.77%` fact writes `168/224`, `0/112` rare writes, `96.61 ± 4.27%` precision).
- Reports an honest tradeoff curve rather than an unachieved joint optimum: raising wake steps lifts post-sleep `M=0` wake recall (`51.79% -> 85.71%`) while trading prior retention (`93.75% -> 64.29%`), so no frozen split met both `>= 85%` prior and `>= 72%` wake simultaneously.

## Diff Scope vs `experiments`
- Stacked on `091ac29`, modifying `6` files (`2` documentation files including `THREE-TIER-PARETO.md`, `3` modules under `src/tmt/runtime/`, and `1` unit test file). `LICENSE.md` untouched (MIT). Zero PII, local paths, or checkpoints committed.

## Verification
- **Full Pytest Suite:** `148 passed in 55.08s` (independent CPU audit).
- **Independent Audit Invariants:** Verified strictly label-free `wake_step` invariance via oracle tag rotation, exact `128` slow optimizer updates across all `60` arm-seed runs, bit-equal frozen prior & live-`M` teachers, exact dev-selection regeneration, and `0` mismatches across every cell in `THREE-TIER-PARETO.md`.
- **7-Seed Held-Out (`44..111`, `M=0` post-sleep) Results:**
  - `Anchor KL 94/34`: **`93.75 ± 9.55%`** prior / `51.79 ± 13.36%` wake.
  - `Recovery 94/34` (baseline): `83.93 ± 13.91%` prior / `61.61 ± 16.31%` wake.
  - `CE 80/48`: `78.57 ± 13.43%` prior / `70.54 ± 12.35%` wake.
  - `CE 76/52`: `68.75 ± 9.55%` prior / `81.25 ± 9.55%` wake.
  - `CE 72/56`: `65.18 ± 7.09%` prior / **`85.71 ± 8.63%`** wake.
  - `Anchor KL 72/56`: `64.29 ± 11.25%` prior / `84.82 ± 12.94%` wake.

## Audit Disclosures
1. **Objective vs dedup confound (`M1`):** CE arms and the reference baseline use `sleep_distinct_wake=False` with original stored prior anchors, whereas Anchor KL arms use `sleep_distinct_wake=True` with rescored pre-wake prior logits.
2. **`n=7` noise (`M2`):** The `0.89 pp` difference between `CE 72/56` and `Anchor KL 72/56` on both probes is within noise at `n=7` (`t = 0.14` prior, `t = 0.13` wake).
3. **Fresh-seed subset (`L3`):** Seeds `44..88` overlap the earlier `091ac29` reference; brand-new untouched seeds `(99, 111)` independently confirm the same tradeoff (`Anchor KL 94/34`: `87.50% / 56.25%`; `Recovery 94/34`: `81.25% / 62.50%`; `CE 80/48`: `75.00% / 75.00%`; `CE 76/52`: `62.50% / 87.50%`; `CE 72/56`: `62.50% / 87.50%`; `Anchor KL 72/56`: `56.25% / 96.88%`).
