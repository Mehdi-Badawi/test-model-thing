> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-8night-revisions` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/rolling-lwf-8night-stress` `9a2334a`)*
> - **Commit SHA:** `d71bcd5441f386cde44c7a8d7d8ea532760b077f` *(freeze commit `57c6534dbf8875b1e5e1d7faac638de2860a3ae9` strictly precedes `docs/selective-lwf-8night.md` with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 2 Medium framing notes / 4 Low)

# PR Title: Add label-free conflict-masked Selective LwF across 8-night disjoint and revision streams

## Summary
- Diagnoses the `N5–N6` revision-track collapse on `feat/rolling-lwf-8night-stress` (`9a2334a`) — finding `Rolling Plain`'s KL opposed observed fact targets on `85.42%` (`32/96` high-pressure updates) of `N6` revision-track updates — and introduces strictly label-free, observation-only conflict-masked LwF arms (`Selective Rolling`, `Selective Dual`, `Selective Hybrid`) tuned on dev seeds `(11, 22, 33)` and frozen at `57c6534dbf8875b1e5e1d7faac638de2860a3ae9` before 5-seed held-out evaluation `(44, 55, 66, 77, 88)`.
- `Selective Rolling` (`0%` prior buffer) recovered `N6` overall (`55.25% -> 63.75%`), `N8` revision-track overall (`65.71% -> 76.79%`), and `S3/S4` unchanged recall (`32.50% / 37.50% -> 61.25% / 63.75%`) while maintaining `97.97%` disjoint, `97.50%` latest revised recall, and `2.50%` obsolete answers — finishing `1.07 pp` behind unregularized `Online` (`77.86%`).
- `Selective Hybrid` (`10%` buffer) reduced obsolete answers from `29/80` (`36.25%`) to `6/80` (`7.50%`) alongside lower `N8 S3` and `N6` overall retention.

## Diff Scope vs `9a2334a`
- `9` files changed (`+1,107` insertions, `-17` deletions): `docs/selective-lwf-8night.md`, `src/tmt/model/model.py`, `src/tmt/runtime/checkpoint.py`, `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/lwf_sleep_benchmark.py`, `src/tmt/runtime/selective_lwf.py`, `src/tmt/runtime/selective_lwf_8night.py`, `src/tmt/runtime/selective_lwf_frozen.py`, `test/runtime/test_selective_lwf_8night.py`.
- `LICENSE.md` identical to `origin/experiments`, `0` tracked `runs/`, clean `git status`, zero PII/local paths/emails/machine names.

## Verification
- **Full Pytest Suite:** `176 passed in 313.81s` (independent CPU audit).
- **Independent Audit Invariants & Spot-Check:**
  - Verified strictly label-free `stop_gradient` masks (`test_training_isolated_from_revision_labels_and_scoring`), `0` buffer reads/adds/`wake_step` calls and `prior_buffer_bytes == 0` on `0%`-buffer `Selective Rolling`/`Selective Dual`, exact `64` slow updates/night across `N1..N8`, `N4 -> N8` CLI resume parity (`test_cli_n4_resume_matches_uninterrupted_n8`), and non-finite mask/anchor rollback guards.
  - Full held-out `seed 44` recompute across all `10` arms reproduced `docs/selective-lwf-8night.md` to the digit across every night, revised-latest, obsolete, `S3`/`S4`, and reverted/learned column, and reconciled the `+11.07`, `-1.07`, and `-2.14 pp` cross-arm deltas.

## Audit Disclosures (`M1`, `M2`, `L1`–`L4`)
1. **Comparator baseline (`M1`):** Headline `S3`/`S4` gains (`+28.75 / +26.25 pp`) are relative to collapsed `Rolling Plain` (`32.50% / 37.50%`). Against `Online` (`45.00% / 70.00%`), `Selective Rolling` leads `S3` (`61.25%`) but trails `S4` (`63.75%`), and trails full replay (`Full CE Replay` `77.50% / 71.25%`).
2. **Selective Hybrid tradeoff (`M2`):** Cutting obsolete answers (`29/80 -> 6/80`, `7.50%`) comes at the cost of lower `N8 S3` (`57.50% -> 32.50%`) and `N6` overall accuracy (`69.75% -> 55.00%`, with `0%` `S3/S4` on `seed 44`), representing a consolidation-vs-stability tradeoff rather than a strict Pareto gain.
3. **Additional low notes (`L1`–`L4`):** `n=5` held-out seeds (`80` revised probes) omit confidence intervals (`1.07 pp` vs `Online` and `3.04 pp` vs `Dual-Anchor Plain` sit within seed variance); dev-to-held-out drops (`Selective Rolling 83.33% -> 76.79%`, `Selective Dual S4 91.67% -> 48.75%`) reflect 3-seed selection optimism; commit-level resume unit test uses a compact `ceonly` model; N5–N6 diagnosis table was audited structurally without separate re-execution.
