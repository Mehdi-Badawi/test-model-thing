> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/meta-titans-3tier-sleep` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-episodic-meta` `9ca1ced`; squash-merge recommended before upstream open)*
> - **Commit SHA:** `a21212ebbdced7bfba67a48e7fa91961c2893c37`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 4 Medium / 5 Low)

# PR Title: Add global gradient clipping for meta-unrolled Titans and Tier-2 M -> Tier-3 Sleep consolidation

## Summary
- Adds global gradient clipping (`1.0`) to meta-unrolled Titans episodic training, raising 3-seed (`11, 22, 33`) 32-distractor frozen-slow-weight recall from `77.41 ± 26.33%` to `85.16 ± 15.34%` (`94.92%, 93.07%, 67.48%`) and isolating weight initialization (vs data stream order) as the cause of Seed 33's variance.
- Adds `python -m tmt titans-consolidate` (`64` slow updates, `32` queries/update, morning probes reset `M=0` with Titans disabled, zero held-out wrapper leakage, atomic non-finite rollback verified): Scoped Entity-Embedding Sleep KL transferred `+38.54 ± 17.77 pp` (`62.50 ± 15.39%` clipped) with exact `0.0` prior-logit drift across disjoint entity IDs.

## Diff Scope vs `experiments`
- Stacked on `9ca1ced` adding meta-clipping, `titans-consolidate` consolidation/pretraining modules, and consolidation unit tests while cleaning parent environment lines in `README.md`. `LICENSE.md` untouched (MIT).

## Verification
- **Full Pytest Suite:** `115 passed in 41.23s` (independent CPU audit).
- **Independent Audit Probes:**
  - Confirmed zero wrapper leakage, exact `64` slow updates per trained arm, fresh-state `M=0` morning evaluation, independent init-vs-stream decoupling (`init 33 / stream 11`: `43.16% -> 67.48%` clipped vs `init 11 / stream 33`: `94.34% -> 94.92%`), bit-identical `array_equal` prior logits under disjoint scoped entity updates, and atomic rollback on non-finite replay logits or updates.

## Transparent Pre-Upstream Action Items (Audit M1–M4, L1–L2)
- Squash-merge the stack (or rewrite `9ca1ced`) before opening publicly so earlier ancestor commit messages/diffs do not retain environment-specific instructions (`M1`).
- Frame KL consolidation transparently against teacher ceilings (`68.2%` wake teacher vs label-supervised `online`/`ce_replay`), note high 3-seed SD (`~25 pp`), add an explicit entity-ID disjointness assertion + note untied encoder/decoder weights, and strip UTF-8 BOMs from the 5 new Python files.
