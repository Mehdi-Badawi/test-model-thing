> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/multisession-recency-balanced` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/multisession-origin-anchor` `ecd470b`)*
> - **Commit SHA:** `98217f2af03fe083fab060702682444ae8829452`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium / 4 Low)

# PR Title: Add 50/50 recency-balanced stratified sleep schedule for 4-night continual learning

## Summary
- Adds `recency_update_counts` (`N1: [64, 0, 0, 0]`, `N2: [32, 32, 0, 0]`, `N3: [16, 16, 32, 0]`, `N4: [11, 11, 10, 32]`), allocating 50% of fixed 64-update sleep budgets to the newest session and splitting the remaining 50% across prior sessions.
- Adds `ce_replay_recency_50_50`, `sleep_origin_kl_recency_50_50`, and `sleep_dual_anchor_kl_recency_50_50` evaluation arms plus documentation in `docs/multisession-recency-results.md`.

## Diff Scope vs `experiments`
- 10 files changed (`.py` and `.md` only, including `docs/multisession-recency-results.md`). `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `127 passed in 93.90s` (independent CPU audit).
- **Exact Budget, Isolation & Resume Verification:**
  - `132` arm-nights across all 3 seeds (`11, 22, 33`) executed exactly `64` slow updates per night with `0` held-out wrapper leaks.
  - `--through-night 2` followed by `--resume` produced exact metric equality across all `132` night records (ignoring wall seconds) and bit-identical bytes across all `33` checkpoint pairs (`1,044` tensors, `0` mismatches) across all 3 seeds.
- **Night-4 Results (`seeds=[11, 22, 33]`, 16-item probes):**
  - `sleep_origin_kl_recency_50_50`: `S1 45.83% / S2 52.08% / S3 72.92% / S4 70.83%` (`S1–S3` mean `56.94%`, all-4 mean `60.42%`, punctuation `96.87%`) — recovers `S4` plasticity by `+25.00 pp` over stratified surprise-gated origin-KL (`45.83%`) and `+20.83 pp` over uniform stratified origin-KL.
  - `sleep_dual_anchor_kl_recency_50_50`: `S1 56.25% / S2 45.83% / S3 72.92% / S4 64.58%` (`S1–S3` mean `58.33%`, all-4 mean `59.90%`, punctuation `96.27%`).

## Transparent Framing Notes (Low L1–L4)
- Flat-reservoir `CE Replay` still holds the highest all-4 mean (`64.06%`) and ties for highest non-Online `S1–S3` mean (`62.50%`), while `sleep_origin_kl_recency_50_50` trades `-3.47` to `-5.56 pp` on `S1–S3` (`56.94%` vs `60.42–62.50%`) to lift `S4` (`70.83%`, ±`14.43%` SD) on a 3-seed / 16-item probe grid.
