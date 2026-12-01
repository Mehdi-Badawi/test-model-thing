> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-permuted-bpb` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/temporal-wiki-format-agnostic` `fbaca61c`)*
> - **Commit SHA:** `2008cfc059feff27e6208a2eee7f280251833838` *(strict docs-only diff in `docs/temporal-wiki-permuted-bpb.md` over code/test freeze `5057e4bd358b41d19af7c7854d3d5739875431f8`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across all `15` commits in `experiments..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED WITH RESERVATIONS`** (`VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `3` non-blocking doc-level Low**, **`146 passed, 0 failed, 0 skipped in 226.87s (0:03:46)`** VPS CPU; author run `434.60s`; all `10` recorded SHA-256 digests verified on disk; all `40` per-seed rows, `3`-layout breakdown, `T0` means/SDs, and `43` dev-table rows independently reproduced)

# PR Title: Stress-test token-ID-agnostic salience micro-replay under permuted template layouts (`docs/temporal-wiki-permuted-bpb.md`)

## Summary & Held-Out (`5` Fresh Seeds `352, 363, 374, 385, 396`, `458.20s`) VPS CPU Results
- **Adaptive vs Fixed Salience Under Permuted Layouts:** At matched `1,800` slow updates per snapshot (`1,800` arrival + `3,600` auxiliary rows for salience arms & `Joint CE`; `Lead-Stratified` uses `792–820` arrival, `648–676` fact, and `323–341` prose rows):
  - **`Adaptive+prose`:** **`52.50 +/- 9.13%`** unchanged / **`47.50 +/- 3.73%`** revised / **`5.106`** unseen BPB / **`1.733`** learned BPB
  - **`Fixed`:** **`45.00%`** unchanged / **`44.17%`** revised / **`5.029`** unseen BPB / **`1.734`** learned BPB
- **Rank-#1 Diagnostic & Peak Payload:** Re-derived from source code at **`98/128`** adaptive vs **`24/128`** fixed rank-#1 answer rows (answer-row indices `3–11`, suffix lengths `1–10`; unique-max counting matches). Peak retained payload measured **`11,473 B`** (`224 x 35 + 3,598 + 35`), or **`8.848%`** of raw CE, **`18.201%`** of compact CE (`63,035 B`), and **`0.292%`** of Full KL (`3,926,180 B`), with **`84.3 MiB`** peak RSS.
- **Honest Missed Targets & Layout Tradeoffs (Disclosed Upfront):** Every held-out seed missed the target thresholds of `75%` unchanged, `65%` revised, and `3.5` unseen BPB (best single seed reached `66.67%`, `54.17%`, and `5.04`). Adaptive trailed `Fixed` on the answer-after-relation layout and incurred `+0.077` higher unseen BPB (`5.106` vs `5.029`).

## Independent Audit Verification & Non-Blocking Low Notes (`0` Crit / `0` High / `0` Med / `3` Low)
- **Independent Audit (`VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB`):** Verified all `10` SHA-256 digests on disk and independently reproduced every table row from `held-out.jsonl` (`40` per-seed rows, `3`-layout breakdown, `T0` means/SDs, and `43` dev-table rows). Leakage and full-vocabulary relabeling invariance are covered by the passing `146`-test suite.
- **`3` Non-Blocking Doc-Level Low Notes:**
  1. **`L1`:** The `98/128` vs `24/128` rank-#1 counts are implied by `hits[1] >= hits[0] + 32` in the test and reproducible from code, though not stored in a digested artifact.
  2. **`L2`:** The `+7.5 pp` `Adaptive` vs `Fixed` lead is directional rather than paired/significance-tested (per-seed unchanged deltas across `352, 363, 374, 385, 396` are `+25.0, -8.3, 0, +4.2, +16.7` pp; revised accuracy is higher in `4/5` seeds).
  3. **`L3`:** The "separate calculation" referenced in the Verification section (`line 186`) has no retained artifact on disk (independently re-run and verified during audit).

## Diff Scope & Verification
- **Post-Freeze Diff (`5057e4b..2008cfc`):** Touches ONLY `docs/temporal-wiki-permuted-bpb.md` (`git diff 5057e4bd358b41d19af7c7854d3d5739875431f8..HEAD -- src/ test/` is `0` bytes).
- **Full Pytest Suite (VPS CPU):** **`146 passed, 0 failed, 0 skipped in 226.87s (0:03:46)`** (`VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB`; author run `434.60s`).
- **Hygiene:** Clean working tree at `2008cfc059feff27e6208a2eee7f280251833838`, zero tracked `runs/` files, zero PII or local machine paths across tracked files/diffs/raw `runs/`, and GitHub noreply identity verified on all `15` commits in `experiments..HEAD`.
