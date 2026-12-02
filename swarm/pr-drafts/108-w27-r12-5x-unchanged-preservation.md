> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w27-r12-5x-unchanged-preservation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `edb3548483782cdd61d7edc86e47db864a28d959` *(docs-only report over freeze `e78bdc2d133dd02b4629525f9adf0b57634144b0`; direct parent `2cd7c4ba452caa9dd575b81019e60971fee413aa` [PR Draft #99](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/99-bpe-unlearning-trust-gate.md); `git diff --binary e78bdc2d133dd02b4629525f9adf0b57634144b0..HEAD -- src/ test/ scripts/` is `0` bytes; `0` `.local` emails across `16` commits ahead of `origin/experiments`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 5 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W27-R12-PRESERVATION`, `claudeAgent/claude-sonnet-5-5`, **`185 passed in 322.92s (0:05:22)`** VPS Linux CPU; author `R-W27-NEON-R12-5X-UNCHANGED-PRESERVATION` `185 passed in 298.11s (0:04:58)` pre-freeze & `185 passed in 247.61s (0:04:07)` post-freeze Host R WSL1 CPU; `6/6` LF freeze SHA-256 digests verified)

# PR Title: Wave 27 `R12b`: Closing `R12` `5x` Unchanged-Fact Recall Dip via Causal Floor & Unchanged Teacher-KL Anchoring (`docs/w27-r12-5x-unchanged-preservation.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `(26501, 26512, 26523, 26534, 26545)`, `O_EXCL` Lock `runs/held_out_w27_r12_preservation.lock`)
Building on Wave 25's `R12` Active Unlearning & Metadata Quorum Gate ([PR Draft #99](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/99-bpe-unlearning-trust-gate.md)), `R12b` targets `R12`'s honest negative: a `-5.9` to `-14.4 pp` unchanged-fact recall dip vs `R11` at `5x` density. `PreservationSleep` (`src/tmt/runtime/distraction_preservation.py`) combines causal `self.gate.superseded` splitting with exact rational unchanged replay floors (`sleep_floor = 2/3`, `wake_floor = 1/1`), dedicated `strat_rng` epoch queues (`<= 889 B` vs `2,048 B` cap, `0` floor violations), and unchanged `FocusTeacher` KL anchoring (`kl_weight = 2.0`) calibrated strictly on dev seeds `(11, 22, 33)` at matched `4,800`/`9,600` optimizer steps and equal `replay_pool_bytes`.

| Regime | 5x Unch `R11 / R12 / R12b-Pres` (%) | 5x `Δ R12b−R11` (pp) | 10x Unch `R11 / R12 / R12b-Pres` (%) | 10x Obs `R11 / R12 / R12b-Pres` (%) | 10x Rev `R11 / R12 / R12b-Pres` (%) | 10x Novel (`R12b-Pres`, %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `contested-fresh` | `91.41 / 93.28 / 94.22` | `+2.81` | `91.88 / 87.81 / 98.91` | `53.44 / 1.25 / 1.56` | `33.75 / 85.31 / 95.31` | `97.19` |
| `contested-repeated-stale` | `82.97 / 81.56 / 84.38` | `+1.41` | `96.41 / 92.34 / 98.44` | `55.62 / 3.12 / 2.81` | `35.31 / 86.56 / 90.31` | `93.12` |
| `persistent-single` | `83.75 / 80.78 / 88.75` | `+5.00` | `94.53 / 91.09 / 95.78` | `54.37 / 3.75 / 3.75` | `34.38 / 84.06 / 85.62` | `91.88` |
| `persistent-answer` | `92.03 / 93.28 / 93.44` | `+1.41` | `98.44 / 96.88 / 97.66` | `52.50 / 2.19 / 0.94` | `41.56 / 92.50 / 94.69` | `96.88` |
| `false-high-spoof-1pct` | `87.34 / 80.78 / 88.75` | `+1.41` | `96.88 / 91.09 / 95.78` | `72.81 / 3.75 / 3.75` | `21.56 / 84.06 / 85.62` | `91.88` |
| `unsigned-genuine-20pct` | `94.69 / 96.25 / 95.16` | `+0.47` | `93.28 / 94.53 / 93.44` | `59.06 / 17.81 / 21.88` | `31.87 / 71.56 / 74.69` | `97.19` |

- **Criterion 1 (`<= 2.0 pp` `5x` unchanged dip vs `R11`): Point-estimate achievement (Holm power caveat).** `R12b-Preserve` stayed above `R11` in all `6/6` regimes at `5x` (`+0.47` to `+5.00 pp`) and within `<= 2.0 pp` at `10x` (`-1.09` to `+7.03 pp`), lifting `5x` unchanged recall by `+7.97 pp [3.35, 12.59]` vs `R12` in `persistent-single` (`nominal p = 0.0087`, `48`-test family Holm `0.419`; none of the unchanged contrasts survive family Holm at `n = 5`).
- **Criterion 2 (`<= 2.0%` `10x` obsolete rate): Honest partial miss.** Met `<= 2.0%` in `contested-fresh` (`1.56%`) and `persistent-answer` (`0.94%`), while reaching `2.81%` (`contested-repeated-stale`) and `3.75%` (`persistent-single`, `false-high-spoof-1pct`) — `5`-regime mean `2.56%` vs `R12` `2.81%` and `R11` `57.75%` (all `6` regimes survive family Holm `p <= 0.0084` vs `R11`). Tradeoffs surviving family Holm vs `R12`: slower `5x` unlearning on `contested-repeated-stale` (`+16.25 pp` obsolete `p = 0.0397`, `-23.44 pp` revised `p = 0.0112`) and `-10.00 pp` lower `10x` stripped target revised recall (`10.00%` vs `20.00%`, `p = 0.0426`).
- **Criterion 3 (Invariants & Safety): Achieved.** `0` wrong/stale pooled writes everywhere, `190/190` & `380/380` spoofed writes, `160/160` & `320/320` stripped writes, `0` floor violations, `0.0` 4-cycle permutation leakage across all `120` cells.

## Honest Limitations & Non-Blocking Audit Findings (`0 Critical / 0 High / 0 Medium / 5 Low`)
1. **Low (`L1` — Wording imprecision on `R12` comparison):** `docs/w27-r12-5x-unchanged-preservation.md` states `R12b-Preserve` *"matched or beat `R12`"* on `10x` obsolete rate in clean/spoofed regimes, whereas `contested-fresh` was `1.56%` vs `1.25%` (`+0.31 pp`), and omits the stripped `-37.2 pp` figure from the `-50.6` to `-69.1 pp` parenthetical range (fixed/noted right beside it in the sentence).
2. **Low (`L2` — Regime double-counting):** Because the Trust Gate rejects spoofs, `persistent-single` and `false-high-spoof-1pct` yield identical rows for `R12`/`R12b`, so their `5x` `+7.97 pp` (`p = 0.0087`) reflects one underlying comparison counted in two table rows.
3. **Low (`L3` — Stripped-target attribution):** The report attributes stripped target revised loss to KL anchoring, yet `R12b-FloorOnly` (without KL) also drops (`6.25%` vs `15.00%` at `5x`), so the replay floor contributes alongside KL.
4. **Low (`L4` — Concurrent runner throughput note):** Arms executed across `5` concurrent spawn workers, so `upd/s` (`126.4–138.0` vs `124.7–138.5`) reflects shared host load; no throughput claim relies on it.
5. **Low (`L5` — Protocol-hygiene notes):** `2,048`-byte cap is fail-closed (`RuntimeError`, observed max `889 B`); `--resume-incomplete` exists as a CLI path around the lock until `complete.json` is written (unused here); zero-variance deterministic count contrasts report `p = 0` as documented.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`e78bdc2d133dd02b4629525f9adf0b57634144b0`)
- **Cross-Family Audit (`VPS-AUDIT-CLAUDE-W27-R12-PRESERVATION`):** **`PASS WITH FINDINGS` (`0/0/0/5`, `0` blockers)**, **`185 passed in 322.92s (0:05:22)`** VPS Linux CPU (`HEAD == edb3548483782cdd61d7edc86e47db864a28d959`, `0B` diff `e78bdc2d1..HEAD` in `src/ test/ scripts/`, prereg inside freeze commit, `0` `.local` emails, `0` tracked `runs/`). *(Untracked gitignored `runs/` artifacts on Host R were unavailable in VPS's fresh worktree.)*
- **LF Git-Blob SHA-256 Digests (`git show e78bdc2d133dd02b4629525f9adf0b57634144b0:<path> | sha256sum`):**
  - `docs/w27-r12-5x-unchanged-preservation-preregistration.md`: `9b03620408e942a040862f04570fe50c43623c4109924e5d8a6a2b4d153df175`
  - `scripts/run_w27_r12_preservation.py`: `ddf0d83e8d5744bfa00e4db50f31c16ce8082ac296ebcdbd877672933ed064d3`
  - `src/tmt/runtime/distraction_preservation.py`: `8850ed9010290899d1a6cc6ea880d259c5ebb7f948af990644988ca14e823aaa`
  - `src/tmt/runtime/distraction_preservation_report.py`: `6292e98dc872036ecbaa4e38a049c9518749a9d90cdcd1f5ced488675b759224`
  - `src/tmt/runtime/distraction_sleep.py`: `f901e7e0dc23db312d1ea4851942c2bd32c0fde4945d7fd3e7862bf077a5d8d0`
  - `test/runtime/test_w27_r12_preservation.py`: `764e843f722677b749d097911df3298a845e4d6cb9ba8eab57257e55a54867e0`
