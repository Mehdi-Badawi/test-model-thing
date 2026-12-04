> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `04ba40bcf7e4bfbad7328969bef851fc793cf486` *(direct-child freeze `903a70c054ea6036a6d589578cf373a5be65beb6` on `origin/mehdi/research-showcase` @ `a727d0f7bd3fee62075cf13c8da885d647fe8e66`; `6` Wave 56 files added, `1`-file report-only freeze diff, `0` Showcase edits; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 4 Low`, `9/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W56-D41-I48-D52-BPE-RESHEAD-ZERO-POS-CUE-SYMMETRY`, `mcp:23bb9504-baa8-4ae9-b526-7babae65a1d3`, `claudeAgent/claude-sonnet-5-5`, **`3490 passed in 965.07s (0:16:05)`** natively on Linux VPS CPU with `0` failures and `0` skips — confirming `test_optimizer_traces_once` passes natively on VPS — plus `238 passed in 56.56s` under `umask 0077` & `238 passed in 55.47s` under `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: Normalized Keys, Orthogonal Slot Init & Lag Curriculum vs Supervised Reference in Real `V = 1,025` BPE + Tied `ResHead` Under Zero Positional Cues (`34.62%` Combined vs `100.00%` Oracle, `n = 8`)

## Summary & Held-Out Results (`(9994001, 9994012, 9994023, 9994034, 9994045, 9994056, 9994067, 9994078)`, `n = 8`, `df = 7`, `1,524.62 s`)
Wave 56 (`feat/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry`) tests whether unit-normalized keys + orthogonal slot basis initialization (`normkey_ortho`), an exchangeable lag curriculum (`lag_curriculum`), or their combination (`normkey_curriculum`) breaks the zero-delimiter AND zero-positional-cue symmetry barrier in real `V = 1,025` BPE (`768` merges, lags `16–156`, `3,374` scored bytes, `1,463` targets / `1,474` total tokens, training-only add-0.5 unigram `4.864044 BPB` / contextual bigram `4.089213 BPB`; two workers `nice 10`):
1. **Honest Negative Result — Combined Arm Missed the Preregistered `>= 65%` Joint Criterion:** `reshead_s16_normkey_curriculum` averaged **`34.62% ± 26.41 pp`** beyond-window recall with **`7/8`** collapses (`< 40%`; only seed `9994045` succeeded at `927/928 = 99.89%`) and **`3.3912 ± 0.0610 BPB`** (`90%` paired prose upper endpoint `+0.071440 > +0.05` vs `reshead_s16_baseline`). Paired beyond-window gains over `reshead_s16_baseline` (`+3.06 pp`) and `pure_gdn_untied` (`+9.83 pp`) both had **`Holm p = 1.0`** (`raw p = 0.809` / `0.333`), as did every label-free recall contrast across the 72-test recall family.
2. **Individual Interventions Remain Bimodal (`7/8` or `8/8` Collapses):** `reshead_s16_lag_curriculum` averaged `34.21% ± 26.59 pp` (`7/8` collapses; `9994045` hit `928/928 = 100.00%`), `reshead_s16_baseline` averaged `31.57% ± 18.53 pp` (`7/8` collapses; `9994067` hit `713/921 = 77.42%`; prose `-0.1428 BPB` better than `pure_gdn_untied`, `p_holm = 0.0196`), `reshead_s16_normkey_ortho` collapsed on **`8/8`** seeds (`25.09% ± 0.87 pp`), and `pure_gdn_untied` collapsed on **`8/8`** seeds (`24.79% ± 0.70 pp`, `3.5269 BPB`).
3. **Supervised Oracle Confirms Architecture Capacity (`100.00%` / `0/4,096` Stale):** `sup_inplace_s16_reshead` recovered **`7,417/7,417 = 100.00% ± 0.00 pp`** beyond-window queries (`0/8` collapses, `0/4,096` Stale-4 errors, `3.3577 ± 0.0400 BPB`), outperforming Combined by **`+65.38 pp`** (`Holm p = 0.0135`) and `-22.39 pp` on Stale-4 (`Holm p = 0.0144`), isolating the bottleneck from model capacity to unsupervised write/routing convergence across seeds. *(Per report disclosure, the oracle also bundles exact lexical writes, auxiliary labels, a distinct read rule, and full-lag training from step 0.)*

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | Params (Total / BB) | `16-24` | `25-64` | `65-104` | `105-156` | Beyond-Window (`± SD`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`± SD`) | Seeds `<40%` | State (Att / Rec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pure_gdn_untied` | `31,087 / 1,334` | `25.18%` | `25.03%` | `24.35%` | `24.93%` | `24.79% ± 0.70 pp` | `24.66%` | `25.71%` | `49.66%` | `3.5269 ± 0.0792` | `8/8` | `0 / 448 B` |
| `reshead_s16_baseline` | `17,268 / 1,739` | `30.56%` | `32.45%` | `31.44%` | `30.50%` | `31.57% ± 18.53 pp` | `30.79%` | `24.15%` | `53.15%` | `3.3841 ± 0.0731` | `7/8` | `2,168 / 156 B` |
| `reshead_s16_normkey_ortho` | `17,525 / 1,996` | `21.01%` | `25.43%` | `24.46%` | `25.32%` | `25.09% ± 0.87 pp` | `24.56%` | `25.49%` | `49.54%` | `3.4034 ± 0.0687` | `8/8` | `2,168 / 156 B` |
| `reshead_s16_lag_curriculum` | `17,268 / 1,739` | `34.15%` | `34.92%` | `33.58%` | `33.86%` | `34.21% ± 26.59 pp` | `34.18%` | `23.02%` | `55.71%` | `3.3841 ± 0.0405` | `7/8` | `2,168 / 156 B` |
| `reshead_s16_normkey_curriculum` | `17,525 / 1,996` | `34.97%` | `34.48%` | `34.78%` | `34.60%` | `34.62% ± 26.41 pp` | `34.45%` | `22.39%` | `56.05%` | `3.3912 ± 0.0610` | `7/8` | `2,168 / 156 B` |
| `sup_inplace_s16_reshead` | `17,268 / 1,739` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00% ± 0.00 pp`** | **`100.00%`** | **`0.00%`** | **`100.00%`** | **`3.3577 ± 0.0400`** | **`0/8`** | `2,176 / 156 B` |

## Cross-Family Audit & Disclosures (`PASS WITH FINDINGS`, `9/10`, `0/0/0/4`)
- **Non-Blocking Audit Findings (`4` Low, `0` Critical/High/Medium):**
  1. `_audit_exact_payload()` discards authenticated rows from `audit_journal(evidence=True)` and calls `_read_journal_file()` a second time (fail-closed because rebuilt payload embeds the second read's SHA-256 and requires byte equality with `published`).
  2. Audit reconstruction shares `registered_decisions`, `student_t_critical`, `gates_from_counts`, and `student_t_tail` with the runtime rather than independently reimplementing the decision predicate; independent pure-Python audit recomputation agreed completely.
  3. `_verify_report_digests` returns without error if the committed report is absent from `HEAD` (to permit pre-report audit runs) and pins `HEAD` rather than a fixed SHA.
  4. Stale `band_of` docstring still says `"None outside lags 2 through 156"` while `MIN_LAG` is `16`.
- **Audit Verification:** `VPS-AUDIT-CLAUDE-W56` independently verified direct-child freeze `903a70c0` on `a727d0f7`, `1`-file report-only freeze diff, `6`-file Showcase diff, `6/6` LF digests (`0` CR), BPE refit & held-out counts, pure-Python Student-t / Holm & `+0.07144` prose upper endpoint checks, `238 passed in 56.56s` (`umask 0077`), `238 passed in 55.47s` (`umask 0022`), and **`3490 passed in 965.07s (0:16:05)`** natively on Linux VPS CPU (`0` failures, `0` skips — confirming Host R's `test_optimizer_traces_once` failure is WSL1-specific).

## Verified LF SHA-256 Manifest (`04ba40bcf7e4bfbad7328969bef851fc793cf486`)
- **Freeze Commit:** `903a70c054ea6036a6d589578cf373a5be65beb6` (direct child of Showcase `a727d0f7bd3fee62075cf13c8da885d647fe8e66`).
- **Held-Out Artifacts (Host R untracked in `/var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry`, Holm max abs error `4.44e-16`):**
  - `held_out.rows.jsonl`: `f14999a2ce7167db7257481ca5c6d45f4886adb366f0ae51b2401b4cb83e8c88`
  - `held_out.json`: `084ea17e04c95a2c94e466f6c52d59c147d725cbedd489e7631131bfb78477a2`
- **Tracked HEAD Files (`04ba40bcf7e4bfbad7328969bef851fc793cf486`, LF-normalized SHA-256, `0` CR):**
  - `docs/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry-prereg.md`: `0a26d97e3beaf289889ab64f2564cd59d9e12f92aee78f95246c6fbc7aef5112`
  - `docs/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry.md`: `3b0a68a41ef99769ff762db48d558918086d5097070c1a76d8e70719e99150d7`
  - `scripts/run_w56_bpe_reshead_zero_pos_cue_symmetry.py`: `19bd0ed67b6067f99c59cc061495b254d90cec94acd968b29dce2d353bfcede5`
  - `src/tmt/model/w56_bpe_reshead_zero_pos_cue_symmetry.py`: `d273c5d03e9a0a96b96e4f5ed3da74c9a63bf77c665be09b6ce7c21dc34526bc`
  - `src/tmt/runtime/w56_bpe_reshead_zero_pos_cue_symmetry.py`: `8c40b75e430f6d2f62c91f5822d0f0810f61f1dbe596e0bf8689c62c80e646a7`
  - `test/runtime/test_w56_bpe_reshead_zero_pos_cue_symmetry.py`: `729b1b8dba544e8261a654b756950a4fd54c947dad9f837a867b2870edbd9ef1`
