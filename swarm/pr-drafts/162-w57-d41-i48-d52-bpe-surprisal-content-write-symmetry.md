> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `673b4c94d237395912a3d5fe76d390109107b2ff` *(parent `78ea9f1c9834f39aa18fd9979e056c20fd2f71d0`, freeze `b89581c6900ac28f3603868254c5688a95a8000d`, Showcase base `a727d0f7bd3fee62075cf13c8da885d647fe8e66`; exact `6`-file Showcase diff `+4,037`, exact `1`-file `+6/-2` docs closure diff vs `78ea9f1c`, `0`-byte freeze diff across all 5 frozen files; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 4 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W57-D41-I48-D52-BPE-SURPRISAL-CONTENT-WRITE-SYMMETRY`, `mcp:6ed24dd3-83e7-4cfc-b264-dbf31f34e2b0`, `claudeAgent/claude-haiku-5-5 medium`, **`3522 passed in 1052.17s (0:17:32)`** natively on Linux VPS CPU with `0` failures and `0` skips — confirming `test_optimizer_traces_once` passes natively on Linux CPU — plus `270 passed in 111.36s (0:01:51)` under `umask 0077` & `270 passed in 117.86s (0:01:57)` under `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: Strictly-Causal Self-Surprisal Write-Gating & Content-Addressed Soft Overwrite in Real `V = 1,025` BPE + Tied `ResHead` Under Zero Positional Cues (Under-Budgeted Negative Test at `325` Updates, `n = 8`)

## Summary & Held-Out Results (`(9995001, 9995012, 9995023, 9995034, 9995045, 9995056, 9995067, 9995078)`, `n = 8`, `df = 7`, `1,864.27 s <= 2,400 s` vs `1,908.94 s` Projection, `325` Updates/Arm)
Wave 57 (`feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry`) evaluates strictly-causal `stop_gradient` self-surprisal write-gating (`4,105` float32 persistent bytes, keeping trainable parameters fixed at `17,268` / `1,739` backbone) and label-free content-addressed soft overwrite in real `V = 1,025` BPE (`768` merges `cabf81e4...d2eaac`, `3,374` UTF-8 bytes / `1,463` scored targets / `1,474` total tokens, training-only add-0.5 unigram `4.864044` / bigram `4.089213` BPB; key-blind full `992/3709` = `26.75%`, cutoff `1012/3709` = `27.28%`, max untrained `32.71%`; `0.0` float32/float64 future-token perturbation on the measured surprisal signal):
1. **Honest Under-Budgeted Negative Result (`M1` Closed at `673b4c94`):** At the dev-selected `325`-update cap (wall-time constrained to modeled `<= 1,900 s`), **none of the label-free arms learned beyond-window recall above chance**: both `pure_gdn_untied` (`24.73%`) and `reshead_s16_baseline` (`24.87%`), like all three interventions (`reshead_s16_surprisal_write` `24.69%`, `reshead_s16_content_overwrite` `24.88%`, `reshead_s16_surprisal_content` `25.12%`), had **`8/8` collapses** (`< 40%`) near 25% chance (`Holm p = 1` across all 72-test recall comparisons against the baselines). None of the interventions met the preregistered joint criterion. This under-budgeted negative test cannot determine whether surprisal write-gating or content-addressed soft overwrite helps or fails at Wave 56's `900`-update horizon, nor can it falsify Wave 56's `900`-update results.
2. **Prose & Supervised Oracle Reference:** Paired one-sided 90% prose BPB upper endpoints vs `reshead_s16_baseline` were `+0.057833` (Missed `<= +0.05`) for Surprisal, `+0.033641` (Pass) for Content, and `+0.031152` (Pass) for Combined; recall gains vs `reshead_s16_baseline` were `-0.1871 pp` (`p = 1`), `+0.0029 pp` (`p = 1`), and `+0.2430 pp` (`p = 1`). Meanwhile `sup_inplace_s16_reshead` recovered **`7,429/7,429`** (`100.00%`) beyond-window queries with **`0/4,096` (`0.00%`)** Stale-4 predictions (`+74.88 pp` / `+74.883818 pp`, `Holm p = 7.91e-15` vs Combined; `3.39744 BPB`; `0/8` collapses).

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | Params (Total / BB) | `16-24` | `25-64` | `65-104` | `105-156` | Beyond-Window (`25-156`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (SD) | Seeds `<40%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087 / 1,334` | `25.08%` | `25.13%` | `23.15%` | `26.00%` | `24.73%` | `24.68%` | `25.98%` | `49.80%` | `3.42721 (0.04989)` | `8/8` |
| `reshead_s16_baseline` | `17,268 / 1,739` | `25.36%` | `25.81%` | `23.51%` | `25.05%` | `24.87%` | `24.90%` | `24.39%` | `50.46%` | `3.40789 (0.04534)` | `8/8` |
| `reshead_s16_surprisal_write` | `17,268 / 1,739` | `25.70%` | `25.69%` | `23.65%` | `24.43%` | `24.69%` | `24.93%` | `25.20%` | `50.15%` | `3.42799 (0.06413)` | `8/8` |
| `reshead_s16_content_overwrite` | `17,268 / 1,739` | `25.78%` | `24.99%` | `23.89%` | `25.80%` | `24.88%` | `24.90%` | `25.24%` | `50.27%` | `3.41242 (0.04576)` | `8/8` |
| `reshead_s16_surprisal_content` | `17,268 / 1,739` | `25.04%` | `26.11%` | `23.70%` | `25.13%` | `25.12%` | `24.93%` | `25.39%` | `49.46%` | `3.41316 (0.03974)` | `8/8` |
| `sup_inplace_s16_reshead` | `17,268 / 1,739` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`100.00%`** | **`3.39744 (0.02406)`** | **`0/8`** |

## Cross-Family Audit & Disclosures (`PASS WITH FINDINGS`, `9/10`, `0/0/0/4`)
- **Remediation & Re-Audit Closure:** Following `VPS-AUDIT-CLAUDE-W57` (`78ea9f1c`), `R-W57-FIX-TERRA-M1-DOCS` (`673b4c94`) pushed an exact `1`-file `+6/-2` docs closure commit closing `M1` (`325`-update under-budgeted framing at lines 3 & 36), `L2` (`3522 passed in 1024.96s` VPS CPU verification line), and `L3` (prose BPB rounding note) with a `0`-byte freeze diff vs `b89581c6`. Cross-family `VPS-REAUDIT-CLAUDE-W57` (`claudeAgent/claude-haiku-5-5 medium`) verified `673b4c94`/`78ea9f1c`/`b89581c6`/`a727d0f7` provenance, `6/6` LF digests, `0` CR, `0` BOM, `0` `.local`/`Co-Authored-By`, `0` altered tables/hashes, `270 passed` under `umask 0077` (`111.36s`) and `umask 0022` (`117.86s`), and **`3522 passed in 1052.17s (0:17:32)`** (`0` failed, `0` skipped) natively on Linux VPS CPU.
- **Remaining Non-Blocking Findings (`4` Low, `0` Critical/High/Medium):**
  1. `L1`: Collapse threshold (`beyond_window < 0.40` in `scripts/run_w57_bpe_surprisal_content_write_symmetry.py:68-70`) is not restated in the summary prose.
  2. `L2`: `"near 25% chance"` names only the unconditional rate rather than the prereg's conditional Bayes baselines (`27.63%` empirical / `27.68%` exact; all held-out arms fall below both).
  3. `L3`: `"dev-selected"` omits the prereg criterion picking `325` as the largest multiple of `25` with modeled wall time `<= 1,900 s`.
  4. `L4`: The prose rounding note (line 288) states `6` decimal places while the main held-out summary table (line 17) displays `5` decimals.

## Verified LF SHA-256 Manifest (`673b4c94d237395912a3d5fe76d390109107b2ff`)
- **Freeze Commit:** `b89581c6900ac28f3603868254c5688a95a8000d` (on Showcase `a727d0f7bd3fee62075cf13c8da885d647fe8e66`; prior report commit `78ea9f1c9834f39aa18fd9979e056c20fd2f71d0`).
- **Held-Out Artifacts (Host R untracked, Holm max abs error `3.33e-16`, Student-t CI max abs error `3.11e-14`):**
  - `journal_sha256`: `3d34a7cfc226c9d6ae7767533d121116ce4cc174f229d8b9690a3485cfcafba8`
  - `payload_sha256`: `113aa67177d66d7d8cbf40ab417bb427084cf624813b06e303da2f22a161e4ac`
  - `controls_sha256`: `1a5e1d0b43097454cfbec65bef5c32778321eb81302948620412d975cb8d2e4b`
  - `dev_sha256`: `8039ce500fbbbc6d593219629710b923a5824c67229460730a5a56c989f7ff30`
  - `key_blind_sha256`: `84737e6942ed8ba6a3e0c9ecd44f776ff8112c3463edcf8e2d466cef806d6a3c`
  - `merges_sha256`: `cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac`
  - `training_prose_sha256`: `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`
  - `scoring_prose_sha256`: `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`
- **Tracked HEAD Files (`673b4c94d237395912a3d5fe76d390109107b2ff`, LF-normalized SHA-256, `0` CR, `0` BOM):**
  - `docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry-prereg.md`: `c26a2b23516781a601a5cbc9530d70df5e362482382f93ecd637e2a2ada2b0c8`
  - `docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md`: `23da231e4ba26c41a9becb86e93def9797db7e0ab3e67bd91877a6c49ca36c20`
  - `scripts/run_w57_bpe_surprisal_content_write_symmetry.py`: `334d67567bf08ce87be9f2b808de7e88215a43ee9b5abe2008bb2c4500a8afb2`
  - `src/tmt/model/w57_bpe_surprisal_content_write_symmetry.py`: `93b026fe82eb9c88739959c99e23bd9d89681698594f0c12a618470e28ab5333`
  - `src/tmt/runtime/w57_bpe_surprisal_content_write_symmetry.py`: `d78706c6e60b8ada5b1540a1e7ec9dca144228c6acee9531b77d3d795189f884`
  - `test/runtime/test_w57_bpe_surprisal_content_write_symmetry.py`: `f76f3706430a6b75a50a8d843eb837a734be29b14f4fcf315066a9a2c667ab72`
