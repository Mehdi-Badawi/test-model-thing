> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w31-d52-unsupervised-code-distractors` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `e9b306519934a67a6a0d92c359685699c4540ff7` *(docs-only disclosure remediation over `c7ffcb18076db2485b255a309c7b7c2699884053` / `e5a3a6371fa072ce1749911d4a48530430d44adb` and freeze `46e3c4406f04818a00d08b73b36b38afadaa9a6e`; `git diff --binary 46e3c4406f04818a00d08b73b36b38afadaa9a6e..HEAD -- src/ test/ scripts/ docs/w31-d52-unsupervised-code-distractors-prereg.md` is `0` bytes; `213/213` table rows byte-identical; pre-note LF SHA-256 `53646a658800d3b8d0e6ee50ff67530f1e2bd6121bdde05a8c0d11f8090b5467`; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W31-D52-UNSUPERVISED-DOCS`, `claudeAgent/claude-sonnet-5-5`, **`368 passed in 50.22s`** VPS Linux CPU; author `R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS` **`368 passed, 0 failed, 0 skipped`** Host R WSL1 `Ubuntu`)

# PR Title: `D#52`: Label-Free Sparse Writes Suppress Code-Distractor Flooding (`0.32%`), Revealing Unsupervised Reader Collapse (`n = 8`)

## Summary & Held-Out Results (`(33101..33178)`, `n = 8`, `df = 7`, `0.2374%` parameter spread)
Additive Wave 31 benchmark (`src/tmt/model/w31_unsup_salience_sparse.py`, `src/tmt/runtime/w31_unsup_code_distractors.py`, `scripts/run_w31_unsup_code_distractors.py`, `test/runtime/test_w31_unsup_code_distractors.py`) testing whether removing all supervised definition/address annotations (present in the supervised Wave 31 run `24327c85`) still suppresses synthetic code-snippet distractor writes under `0.00 / 0.15 / 0.40` code ratios:

- **Code Admission & Bank Retention (`0` Explicit Labels):**
  - The label-free sparse arm admitted **`941 / 290,351`** pooled code-origin offers across nonzero loads (**`335 / 97,980 = 0.34%`** at `0.15`; **`606 / 192,371 = 0.32%`** at `0.40`), well below `salience` (`1,451 / 97,980` at `0.15`; `3,259 / 192,371 = 1.69%` at `0.40`) and `ordinary overwrite` (`14,023 / 97,980 = 14.31%` at `0.15`; `28,291 / 192,371 = 14.71%` at `0.40`).
  - Displaced **`0`** definition values via code writes (vs `1,759` displaced by `salience` and `180` by `ordinary overwrite` at `0.40`), wrote **`100.00% (71,138 / 71,138)`** eligible definition values, and held targets in **`1,151 / 1,536` (`74.93%`)** K=16 probes and **`1,403 / 1,536` (`91.34%`)** revised probes at `0.40` (code occupied `1.20%` of filled sparse slots vs `1.91%` / `7.29%`).
- **Joint Recall Criterion Missed (Honest Negative Readout Finding):**
  - Despite retaining the target in `74.93%` / `91.34%` of `0.40` probes, four-choice accuracy given a retained hit was only `28.76%` (`K = 16`) and `25.87%` (`revised`), yielding overall recall of **`27.67%` (`K = 16`)** and **`25.78%` (`revised`)** at `0.40` (missed `90%` preregistered floor; vs `ordinary overwrite`: `-4.56 pp [-18.21, +9.09]` `K = 16` and `-9.83 pp [-30.09, +10.43]` `revised`, both `p_holm = 1`).
  - Seed concentration: `ordinary overwrite`'s average `10.22–11.52 pp` revised lead over `salience` was driven almost entirely by outlier seed `33134` (`92.19–94.27%` revised recall, contributing `8.20–8.53 pp` of the mean gap; seed `33101` `29.69–34.90%`; all `6` overwrite-vs-salience Holm contrasts have `p_holm = 1`).
  - Note on downstream follow-up: Waves 32 (`ff30e96f`) and 32b (`b8aa6291`) isolate and resolve this writer-vs-reader bottleneck without positional priors.

## Scope Disclosures & `2` Non-Blocking Low Notes (`M1-M2` & `L1-L3` Closed)
- **`M1` / `L1` / `M2` / `L2` / `L3` closed in `docs/w31-d52-unsupervised-code-distractors.md`:**
  - Discloses the stream-end positional prior (`byte_weights` multiplies non-padding target weights by `1 + 32*exp(-d/12)`, reaching `33x` on the last byte, `~13x` at `d = 12`, `~5x` at `d = 24` over `?Kv` queries) shared by all arms, plus sparse-only write-budget and `raw_cache_loss` induction losses, `33134` / `33101` seed behavior across all `6` Holm contrasts, comma-formatted `1,759`, and `frozen_identity` digest behavior.
- **Residual `2` Non-Blocking Low Notes (`VPS-REAUDIT-CLAUDE` `03130557`):**
  1. `raw_cache_loss` (`w31_unsup_code_distractors.py:301`) also multiplies by `byte_weights(target)` (`byte_weights(target) * any(matches)`), so the sparse-only cache loss shares that same stream-end weighting.
  2. Quoted step-batch parity `8.34e-7` to `8.94e-7` applies to `aligned_init=True` (unaligned runs span `6.63e-7` to `8.94e-7`, all far below the `1e-5` tolerance).

## LF-Normalized SHA-256 Digest Manifest (`46e3c4406f04818a00d08b73b36b38afadaa9a6e`, `5/5` Verified)
- `src/tmt/model/w31_unsup_salience_sparse.py`: `25300a3270092281e8b07269b30a62c2bc6f9394eaac07a7b755492399f9fd03`
- `src/tmt/runtime/w31_unsup_code_distractors.py`: `b39ca09ee360561dd0ba2b20efacd46e70fe2d22494eb350ec485e67ebbe36ff`
- `scripts/run_w31_unsup_code_distractors.py`: `38a7a335364509e77b527d9497260bcd0b8e0377683e524f7ac156dc17bd5877`
- `test/runtime/test_w31_unsup_code_distractors.py`: `c0f66ff591c3eb08489a4938f0bba67f758ab1aaa40a6b2e9c3b57a051da96bf`
- `docs/w31-d52-unsupervised-code-distractors-prereg.md`: `841f2666d2cd5f6fa7529b8f6b4e14dbd1b324ae51cb11536f46d71b629f69dd`
