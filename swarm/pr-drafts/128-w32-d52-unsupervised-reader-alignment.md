> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w32-d52-unsupervised-reader-alignment` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ec875c657e929fcb8d76dc9cf284e060abe83005` *(docs-only disclosure remediation commits `11e3c407` + `ec875c65` over `ff30e96f` and freeze `12e73eb0cf15c92fa360ba8c4a4040e41294f034`; `git diff --binary 12e73eb0cf15c92fa360ba8c4a4040e41294f034..HEAD -- src/ test/ scripts/ docs/w32-d52-unsupervised-reader-alignment-prereg.md` is `0` bytes; `75/75` table rows byte-identical to `ff30e96f`; pre-note LF SHA-256 `ea1d7d24b81d44acd54cef42746ac39ca57f33e85cbfc1905cae0032311fb6a3`; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W32-D52-READER-ALIGN-DOCS`, `claudeAgent/claude-sonnet-5-5`, **`378 passed in 61.80s`** VPS Linux CPU; author `R-W32-FIX-CODEX-D52-READER-ALIGN-DOCS` **`378 passed, 0 failed, 0 skipped in 73.65s`** Host R WSL1 `Ubuntu`)

# PR Title: `D#52`: Deterministic Adjacent-Byte Reader Alignment Recovers `100.00%` of Retained Bank Targets (`82.75%` Revised Recall @ `0.40`, `n = 8`)

## Summary & Held-Out Results (`n = 8`, `df = 7`, `18,432` probe evaluations per reader / `36,864` total predictions, `0.0%` parameter spread)
Additive Wave 32 benchmark (`src/tmt/model/w32_reader_alignment.py`, `src/tmt/runtime/w32_reader_alignment.py`, `scripts/w32_reader_alignment_run.py`, `test/runtime/test_w32_reader_alignment.py`) testing whether the label-free sparse bank from Wave 31 actually holds targets that the unsupervised neural reader (`~24–26%` recall in `e9b30651`) failed to decode. Each seed shared one fit (`42,646` trained parameters, `0.0%` spread, one-shot grid `377.6 s` on `4` Host R WSL1 `Ubuntu` workers under `uniform_cache_loss`):

- **Conditional Recall Given Hit (`100.00%`) & Four-Choice Recall Lift (`0.40` Code Load):**
  - At `0.40` code load, bank retention was **`47.72%`** (`K = 16`), **`76.95%`** (`revised`), and **`33.46%`** (`unrevised`).
  - Matching raw `tokens[slot - 1] == query` and putting untuned `0.90` copy mass on `tokens[slot]` at the newest live match (`aligned_log_probs`) raised **recall given a bank hit to `100.00%`** vs the neural reader's **`25.92%`** (`K = 16`, `+73.21 pp [+69.72, +76.69]`, `p_holm = 2.111e-09`) and **`24.20%`** (`revised`, `+75.56 pp [+72.09, +79.02]`, `p_holm = 1.883e-09`).
  - Overall four-choice recall at `0.40` rose **`24.35% -> 59.70%`** (`K = 16`, **`+35.35 pp [+22.36, +48.34]`**, `p_holm = 0.0009455`), **`24.93% -> 82.75%`** (`revised`, **`+57.81 pp [+46.68, +68.95]`**, `p_holm = 5.448e-05`), and **`24.74% -> 49.54%`** (`unrevised`, `+24.80 pp [+17.06, +32.55]`, `p_holm = 0.0009455`), with near-chance miss accuracy (`22.91%` `K = 16`, `25.14%` `revised`). All four primary `0.40` paired tests passed Holm correction.
- **Honest Practical-Target Miss & Cross-Wave Trade-Off:**
  - Overall recall remained below the preregistered `90%` practical floor in both primary cells (`59.70%` `K = 16`, `82.75%` `revised`), and the writer under `uniform_cache_loss` admitted **`4.24%`** of code offers with **`10`** definition displacements at `0.40` (above the `1%` ceiling, vs historical Wave 31 sparse `0.32%` / `0` displacements across different seeds and objectives).
  - Downstream waves **32b** (`b8aa6291`, learned neural reader achieving `100.00%` K16 retention & `100.00%` given-hit recall) and **33** (`feat/w33-d52-nonadjacent-layout-generalization`, breaking adjacent-byte assumptions) address those two gaps directly.

## Explicit Scope Disclosures (`M1` & `L1-L3` Verified Closed)
- **`M1` (Adjacent-Byte Layout Scope):** `aligned_log_probs` and `uniform_cache_loss` hard-code the synthetic adjacent-byte layout (`~{key}{value}\n` definitions, `?{key}` queries, `tokens[slot - 1] == query` copy onto `tokens[slot]`). Thus `100.00%` given-hit recall demonstrates target-slot retention under that deterministic readout; learned or layout-general retrieval lies outside this result's scope and layout swaps are untested here.
- **`L1` (Shared 24-Offer Tail Mask):** Wave 31 (`w31_unsup_code_distractors.py:316`) and Wave 32 (`w32_reader_alignment.py:51`) share `eligible = positions + window < sum(tokens != 0) - 1`, excluding the final `24` real-successor offers from the writer penalty; any interaction with switching to uniform loss (`4.24%` vs `0.32%` code writes) is unisolated across waves.
- **`L2` (Copy Mass Constant):** `0.90` copy mass is an untuned constant affecting log-likelihood metrics; any weight `> 0.50` produces identical top-1 recall on a match.
- **`L3` (Host R Reproducibility & Provenance):** Held-out artifacts reside on Host R (`DESKTOP-RQ4U46R` WSL1 `Ubuntu` gate `w32_reader_alignment.py#L242-L248`) under `/var/tmp/tmt-w32-d52-reader-align/` (`held_out.lock` `b7587e45c18fa1413fed80dec4d0f99479aa2e78c01a347e66d9ada5c1e94b55`, `held_out.rows.jsonl` `bc3c965cb2a61e3a7a88a2e2af39f2412f8ca734c600f6ffa43d3a3a64d126eb`, `held_out.json` `d18550590082e98546439ca188b491c5a051e585b11c396643ba8c136106ab88`, `verify.py` `1918881526f721c0e7cc72a0c780e67f59a7cf9c3f54920a77949668cf17fb0f`); causality is `0.0` future-token delta with strict zero-annotation enforcement.

## LF-Normalized SHA-256 Digest Manifest (`12e73eb0cf15c92fa360ba8c4a4040e41294f034`, `5/5` Verified)
- `src/tmt/model/w32_reader_alignment.py`: `924fbdf97b8d00fb912ec215af8a7175de5cb9a885de89f9f8dd2fd49da25802`
- `src/tmt/runtime/w32_reader_alignment.py`: `3ff0900788881331fc29199f4a1ba11daa1722c7e59a7d8631572a5e9e40210b`
- `scripts/w32_reader_alignment_run.py`: `0ed23039a1b59973c19762c49a8ebb0438df5f409259b7c77947e32901106afc`
- `test/runtime/test_w32_reader_alignment.py`: `702437b68855ee967ca1331fe3f05d7b632132b1cdcb32e74bfd2988cc0f27bc`
- `docs/w32-d52-unsupervised-reader-alignment-prereg.md`: `9d54ea1b3b6d5372334513e880c3fb973ac65caa04c2e3085529ce220327fcd3`
