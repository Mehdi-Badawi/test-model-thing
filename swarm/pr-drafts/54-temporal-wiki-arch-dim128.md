> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-arch-dim128` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/modular-tbptt-cl-matrix` `70fe692`)*
> - **Commit SHA:** `dd56c458209382cb86309dab34e79682c9d2f5b4` *(pushed on `origin`; zero `src/`/`test/` edits post-freeze `d339dd87db3ae27181709dff85957757002912d1`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-REAUDIT-CLAUDE-TEMPORAL-WIKI-128`, `claudeAgent/claude-sonnet-5-5`, `0` blockers — *"The reservations don't block merge"*; ALL `4` dev selection scores recomputed identically; ALL `M1–M5` & `L1–L8` closed)

# PR Title: Benchmark dim=128 natural-language BPE Mini-TemporalWiki across 5 architectures and Modular Adapter

## Summary
- Evaluates `126` held-out trials (`6` configs `tmt0`, `tmt1`, `gdn`, `cms`, `titans`, `tmt0 + Modular Adapter` × `7` arms × `3` seeds) on natural-language BPE Mini-TemporalWiki (`dim=128`), committing both the `36`-row dev selection log (`swarm/TEMPORAL-WIKI-DIM128-DEV-RESULTS.jsonl`) and `18`-row held-out per-seed log (`swarm/TEMPORAL-WIKI-DIM128-RESULTS.jsonl`).
- **Honest Negatives & Comparative Findings:**
  - Titans-only `Plain LwF` did not carry over (`8.3%` revised recall under `Online` & `Plain LwF`; `<20%` across every Titans arm, max `15.0%` EWC).
  - `Full Sleep` led unchanged recall on `5/6` configs while T1-gap means sit near-parity (`~0`) on `tmt0`, `tmt1`, `gdn`, and `cms`, clearly favor obsolete T1 on `adapter`, and sit negative on `titans` (`Hybrid >= Full Sleep` at T1 holds across the 5 full-model configs while T1 hybrid footprint `773,080–779,272 B` exceeds Full Sleep's `708,120 B`, dropping below Full Sleep at T2 `796,684–811,852 B` vs `944,160 B`).
  - `EWC` was effectively inert at the tested strengths (`100` / `1,000` on T0-converged models with small gradients); uniform baseline on the 4 prose sentences is `8.4` bits/token (`log2 346 = 8.43`), normalized as `6.4` bits/byte.

## Dev Selection Table (Recomputed Identically from Committed `36`-Row Dev JSONL)
| Candidate (`phase=dev`, `seeds=[11,22,33]`, `6` configs) | T2 Unchanged % | T2 Revised % | Balanced % |
|---|---:|---:|---:|
| **`Hybrid (weight=1, T=1)`** *(winner)* | `55.56` | `39.17` | **`47.36`** |
| `EWC (strength=1000)` | `33.06` | `58.06` | `45.56` |
| `EWC (strength=100)` | `30.00` | `59.17` | `44.58` |
| `Hybrid (weight=4, T=0.5)` | `59.17` | `27.50` | `43.33` |

*(Discloses asymmetric tuning: only Hybrid and EWC were dev-tuned; Adapter LwF footnote contrasts `505,000 B` full deep-copy teacher [`788,248 B` measured] vs `298,416 B` minimal delta accounting.)*

## Diff Scope & Verification
- **Diff vs `70fe692`:** `8` files changed (`+1,084` insertions): `scripts/report_temporal_wiki.py`, `src/tmt/runtime/temporal_wiki{,_data,_frozen}.py`, `swarm/TEMPORAL-WIKI-DIM128{.md,-DEV-RESULTS.jsonl,-RESULTS.jsonl}`, `test/runtime/test_temporal_wiki.py`. Zero `src/` or `test/` edits post-freeze `d339dd8`.
- **Full Pytest Suite:** `239 passed in 109.49s` (Host R WSL1, final Claude re-audit; author run `173.58s`).
- **Hygiene:** Zero tracked `runs/`, zero PII, local paths (`/mnt`, `/Users`, `/home`, `/var/tmp`), emails, or secrets; reproducible commands use `${COMPILER_BIN:?}` placeholders.

## Non-Blocking Audit Reservations
- Post-freeze range `d339dd8..dd56c45` contains zero `src/`/`test/` edits and touches `3` data/doc files (`TEMPORAL-WIKI-DIM128.md` `+192`, `TEMPORAL-WIKI-DIM128-DEV-RESULTS.jsonl` `+36`, plus `TEMPORAL-WIKI-DIM128-RESULTS.jsonl` `+18` held-out rows from `6de0756`); dev rows carry `freeze_sha: null` (timings not byte-reproducible, already disclosed at `:38`).
