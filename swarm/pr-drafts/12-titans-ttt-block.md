> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-ttt-block` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `290d3fb5ae842957045171dc33df2e49ccd33f86`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5` re-audit, **0 Critical / 0 High / 0 Medium**, 3 Low notes)

# PR Title: Add Titans neural memory block (`titans`) with pre-save state validation and reset-`M` ablation benchmark

## Summary
- Adds selectable `titans` block (`src/tmt/model/blocks.py`), strict checkpoint runtime validation (`src/tmt/runtime/checkpoint.py`), evaluation benchmark (`scripts/benchmark_titans.py`), and tests (`test/model/test_titans_block.py`, `test/runtime/test_titans_benchmark.py`):
  - **Pre-Write Checkpoint Validation & Atomic Overwrite Safety:** `checkpoint.save` calls `block.validate` and `block.validate_runtime` (rejecting non-finite `NaN`/`Inf` fast-weight memory `M`) before writing via temporary file + `os.replace`, leaving existing valid checkpoints untouched on failed saves.
  - **Deconfounded `live M` / `reset M` / `slow-only` Ablation Suite:** Separates slow-weight learning from fast-weight memory `M` contributions across continual shift (`ceonly` loss, `1,536` warmup + `768` updates/arm) and frozen-slow-weight episodic wake probes.

## Diff Scope vs `experiments`
- 5 files changed (`+594/-10`): `scripts/benchmark_titans.py`, `src/tmt/model/blocks.py`, `src/tmt/runtime/checkpoint.py`, `test/model/test_titans_block.py`, `test/runtime/test_titans_benchmark.py`. `LICENSE.md` untouched.

## Verification
- **Full Pytest Suite:** `87 passed in 12.32s` (independent CPU re-audit).

## Honest Empirical Findings (`seeds=[11, 22, 33]`, `ceonly`, 4-Choice Chance = `25%`, Mean +/- SD)

| Metric | `TMT0 live` | `Titans live M` | `Titans reset M` | `Titans slow-only` |
|---|---:|---:|---:|---:|
| New accuracy before -> after (%) | `41.7 -> 83.3` | `25.0 -> 100.0` | `25.0 -> 100.0` | `25.0 -> 100.0` |
| Changed accuracy before -> after (%) | `0.0 -> 83.3 +/- 14.4` | `0.0 -> 41.7 +/- 14.4` | `0.0 -> 25.0 +/- 25.0` | `0.0 -> 25.0 +/- 25.0` |
| Unchanged accuracy before -> after (%) | `100.0 -> 83.3 +/- 28.9` | `100.0 -> 100.0 +/- 0.0` | `100.0 -> 100.0 +/- 0.0` | `100.0 -> 100.0 +/- 0.0` |
| Raw Shift forgetting (pp) | `16.7 +/- 28.9` | `0.0 +/- 0.0` | `0.0 +/- 0.0` | `0.0 +/- 0.0` |
| Obsolete reversal after Shift (%) | `83.3 +/- 14.4` | `41.7 +/- 14.4` | `25.0 +/- 25.0` | `25.0 +/- 25.0` |

- **Scientific Attribution (Deconfounded):**
  - Slow-weight updates alone sufficed for the `+75.0 pp` new-fact acquisition (`reset M` and `slow-only` also reached `100.0%`), whereas stored `M` contributed a directional `+16.7 pp` changed-fact lift (`41.7%` vs `25.0%`, `n=3` high-variance).
  - Unchanged facts started at a `100%` ceiling with no room to improve; live Titans traded lower overwrite (`41.7%` vs `83.3%`) for stability (`0.0 pp` vs `16.7 pp` forgetting).
  - Under **frozen slow weights** (episodic wake probe), paired `live - reset M` contribution was **`0.0 +/- 3.1 pp`** (`Titans live M` `+2.6 +/- 4.8 pp`, `Titans reset M` `+2.6 +/- 1.8 pp`, `slow-only` `0.0 +/- 0.0 pp`), motivating follow-on meta-unrolled episodic training.
  - Shift cost on `ceonly`: `1.91s` (`402.4 tok/s`) vs `tmt0` `1.20s` (`640.0 tok/s`) (`~38–59%` longer wall time across seeds/runs, `17,828` vs `17,825` params).

## Transparent Notes / Pre-Open Checklist from Audit
- *(Low #1)* Sample size `n=3` has SDs exceeding means on directional `M` differences; treat `M` changed-fact gains as directional only.
- *(Low #2)* `slow_only` assumes `M` read is Titans' sole fast path (documented in code comments).
- *(Low #3)* Overhead timings include optimizer startup variance and are indicative only.
