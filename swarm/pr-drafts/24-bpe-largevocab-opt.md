> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/bpe-largevocab-opt` -> **Target:** `jrz97619761/test-model-thing:experiments` *(currently a local commit stacked on `795b2d2` pending branch push/sync; supersedes PR draft `#8`)*
> - **Commit SHA:** `16363cdeed5ec8f108a28770091d65ee96cd7f5c`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 1 Medium / 4 Low)

# PR Title: Optimize large-vocab dense BPE encoding and make ranks access mutation-safe

## Summary
- Fixes the dense 5k–50k merge regression introduced in `795b2d2` via a dedicated `_merge_dense` fast path while preserving sparse-interaction speedups and making external `.ranks` reads and in-place mutations safe via copy-on-expose fallback.
- Adds regression and performance coverage across dense byte-only, ASCII-only, multi-tier mixed, cascading, UTF-8, and Python-source workloads (`scripts/benchmark_bpe.py`, `src/tmt/model/tokenizers.py`, `test/model/test_bpe_perf.py`).

## Diff Scope vs `experiments`
- 3 files changed (`scripts/benchmark_bpe.py`, `src/tmt/model/tokenizers.py`, `test/model/test_bpe_perf.py`). `LICENSE.md` untouched (MIT). Zero PII, local paths, or runtime artifacts committed.

## Verification
- **Full Pytest Suite:** `94 passed in 4.77s` (independent CPU audit).
- **Parity, Fuzz & Mutation Safety Probes:**
  - `TOTAL BAD 0` across 16 table configurations (empty, 1-merge, 300 ASCII, dense byte/ASCII/multi-tier 5k/20k/50k, and cascading chains; `_merge_dense` invoked 384 times), plus decode round-trips.
  - `400` random fuzz tables / `1,200` encodes with `0` mismatches vs `7f6c319`.
  - `23/23` mutation & concurrency checks passed (in-place edits/inserts/deletes, negative ranks, pre-encode `.ranks` reference identity, mutate-and-revert, wholesale `ranks` replacement, `mergelist()` ordering, 4-thread concurrent mutation safety, pickle/deepcopy, `bytearray`/`memoryview`).
- **Interleaved Best-of-5 CPU Benchmarks:** Faster than BOTH `7f6c319` (`1.74–4.46x`) and `795b2d2` (`1.23–4.25x`) across all 9 dense 5k/20k/50k test cases:
  - `dense-allbytes-5k (rand-bytes)`: `41.5 ms` (`7f6c319`) / `63.5 ms` (`795b2d2`) -> `14.9 ms` (`2.78x` vs `7f6c319`, `4.25x` vs `795b2d2`).
  - `dense-allbytes-5k (python-src)`: `77.7 ms` / `104.3 ms` -> `27.1 ms` (`2.87x` / `3.86x`).
  - `dense-allbytes-20k (python-src)`: `217.2 ms` / `130.7 ms` -> `51.9 ms` (`4.18x` / `2.52x`).
  - `dense-allbytes-50k (python-src)`: `530.1 ms` / `146.5 ms` -> `118.8 ms` (`4.46x` / `1.23x`).
  - *(Speedup ratios are directional under shared CPU load during independent audit runs.)*

## Transparent Pre-Upstream Notes
- **M1:** Accessing `bpe.ranks` triggers copy-on-expose and permanently disables the fast path for that instance (outputs remain exact at plain `BPE.merge` speed; internal `mergelist()` reads `_rank_state` directly). Document on the property or expose a read-only view before or in follow-up.
- Generalize the load-average print label in `scripts/benchmark_bpe.py` and push/sync local commit `16363cd` to `Mehdi-Badawi/test-model-thing` before opening upstream.
