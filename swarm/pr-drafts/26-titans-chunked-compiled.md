> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-chunked-compiled` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-episodic-meta` `9ca1ced`)*
> - **Commit SHA:** `5453297c63334b41d34ebe35523351c9d07e4690`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium / 3 Low)

# PR Title: Compile chunked fast-weight updates and batched QKV projections for Titans

## Summary
- Batches `W_k`, `W_v`, and `W_q` projections and compiles sequential 8-token fast-weight chunks (with exact-length tails) across `TitansBlock` forward, episodic meta-unroll, and online `train_step` (preserving frozen-parameter `train_step` execution).
- Cleans environment-specific lines out of `README.md` to portable generic `python` invocations while preserving `LICENSE.md` (MIT).

## Diff Scope vs `experiments`
- 6 files changed (`README.md`, `scripts/benchmark_titans_throughput.py`, `src/tmt/model/blocks.py`, `src/tmt/model/model.py`, `src/tmt/runtime/episodic.py`, new parity/throughput tests). `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `163 passed in 79.60s` (independent CPU audit).
- **Strict Numerical Parity & Compatibility vs `9ca1ced`:**
  - `6,927` episodic comparison keys (`T ∈ {1, 7, 8, 9, 15, 16, 17, 32}`, `dim ∈ {32, 64, 128}`, `B ∈ {1, 3}`) and `2,619` online/frozen keys, `0` non-finite keys, **`WORST 9.54e-7 <= 1e-6`**.
  - Forward & reverse checkpoint load/resume compatibility with `9ca1ced` (`4.8e-7` loss diff); `12/12` NaN/Inf and norm-bound guard probes byte-identical.
- **CPU Throughput & Exact Accuracy Parity:**
  - Independent interleaved CPU speedups: `1.50–1.78x` online/step (`dim=32/64/128`), `1.12–1.66x` forward/meta.
  - Full 3-seed 32-distractor meta recall benchmark wall time fell from `27.9 s` to `18.3 s` with identical recall (`77.41%` live / `23.70%` reset / `+53.71 pp`).

## Low Non-Blocking Follow-Up Notes
- Consider relative tolerance (`atol=1e-6 + rtol*|ref|`) in `assert_parity` so float32 loss comparisons around `~5` have extra BLAS/CPU headroom (`L1`).
