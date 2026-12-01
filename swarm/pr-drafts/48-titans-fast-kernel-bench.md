> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-fast-kernel-bench` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-compiled-3tier-multisession` `a8ed2f3`)*
> - **Commit SHA:** `f999b2c53209214db55fc697b37425083f970fc1` *(pushed on `origin`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-AUDIT-GROK-TITANS-FAST-KERNEL`, `cursor/grok-4.7`, **`0` Critical / `0` High / `0` Medium / `0` Low**)

# PR Title: Add {8, 16, 32, 64} bucketed Titans chunk compilation and batched Wake rollout

## Summary
- Replaces single-width (`8`-token) serial compiled Titans chunk stepping with a **`{8, 16, 32, 64}` largest-first bucketed chunk compiler** + **1–7 token eager tail** in `src/tmt/model/blocks.py`, paired with deduplicated batched Wake scoring (`wake_live` in `consolidation.py` / `titans_multisession.py`) that rolls each unique context once and gathers per query.
- Cuts 4-night compiled inference chunk calls from **`2,048` -> `64`** (`2,045 hits / 3 misses` -> `62 hits / 2 misses`; both graphs compiled on Night 1 and reused through Night 4), cuts unique length-`44` context rollouts from **`320` -> `40`** (`320 / 8`), reduces Wake replay from **`5.48 s` -> `0.99 s`** (`5.53x`), and achieves **`1.32x`** paired eager-vs-bucketed speedup (`62.99 s -> 47.69 s`; `1.20x` vs legacy `62.09 s -> 51.86 s`).
- Diagnoses MLX autodiff `value_and_grad` compile-cache bypasses (`mlx/compile.cpp`: pretraining lengths `15, 23, 47, 71` drop from `960` -> `240` calls), adds portable `--device cpu|metal|cuda` runtime gating, and honestly reports non-reproduction of the historical `0.66–0.69x` CPU compiled slowdown (`a8ed2f3` spot check reversed to `183.39 s` vs `9ed8bc6` `248.67 s`, noting up to `3.125 pp` `100/32` independent-run variance).

## Diff Scope vs `a8ed2f3`
- `8` files changed (`+663` insertions, `-23` deletions):
  - `docs/titans-fast-kernel-bench.md`
  - `scripts/benchmark_titans_fast_kernel.py`
  - `src/tmt/model/blocks.py`
  - `src/tmt/runtime/consolidation.py`
  - `src/tmt/runtime/episodic.py`
  - `src/tmt/runtime/titans_multisession.py`
  - `test/runtime/test_titans_chunked.py`
  - `test/runtime/test_titans_multisession.py`
- Zero tracked `runs/`, zero hardcoded local paths, secrets, or PII.

## Verification
- **Full Pytest Suite:** `187 passed in 98.88s` (Host R WSL1 CPU, independent Grok audit `R-AUDIT-GROK-TITANS-FAST-KERNEL`, `0` skipped, `0` failed; `47.91s` reported on author run).
- **Numerical Parity & Invariants:**
  - `--audit` matched raw `_titans_advance` across `64` fast rollouts + pretraining shapes within **`1.07e-8`** max abs diff (`<= 1e-6` enforced in both CLI and `test/runtime/test_titans_chunked.py`).
  - Verified exact bucket call schedules `[8, 8, 8, 32, 16, 8, 64, 64, 32, 16, 8]` and `[8, 32, 16, 64]`, batched `wake_live` equivalence (dropping only duplicate context rollouts and unused `reset_M` / `slow_only` predictions), and clean missing-backend guards on `--device cpu|metal|cuda`.
