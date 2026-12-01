> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/modular-tbptt-cl-matrix` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/scaled-arch-cl-bench` `282222f`)*
> - **Commit SHA:** `70fe692c24358f2cb209f21f21cefe1a72432798`
> - **Cross-Family Audit Verdict:** **APPROVE** (`antigravity/gemini-4-hydrogen`, 0 Critical / 0 High / 0 Medium / 0 Low)

# PR Title: Add scaled `dim=128` multi-item tracking, `TBPTT(K=8)`, and detachable Modular Adapter continual-learning matrix

## Summary
- Extends the scaled `dim=128` continual-learning matrix with `TBPTT(K=8)` truncated backpropagation, `2/4/8`-item tracking probes, `6/16`-byte delayed recall probes, and detachable `Modular Low-Rank Adapter` evaluation across `Online`, `1:1 CE Replay`, `Wake-to-Sleep (token-matched)`, and `tmt0 + Modular Adapter`.
- Reports 5-seed `dim=128` findings: `titans` leads `16b` delayed recall (`23.5%` vs `tmt0` `14.2%`), `tmt0` holds `6b` (`52.7%`), `TBPTT(K=8)` improves 2-item tracking (`50.6%`, `+1.41 pp`), `cms` leads 8-item tracking (`15.5%`), and detaching the Modular Adapter restores exact `0.000` `bpb_delta` and `100%` warmup scores across all 5 seeds while attached adaptation reaches `56.25%` updated (`25%` unchanged; seed 11 shows `37.5%` unchanged / `62.5%` updated / `75.0%` revised attached vs `100.0%` unchanged / `0.000` `bpb_delta` detached).

## Diff Scope vs `282222f`
- `10` files changed (`+730` insertions, `-20` deletions): `scripts/benchmark_modular_matrix.py`, `src/tmt/model/block_base.py`, `src/tmt/model/blocks.py`, `src/tmt/model/model.py`, `src/tmt/runtime/cl_benchmark.py`, `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/modular_matrix.py`, `src/tmt/runtime/scaled_archs.py`, `swarm/MODULAR-TBPTT-CL-MATRIX.md`, `test/runtime/test_modular_matrix.py`.
- `LICENSE.md` identical to `origin/experiments`. Zero untracked `runs/`, zero PII/local paths/hostnames/control bytes across all `730` added lines.

## Verification
- **Full Pytest Suite:** `233 passed in 125.64s` (independent CPU audit).
- **Independent Audit Numerical & Budget Checks:**
  - **`TBPTT(K=8)` Finite-Difference Check (`eps = 1e-3`):** Prior-window embedding gradients identically `0`, central finite-diff relative errors `0.000112–0.002614` across embedding, decay, block weights, and decoder weights.
  - **Budget Parity:** Exact `120` optimizer updates / `15,360` opt tokens across probe arms (`seed 11` Track 2/4/8 and Recall 6b/16b matched table), and exact `16` updates / `4,096` opt tokens across shift arms (`+1,024` wake tokens on `Wake-to-Sleep`).
  - **Adapter Detach Invariance:** Exact `0.000` `bpb_delta` and bit-identical restoration of base weights, optimizer state, and warmup recall (`100.0%` unchanged) upon adapter detachment.
