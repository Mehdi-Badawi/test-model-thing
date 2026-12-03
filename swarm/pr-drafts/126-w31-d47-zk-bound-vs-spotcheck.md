> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w31-d47-zk-bound-vs-spotcheck` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6e481504884d0a60137c2c82bb18dfe2848bc0b3` *(docs-only `+11/-4` disclosure remediation over `31bf44ba8701e2261f9ec32924a7630056ed838c` and freeze `68a8ada8baa8b2b57db429ba83afc1be905d1142`; `git diff --binary 68a8ada8baa8b2b57db429ba83afc1be905d1142..HEAD -- src/ test/ scripts/ docs/w31-d47-zk-bound-vs-spotcheck-prereg.md` is `0` bytes; `120/120` numeric table rows identical; pre-note LF SHA-256 `85f24d6ddf5ef456d0cc486c5f17e88a2b2aa6d80141e52793357eb4a122c1ef`; `0` `.local` emails; `0` tracked `runs/`)*
> - **3rd-Family Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`R-REAUDIT-GROK-W31-D47-ZK-BOUND`, `cursor/grok-4.7`, **`740 passed in 565.95s`** Host R WSL1 `Ubuntu`, following Codex `VPS-AUDIT-CODEX-W31-D47-ZK-BOUND` `0/0/3/3` on Claude's branch; author `R-W31-FIX-CLAUDE-D47-ZK-DOCS` **`740 passed in 495.10s`** Host R WSL1 `Ubuntu`)

# PR Title: `D#47`: ZK-Bound Gradient Relation Accounting vs End-to-End Fiat-Shamir JVP Projections & `p_audit` Replica Spot Checks (`n = 5`)

## Summary & Held-Out Results (`[28701, 28712, 28723, 28734, 28745]`, `n = 5`, `30` cells, `--workers 4`, `nice 10`, `769.5s` wall, `0` violations, all primary clauses PASS)
Additive Wave 31 benchmark (`src/tmt/runtime/w31_d47_zk_bound_benchmark.py`, `scripts/w31_d47_run.py`, `scripts/w31_d47_report.py`, `scripts/w31_d47_digests.sh`, `test/runtime/test_w31_d47_zk_bound_benchmark.py`) quantifying verification cost vs Byzantine detection across `unverified_mean`, `commit_only`, `full_backprop_zk_bound` (deterministic fixed-point `2^-20` replica re-execution + analytic step arithmetization count), end-to-end `freivalds_k4` / `freivalds_k16` JVP checks, and `spotcheck_p0.10 / 0.25 / 0.50`:

1. **Analytic Full-Step Constraint & Witness Cost (`dim = 64 / 128 / 256`, `2` layers, NO real ZK prover built):**
   - Padded `129`-token batch: `10.5M / 27.0M / 78.9M` constraints (`tmt0`, fitted exponent `1.455`) and `12.7M / 31.1M / 86.9M` (`gdn`, exponent `1.386`), witness `0.08` to `0.70 GB` at `8 B`/wire (`126`-token counts `77.1M` / `84.9M` at `dim = 256`, same rounded exponents `1.455` / `1.386`; `bwd_rescale = 2 * fwd_rescale` approximation).
2. **Exact Deterministic Relation (`full_backprop_zk_bound`):**
   - **`2.07x`** a bare training step (witness-generation equivalent, no proof); **`100.0%`** detection of all four attacks (`sign_flip`, `scale_10x`, `stealth_poison_0.2x`, `post_commit_equivocation`), **`0.000% (0 / 2,640)`** false rejections, **`0 / 6,150`** honest replica integer drift on tested host.
3. **Lightweight Random Projections (`freivalds_k4` / `freivalds_k16`):**
   - Sound-without-trusted-witness JVP check detects `100.0%` (`0` false rejections, tolerance `0.01`, float32), but costs **`4.0x` (`k = 4`)** and **`10.9x` (`k = 16` single-batch microbench)** bare step (`2.8x` and `9.2x` re-execution; trajectory verifier tests projections `0-4` first). Committed-witness `O(k D^2)` variant is analytic-only (`4.7M` MACs at `dim = 256`, `k = 4`; NOT executed/soundness-tested).
4. **Probabilistic Spot Checks (`p_audit = 0.10 / 0.25 / 0.50`):**
   - Linearly graded overhead **`1.16x / 1.31x / 1.57x`**, realized per-round consistent-poison detection **`9.7% / 24.0% / 48.1%`**; mean first-detect round `2.8 / 2.4 / 0.9` excludes undetected runs (`39 / 90` consistent-poison scenarios at `p = 0.10` had `0` detections in `8` rounds).
5. **Commitments & Stealth Attacks (`commit_only`) + Training BPB:**
   - `commit_only` costs `1.06x` and stops `100.0%` equivocation but `0.0%` consistent poison (`0.2x` stealth poison norm ratio `1.000`, cosine `+0.575` passes commitments & norm screens).
   - Plain-mean attack BPB `5.0580` (`unverified_mean`) vs `4.9341` (`commit_only`), `4.9400` (`full`/`freivalds`), `4.8434-4.9152` (`spotcheck`), with **no BPB contrast surviving Holm (`df = 4`, `p_holm >= 0.08738`)**.

## Scope & Post-Audit Closures (`M1-M3` & `L1-L3` Closed)
- **`M1`:** Clarified `129` padded vs `126` token counts (`10.5M/27.0M/78.9M`, `12.7M/31.1M/86.9M` vs `77.1M/84.9M`), identical `1.455`/`1.386` exponents, and `bwd_rescale = 2 * fwd_rescale` approximation.
- **`M2`:** Clarified `audit_coin` is deterministically keyed by public `(experiment seed, cell, mechanism, attack, round, client)` (modeling unpredictability rather than cryptographic aggregator secrecy) and equivocation geometry lives under `sign_flip`.
- **`M3`:** Clarified `10.9x` (`10.867x`) single-batch microbenchmark vs staged early-exit trajectory verifier.
- **`L1-L3`:** Disclosed zero-detection exclusions (`39/90` at `p=0.10`), exact attack BPB values (`5.0580 / 4.9341 / 4.9400 / 4.8434-4.9152`), and minimum BPB Holm value `0.08738`.

## LF-Normalized SHA-256 Digest Manifest (`68a8ada8baa8b2b57db429ba83afc1be905d1142`, `6/6` Verified)
- `src/tmt/runtime/w31_d47_zk_bound_benchmark.py`: `f0c1ba3eb2beb046a15d44078ebd1cd0a25ec13e1c186a06b3e80d770d3dfe8d`
- `scripts/w31_d47_run.py`: `7d178bd7f0ea2f45024ecc2e475e2afbd9152ba6f8a4f3be2310769fce3d2368`
- `scripts/w31_d47_report.py`: `59aed94a572dca6862d50f81f91c02d4035ca959b8f1f942484eb7c500d7c61f`
- `scripts/w31_d47_digests.sh`: `9399b112299f2af909ee42058ee4f40140b940444ca653945ae982a962091e75`
- `test/runtime/test_w31_d47_zk_bound_benchmark.py`: `c49a5772f7771cda7e48ff78aebc8689b0ae0b15b3c080698fa8f35a604dc8e6`
- `docs/w31-d47-zk-bound-vs-spotcheck-prereg.md`: `7702e3ea20656dba0151ee577d8b70c065b473b47939049efcccaef9b0606761`
