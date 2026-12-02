> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w26-d51-k-scaling-hnet` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `3482a7d0d9c97bc4a0c6756be2f932b2c94383fe` *(docs-only `M1` & `L1–L2` remediation over `981f4b2854964c40bdf02720d1b7f29d723be2f3` and freeze `f636048fec6f4df7832ac36f2250fb821d3275c7`; `git diff --binary f636048fec6f4df7832ac36f2250fb821d3275c7..HEAD -- src/ test/ scripts/` is `0` bytes; `git diff --stat 981f4b28..HEAD` touches ONLY `docs/w26-d51-k-scaling-hnet.md` `+18/-10`; `0` `.local` ancestor emails across `origin/main..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `M1` & `L1–L2` closed)** (`VPS-REAUDIT-CLAUDE-W26-D51-K-SCALING-HNET`, `claudeAgent/claude-sonnet-5-5`, **`145 passed in 10.87s`** VPS Linux CPU; Neon docs fix `145 passed in 10.86s` Host R WSL1 CPU; prior VPS Claude audit `0/0/1/3` `145 passed in 13.92s`; Neon author `145 passed in 22.48s`; `3/3` freeze LF SHA-256 digests verified)

# PR Title: Wave 26 Partner `D#51`: Block-Count Scaling (`K = 1, 2, 3, 4, 6`) & Asymmetric H-Net Symmetrical-I/O Workarounds (`docs/w26-d51-k-scaling-hnet.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `26401..26445`, `O_EXCL` Lock `runs/held_out_w26_d51_k_hnet.lock`, `wall = 1,404.0s`)
Answering Partner **`D#51`** (`jrz97619761` & `koda-dernet`: why `SakanaAI/DiffusionBlocks` struggled outside `K = 3`, and how to work around DiffusionBlocks' symmetrical-I/O constraint for **H-Net**), we evaluate Part 1 (`K = 1, 2, 3, 4, 6` scaling across 6-layer `tmt0`, `gdn`, `tmt0x5+swa`, and `swax6`, `0.0%` param diff across `K`, `2.82%` across architectures; `140` held-out runs) and Part 2 (`hnet_e2e`, `hnet_env_adapter_k3`, and `hnet_latent_bridge_k3`, `1.90%` param spread; `15` held-out runs) calibrated strictly on dev seeds `(11, 22, 33)` and evaluated once on fresh seeds `(26401, 26412, 26423, 26434, 26445)` (`paired Student-t`, `df = 4`, Holm–Bonferroni `m = 8` Part 1 / `m = 3` Part 2):

### Part 1: Block-Count Scaling (`K = 1, 2, 3, 4, 6`)
*Memory-proxy note:* `Act Mem Proxy (Analytic)` is a deterministic formula (`act_mem_proxy_bytes = max(P) * B * T * D * 4`, scaling to `33.3%` at `K = 3, 4` and `16.7%` at `K = 6` vs `K = 1`), **not** runtime-measured memory; runtime-measured `Peak RSS` (`ru_maxrss`) stayed flat around `85.7 MB` (`76.1–85.7 MB`) at `dim <= 48`.

| Arch | Regime | `K` | Partition | Params | Prose BPB ↓ | Live Recall ↑ | 1-Hop / 2-Hop | Act Mem Proxy (Analytic) | Peak RSS (Measured) | Train tok/s ↑ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | 1 | `[6]` | 39,617 | **2.729 ± 0.161** | **33.59 ± 3.83%** | 35.0 / 32.2% | 403.2 KB | 76.1 MB | **1,240.1** |
| `tmt0` | `diff_k2` | 2 | `[3, 3]` | 39,617 | 4.695 ± 0.696 | 32.03 ± 4.38% | 31.9 / 32.2% | 201.6 KB | 79.0 MB | 842.0 |
| `tmt0` | `diff_k3` | 3 | `[2, 2, 2]` | 39,617 | 4.751 ± 1.019 | 27.34 ± 3.71% | 22.8 / 31.9% | 134.4 KB | 85.3 MB | 826.1 |
| `tmt0` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 39,617 | 4.935 ± 1.142 | 30.47 ± 8.32% | 28.1 / 32.8% | 134.4 KB | 85.7 MB | 490.1 |
| `tmt0` | `diff_k6` | 6 | `[1]*6` | 39,617 | 4.379 ± 0.173 | 25.62 ± 6.52% | 25.9 / 25.3% | **67.2 KB** | 85.7 MB | 364.5 |
| `gdn` | `e2e_k1` | 1 | `[6]` | 39,561 | **2.156 ± 0.189** | 22.03 ± 1.69% | 21.2 / 22.8% | 336.0 KB | 85.7 MB | 211.8 |
| `gdn` | `diff_k3` | 3 | `[2, 2, 2]` | 39,561 | 5.092 ± 0.910 | **28.75 ± 4.98%** | 25.6 / 31.9% | 112.0 KB | 85.7 MB | **439.9** |
| `gdn` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 39,561 | 4.993 ± 0.778 | 27.19 ± 2.89% | 25.0 / 29.4% | 112.0 KB | 85.7 MB | 428.6 |
| `gdn` | `diff_k6` | 6 | `[1]*6` | 39,561 | 4.951 ± 0.358 | 26.25 ± 3.65% | 24.7 / 27.8% | **56.0 KB** | 85.7 MB | 388.7 |
| `tmt0x5+swa` | `e2e_k1` | 1 | `[6]` | 40,139 | **2.873 ± 0.234** | **37.97 ± 4.54%** | 45.0 / 30.9% | 352.8 KB | 85.7 MB | **2,884.6** |
| `tmt0x5+swa` | `diff_k3` | 3 | `[2, 2, 2]` | 40,139 | 3.880 ± 0.597 | 31.56 ± 7.71% | 32.5 / 30.6% | 117.6 KB | 85.7 MB | 1,480.2 |
| `tmt0x5+swa` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 40,139 | 3.873 ± 0.514 | 35.16 ± 6.25% | 37.2 / 33.1% | 117.6 KB | 85.7 MB | 1,253.0 |
| `tmt0x5+swa` | `diff_k6` | 6 | `[1]*6` | 40,139 | 3.442 ± 0.174 | 27.66 ± 2.95% | 27.5 / 27.8% | **58.8 KB** | 85.7 MB | 815.2 |
| `swax6` | `e2e_k1` | 1 | `[6]` | 39,037 | **3.473 ± 0.306** | **33.12 ± 6.50%** | 41.6 / 24.7% | 193.2 KB | 85.7 MB | **2,803.6** |
| `swax6` | `diff_k3` | 3 | `[2, 2, 2]` | 39,037 | 7.158 ± 1.577 | 26.41 ± 5.34% | 27.5 / 25.3% | 64.4 KB | 85.7 MB | 1,308.3 |
| `swax6` | `diff_k6` | 6 | `[1]*6` | 39,037 | 5.360 ± 0.708 | 27.50 ± 3.96% | 27.5 / 27.5% | **32.2 KB** | 85.7 MB | 1,040.5 |

- **`K = 3` (`[2, 2, 2]`) is the systems knee on the analytic memory-proxy + throughput trade-off:** `K = 4` (`[2, 1, 1, 2]`) achieves identical `33.3%` analytic peak `act_mem_proxy_bytes` as `K = 3` while losing throughput significantly across all `4/4` architectures (`tmt0 -336.0 tok/s p_holm = 0.00001`, `tmt0x5+swa -227.2 p_holm = 0.00025`, `swax6 -57.6 p_holm = 0.00266`, `gdn -11.3 p_holm = 0.00075`; on `tmt0`, `K = 2` `842.0 tok/s` edges `K = 3` `826.1 tok/s`). On `gdn`, `diff_k3` more than doubles throughput vs `e2e_k1` (`+228.1 tok/s`, `p_holm < 0.00001`, `439.9` vs `211.8`), peaking at `K = 3` and declining at `K = 4, 6` (`-51.2 tok/s`, `p_holm = 0.00041`). `K = 6` (`16.7%` analytic act mem proxy) cuts fast-stack throughput sharply (`tmt0x5+swa -665.0 tok/s`, `p_holm < 0.00001`) and causes the sole Holm-significant live-recall drop (`tmt0x5+swa -10.31 pp`, `p_holm = 0.03973`), while achieving the lowest decoupled `diff_k*` mean BPB on 3 of 4 architectures (`tmt0 4.379`, `tmt0x5+swa 3.442`, `swax6 5.360`, `gdn 4.951` vs `5.092`).
- **Honest quality trade-off:** `e2e_k1` remains the prose BPB leader in `5/5` raw paired seed comparisons across every architecture (though `tmt0 diff_k3 - e2e_k1` `p_holm = 0.08707` and `tmt0x5+swa diff_k3 - e2e_k1` `p_holm = 0.18603` are non-significant under Holm). On recurrent stacks, `diff_k3` did not outperform `local_ce_k3` (`p_holm >= 0.49` across the complete `m = 8` family in gitignored JSON), while stabilizing `swax6` (`7.158 ± 1.577` vs `11.153 ± 10.732`).

### Part 2: Asymmetric H-Net Workarounds (`dim 38 vs 48`, `1.90%` Param Spread)
| Mode | `K` | Dim | Params | Prose BPB ↓ | Live Recall ↑ | Bridge MSE | Grad Var | Act Mem Proxy (Analytic) | Peak RSS (Measured) | Train tok/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 1 | 48 | 66,497 | **2.821 ± 0.235** | 28.28 ± 3.47% | 0.0000 | 3.50 | 339.6 KB | 85.7 MB | **2,544.4** |
| `hnet_env_adapter_k3` | 3 | 38 | 65,257 | 3.339 ± 0.488 | **31.56 ± 6.60%** | 0.1685 | 41.40 | **160.6 KB** | 85.7 MB | 1,423.3 |
| `hnet_latent_bridge_k3` | 3 | 48 | 66,497 | 3.887 ± 0.221 | 24.69 ± 4.01% | **0.0228** | **5.55** | 169.8 KB | 85.7 MB | 1,528.1 |

- `hnet_env_adapter_k3` reduces the analytic activation-memory proxy by `-52.7%` (`160.6` vs `339.6 KB`), explicitly decomposed into hidden width `dim = 38` vs `48` (`~0.79×`) leaving `~40%` attributable to structural `K = 3` partitioning, with `+0.519` BPB vs `hnet_e2e` (`p_holm = 0.04748`) and `31.56%` live recall (`4/5` raw wins, `p_holm = 0.32189`).
- `hnet_latent_bridge_k3` achieves `-50.0%` purely structural analytic act-mem proxy reduction at matched `dim = 48` (`169.8 KB`) and `7.4×` lower latent bridge MSE (`0.0228` vs `0.1685`, `p_holm = 0.00992`) yet `+1.066` worse BPB vs `hnet_e2e` (`p_holm = 0.00274`) and `+0.547` worse BPB vs `hnet_env_adapter_k3` (`p_raw = 0.05131`), revealing that low compressed `T/2` latent denoising MSE is insufficient without full-resolution `(B, T, D)` byte-boundary alignment.

## Honest Limitations & Audit Closure
- VPS Claude `M1` and `L1–L2` are fully closed in `docs/w26-d51-k-scaling-hnet.md` (`3482a7d0`): all analytic `act_mem_proxy_bytes` figures are distinguished from flat runtime `Peak RSS` (`76.1–85.7 MB`), `-52.7%` breaks out the `dim 38 vs 48` width factor, `Q1` notes `tmt0 K=2` & `diff_k6` nuances, and `L2` documents gitignored held-out JSON traceability for full `m = 8` rows.
- `120`-update (`batch_mult = 2`) budget keeps live recall below induction saturation (`22%–38%`).

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`f636048fec6f4df7832ac36f2250fb821d3275c7`)
- **Final Cross-Family Re-Audit (`VPS-REAUDIT-CLAUDE-W26-D51-K-SCALING-HNET`):** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)**, **`145 passed in 10.87s`** VPS Linux CPU (`HEAD == 3482a7d0d9c97bc4a0c6756be2f932b2c94383fe`, `0` bytes diff `f636048f..HEAD` in `src/ test/ scripts/`, `0` `.local` ancestor emails, `0` tracked `runs/`).
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests (`git show f636048fec6f4df7832ac36f2250fb821d3275c7:<path> | sha256sum`):**
  - `src/tmt/runtime/d51_k_scaling_hnet.py`: `c7f13eb7f1e4a2475f3a3e2a47ab1f088e3ff7a38db13d88eacc14d156f46b9b`
  - `scripts/run_d51_k_scaling_hnet.py`: `5ef331d97a7123e991558bc1e963aa287a8912a036296b65f2288bc4c51abf03`
  - `test/runtime/test_d51_k_scaling_hnet.py`: `084e89e3252f1ff458b421aa0593d18c8dcf8b3e151563b0955f5ddc5e67a27e`
  - Gitignored `runs/held_out_w26_d51_k_hnet_f636048.json` *(original host)*: `1a901a3b4b3944b54283de43d57d3d679970c4120398923f6b84f29638092614`
