> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w28-d51-high-power-unequal-123` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `2e0965533b23205e8c6724f537c1e339f45477de` *(docs-only report over freeze `ad152b4d9f437b9d1158aa96dca496f632d536da`; built on [PR Draft #110](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/110-w27-d51-unequal-blocks-hnet.md) `266815eee` without modifying Wave 27 frozen files; preregistration `docs/w28-d51-high-power-unequal-123-prereg.md` inside freeze; `git diff --binary ad152b4d9f437b9d1158aa96dca496f632d536da..HEAD -- src/ test/ scripts/` is `0` bytes; `0` `.local` emails across `13` commits ahead of `origin/experiments`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W28-D51-HIGH-POWER-UNEQUAL-123`, `claudeAgent/claude-sonnet-5-5`, **`188 passed in 18.62s`** VPS Linux CPU; Grok author `R-W28-GROK-D51-HIGH-POWER-UNEQUAL-123` `188 passed, 0 failed, 0 skipped`; `4/4` LF freeze SHA-256 digests matched; Wave 27 files untouched; all `df = 9` / `m = 6` Holm contrasts verified)

# PR Title: Partner `D#51`: High-Power `n = 10` Unequal `[1,2,3]` Block Sizing & Compressed Byte-Boundary H-Net (`docs/w28-d51-high-power-unequal-123.md`)

## Summary & Held-Out Results (`10` Fresh Seeds: `(27201..27300)`, `wall = 905.3 s`, `workers = 5`)
Building cleanly on `feat/w27-d51-unequal-blocks-hnet` (`266815eee`) without modifying any Wave 27 files, this PR resolves two open questions from `D#51`:
1. **Part 1 — High-Power `n = 10` Resolution of Unequal `K = 3` Block Sizing (`120` held-out runs, `0.0%` param diff):** Tests `e2e_k1 [6]`, `diff_k3_222 [2,2,2]`, `diff_k3_123 [1,2,3]`, and `diff_k3_132 [1,3,2]` on 6-layer `tmt0` (`39,617` params), `tmt0x5+swa` (`40,139`), and `gdn` (`39,561`) at `120` updates (`batch_mult = 2`).
2. **Part 2 — Compressed Byte-Boundary Skip (`hnet_bottleneck_env_k3`, `40` held-out runs):** Tests whether passing a detached half-width (`dim -> dim/2`) channel-averaged byte-resolution boundary with rank-2 receiving upsamples (`+288` params, `66,785` total, `2.34%` spread vs `hnet_env_adapter_k3`) closes Wave 26/27's latent-bridge BPB gap against `hnet_env_adapter_k3`.

### Part 1 Table (`10`-Seed Mean ± SD, Analytic Tensor Inventory Peak Stage Mem vs Sequential CPU `tok/s`)
| Arch | Regime | Partition | Params | Prose BPB ↓ | Live Recall ↑ | Peak Stage Mem (Analytic) | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[6]` | `39,617` | **`2.638 ± 0.251`** | **`33.8%`** | `396.0 KB` | **`4,096`** |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | `39,617` | `4.712 ± 0.746` | `29.8%` | `132.0 KB` | `1,516` |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | `39,617` | **`3.320 ± 0.184`** | `25.9%` | `198.0 KB` | `1,650` |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | `39,617` | `4.025 ± 0.369` | `26.9%` | `198.0 KB` | `1,533` |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | `40,139` | **`2.863 ± 0.513`** | **`38.6%`** | `346.5 KB` | **`4,002`** |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | `40,139` | `3.869 ± 0.939` | `31.3%` | `115.5 KB` | `1,650` |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | `40,139` | `3.329 ± 0.322` | `32.7%` | `173.2 KB` | `1,600` |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | `40,139` | `3.590 ± 0.281` | `30.8%` | `173.2 KB` | `1,556` |
| `gdn` | `e2e_k1` | `[6]` | `39,561` | **`2.382 ± 0.275`** | `27.8%` | `330.0 KB` | **`706`** |
| `gdn` | `diff_k3_222` | `[2,2,2]` | `39,561` | `4.672 ± 0.664` | `26.2%` | `110.0 KB` | `456` |
| `gdn` | `diff_k3_123` | `[1,2,3]` | `39,561` | **`3.736 ± 0.308`** | `26.4%` | `165.0 KB` | `463` |
| `gdn` | `diff_k3_132` | `[1,3,2]` | `39,561` | `4.768 ± 0.650` | `23.7%` | `165.0 KB` | `455` |

- **BREAKTHROUGH Part 1 (`df = 9`, `m = 6` Holm):** Heavy-rear `[1,2,3]` decisively beats symmetric `[2,2,2]` on **`10/10` seeds** for both **`tmt0`** (**`-1.392` BPB**, 95% CI `[−1.950, −0.834]`, Holm CI `[−2.116, −0.669]`, **`p_holm = 0.00126`**) and **`gdn`** (**`-0.936` BPB**, Holm CI `[−1.549, −0.323]`, **`p_holm = 0.00537`**), while `[1,2,3]` also beats `[1,3,2]` on `10/10` seeds (`−0.705` & `−1.032`, `p_holm <= 0.00126`). On `tmt0x5+swa`, `[1,2,3] − [2,2,2]` stays negative (`−0.540` BPB, `8/10` seeds, `p_raw = 0.04824`) but is non-significant after Holm (`p_holm = 0.19298`). Heavy-middle `[1,3,2]` is not significantly better than `[2,2,2]` on any stack (`tmt0` `p_holm = 0.06246`), and reduces `tmt0` live recall (`−2.89 pp`, `p_holm = 0.04312`, failing `P1-H5` there). Analytic peak stage memory of unequal partitions is `1.5×` symmetric and `0.5×` `e2e_k1` (tying `[2,2,2]` at `1.333` fit index on heterogeneous `rear_big (1,1,2)`). `e2e_k1` remains the overall quality & `tok/s` ceiling.

### Part 2 Table (`H-Net` `K = 3` Symmetric-I/O Workarounds, `n = 10`)
| Mode | Dim | Params | Aux | Prose BPB ↓ | Live Recall ↑ | Bridge MSE | Full-Inventory Peak | Peak RSS | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | `48` | `66,497` | `0` | **`2.762 ± 0.150`** | `28.5%` | `0` | `338.4 KB` | `87.5 MB` | **`2,797`** |
| `hnet_env_adapter_k3` | `38` | `65,257` | `30,458` | `3.268 ± 0.213` | `25.7%` | `0.184` | **`160.1 KB`** | `87.5 MB` | `1,459` |
| `hnet_latent_bridge_k3` | `48` | `66,497` | `50,626` | `3.970 ± 0.201` | `25.2%` | **`0.025`** | `236.2 KB` | `87.5 MB` | `1,481` |
| `hnet_bottleneck_env_k3` | `48` | `66,785` | `50,626` | `4.003 ± 0.310` | `24.5%` | `0.034` | `336.8 KB` | `87.5 MB` | `1,490` |

- **Honest Negative Part 2:** `hnet_bottleneck_env_k3` fails pre-registered `P2-H1` (`+0.033` BPB vs `hnet_latent_bridge_k3`, 95% CI `[−0.258, +0.324]`, `p_holm = 0.80248`, `5/10` seeds each way, **`-4.7%` gap closure** vs `env_adapter`), remaining `+0.736` worse than `hnet_env_adapter_k3` (`p_holm = 0.00045`, `10/10`) and `+1.242` worse than `hnet_e2e` (`p_holm = 0.00002`, `10/10`), while increasing full-inventory analytic stage peak to **`336.8 KB`** (`~hnet_e2e` `338.4 KB`, above latent `236.2 KB`).

## Honest Caveats & Audit Disclosures (`0/0/0/2` Low Notes)
1. **L1 (Gitignored `runs/` artifacts on VPS):** The `3` gitignored `runs/*` artifacts (`.json`/`.lock`) reside on Host R and were absent on the clean VPS audit checkout, so VPS verified exact `4/4` LF freeze SHA-256 blobs + internal mathematical reconciliation of all `df = 9`/`m = 6` Holm rows and analytic peak memory formulas.
2. **L2 (Process-level `ru_maxrss`):** `Peak RSS` (`87.5 MB` across all `4` H-Net modes) is process-wide `ru_maxrss` over sequential runs within each worker process, so it cannot isolate per-mode stage activation savings at this small `dim = 48` scale (which is tracked via the analytic full tensor inventory instead).
3. `tmt0x5+swa` heavy-rear remains unresolved (`8/10`, `p_raw = 0.048`, `p_holm = 0.193`); `[1,2,3]` trades `−3.83 pp` (`p_holm = 0.075` NS) / `[1,3,2]` `−2.89 pp` (`p_holm = 0.043`) live recall on `tmt0`; `hnet_env_adapter_k3` carries the `dim 38 vs 48` width confound; throughput & RSS are single-process CPU.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`ad152b4d9f437b9d1158aa96dca496f632d536da`)
- **Cross-Family Audit (`VPS-AUDIT-CLAUDE-W28-D51-HIGH-POWER-UNEQUAL-123`):** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)**, **`188 passed in 18.62s`** VPS Linux CPU (`HEAD == 2e0965533b23205e8c6724f537c1e339f45477de`, `0B` diff `ad152b4d..HEAD` in `src/ test/ scripts/`, `0` `.local` emails across `origin/experiments..HEAD`, `0` tracked `runs/`).
- `src/tmt/runtime/d51_high_power_unequal_123.py` (`7ce46d6d5d56502deb5a30394b8c68fd79e36e2aaa0de4c31d2ce4a21af920a3`), `scripts/run_d51_high_power_unequal_123.py` (`7b813017ef0aaa5300a3870daf120eed47f34a973158c37b226f6479baf6c639`), `test/runtime/test_d51_high_power_unequal_123.py` (`1ab13f0703d903221ff3f72ad214a881d5e5292be98d84d626db4854f8d7b5bc`), `docs/w28-d51-high-power-unequal-123-prereg.md` (`6171cbcbbde664072e8ff5143efe531aaf564d2a543c06731e332d7d0ebf8f77`).
