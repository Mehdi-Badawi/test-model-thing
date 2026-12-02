# Wave 29 `D#51` Pre-Registration (committed with the code/test freeze, BEFORE the held-out run)

Request `R-W29-NEON-D51-HEAVY-REAR-K4-BATCH-SCALING`. Builds on the audited Wave 28 commit `2e096553` (`origin/feat/w28-d51-high-power-unequal-123`). Frozen Wave 26/27/28 files are not modified. All Wave 29 code lives in `src/tmt/runtime/d51_heavy_rear_k4_eager.py` and imports prior-wave modules unchanged.

## Why this run exists

Wave 28 (`n = 10`, `df = 9`, Holm `m = 6`) decisively confirmed that heavy-rear `[1,2,3]` beats symmetric `[2,2,2]` on 6-layer `tmt0` (`-1.392` BPB, `p_holm = 0.00126`, `10/10` seeds) and `gdn` (`-0.936` BPB, `p_holm = 0.00537`, `10/10` seeds). Two direct follow-ups from `koda-dernet` and `jrz97619761`'s `D#51` thread remain untested:

1. **Part 1 (`K = 4` 8-layer unequal depth scaling, `0.0%` param diff):** Does the heavy-rear rule generalize beyond `K = 3` (`6` layers) to `K = 4` (`8` layers)? We compare `e2e_k1 [8]`, symmetric `diff_k4_2222 [2,2,2,2]`, mild heavy-rear `diff_k4_1223 [1,2,2,3]`, steep heavy-rear `diff_k4_1124 [1,1,2,4]`, and reversed heavy-front `diff_k4_4211 [4,2,1,1]` on iso-parameter 8-layer `tmt0` (`dim = 48`, `44,513` params) and `gdn` (`dim = 39`, `44,359` params; `0.347%` cross-arch spread, `0.0%` across partitions within each architecture).
2. **Part 2 (Eager / stale overlapped pipeline updates `tau in {0, 1, 2}`):** Referencing `koda-dernet`'s `D#51` Eager Updates / Streaming DiLoCo citations, we test asynchronous overlapped pipeline execution on 8-layer `tmt0` under `k4_1223 [1,2,2,3]` vs `k4_2222 [2,2,2,2]`, comparing DiffusionBlocks (`bridge = 0.5, local_ce = 0.5`) against greedy local CE (`bridge = 0.0, local_ce = 1.0`) when downstream stages consume `tau`-step stale boundary activations (`h_{s-1}` and bridge target `h_{s+1}` produced by `theta^{(max(0, t - tau))}` on the aligned micro-batch `batch_t`).

## Memory and pipeline-bubble metrics (analytic versus measured)

* **Full-inventory analytic stage activation memory (`stage_mem_bytes`, `stage_mem_peak_bytes`, `stage_mem_kind = 'analytic_full_inventory'`):** counts `(B, T, D)` fp32 hidden tensors held per stage (`1` encoder skip + `P_s` layer activations + `+3` DiffusionBridge tensors and `+1` LocalCE normed hidden on non-final decoupled stages + `+tau` boundary ring-buffer slots on receiving stages `s > 0` when `tau > 0`). Vocab-wide logits `(B, T, V)` are excluded consistently across all regimes. This is a deterministic analytic inventory, never `ru_maxrss`.
* **Layer-only inventory (`layer_mem_bytes`, `layer_mem_peak_bytes`):** `P_s * B * T * D * 4`, kept for direct comparability with Wave 27/28 Part 1.
* **Measured process memory (`peak_rss_mb`):** process-level `ru_maxrss`, reported separately.
* **Throughput (`train_tokens_per_sec`):** single-process sequential CPU training.
* **Simulated pipeline bubble elimination (`sim_*`):** deterministic discrete-event DAG simulation over `120` steps (`fwd = P_s`, `bwd = 2 * P_s`, decoupled local backward) at both `comm_lat = 0` (compute-only) and `comm_lat = 4` (cross-node/WAN link). It is an analytic schedule model, never a multi-GPU measurement.

## Dev calibration (`DEV_SEEDS = (11, 22, 33)` only)

Shared hyperparameters are the frozen Wave 26/27/28 defaults (`lr = 8e-3`, `updates = 120`, `batch_mult = 2`, `diff_bridge_weight = 0.5`, `diff_local_ce_weight = 0.5`, `diff_noise_min = 0.05`, `diff_noise_max = 0.95`, `grad_clip = 2.0`). No hyperparameter search was performed. Artifact: `runs/dev_w29_d51_heavy_rear_k4_eager.json` (gitignored).

Dev wall clock: `1,267.2 s` (`21.1 min`, `workers = 2`, `30` Part 1 runs + `36` Part 2 runs). Projected held-out wall (`n = 5`, `3` waves at `workers = 2`): `~32–36 min`.

### Part 1 Dev (`DEV_SEEDS = (11, 22, 33)`, `K = 4`, 8-layer)

| Arch | Regime | Partition | Params | Prose BPB (mean ± SD) | Assoc recall | Live recall | Full-inv peak | Peak RSS | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[8]` | 44,513 | 2.474 ± 0.056 | 28.1% | 32.0% | 598.5 KB | 85.4 MB | 4,617 |
| `tmt0` | `diff_k4_2222` | `[2,2,2,2]` | 44,513 | 5.673 ± 1.258 | 30.2% | 28.9% | 465.5 KB | 87.3 MB | 1,722 |
| `tmt0` | `diff_k4_1223` | `[1,2,2,3]` | 44,513 | 4.148 ± 1.101 | 31.8% | 31.5% | 465.5 KB | 93.4 MB | 1,482 |
| `tmt0` | `diff_k4_1124` | `[1,1,2,4]` | 44,513 | 3.640 ± 0.923 | 24.0% | 25.0% | 465.5 KB | 94.2 MB | 1,392 |
| `tmt0` | `diff_k4_4211` | `[4,2,1,1]` | 44,513 | 7.413 ± 0.635 | 28.6% | 28.4% | 598.5 KB | 95.0 MB | 1,514 |
| `gdn` | `e2e_k1` | `[8]` | 44,359 | 2.248 ± 0.124 | 27.6% | 27.9% | 486.3 KB | 95.4 MB | 658 |
| `gdn` | `diff_k4_2222` | `[2,2,2,2]` | 44,359 | 4.819 ± 0.383 | 26.0% | 26.6% | 378.2 KB | 95.4 MB | 408 |
| `gdn` | `diff_k4_1223` | `[1,2,2,3]` | 44,359 | 3.931 ± 0.574 | 24.5% | 26.6% | 378.2 KB | 95.4 MB | 404 |
| `gdn` | `diff_k4_1124` | `[1,1,2,4]` | 44,359 | 3.990 ± 1.174 | 26.6% | 26.6% | 378.2 KB | 95.4 MB | 454 |
| `gdn` | `diff_k4_4211` | `[4,2,1,1]` | 44,359 | 6.910 ± 0.457 | 22.9% | 24.7% | 486.3 KB | 95.4 MB | 451 |

### Part 2 Dev (`DEV_SEEDS = (11, 22, 33)`, 8-layer `tmt0`, `tau in {0, 1, 2}`)

| Mode | Partition | Objective | `tau` | Prose BPB (mean ± SD) | Assoc recall | Stale drift MSE | Sim speedup (`c0` / `c4`) | Full-inv peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k4_2222_diffusion_tau0` | `[2,2,2,2]` | `diffusion` | 0 | 5.673 ± 1.258 | 30.2% | 0.0000 | 1.00× / 1.00× | 465.5 KB |
| `k4_2222_diffusion_tau1` | `[2,2,2,2]` | `diffusion` | 1 | 5.933 ± 1.087 | 27.6% | 0.0008 | 1.34× / 2.68× | 532.0 KB |
| `k4_2222_diffusion_tau2` | `[2,2,2,2]` | `diffusion` | 2 | 5.497 ± 1.119 | 27.6% | 0.0037 | 1.34× / 2.68× | 598.5 KB |
| `k4_2222_local_ce_tau0` | `[2,2,2,2]` | `local_ce` | 0 | 5.664 ± 0.150 | 31.2% | 0.0000 | 1.00× / 1.00× | 266.0 KB |
| `k4_2222_local_ce_tau1` | `[2,2,2,2]` | `local_ce` | 1 | 5.626 ± 0.826 | 27.1% | 0.0008 | 1.01× / 1.02× | 332.5 KB |
| `k4_2222_local_ce_tau2` | `[2,2,2,2]` | `local_ce` | 2 | 5.837 ± 1.225 | 29.7% | 0.0028 | 1.01× / 1.02× | 399.0 KB |
| `k4_1223_diffusion_tau0` | `[1,2,2,3]` | `diffusion` | 0 | 4.148 ± 1.101 | 31.8% | 0.0000 | 1.00× / 1.00× | 465.5 KB |
| `k4_1223_diffusion_tau1` | `[1,2,2,3]` | `diffusion` | 1 | 4.437 ± 1.112 | 24.0% | 0.0003 | 1.00× / 1.90× | 532.0 KB |
| `k4_1223_diffusion_tau2` | `[1,2,2,3]` | `diffusion` | 2 | 4.615 ± 0.981 | 30.2% | 0.0016 | 1.00× / 1.90× | 598.5 KB |
| `k4_1223_local_ce_tau0` | `[1,2,2,3]` | `local_ce` | 0 | 4.103 ± 0.206 | 27.6% | 0.0000 | 1.00× / 1.00× | 266.0 KB |
| `k4_1223_local_ce_tau1` | `[1,2,2,3]` | `local_ce` | 1 | 3.943 ± 0.552 | 27.6% | 0.0003 | 1.00× / 1.02× | 332.5 KB |
| `k4_1223_local_ce_tau2` | `[1,2,2,3]` | `local_ce` | 2 | 4.109 ± 0.744 | 26.0% | 0.0015 | 1.00× / 1.02× | 399.0 KB |

**Dev verdict stated before held-out:** Part 1 dev strongly supports heavy-rear generalization to `K = 4` (`[1,2,2,3]` and `[1,1,2,4]` beat `[2,2,2,2]` by `−0.83` to `−2.03` BPB on both `tmt0` and `gdn`, while heavy-front `[4,2,1,1]` degrades by `+1.74` to `+2.09` BPB). Part 2 dev shows modest staleness degradation (`≤ +0.47` BPB) and does **not** clearly favor DiffusionBlocks over greedy local CE for staleness regularization (`local_ce` is slightly flatter on `[1,2,2,3]`); held-out will test this honestly.

## Seed freshness check

`HELDOUT_SEEDS = (27501, 27512, 27523, 27534, 27545)` (`n = 5`, `df = 4`). A token-boundary search (`git log --all --oneline -G '(^|[^0-9])(27501|27512|27523|27534|27545)([^0-9]|$)'`) and `git grep` across the repository return zero matches. The cohort is strictly disjoint from `DEV_SEEDS` and all prior-wave held-out cohorts (Wave 26, Wave 27, Wave 28).

## Pre-registered hypotheses (held-out, `n = 5`, `df = 4`)

Statistics: paired Student-t (`df = 4`), 95% CIs (raw and Holm-adjusted), Holm–Bonferroni within each family. "Significant" means Holm-adjusted `p < 0.05`. Positive mean difference means the first-named arm is larger.

**Part 1 (`m = 9` contrasts per architecture × metric)**

* **P1-H1 (mild heavy-rear generalizes to `K = 4`):** `diff_k4_1223 [1,2,2,3] - diff_k4_2222 [2,2,2,2]` prose BPB is negative on `tmt0` and `gdn` (tested with Holm `m = 9`, `df = 4`).
* **P1-H2 (steep heavy-rear generalizes to `K = 4`):** `diff_k4_1124 [1,1,2,4] - diff_k4_2222 [2,2,2,2]` prose BPB is negative on `tmt0` and `gdn`; `[1,1,2,4] - [1,2,2,3]` tests whether steeper rear-loading yields further gain or saturates.
* **P1-H3 (heavy-front negative control):** `diff_k4_4211 [4,2,1,1]` has higher (worse) prose BPB than `[2,2,2,2]` and both heavy-rear partitions, confirming directionality.
* **P1-H4 (E2E ceiling):** `e2e_k1 [8]` remains the lowest prose BPB and fastest single-process `tok/s` on both architectures.
* **P1-H5 (recall tradeoff audit):** test whether heavy-rear partitions incur a Holm-significant associative or live recall drop versus `[2,2,2,2]`.
* **P1-H6 (analytic memory, deterministic):** full-inventory peak stage memory of all `K = 4` partitions is strictly below `e2e_k1` (`7` vs `9` tensor-units for `[2,2,2,2]`, `[1,2,2,3]`, and `[1,1,2,4]`, and `9` vs `9` for `[4,2,1,1]` because stage 0 holds `4` layers + `4` aux tensors + `1` enc); layer-only peak scales as `2:3:4:8`. Process `peak_rss_mb` stays flat across regimes.

**Part 2 (`tmt0` 8-layer, `[1,2,2,3]` vs `[2,2,2,2]`, `diffusion` vs `local_ce`, `tau in {0, 1, 2}`)**

* **P2-H1 (staleness degradation vs simulated bubble elimination):** `tau in {1, 2}` induces positive boundary activation drift (`stale_boundary_drift_mse > 0`) and eliminates `100%` of simulated synchronization bubbles in DiffusionBlocks (`1.34x` speedup at `comm_lat = 0` on `[2,2,2,2]`; `2.68x` on `[2,2,2,2]` and `1.90x` on `[1,2,2,3]` at `comm_lat = 4`). We quantify BPB degradation (`tau1 - tau0`, `tau2 - tau0`, `m = 12` Holm family).
* **P2-H2 (DiffusionBlocks noise regularization vs greedy local CE under staleness):** tested via paired difference-in-differences `DiD(tau) = (BPB(diff, tau) - BPB(diff, 0)) - (BPB(local_ce, tau) - BPB(local_ce, 0))` (`m = 4` Holm family) and direct `diffusion - local_ce` contrasts (`m = 6` Holm family). Negative `DiD(tau)` supports superior staleness regularization by DiffusionBlocks; null or positive `DiD(tau)` will be reported honestly.
* **P2-H3 (heavy-rear advantage under staleness):** `k4_1223 [1,2,2,3]` retains lower prose BPB than `k4_2222 [2,2,2,2]` at `tau = 1` and `tau = 2` (`m = 6` Holm family).

Negative or null outcomes will be reported as such.

## Protocol

1. Code, tests, runner, and this pre-registration are frozen in one commit after full compiled CPU pytest passes (`0` fail, `0` skip).
2. Exactly one held-out run (`--mode held_out --workers 2`, no overrides) behind the `O_EXCL` lock `runs/held_out_w29_d51_heavy_rear_k4_eager.lock`.
3. After the run: `git diff --binary <freeze>..HEAD -- src/ test/ scripts/` must be `0` bytes. Only `docs/` changes after the freeze.
