# Wave 28 `D#51` Pre-Registration (committed with the code/test freeze, BEFORE the held-out run)

Request `R-W28-GROK-D51-HIGH-POWER-UNEQUAL-123`. Builds on the frozen Wave 27 commit `266815eee` (`origin/feat/w27-d51-unequal-blocks-hnet`). Wave 27 files are not modified. All Wave 28 code lives in `src/tmt/runtime/d51_high_power_unequal_123.py` and imports the frozen Wave 26 and Wave 27 modules.

## Why this run exists

Wave 27 (`n = 5`, `df = 4`, Holm `m = 8`) found heavy-rear `[1,2,3]` lower than symmetric `[2,2,2]` on `5/5` seeds on `tmt0` (`−1.146` BPB, `p_raw = 0.0339`, `p_holm = 0.0703`) and on `4/5` seeds on `tmt0x5+swa` (`−0.850`, `p_holm = 0.131`). Superiority was not confirmed. Wave 27 also showed `hnet_latent_bridge_k3` trails `hnet_env_adapter_k3` by `+0.553` BPB (`p_holm = 0.0153`), and `hnet_dual_res_bridge_k3` failed to close that gap (`−0.145`, not significant) at a full-inventory analytic peak of `367.2 KB`.

## Design

**Part 1 — high-power unequal `K = 3`.** Same 6-layer iso-parameter stacks as Wave 26/27. Regimes: `e2e_k1 [6]`, `diff_k3_222 [2,2,2]`, `diff_k3_123 [1,2,3]`, `diff_k3_132 [1,3,2]`. Heavy-front `[3,2,1]` is not re-run. Architectures: `tmt0` (`39,617` params, `dim 48`), `tmt0x5+swa` (`40,139`, `dim 42`), and `gdn` (`39,561`). Base-stack parameters are identical across partitions within an architecture (`0.0%`). Update rule, token budget (`120` updates, `batch_mult = 2`), and noise stream are the frozen Wave 27 trainer.

`gdn` is included because the dev timing gate cleared the budget. One full dev seed (3 architectures × 4 regimes + 4 H-Net modes) took `640.6 s` at `workers = 3`. Held-out `n = 10` at `workers = 5` is two waves of that seed, about `21 min`, inside the `~30–40 min` comfort window.

**Part 2 — `hnet_bottleneck_env_k3`.** The trunk is the latent H-Net at `dim = 48` (`66,497` trunk params). Two rank-2 pointwise upsamples (`288` parameters, last linear zero-initialized) bring the total to `66,785`. Spread versus the narrow env adapter (`65,257`, `dim 38`) is `(66785 − 65257) / 65257 = 2.34%`, within `≤ 3%`. Spread versus `hnet_e2e` (`66,497`) is `0.433%`. Auxiliary bridge / local-CE parameters match the latent bridge (`50,626`) and are discarded at inference.

Between stages the sender forms a byte-resolution view (detached byte state plus a parameter-free causal upsample of the latent trunk) and compresses it with a parameter-free channel bottleneck: output channel `i` is the mean of channels `i` and `i + D/2` at the same time index (`dim → dim/2`). The receiving stage owns the rank-2 upsample (`dim/2 → dim`), adds the causally pooled result onto the latent trunk, and never sends gradient through the boundary (`stop_gradient`). Unit tests require exact `0.0` future-token leakage and exact `0.0` cross-stage gradients.

## Memory metrics (analytic inventory versus measured RSS)

* Part 1 `stage_mem_bytes`: `P_s * B * T * D * 4`. Same convention as Wave 26/27. Not a measured allocation.
* Part 2 full inventory: the Wave 27 latent-bridge tensor count, plus an emit group (byte-resolution boundary view at width `D`, compressed boundary at width `D/2`) and a receive group (compressed boundary, upsample back to `D`, pooled add at `T_c`). A stage that both emits and receives counts `max(emit, receive)` because those groups are sequential. Vocab-wide logits are excluded for every mode. This is not `ru_maxrss`.
* `peak_rss_mb` is process-level `ru_maxrss`, reported separately. At this scale it is dominated by Python and MLX.
* Throughput is single-process sequential CPU training. It is not a multi-GPU or pipeline measurement.
* `hetero_fit_index` uses the same hypothetical VRAM profiles as Wave 27.

## Dev calibration (`DEV_SEEDS = (11, 22, 33)` only)

Shared settings are the Wave 26/27 defaults (`lr = 8e-3`, `updates = 120`, `bridge = 0.5`, `local_ce = 0.5`). No new loss weight was searched. Artifact: `runs/dev_w28_d51_hp_unequal_123.json` (gitignored).

Re-running the frozen Wave 27 trainer reproduces that wave's published dev means for every overlapping cell except `tmt0` `[2,2,2]`, which is `4.725 ± 1.035` here (per seed `3.546`, `5.143`, `5.486`) rather than the `3.407 ± 0.341` written in the Wave 27 pre-registration. `[1,2,3]` and `[1,3,2]` on `tmt0`, and all three `tmt0x5+swa` partitions, match the Wave 27 pre-registration to three decimals. The held-out below uses this freeze's trainer, not the earlier written `3.407`.

| Arch | Regime | Partition | Params | BPB (mean ± sd) | Live recall | Bridge MSE | tok/s | Analytic stage mem |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `tmt0` | `e2e_k1` | `[6]` | 39,617 | 2.635 ± 0.353 | 32.3% | 0 | 2,617 | 396.0 KB |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | 39,617 | 4.725 ± 1.035 | 26.8% | 0.201 | 1,120 | 132.0 KB |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | 39,617 | 3.496 ± 0.176 | 27.3% | 0.163 | 1,010 | 66 / 132 / 198 KB |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | 39,617 | 3.979 ± 0.601 | 25.8% | 0.144 | 1,088 | 66 / 198 / 132 KB |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | 40,139 | 2.651 ± 0.153 | 40.6% | 0 | 2,816 | 346.5 KB |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | 40,139 | 4.370 ± 0.776 | 33.3% | 0.269 | 1,106 | 115.5 KB |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | 40,139 | 3.588 ± 0.413 | 33.1% | 0.293 | 1,151 | 57.8 / 115.5 / 173.2 KB |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | 40,139 | 4.320 ± 0.920 | 31.2% | 0.232 | 1,073 | 57.8 / 173.2 / 115.5 KB |
| `gdn` | `e2e_k1` | `[6]` | 39,561 | 2.141 ± 0.101 | 26.0% | 0 | 556 | 330.0 KB |
| `gdn` | `diff_k3_222` | `[2,2,2]` | 39,561 | 4.586 ± 0.219 | 24.7% | 0.202 | 369 | 110.0 KB |
| `gdn` | `diff_k3_123` | `[1,2,3]` | 39,561 | 3.636 ± 0.358 | 25.0% | 0.173 | 307 | 55 / 110 / 165 KB |
| `gdn` | `diff_k3_132` | `[1,3,2]` | 39,561 | 4.436 ± 0.072 | 28.4% | 0.178 | 327 | 55 / 165 / 110 KB |

| H-Net mode | dim | Params | Aux | BPB | Live recall | Bridge MSE | Full-inventory peak | RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 48 | 66,497 | 0 | 2.523 ± 0.065 | 33.9% | 0 | 334.0 KB | 87.9 MB |
| `hnet_env_adapter_k3` | 38 | 65,257 | 30,458 | 3.211 ± 0.142 | 28.1% | 0.187 | 158.3 KB | 87.9 MB |
| `hnet_latent_bridge_k3` | 48 | 66,497 | 50,626 | 3.813 ± 0.240 | 24.0% | 0.0224 | 233.5 KB | 87.9 MB |
| `hnet_bottleneck_env_k3` | 48 | 66,785 | 50,626 | 4.064 ± 0.397 | 24.7% | 0.0273 | 333.2 KB | 87.9 MB |

Dev gap: `latent − env = +0.602` BPB, `latent − bottleneck = −0.251` (bottleneck is worse), closure fraction `−0.416`. The compressed boundary does not improve dev BPB over the plain latent bridge. Its full-inventory peak sits on the `hnet_e2e` ceiling (`333` vs `334 KB`), above the latent bridge (`233.5 KB`) and below Wave 27 dual-res (`366.5 KB` on the same dev seeds). RSS is flat and is not that inventory.

**Dev verdict stated before held-out:** heavy-rear is the best `K = 3` partition on the dev mean for all three architectures, but `n = 3` is not a confirmation. The bottleneck is not expected to close the latent-versus-env BPB gap.

## Seed check

`HELDOUT_SEEDS = (27201, 27212, 27223, 27234, 27245, 27256, 27267, 27278, 27289, 27300)`. A token-boundary search (`git log --all -G` with non-digit boundaries around each integer) returns no commits. These seeds are disjoint from `DEV_SEEDS`, Wave 26 held-out seeds, and Wave 27 held-out seeds. Raw `git log -S` also matches digit runs inside unrelated historical floats (for example `0.0016307272017002106`); those are not seed assignments.

## Pre-registered hypotheses (held-out, `n = 10`, `df = 9`)

Statistics: paired Student-t, 95% CIs (raw and Holm-adjusted), Holm–Bonferroni within each metric family. Part 1: `m = 6` contrasts per architecture × metric (`123−222`, `132−222`, `123−132`, `222−e2e`, `123−e2e`, `132−e2e`). Part 2: `m = 6` contrasts per metric (bottleneck−latent, bottleneck−env, bottleneck−e2e, env−e2e, latent−e2e, latent−env). Metric families: `prose_bpb`, `live_recall_choice`, `bridge_mse`, `grad_norm_var`, `train_tokens_per_sec`. "Significant" means Holm-adjusted `p < 0.05`. Positive mean difference means the first-named arm is larger.

**Part 1**

* **P1-H1 (heavy-rear does not degrade):** `[1,2,3] − [2,2,2]` prose BPB is not significantly positive on any architecture, and the point estimate is `< +0.5` BPB. Dev: `−1.229`, `−0.782`, `−0.950`.
* **P1-H2 (primary, the unresolved Wave 27 claim):** `[1,2,3]` has lower prose BPB than `[2,2,2]` (paired mean `< 0`) on `tmt0`. Holm significance at `m = 6`, `df = 9` is the confirmatory bar. Dev and Wave 27 point the same way; significance was not reached at `n = 5` and is not assumed here.
* **P1-H3 (`[1,3,2]` is not a win over symmetric):** `[1,3,2] − [2,2,2]` is not significantly negative on prose BPB. The point estimate may still be negative (dev: `−0.746`, `−0.051`, `−0.150`).
* **P1-H4 (E2E remains best):** `e2e_k1` has lower BPB than every `K = 3` partition on every architecture.
* **P1-H5 (recall):** no Holm-significant live-recall difference among the three `K = 3` partitions.
* **P1-H6 (throughput):** on `tmt0` and `tmt0x5+swa`, both unequal partitions are within `±10%` of `[2,2,2]` mean tok/s. On `gdn`, dev heavy-rear is `−16.8%` (`307` vs `369` tok/s), so a violation there is expected and is a sequential-scan effect, not a quality result.
* **P1-H7 (analytic memory, deterministic):** peak stage memory of `[1,2,3]` and `[1,3,2]` is exactly `1.5×` `[2,2,2]` and `0.5×` `e2e_k1`. On hypothetical `rear_big (1,1,2)`, `[1,2,3]` ties `[2,2,2]` at fit index `1.333`.

**Part 2**

* **P2-H1 (primary, expected to FAIL):** `hnet_bottleneck_env_k3` closes `≥ 50%` of the latent-versus-env gap, i.e. `BPB(bottleneck) ≤ BPB(latent) − 0.5 * (BPB(latent) − BPB(env))`, with Holm-significant `bottleneck − latent < 0`. Dev closure is `−41.6%`. Prediction: the criterion is not met.
* **P2-H2:** bottleneck bridge MSE stays within `2×` of the latent bridge and below the env adapter. Dev: `0.027` vs `0.022` vs `0.187`.
* **P2-H3:** `hnet_e2e` keeps the lowest BPB.
* **P2-H4 (deterministic memory):** under the full inventory, the bottleneck peak is above the latent bridge and below Wave 27 dual-res (`366.5 KB` dev / `367.2 KB` held-out), and it lands on the `hnet_e2e` ceiling (dev `333.2` vs `334.0 KB`). `peak_rss_mb` stays flat and is not used as the stage-memory claim.
* **P2-H5 (recall):** no Holm-significant live-recall difference between the bottleneck and any other mode.

Negative or null outcomes will be reported as such.

## Protocol

1. Code, tests, the runner, and this document are one freeze commit after the full compiled CPU pytest suite passes (`0` failures, `0` skips).
2. Exactly one held-out run (`--mode held_out`, no overrides, `--workers 5`) behind the `O_EXCL` lock `runs/held_out_w28_d51_hp_unequal_123.lock`.
3. After the run: `git diff --binary <freeze>..HEAD -- src/ test/ scripts/` must be `0` bytes. Only `docs/` changes after the freeze.
