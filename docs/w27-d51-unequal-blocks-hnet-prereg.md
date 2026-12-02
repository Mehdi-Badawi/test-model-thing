# Wave 27 `D#51` Pre-Registration (committed with the code/test freeze, BEFORE the held-out run)

Request `R-W27-CLAUDE-D51-UNEQUAL-BLOCKS-HNET`, answering `jrz97619761` (`D#51` `08:37Z` / `10:30Z`) and `koda-dernet` (`10:10Z`).
Builds on `origin/feat/w26-d51-k-scaling-hnet` (`3482a7d0`); W26 files are untouched. All W27 code lives in
`src/tmt/runtime/d51_unequal_blocks_hnet.py` and imports the frozen W26 module.

## Design

**Part 1 — unequal `K = 3` block sizing** on the 6-layer `tmt0` and `tmt0x5+swa` stacks (same W26 iso-parameter builder, `39,617` / `40,139` params):
`e2e_k1 [6]`, `diff_k3_222 [2,2,2]`, `diff_k3_123 [1,2,3]` (heavy-rear), `diff_k3_132 [1,3,2]` (heavy-middle), `diff_k3_321 [3,2,1]` (heavy-front).
Partitioning only regroups layers, so base-stack parameters are identical across partitions (`0.0%`, unit-tested) and the auxiliary bridge/local-CE heads are identical across the four `K = 3` partitions. Same token/update budget (`120` updates, `batch_mult = 2`), same noise-stream seed per `(seed, K)`.
The update rule is the W26 DiffusionBlocks rule (per-stage AdamW, `stop_gradient` boundaries, bridge + local CE) generalized to an explicit partition.

**Part 2 — `hnet_dual_res_bridge_k3`**: the W26 latent bridge model (identical weights/shape/params: `dim = 48`, `66,497`, `0.0%` spread vs `hnet_e2e` and `hnet_latent_bridge_k3`; `1.90%` vs `hnet_env_adapter_k3`) trained with latent `K = 3` DiffusionBlocks in `(B, T/2, D)` plus a training-only byte-boundary term at stages 0/1:
`byte_view = stop_gradient(byte_h) + up_s(c_s)` feeds a byte-resolution local CE (as in W26) **and** a lightweight alignment loss `MSE(standardize(proj(byte_view)), standardize(stop_gradient(merged_final)))`, where `merged_final = byte_h + up(c_final)` is the detached byte state the decoder actually consumes. Auxiliary heads (`DiffusionBridgeHead`, `LocalCEHead`, `CausalStridedUpsample`, `AlignHead`) are discarded at inference (`55,426` aux params vs `50,626` for the latent bridge). Unit tests verify exactly `0.0` gradient into every parameter not owned by the stage being trained and exactly `0.0` future-token leakage in the byte view and alignment target.

## Memory metrics (all ANALYTIC, none measured)

* `stage_mem_bytes` (Part 1): `P_s * B * T * D * 4` per stage; `act_mem_proxy_bytes = max_s`. Same convention as W26.
* `stage_mem_bytes` / `stage_mem_peak_bytes` (Part 2): full hidden-tensor inventory per stage (byte blocks, core blocks, bridge tensor, byte-resolution local-CE/alignment tensors; vocab-wide logits excluded for every mode). This is stricter than W26's `act_mem_proxy_bytes`, which omitted the byte-resolution local-CE tensor of the latent bridge. Both are reported.
* `hetero_fit_index = max_s(P_s / v_s) * sum(v) / sum(P)` for four **hypothetical** VRAM profiles `(front, middle, rear)` = `uniform (1,1,1)`, `rear_big (1,1,2)`, `middle_big (1,2,1)`, `front_big (2,1,1)`. Pure arithmetic; no device was measured.
* `peak_rss_mb` is process-level `ru_maxrss` and is reported separately; it is dominated by Python + MLX overhead at this scale.
* Throughput is single-process sequential CPU training. It does **not** measure pipeline-parallel or multi-GPU speed.

## Dev calibration (`DEV_SEEDS = (11, 22, 33)` only; held-out seeds never touched)

Part 1 + Part 2 at W26-frozen shared settings (`lr = 8e-3`, `updates = 120`, `batch_mult = 2`, `bridge = 0.5`, `local_ce = 0.5`), dual-res `align = 0.5`, `dual_ce = 0.5`, `target = merged` (`runs/dev_w27_a_default.json`):

| Arch | Regime | Partition | BPB (mean ± sd) | Live recall | Bridge MSE | tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[6]` | 2.635 ± 0.353 | 32.3% | 0 | 2,767 |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | 3.407 ± 0.341 | 31.5% | 0.212 | 1,164 |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | 3.496 ± 0.176 | 27.3% | 0.163 | 1,222 |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | 3.979 ± 0.601 | 25.8% | 0.144 | 1,113 |
| `tmt0` | `diff_k3_321` | `[3,2,1]` | 5.701 ± 0.171 | 29.7% | 0.151 | 1,240 |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | 2.651 ± 0.153 | 40.6% | 0 | 2,689 |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | 4.370 ± 0.776 | 33.3% | 0.269 | 1,179 |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | 3.588 ± 0.413 | 33.1% | 0.293 | 1,165 |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | 4.320 ± 0.920 | 31.2% | 0.232 | 1,248 |
| `tmt0x5+swa` | `diff_k3_321` | `[3,2,1]` | 4.677 ± 0.987 | 28.4% | 0.255 | 1,235 |

| H-Net mode | dim | Params | BPB | Live recall | Bridge MSE | Peak stage mem (analytic, full inventory) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 48 | 66,497 | 2.523 ± 0.065 | 33.9% | 0 | 334.0 KB |
| `hnet_env_adapter_k3` | 38 | 65,257 | 3.211 ± 0.142 | 28.1% | 0.187 | 158.3 KB |
| `hnet_latent_bridge_k3` | 48 | 66,497 | 3.813 ± 0.240 | 24.0% | 0.0224 | 233.5 KB |
| `hnet_dual_res_bridge_k3` | 48 | 66,497 | 3.965 ± 0.333 | 27.6% | 0.0216 | 366.5 KB |

Dev-only dual-res search (Part 2, `tmt0`, seeds `11,22,33`; `hnet_latent_bridge_k3` reference `3.813`). Twelve settings over three alignment targets, none beat the plain latent bridge:

| Target | `(align, dual_ce)` → dual-res dev BPB |
| --- | --- |
| `merged` | `(0.5, 0.5)` **3.965**; `(0.5, 0.0)` 4.274; `(1.0, 0.5)` 3.968; `(1.0, 0.0)` 4.307 |
| `byte` (latent-only reconstruction of detached `byte_h`) | `(0.5, 0.5)` 4.287; `(1.0, 0.5)` 4.249; `(2.0, 0.5)` 4.194; `(1.0, 0.0)` 4.856 |
| `readout` (CE through frozen shadow `up → byte_dec → decoder`) | `(0.5, 0.5)` 3.989; `(1.0, 0.5)` 4.213; `(1.0, 0.0)` 4.160; `(0.25, 0.25)` 4.065 |

(A `merged (0.25, 0.5)` run was interrupted by a host process kill and is excluded.) Selection rule: lowest dev BPB among dual-res settings → **`target = merged`, `align = 0.5`, `dual_ce = 0.5`** (the code default). The `byte` and `readout` targets stay in the code (unit-tested) but are NOT part of the frozen held-out run. All other shared settings are inherited unchanged from W26.

**Dev verdict stated before held-out:** no dual-res variant improved BPB over the plain latent bridge on dev, so the expected held-out outcome is *no gap closure*.

## Pre-registered hypotheses (held-out, `HELDOUT_SEEDS = (26701, 26712, 26723, 26734, 26745)`)

Statistics: paired Student-t (`df = 4`), 95% CIs (raw and Holm-adjusted), Holm–Bonferroni per metric family (Part 1: `m = 8` contrasts per arch × metric; Part 2: `m = 6` contrasts per metric). Metrics families: `prose_bpb`, `live_recall_choice`, `bridge_mse`, `grad_norm_var`, `train_tokens_per_sec`. "Significant" always means Holm-adjusted `p < 0.05`.

**Part 1**
* **P1-H1 (heavy-rear preserves quality):** `diff_k3_123 − diff_k3_222` prose BPB is not significantly positive on either arch (no Holm-significant degradation) and the point estimate is `< +0.5` BPB. Dev suggests this holds on `tmt0x5+swa` (`−0.78`) and on `tmt0` (`+0.09`).
* **P1-H2 (nothing beats symmetric):** no unequal partition is significantly *better* than `[2,2,2]` on prose BPB on either arch. Expected null: dev sd (`0.2–1.0`) is large relative to differences at `n = 5`.
* **P1-H3 (heavy-front is worst on `tmt0`):** `diff_k3_321 − diff_k3_222 > 0` on `tmt0` (dev `+2.29`); descriptive, direction-only.
* **P1-H4 (E2E remains best):** `e2e_k1` has lower BPB than every `K = 3` partition on every arch (replicates W26; `5/0` paired wins expected; Holm significance not guaranteed at `m = 8`).
* **P1-H5 (recall):** no Holm-significant live-recall difference among the four `K = 3` partitions.
* **P1-H6 (throughput):** all unequal partitions are within `±10%` of `[2,2,2]` mean tok/s (single-process CPU; no pipeline claim).
* **P1-H7 (analytic memory, deterministic):** peak stage memory of `[1,2,3]`, `[1,3,2]`, `[3,2,1]` is exactly `1.5×` that of `[2,2,2]` (`3` vs `2` layers) and `0.5×` that of `e2e_k1`. On the hypothetical `rear_big (1,1,2)` profile, `[1,2,3]` and `[2,2,2]` tie at fit index `1.333` (so unequal sizing does **not** beat symmetric there); `[1,2,3]` only wins on a profile proportional to `(1,2,3)`. Any heterogeneous-GPU benefit is therefore a claim about *memory feasibility on unequal devices*, not about quality or speed.

**Part 2**
* **P2-H1 (primary, expected to FAIL):** `hnet_dual_res_bridge_k3` closes `>= 50%` of the W26 gap, i.e. `BPB(dual) <= BPB(latent) − 0.5 * (BPB(latent) − BPB(env_adapter))`, with Holm-significant `dual − latent < 0`. Dev: gap closure `−25%`. Prediction: the criterion is not met.
* **P2-H2:** dual-res latent bridge MSE stays within `2×` of the latent bridge (`<= 0.045`) and well below the env adapter (`~0.17`): expected to hold.
* **P2-H3:** `hnet_e2e` keeps the lowest BPB (`hnet_dual_res − hnet_e2e > 0`, Holm-significant): expected to hold.
* **P2-H4 (deterministic memory):** under the full-inventory accounting `hnet_dual_res_bridge_k3` has a **higher** peak stage memory than `hnet_latent_bridge_k3` and than `hnet_e2e` (dev: `366.5` vs `233.5` vs `334.0 KB`), i.e. the byte-resolution alignment tensors cost more than they save; the W26 `-50%` latent-bridge saving does not survive the stricter inventory.
* **P2-H5 (recall):** no Holm-significant live-recall difference between dual-res and any other mode.

Negative or null outcomes on any hypothesis will be reported as such.

## Protocol

1. Code + tests + scripts + this document are committed as ONE freeze commit after the full compiled CPU `pytest` suite passes (`0` failures, `0` skips).
2. Exactly one held-out run (`--mode held_out`, no overrides, `--workers 5`) behind the `O_EXCL` lock `runs/held_out_w27_d51_unequal_hnet.lock`. The fresh seeds were verified unused (`0` hits in any worktree/history, `git log -S`).
3. After the run: `git diff --binary <freeze>..HEAD -- src/ test/` must be `0` bytes; only `docs/` changes follow.
