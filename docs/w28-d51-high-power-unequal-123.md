# Wave 28 (`D#51`): High-Power Resolution of Unequal `[1,2,3]` and a Compressed Byte-Boundary H-Net

Request `R-W28-GROK-D51-HIGH-POWER-UNEQUAL-123`. Builds on the audited Wave 27 commit `266815eee` without modifying Wave 27 files. Protocol: dev seeds `(11, 22, 33)` → pre-registration inside the freeze (`ad152b4d9f437b9d1158aa96dca496f632d536da`) → one held-out run on fresh seeds `(27201, 27212, 27223, 27234, 27245, 27256, 27267, 27278, 27289, 27300)` behind `runs/held_out_w28_d51_hp_unequal_123.lock`. The pre-registration (`docs/w28-d51-high-power-unequal-123-prereg.md`) was committed before any held-out number existed.

> **Memory-metric scope.** Every number named `stage_mem` or "peak stage mem" is a deterministic analytic tensor inventory (`tensor count × B × T × D × 4` bytes, with the `D/2` boundary counted at half width). It is not a runtime allocation. The only measured memory is process `Peak RSS` (`ru_maxrss`), which stays at about `87–88 MB` for every H-Net mode. Throughput is single-process sequential CPU training.

## Executive summary

### Does heavy-rear `[1,2,3]` beat symmetric `[2,2,2]` at `n = 10`?

Yes on `tmt0` and `gdn`. Not confirmed on `tmt0x5+swa`.

* **`tmt0`:** `[1,2,3] − [2,2,2] = −1.392` BPB, 95% CI `[−1.950, −0.834]`, Holm CI `[−2.116, −0.669]`, `t_9 = −5.646`, `p_raw = 0.00032`, **`p_holm = 0.00126`**, lower on **`10/10`** seeds. Wave 27's unresolved `−1.146` (`p_holm = 0.070`, `df = 4`, `m = 8`) is a confirmed improvement at `df = 9`, `m = 6`.
* **`gdn`:** `−0.936` BPB, Holm CI `[−1.549, −0.323]`, `p_holm = 0.00537`, **`10/10`** seeds.
* **`tmt0x5+swa`:** `−0.540` BPB, raw CI `[−1.075, −0.005]`, `p_raw = 0.048`, **`p_holm = 0.193`**, lower on `8/10` seeds. The point estimate stays negative. Holm does not call it.

Heavy-middle `[1,3,2]` is not significantly better than symmetric on any architecture (closest: `tmt0` `−0.687`, `p_holm = 0.062`). On `tmt0` and `gdn`, `[1,2,3]` is also significantly better than `[1,3,2]` (`−0.705` and `−1.032`, both `p_holm ≤ 0.0013`, `10/10`). `e2e_k1` remains the quality ceiling on `tmt0` and `gdn` (every `K = 3` contrast Holm-significant). On `tmt0x5+swa`, only `[1,3,2] − e2e` is Holm-significant (`+0.727`, `p_holm = 0.016`); `[1,2,3] − e2e` is `+0.466`, `p_holm = 0.193`.

Parameter count does not move (`0.0%` within each architecture). Analytic peak stage memory of `[1,2,3]` and `[1,3,2]` is exactly `1.5×` symmetric and `0.5×` end-to-end. On the hypothetical `rear_big (1,1,2)` profile, `[1,2,3]` still only ties `[2,2,2]` (fit index `1.333`). The quality gain is real on `tmt0` and `gdn`. It is not a memory win on equal devices.

### Does the compressed byte-boundary skip close the latent-bridge gap?

No. `hnet_bottleneck_env_k3 − hnet_latent_bridge_k3 = +0.033` BPB, 95% CI `[−0.258, +0.324]`, `p_holm = 0.802`, `5/10` seeds each way. Gap closure versus the env adapter is **`−4.7%`** (dev was `−42%`). Pre-registered P2-H1 fails, as the dev run predicted.

The latent bridge still trails the env adapter by **`+0.702`** BPB (`p_holm = 0.00002`, `10/10`), a sharper copy of Wave 27's `+0.553`. The bottleneck is **`+0.736`** worse than the env adapter and **`+1.242`** worse than `hnet_e2e` (both Holm-significant, `10/10`). Its bridge MSE stays low (`0.034` vs latent `0.025` vs env `0.184`): the bridge-MSE paradox stands.

Under the full inventory the bottleneck peak is **`336.8 KB`**, on the `hnet_e2e` ceiling (`338.4 KB`) and above the latent bridge (`236.2 KB`), below Wave 27 dual-res (`367.2 KB`). Process RSS is **`87.5 MB` for every mode**. The half-width boundary does not show up in RSS, and it does not buy BPB.

## Design

* **Part 1.** `e2e_k1 [6]`, `diff_k3_222 [2,2,2]`, `diff_k3_123 [1,2,3]`, `diff_k3_132 [1,3,2]` on 6-layer `tmt0` (`39,617`), `tmt0x5+swa` (`40,139`), and `gdn` (`39,561`). Heavy-front `[3,2,1]` was not repeated. `120` updates, `batch_mult = 2`. `120` held-out runs.
* **`gdn` timing gate.** One full dev seed took `640.6 s` at `workers = 3`. Held-out `n = 10` at `workers = 5` is two waves. Measured held-out wall was `905.3 s` (`15.1 min`), inside the `30–40 min` budget, so `gdn` stayed in.
* **Part 2.** `hnet_bottleneck_env_k3` keeps the latent trunk at `dim = 48` and adds two rank-2 receiving-stage upsamples (`288` params; last linear zero-initialized). Total `66,785`. Spread versus `hnet_e2e` (`66,497`) is `0.433%`. Spread versus `hnet_env_adapter_k3` (`65,257`, `dim 38`) is `2.34%`, inside `≤ 3%`. The sender emits a detached byte-resolution boundary compressed by a parameter-free channel mean (`dim → dim/2`). The next stage upsamples that boundary back to `dim` and adds the causal pair-mean onto the latent trunk. Cross-stage tensors are `stop_gradient`. `40` held-out runs.
* **Statistics.** Paired Student-t, `df = 9`. Holm–Bonferroni within family. Part 1 `m = 6` per architecture × metric. Part 2 `m = 6` per metric. Positive difference means the first-named arm is larger. `W/L/T` counts seeds with difference `> 0` / `< 0` / `= 0`.

## Part 1 results (mean ± SD, `n = 10`)

| Arch | Regime | Partition | Params | Prose BPB ↓ | Live recall ↑ | Analytic peak stage mem | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[6]` | 39,617 | **2.638 ± 0.251** | **33.8%** | 396.0 KB | **4,096** |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | 39,617 | 4.712 ± 0.746 | 29.8% | 132.0 KB | 1,516 |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | 39,617 | **3.320 ± 0.184** | 25.9% | 198.0 KB | 1,650 |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | 39,617 | 4.025 ± 0.369 | 26.9% | 198.0 KB | 1,533 |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | 40,139 | **2.863 ± 0.513** | **38.6%** | 346.5 KB | **4,002** |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | 40,139 | 3.869 ± 0.939 | 31.3% | 115.5 KB | 1,650 |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | 40,139 | 3.329 ± 0.322 | 32.7% | 173.2 KB | 1,600 |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | 40,139 | 3.590 ± 0.281 | 30.8% | 173.2 KB | 1,556 |
| `gdn` | `e2e_k1` | `[6]` | 39,561 | **2.382 ± 0.275** | 27.8% | 330.0 KB | **706** |
| `gdn` | `diff_k3_222` | `[2,2,2]` | 39,561 | 4.672 ± 0.664 | 26.2% | 110.0 KB | 456 |
| `gdn` | `diff_k3_123` | `[1,2,3]` | 39,561 | **3.736 ± 0.308** | 26.4% | 165.0 KB | 463 |
| `gdn` | `diff_k3_132` | `[1,3,2]` | 39,561 | 4.768 ± 0.650 | 23.7% | 165.0 KB | 455 |

Analytic peak of `[1,2,3]` / `[1,3,2]` is `198/132 = 1.5` on `tmt0`, `173.2/115.5 = 1.5` on `tmt0x5+swa`, and `165/110 = 1.5` on `gdn`, and half the end-to-end peak in each case. Hypothetical fit index is unchanged from Wave 27: `[1,2,3]` ties `[2,2,2]` at `1.333` on `rear_big (1,1,2)` and is worse on uniform VRAM (`1.5` vs `1.0`).

### Prose BPB contrasts (`df = 9`, `m = 6`)

| Arch | Contrast | Mean diff | 95% CI | Holm CI | `t_9` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `[1,2,3] − [2,2,2]` | **−1.392** | `[−1.950, −0.834]` | `[−2.116, −0.669]` | −5.646 | 0.00032 | **0.00126** | Yes | 0/10/0 |
| `tmt0` | `[1,3,2] − [2,2,2]` | −0.687 | `[−1.419, +0.044]` | `[−1.419, +0.044]` | −2.126 | 0.06246 | 0.06246 | No | 2/8/0 |
| `tmt0` | `[1,2,3] − [1,3,2]` | **−0.705** | `[−1.000, −0.410]` | `[−1.055, −0.355]` | −5.404 | 0.00043 | **0.00126** | Yes | 0/10/0 |
| `tmt0` | `[2,2,2] − e2e` | **+2.074** | `[+1.554, +2.594]` | `[+1.327, +2.821]` | +9.022 | 0.00001 | **0.00004** | Yes | 10/0/0 |
| `tmt0` | `[1,2,3] − e2e` | **+0.681** | `[+0.408, +0.954]` | `[+0.306, +1.057]` | +5.647 | 0.00031 | **0.00126** | Yes | 9/1/0 |
| `gdn` | `[1,2,3] − [2,2,2]` | **−0.936** | `[−1.453, −0.419]` | `[−1.549, −0.323]` | −4.098 | 0.00269 | **0.00537** | Yes | 0/10/0 |
| `gdn` | `[1,3,2] − [2,2,2]` | +0.096 | `[−0.542, +0.734]` | `[−0.542, +0.734]` | +0.340 | 0.74146 | 0.74146 | No | 5/5/0 |
| `gdn` | `[1,2,3] − [1,3,2]` | **−1.032** | `[−1.363, −0.701]` | `[−1.461, −0.603]` | −7.050 | 0.00006 | **0.00018** | Yes | 0/10/0 |
| `tmt0x5+swa` | `[1,2,3] − [2,2,2]` | −0.540 | `[−1.075, −0.005]` | `[−1.275, +0.196]` | −2.284 | 0.04824 | 0.19298 | No | 2/8/0 |
| `tmt0x5+swa` | `[1,3,2] − [2,2,2]` | −0.279 | `[−0.940, +0.382]` | `[−0.940, +0.382]` | −0.954 | 0.36481 | 0.36481 | No | 5/5/0 |
| `tmt0x5+swa` | `[1,2,3] − e2e` | +0.466 | `[−0.024, +0.955]` | `[−0.169, +1.100]` | +2.153 | 0.05973 | 0.19298 | No | 7/3/0 |
| `tmt0x5+swa` | `[1,3,2] − e2e` | **+0.727** | `[+0.326, +1.128]` | `[+0.130, +1.323]` | +4.099 | 0.00268 | **0.01609** | Yes | 8/2/0 |

The other `K = 3 − e2e` contrasts on `tmt0` and `gdn` are all Holm-significant and positive (worse BPB), `10/10` or `9/10`. Full families, including gradient-variance, are in `runs/held_out_w28_d51_hp_unequal_123_ad152b4.json`.

### Recall and throughput, the contrasts that matter

| Metric | Arch | Contrast | Mean diff | `p_Holm` | Sig | W/L/T |
| --- | --- | --- | ---: | ---: | :---: | :---: |
| Recall | `tmt0` | `[1,3,2] − [2,2,2]` | −2.89 pp | **0.04312** | Yes | 1/8/1 |
| Recall | `tmt0` | `[1,2,3] − [2,2,2]` | −3.83 pp | 0.07454 | No | 2/8/0 |
| Recall | `tmt0x5+swa` | any `K=3` pair | within ±1.9 pp | ≥ 0.184 | No | — |
| Recall | `gdn` | any `K=3` pair | within ±2.7 pp | 1.000 | No | — |
| tok/s | `tmt0` | `[1,2,3] − [2,2,2]` | +134 (`+8.8%`) | **0.00212** | Yes | 10/0/0 |
| tok/s | `tmt0x5+swa` | `[1,3,2] − [2,2,2]` | −94 (`−5.7%`) | **< 0.00001** | Yes | 0/10/0 |
| tok/s | `gdn` | `[1,2,3] − [2,2,2]` | +7.6 (`+1.7%`) | **0.04082** | Yes | 7/3/0 |
| tok/s | all three | any `K=3 − e2e` | large and negative | < 0.00001 | Yes | 0/10/0 |

Every unequal-versus-symmetric throughput ratio is inside **`±10%`**. Several of those small gaps are still Holm-significant at `n = 10`. End-to-end training remains about `2.4–2.6×` faster than `K = 3` on `tmt0` and `tmt0x5+swa`, and about `1.5×` faster on `gdn`.

## Part 2 results (mean ± SD, `n = 10`)

| Mode | Dim | Params | Aux | Prose BPB ↓ | Live recall ↑ | Bridge MSE | Full-inventory peak | Peak RSS | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 48 | 66,497 | 0 | **2.762 ± 0.150** | 28.5% | 0 | 338.4 KB | 87.5 MB | **2,797** |
| `hnet_env_adapter_k3` | 38 | 65,257 | 30,458 | 3.268 ± 0.213 | 25.7% | 0.184 | **160.1 KB** | 87.5 MB | 1,459 |
| `hnet_latent_bridge_k3` | 48 | 66,497 | 50,626 | 3.970 ± 0.201 | 25.2% | **0.025** | 236.2 KB | 87.5 MB | 1,481 |
| `hnet_bottleneck_env_k3` | 48 | 66,785 | 50,626 | 4.003 ± 0.310 | 24.5% | 0.034 | 336.8 KB | 87.5 MB | 1,490 |

`336.8 KB` versus `87.5 MB` is the distinction the inventory is for: the analytic stage ceiling moved, the process RSS did not.

| Contrast | Mean diff | 95% CI | `p_Holm` | Sig | W/L/T |
| --- | ---: | ---: | ---: | :---: | :---: |
| bottleneck − latent, BPB | +0.033 | `[−0.258, +0.324]` | 0.80248 | No | 5/5/0 |
| bottleneck − env, BPB | **+0.736** | `[+0.469, +1.002]` | **0.00045** | Yes | 10/0/0 |
| bottleneck − e2e, BPB | **+1.242** | `[+0.959, +1.524]` | **0.00002** | Yes | 10/0/0 |
| latent − env, BPB | **+0.702** | `[+0.541, +0.864]` | **0.00002** | Yes | 10/0/0 |
| env − e2e, BPB | **+0.506** | `[+0.323, +0.689]` | **0.00045** | Yes | 9/1/0 |
| bottleneck − latent, bridge MSE | +0.0087 | `[−0.0023, +0.0196]` | 0.10695 | No | 7/3/0 |
| bottleneck − env, bridge MSE | **−0.150** | `[−0.184, −0.117]` | **0.00001** | Yes | 0/10/0 |
| bottleneck − latent, recall | −0.78 pp | `[−4.35, +2.79]` pp | 1.000 | No | 5/5/0 |
| bottleneck − latent, tok/s | +8.9 | `[−45, +63]` | 0.810 | No | 3/7/0 |

## Pre-registration scorecard

| Hypothesis | Outcome |
| --- | --- |
| **P1-H1** heavy-rear not significantly worse, point estimate `< +0.5` | **Holds** on all three architectures (`−1.392`, `−0.540`, `−0.936`) |
| **P1-H2** `[1,2,3]` lower than `[2,2,2]` on `tmt0`, Holm bar open | **Holds, and is Holm-significant** (`p_holm = 0.00126`, `10/10`). Also significant on `gdn`. Not significant on `tmt0x5+swa` |
| **P1-H3** `[1,3,2]` not significantly better than symmetric | **Holds** (closest `p_holm = 0.062`) |
| **P1-H4** `e2e_k1` lowest BPB versus every `K = 3` partition | **Holds in direction** on all `9` contrasts (means). Holm-significant on `7/9`. The two misses are `tmt0x5+swa` `[2,2,2]` (`p_holm = 0.082`) and `[1,2,3]` (`p_holm = 0.193`; `[1,2,3]` is lower than `e2e` on `3/10` seeds) |
| **P1-H5** no Holm-significant recall difference among `K = 3` partitions | **Fails on `tmt0`:** `[1,3,2]` recall is `−2.89` pp versus `[2,2,2]`, `p_holm = 0.043`. Holds on `tmt0x5+swa` and `gdn` |
| **P1-H6** unequal tok/s within `±10%` of symmetric | **Holds** (`+8.8%` to `−5.7%`; `gdn` heavy-rear is `+1.7%`, not the dev `−17%`). Some of those gaps are still Holm-significant |
| **P1-H7** analytic peak `1.5×` symmetric / `0.5×` E2E; rear-big tie | **Holds** |
| **P2-H1** bottleneck closes `≥ 50%` of the latent−env gap | **Fails** (`−4.7%`, `p_holm = 0.802`). Predicted from dev |
| **P2-H2** bottleneck MSE within `2×` latent and below env | **Holds** (`0.034` vs `0.025` vs `0.184`) |
| **P2-H3** `hnet_e2e` lowest BPB | **Holds** (`p_holm = 0.00002`) |
| **P2-H4** full-inventory peak above latent, below dual-res, near E2E; RSS separate | **Holds** (`336.8` vs `236.2` vs `367.2` vs `338.4 KB`; RSS `87.5 MB` for all four) |
| **P2-H5** no Holm-significant recall difference for the bottleneck | **Holds** (minimum `p_holm = 0.827`) |

## Caveats

1. **`tmt0x5+swa` is still unresolved.** Eight of ten seeds favor heavy-rear, and the raw interval excludes zero, but the `m = 6` Holm adjustment does not. Do not quote a three-architecture win.
2. **The confirmed BPB gain is not free of a recall cost on `tmt0`.** Heavy-middle is significantly worse than symmetric on live recall there. Heavy-rear's own recall drop versus symmetric (`−3.83` pp) is not Holm-significant (`p_holm = 0.075`).
3. **Equal-VRAM clusters should still prefer symmetric sizing.** The analytic fit index says so. Heavy-rear helps when the rear device actually has more memory, or when the quality result above is the goal and the `1.5×` stage ceiling fits.
4. **Decoupled training is still far behind end-to-end** on BPB (`+0.47` to `+2.39`) and on tokens per second.
5. **The bottleneck is a null on BPB and an inventory cost.** Dev closure was negative and held-out closure is `−4.7%`. Passing a detached half-width byte boundary next to the latent trunk did not move the latent bridge toward the env adapter. RSS cannot see that cost at this scale.
6. **The env adapter is still width-confounded** (`dim 38` vs `48`). Its BPB advantage and its `160 KB` inventory both include that factor.
7. **No multi-GPU run.** Throughput and RSS are one CPU process.

## Reproducibility

```bash
# Host R WSL1 CPU
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_high_power_unequal_123.py \
  --mode dev --out runs/dev_w28_d51_hp_unequal_123.json --workers 3

# Single held-out attempt. A second launch fails on the O_EXCL lock before any work.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_high_power_unequal_123.py \
  --mode held_out --workers 5 \
  --lock runs/held_out_w28_d51_hp_unequal_123.lock \
  --out runs/held_out_w28_d51_hp_unequal_123_ad152b4.json
```

Held-out wall `905.3 s` (`workers = 5`, `120` Part 1 runs + `40` Part 2 runs). Unit tests cover exact `0.0` future-token leakage, exact `0.0` cross-stage gradients, the zero-init upsample matching the latent trunk, `0.0%` partition parameter identity, the `≤ 3%` H-Net spread at `dim = 48`, full-inventory accounting of the half-width boundary as distinct from RSS, seed disjointness, and the single-attempt lock.

## Frozen artifacts and LF SHA-256

* **Freeze commit:** `ad152b4d9f437b9d1158aa96dca496f632d536da`.
* **Pytest before the freeze:** `188 passed`, `0` failed, `0` skipped, verbatim host command above.
* **Digest convention:** `git cat-file blob <freeze>:<path>` then SHA-256. Blobs are LF (`0` CR bytes).

| File | SHA-256 |
| --- | --- |
| `src/tmt/runtime/d51_high_power_unequal_123.py` | `7ce46d6d5d56502deb5a30394b8c68fd79e36e2aaa0de4c31d2ce4a21af920a3` |
| `scripts/run_d51_high_power_unequal_123.py` | `7b813017ef0aaa5300a3870daf120eed47f34a973158c37b226f6479baf6c639` |
| `test/runtime/test_d51_high_power_unequal_123.py` | `1ab13f0703d903221ff3f72ad214a881d5e5292be98d84d626db4854f8d7b5bc` |
| `docs/w28-d51-high-power-unequal-123-prereg.md` | `6171cbcbbde664072e8ff5143efe531aaf564d2a543c06731e332d7d0ebf8f77` |
| `runs/held_out_w28_d51_hp_unequal_123_ad152b4.json` *(gitignored)* | `0234fa374083f90085a1e8c6654800333cdc5bbb374d58840bc13f15f42b4db4` |
| `runs/held_out_w28_d51_hp_unequal_123.lock` *(gitignored)* | `d97f4c200664ee7e74f08dc03a9edd7336b9707189208b4b9bbde931e86ad85b` |
| `runs/dev_w28_d51_hp_unequal_123.json` *(gitignored)* | `db71fe7cf802377f9c0ba7556d443ba8ecd8abee9829222f0f1d0be85ac4cce7` |
