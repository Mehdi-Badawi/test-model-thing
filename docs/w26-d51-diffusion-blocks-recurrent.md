# Wave 26 / Partner D#51: `DiffusionBlocks` & `DiLoCo-int8` on Non-Transformer vs Transformer Stacks

**Question (`D#51`, `koda-dernet` + `jrz97619761`):** *Does `DiffusionBlocks` (`arXiv:2506.14202`) work well with non-transformer-based architectures given it was built on transformers?*

**Freeze commit:** `5a59caca26df5e68323a358934eba67816f29883` (`5a59cac`)  
**Held-out lock:** `runs/held_out_w26_d51.lock` (`O_EXCL` single-attempt guard)  
**Parameter parity:** `42,257`–`42,641` base-stack params across all 4 stacks (`0.91%` spread, `<= 3.0%` budget; excludes uncounted training-only auxiliary heads)

---

## Executive Summary

On a matched-parameter (`0.91%` base-stack spread) Host R WSL1 CPU benchmark across four 4-layer causal architectures (`tmt0`, `gdn`, `tmt0x3+swa`, and causal Transformer control `swax4`) and four training/sync regimes (`e2e_bptt`, `diffusion_blocks_k2`, `greedy_local_ce_k2`, `diloco_int8`), **decoupled `K=2` `DiffusionBlocks` (implemented as a lightweight per-stage auxiliary denoising-bridge approximation rather than full Sakana `arXiv:2506.14202` noise-level partitioning across blocks) transfers unevenly to non-transformer architectures and is outperformed by `diloco_int8` as a low-communication training regime at this scale**:

1. **Pure recurrent `tmt0` tolerates `diffusion_blocks_k2` on held-out prose BPB without significant degradation, but flipped sign from dev:** On held-out, `tmt0` scores `2.233 ± 0.092` vs `2.454 ± 0.458` `e2e_bptt` (`diff = -0.221`, `p_holm = 0.25228`) with lower seed-to-seed BPB variance (`0.092` vs `0.458`), while halving the inter-block activation communication proxy (`224.0` vs `448.0 B/tok`) and activation memory proxy (`156.1` vs `312.2 KB`). However, on dev calibration `tmt0` diffusion BPB was worse than both `e2e_bptt` (`2.596` vs `2.286`) and `greedy_local_ce_k2` (`2.209`) before flipping nonsignificantly on held-out.
2. **Non-transformer stacks beat the matched causal Transformer `swax4` on prose BPB under `diffusion_blocks_k2`**, with `tmt0` (`-1.621` BPB, `p_holm = 0.00102`), `gdn` (`-1.498` BPB, `p_holm = 0.00096`), and `tmt0x3+swa` (`-1.294` BPB, `p_holm = 0.00104`) all significantly lower-BPB than `swax4` (`3.854 ± 0.332`).
3. **Honest negative — `gdn` and `swax4` degrade significantly under `diffusion_blocks_k2` vs `e2e_bptt`:** `gdn` loses `+0.563` BPB (`p_holm = 0.02384`, 5/5 seeds worse) and `swax4` loses `+0.638` BPB (`p_holm = 0.04402`, 5/5 seeds worse).
4. **Honest null — this `diffusion_blocks_k2` variant does not beat `greedy_local_ce_k2`:** Across all 4 architectures and all quality metrics (prose BPB, 1-hop associative recall, live recall), this lightweight auxiliary denoising-bridge approximation shows no significant advantage over `greedy_local_ce_k2` (`all p_holm >= 0.437`), while running significantly slower in training throughput (`-18.3` to `-524.8 tok/s`, all `p_holm <= 0.02133`) due to the score/noise bridge pass (and, relative to `e2e_bptt`, forwarding Stage 1 twice per step in decoupled training).
5. **`diloco_int8` (`H=10` local steps, 2 peers, `int8` outer delta sync) is the strongest low-communication regime:** It preserves `e2e_bptt` prose BPB and associative recall across all 4 architectures (`all p_holm >= 0.44191`) while reducing reported bytes/token by `86.7%–92.5%` (`33.7–34.0 B/tok`), contrasting data-parallel outer parameter-delta sync against the pipeline-parallel activation boundary proxy (`2*dim*4` B/tok, which excludes `enc` bytes consumed by `tmt0`/`gdn` Stage 2).

---

## Experimental Protocol

- **Architectures (4-layer causal stacks, `dim=64`, `vocab=256`, `seq_len=64`; `0.91%` parity covers base stacks only and excludes uncounted training-only auxiliary heads):**
  - `tmt0` (`42,257` params): `tmt0 x 4` (pure recurrent `TMT0` stack)
  - `gdn` (`42,511` params): `gdn x 4` (pure recurrent `GatedDeltaNet` stack)
  - `tmt0x3+swa` (`42,641` params): `tmt0 x 3 + CausalSWABlock` (calibrated hybrid)
  - `swax4` (`42,561` params): `CausalSWABlock x 4` (matched causal Transformer control)
- **Regimes:**
  - `e2e_bptt`: End-to-End BPTT baseline with global gradient clipping (`448.0 / 392.0 / 384.0 / 256.0 B/tok` pipeline-parallel activation boundary proxy `2*dim*4` per token; excludes `enc` bytes consumed by `tmt0`/`gdn` Stage 2).
  - `diffusion_blocks_k2`: `K=2` decoupled stages (`stop_gradient` between stage 1 and stage 2) using a lightweight per-stage auxiliary denoising-bridge approximation (`DiffusionBridgeHead` predicting clean target embeddings from `z_tau = f(embed(tgt))`, training-only with zero eval leakage) plus a stage-1 `LocalCEHead`, rather than full Sakana `arXiv:2506.14202` noise-level partitioning across blocks. Zero cross-stage gradient flow verified in unit tests. Uses per-stage gradient clipping (vs global clipping in `e2e_bptt`), uncounted training-only auxiliary head parameters, and forwards Stage 1 twice per step (once for Stage 1 grad and once detached for Stage 2 input).
  - `greedy_local_ce_k2`: `K=2` decoupled stages (`stop_gradient` between stages) with a stage-local cross-entropy head (`LocalCEHead`, uncounted training-only params) control, per-stage gradient clipping, and the same double Stage-1 forward per step.
  - `diloco_int8`: 2-peer data-parallel `H=10` inner local steps followed by quantized `int8` outer parameter delta synchronization (`33.7–34.0 B/tok`; compared against the pipeline-parallel activation boundary proxy above).
- **Strict Dev -> Freeze -> Single Held-Out Split:**
  - Calibrated exclusively on `DEV_SEEDS = (11, 22, 33)` (`updates=160`, `batch_mult=2`, `lr=5e-3`, `inner_steps=10`).
  - Frozen at commit `5a59caca26df5e68323a358934eba67816f29883` covering `src/`, `test/`, and `scripts/`.
  - Single held-out run enforced via `O_EXCL` lock (`runs/held_out_w26_d51.lock`) on `HELDOUT_SEEDS = (26101, 26112, 26123, 26134, 26145)`.
- **Statistics:** Paired Student-$t$ (`df=4`, 95% CIs) with Holm-Bonferroni corrected $p$-values and simultaneous Holm-adjusted CIs applied within each metric × comparison family (`m = 3–4`: `m = 4` architectures in Tables 1–3, `m = 3` non-transformer stacks vs `swax4` in Table 4). `W/L/T` counts seeds with `diff > 0` / `diff < 0` / `diff == 0` (so for lower-is-better `prose_bpb`, `5/0/0` means worse on 5/5 seeds).

---

## Dev Calibration Summary (`DEV_SEEDS = (11, 22, 33)`)

Run artifact: `runs/dev_w26_d51_u160_lr5e3.json` (`wall_sec = 403.2s`, `param_spread = 0.91%`).

| Arm | Params | Prose BPB | 1-Hop Assoc | Live Recall | Comm B/tok | ActMem KB | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0__e2e_bptt` | 42,257 | 2.286 ± 0.219 | 34.90 ± 4.51% | 32.81 ± 5.47% | 448.0 | 315.0 | 4780.6 |
| `tmt0__diffusion_blocks_k2` | 42,257 | 2.596 ± 0.366 | 31.25 ± 3.12% | 29.69 ± 2.07% | 224.0 | 157.5 | 2579.6 |
| `tmt0__greedy_local_ce_k2` | 42,257 | 2.209 ± 0.226 | 31.25 ± 5.41% | 29.69 ± 2.71% | 224.0 | 157.5 | 3404.0 |
| `tmt0__diloco_int8` | 42,257 | 2.367 ± 0.342 | 31.77 ± 7.71% | 31.25 ± 6.20% | 33.7 | 157.5 | 4001.3 |
| `gdn__e2e_bptt` | 42,511 | 1.697 ± 0.128 | 28.65 ± 7.22% | 28.65 ± 4.30% | 392.0 | 275.6 | 1082.1 |
| `gdn__diffusion_blocks_k2` | 42,511 | 2.539 ± 0.245 | 25.52 ± 3.25% | 24.74 ± 2.74% | 196.0 | 137.8 | 823.2 |
| `gdn__greedy_local_ce_k2` | 42,511 | 2.610 ± 0.328 | 29.69 ± 8.12% | 27.60 ± 6.07% | 196.0 | 137.8 | 874.9 |
| `gdn__diloco_int8` | 42,511 | 1.981 ± 0.086 | 26.04 ± 2.39% | 26.56 ± 4.06% | 34.0 | 137.8 | 583.1 |
| `tmt0x3+swa__e2e_bptt` | 42,641 | 2.183 ± 0.201 | 61.46 ± 3.93% | 52.86 ± 1.97% | 384.0 | 270.0 | 4483.1 |
| `tmt0x3+swa__diffusion_blocks_k2` | 42,641 | 2.322 ± 0.047 | 39.58 ± 3.61% | 36.98 ± 5.20% | 192.0 | 135.0 | 2318.0 |
| `tmt0x3+swa__greedy_local_ce_k2` | 42,641 | 2.252 ± 0.039 | 41.67 ± 11.09% | 39.32 ± 10.17% | 192.0 | 135.0 | 3184.9 |
| `tmt0x3+swa__diloco_int8` | 42,641 | 2.133 ± 0.145 | 52.60 ± 6.51% | 43.23 ± 3.52% | 34.0 | 135.0 | 3370.3 |
| `swax4__e2e_bptt` | 42,561 | 3.139 ± 0.255 | 82.81 ± 29.77% | 77.34 ± 29.16% | 256.0 | 180.0 | 4135.4 |
| `swax4__diffusion_blocks_k2` | 42,561 | 3.784 ± 0.433 | 67.71 ± 14.09% | 51.56 ± 14.34% | 128.0 | 90.0 | 2300.2 |
| `swax4__greedy_local_ce_k2` | 42,561 | 4.048 ± 0.880 | 37.50 ± 1.56% | 32.29 ± 4.71% | 128.0 | 90.0 | 2508.6 |
| `swax4__diloco_int8` | 42,561 | 3.064 ± 0.079 | 67.19 ± 29.81% | 56.25 ± 20.21% | 34.0 | 90.0 | 3234.8 |

*Dev-to-held-out sign flip note:* On dev, `tmt0__diffusion_blocks_k2` prose BPB (`2.596`) was worse than both `tmt0__e2e_bptt` (`2.286`) and `tmt0__greedy_local_ce_k2` (`2.209`) before flipping nonsignificantly on held-out (`2.233` vs `2.454` `e2e_bptt`, `p_holm = 0.25228`, and `2.371` `greedy_local_ce_k2`).

---

## Held-Out Summary (`HELDOUT_SEEDS = (26101, 26112, 26123, 26134, 26145)`)

Run artifact: `runs/held_out_w26_d51.json` (`wall_sec = 1312.1s`, `param_spread = 0.91%`).

| Arm | Params | Prose BPB | 1-Hop Assoc | Live Recall | Comm B/tok | ActMem KB | Peak RSS MB | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0__e2e_bptt` | 42,257 | 2.454 ± 0.458 | 31.87 ± 8.24% | 32.97 ± 5.99% | 448.0 | 312.2 | 63.0 | 3777.9 |
| `tmt0__diffusion_blocks_k2` | 42,257 | 2.233 ± 0.092 | 33.44 ± 5.01% | 32.34 ± 3.77% | 224.0 | 156.1 | 68.7 | 1763.0 |
| `tmt0__greedy_local_ce_k2` | 42,257 | 2.371 ± 0.283 | 32.50 ± 6.48% | 33.12 ± 4.61% | 224.0 | 156.1 | 68.8 | 2287.8 |
| `tmt0__diloco_int8` | 42,257 | 2.397 ± 0.145 | 31.56 ± 7.19% | 31.09 ± 4.00% | 33.7 | 156.1 | 69.1 | 2986.5 |
| `gdn__e2e_bptt` | 42,511 | 1.793 ± 0.256 | 25.31 ± 3.01% | 24.53 ± 1.42% | 392.0 | 273.2 | 73.7 | 921.3 |
| `gdn__diffusion_blocks_k2` | 42,511 | 2.355 ± 0.078 | 24.38 ± 0.86% | 25.16 ± 2.02% | 196.0 | 136.6 | 73.7 | 202.1 |
| `gdn__greedy_local_ce_k2` | 42,511 | 2.446 ± 0.253 | 25.31 ± 3.01% | 27.34 ± 2.76% | 196.0 | 136.6 | 73.7 | 220.4 |
| `gdn__diloco_int8` | 42,511 | 1.932 ± 0.131 | 26.25 ± 4.99% | 25.31 ± 4.23% | 34.0 | 136.6 | 73.7 | 154.0 |
| `tmt0x3+swa__e2e_bptt` | 42,641 | 2.248 ± 0.257 | 51.25 ± 4.19% | 44.84 ± 5.91% | 384.0 | 267.6 | 74.4 | 1877.0 |
| `tmt0x3+swa__diffusion_blocks_k2` | 42,641 | 2.559 ± 0.242 | 41.88 ± 3.73% | 38.44 ± 3.38% | 192.0 | 133.8 | 74.9 | 927.7 |
| `tmt0x3+swa__greedy_local_ce_k2` | 42,641 | 2.342 ± 0.068 | 40.00 ± 7.04% | 38.91 ± 4.98% | 192.0 | 133.8 | 75.4 | 1051.7 |
| `tmt0x3+swa__diloco_int8` | 42,641 | 2.290 ± 0.226 | 44.69 ± 6.40% | 41.72 ± 3.85% | 34.0 | 133.8 | 75.4 | 1114.1 |
| `swax4__e2e_bptt` | 42,561 | 3.215 ± 0.138 | 80.62 ± 16.03% | 67.50 ± 19.62% | 256.0 | 178.4 | 75.4 | 1297.7 |
| `swax4__diffusion_blocks_k2` | 42,561 | 3.854 ± 0.332 | 58.13 ± 21.72% | 45.16 ± 12.67% | 128.0 | 89.2 | 75.4 | 805.7 |
| `swax4__greedy_local_ce_k2` | 42,561 | 3.684 ± 0.205 | 49.69 ± 23.13% | 40.00 ± 16.10% | 128.0 | 89.2 | 75.4 | 1201.5 |
| `swax4__diloco_int8` | 42,561 | 3.238 ± 0.199 | 80.94 ± 22.25% | 69.53 ± 23.55% | 34.0 | 89.2 | 75.4 | 1012.0 |

---

## Paired Student-t (`df=4`) & Holm-Bonferroni Comparisons (Held-Out)

*Conventions:* `W/L/T` counts seeds with `diff > 0` / `diff < 0` / `diff == 0` (first arm minus second arm); because `prose_bpb` is lower-is-better, `5/0/0` on `prose_bpb` means worse (higher BPB) on 5/5 seeds and `0/5/0` means better (lower BPB) on 5/5 seeds. Holm-Bonferroni correction is applied within each metric × comparison family (`m = 4` in Tables 1–3; `m = 3` in Table 4; `m = 3–4`).

### 1. `diffusion_blocks_k2` vs `e2e_bptt` (per architecture)

| Metric | Architecture | Diff | 95% CI | Holm 95% CI | $t$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Sig | W/L/T |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| `prose_bpb` | `tmt0` | -0.221 | [-0.680, +0.238] | [-0.680, +0.238] | -1.337 | 0.25228 | 0.25228 | No | 2/3/0 |
| `prose_bpb` | `gdn` | +0.563 | [+0.270, +0.856] | [+0.107, +1.018] | +5.331 | 0.00596 | **0.02384** | **Yes** | 5/0/0 |
| `prose_bpb` | `tmt0x3+swa` | +0.311 | [-0.085, +0.707] | [-0.187, +0.810] | +2.182 | 0.09453 | 0.18907 | No | 4/1/0 |
| `prose_bpb` | `swax4` | +0.638 | [+0.208, +1.069] | [+0.024, +1.253] | +4.115 | 0.01467 | **0.04402** | **Yes** | 5/0/0 |
| `assoc_recall_acc` | `tmt0` | +1.562pp | [-5.297, +8.422] | [-7.073, +10.198] | +0.632 | 0.56144 | 1.00000 | No | 4/1/0 |
| `assoc_recall_acc` | `gdn` | -0.938pp | [-5.610, +3.735] | [-5.610, +3.735] | -0.557 | 0.60717 | 1.00000 | No | 2/2/1 |
| `assoc_recall_acc` | `tmt0x3+swa` | -9.375pp | [-17.374, -1.376] | [-21.806, +3.056] | -3.254 | 0.03126 | 0.12503 | No | 1/4/0 |
| `assoc_recall_acc` | `swax4` | -22.500pp | [-47.368, +2.368] | [-57.976, +12.976] | -2.512 | 0.06591 | 0.19774 | No | 0/5/0 |
| `live_recall_acc` | `tmt0` | -0.625pp | [-4.931, +3.681] | [-4.931, +3.681] | -0.403 | 0.70754 | 1.00000 | No | 2/2/1 |
| `live_recall_acc` | `gdn` | +0.625pp | [-2.621, +3.871] | [-3.462, +4.712] | +0.535 | 0.62131 | 1.00000 | No | 3/2/0 |
| `live_recall_acc` | `tmt0x3+swa` | -6.406pp | [-16.165, +3.352] | [-20.327, +7.515] | -1.823 | 0.14243 | 0.42730 | No | 1/4/0 |
| `live_recall_acc` | `swax4` | -22.344pp | [-47.904, +3.217] | [-62.065, +17.378] | -2.427 | 0.07221 | 0.28884 | No | 0/5/0 |
| `train_tokens_per_sec` | `tmt0` | -2014.9 | [-2038.3, -1991.6] | [-2048.3, -1981.6] | -239.521 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `gdn` | -719.1 | [-724.3, -714.0] | [-727.2, -711.1] | -384.931 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `tmt0x3+swa` | -949.2 | [-1045.5, -853.0] | [-1045.5, -853.0] | -27.382 | 0.00001 | **0.00001** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `swax4` | -492.0 | [-523.3, -460.7] | [-531.4, -452.6] | -43.645 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |

### 2. `diffusion_blocks_k2` vs `greedy_local_ce_k2` (per architecture)

| Metric | Architecture | Diff | 95% CI | Holm 95% CI | $t$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Sig | W/L/T |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| `prose_bpb` | `tmt0` | -0.138 | [-0.487, +0.211] | [-0.636, +0.360] | -1.098 | 0.33369 | 1.00000 | No | 1/4/0 |
| `prose_bpb` | `gdn` | -0.091 | [-0.436, +0.254] | [-0.436, +0.254] | -0.733 | 0.50404 | 1.00000 | No | 1/4/0 |
| `prose_bpb` | `tmt0x3+swa` | +0.217 | [-0.077, +0.511] | [-0.239, +0.673] | +2.053 | 0.10933 | 0.43730 | No | 4/1/0 |
| `prose_bpb` | `swax4` | +0.170 | [-0.444, +0.783] | [-0.602, +0.942] | +0.769 | 0.48489 | 1.00000 | No | 4/1/0 |
| `assoc_recall_acc` | `tmt0` | +0.938pp | [-4.122, +5.997] | [-5.432, +7.307] | +0.514 | 0.63403 | 1.00000 | No | 4/1/0 |
| `assoc_recall_acc` | `gdn` | -0.938pp | [-4.961, +3.086] | [-7.189, +5.314] | -0.647 | 0.55289 | 1.00000 | No | 2/3/0 |
| `assoc_recall_acc` | `tmt0x3+swa` | +1.875pp | [-6.287, +10.037] | [-9.769, +13.519] | +0.638 | 0.55829 | 1.00000 | No | 2/2/1 |
| `assoc_recall_acc` | `swax4` | +8.438pp | [-43.141, +60.016] | [-43.141, +60.016] | +0.454 | 0.67325 | 1.00000 | No | 2/3/0 |
| `live_recall_acc` | `tmt0` | -0.781pp | [-5.279, +3.717] | [-7.198, +5.635] | -0.482 | 0.65483 | 1.00000 | No | 1/4/0 |
| `live_recall_acc` | `gdn` | -2.188pp | [-6.654, +2.279] | [-9.128, +4.753] | -1.360 | 0.24549 | 0.98197 | No | 1/4/0 |
| `live_recall_acc` | `tmt0x3+swa` | -0.469pp | [-5.300, +4.362] | [-5.300, +4.362] | -0.269 | 0.80094 | 1.00000 | No | 2/3/0 |
| `live_recall_acc` | `swax4` | +5.156pp | [-25.950, +36.263] | [-34.006, +44.318] | +0.460 | 0.66926 | 1.00000 | No | 2/3/0 |
| `train_tokens_per_sec` | `tmt0` | -524.8 | [-542.2, -507.3] | [-551.9, -497.6] | -83.464 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `gdn` | -18.3 | [-20.2, -16.4] | [-21.0, -15.5] | -26.530 | 0.00001 | **0.00004** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `tmt0x3+swa` | -123.9 | [-195.0, -52.8] | [-213.4, -34.4] | -4.840 | 0.00840 | **0.01679** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `swax4` | -395.7 | [-694.9, -96.6] | [-694.9, -96.6] | -3.673 | 0.02133 | **0.02133** | **Yes** | 1/4/0 |

### 3. `diloco_int8` vs `e2e_bptt` (per architecture)

| Metric | Architecture | Diff | 95% CI | Holm 95% CI | $t$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Sig | W/L/T |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| `prose_bpb` | `tmt0` | -0.057 | [-0.513, +0.399] | [-0.631, +0.517] | -0.346 | 0.74672 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `gdn` | +0.139 | [-0.050, +0.329] | [-0.155, +0.433] | +2.044 | 0.11048 | 0.44191 | No | 4/1/0 |
| `prose_bpb` | `tmt0x3+swa` | +0.042 | [-0.112, +0.195] | [-0.177, +0.261] | +0.757 | 0.49139 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `swax4` | +0.023 | [-0.259, +0.305] | [-0.259, +0.305] | +0.228 | 0.83084 | 1.00000 | No | 3/2/0 |
| `assoc_recall_acc` | `tmt0` | -0.312pp | [-8.000, +7.375] | [-9.990, +9.365] | -0.113 | 0.91557 | 1.00000 | No | 2/3/0 |
| `assoc_recall_acc` | `gdn` | +0.938pp | [-5.289, +7.164] | [-7.945, +9.820] | +0.418 | 0.69738 | 1.00000 | No | 3/2/0 |
| `assoc_recall_acc` | `tmt0x3+swa` | -6.562pp | [-16.865, +3.740] | [-22.573, +9.448] | -1.769 | 0.15170 | 0.60681 | No | 1/4/0 |
| `assoc_recall_acc` | `swax4` | +0.312pp | [-23.896, +24.521] | [-23.896, +24.521] | +0.036 | 0.97313 | 1.00000 | No | 3/2/0 |
| `live_recall_acc` | `tmt0` | -1.875pp | [-10.208, +6.458] | [-13.763, +10.013] | -0.625 | 0.56604 | 1.00000 | No | 2/3/0 |
| `live_recall_acc` | `gdn` | +0.781pp | [-4.576, +6.139] | [-5.963, +7.526] | +0.405 | 0.70628 | 1.00000 | No | 3/2/0 |
| `live_recall_acc` | `tmt0x3+swa` | -3.125pp | [-12.199, +5.949] | [-17.226, +10.976] | -0.956 | 0.39313 | 1.00000 | No | 2/3/0 |
| `live_recall_acc` | `swax4` | +2.031pp | [-36.274, +40.337] | [-36.274, +40.337] | +0.147 | 0.89007 | 1.00000 | No | 3/2/0 |
| `train_tokens_per_sec` | `tmt0` | -791.4 | [-822.1, -760.7] | [-835.2, -747.6] | -71.588 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `gdn` | -767.3 | [-772.4, -762.2] | [-775.2, -759.4] | -417.475 | 0.00000 | **0.00000** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `tmt0x3+swa` | -762.8 | [-880.4, -645.2] | [-910.9, -614.7] | -18.007 | 0.00006 | **0.00011** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `swax4` | -285.7 | [-512.7, -58.7] | [-512.7, -58.7] | -3.494 | 0.02502 | **0.02502** | **Yes** | 0/5/0 |

### 4. Non-Transformer vs `swax4` under `diffusion_blocks_k2`

| Metric | Comparison | Diff | 95% CI | Holm 95% CI | $t$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Sig | W/L/T |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| `prose_bpb` | `tmt0 - swax4` | -1.621 | [-2.060, -1.182] | [-2.174, -1.069] | -10.258 | 0.00051 | **0.00102** | **Yes** | 0/5/0 |
| `prose_bpb` | `gdn - swax4` | -1.498 | [-1.858, -1.138] | [-2.012, -0.985] | -11.554 | 0.00032 | **0.00096** | **Yes** | 0/5/0 |
| `prose_bpb` | `tmt0x3+swa - swax4` | -1.294 | [-1.716, -0.873] | [-1.716, -0.873] | -8.528 | 0.00104 | **0.00104** | **Yes** | 0/5/0 |
| `assoc_recall_acc` | `tmt0 - swax4` | -24.688pp | [-53.867, +4.492] | [-61.422, +12.047] | -2.349 | 0.07860 | 0.15719 | No | 1/4/0 |
| `assoc_recall_acc` | `gdn - swax4` | -33.750pp | [-60.052, -7.448] | [-71.272, +3.772] | -3.563 | 0.02353 | 0.07059 | No | 0/5/0 |
| `assoc_recall_acc` | `tmt0x3+swa - swax4` | -16.250pp | [-47.188, +14.688] | [-47.188, +14.688] | -1.458 | 0.21851 | 0.21851 | No | 2/3/0 |
| `live_recall_acc` | `tmt0 - swax4` | -12.812pp | [-32.099, +6.474] | [-37.093, +11.468] | -1.844 | 0.13888 | 0.27776 | No | 1/4/0 |
| `live_recall_acc` | `gdn - swax4` | -20.000pp | [-34.657, -5.343] | [-40.909, +0.909] | -3.789 | 0.01929 | 0.05788 | No | 0/5/0 |
| `live_recall_acc` | `tmt0x3+swa - swax4` | -6.719pp | [-26.127, +12.690] | [-26.127, +12.690] | -0.961 | 0.39091 | 0.39091 | No | 2/3/0 |
| `train_tokens_per_sec` | `tmt0 - swax4` | +957.3 | [+746.7, +1167.9] | [+656.8, +1257.7] | +12.620 | 0.00023 | **0.00068** | **Yes** | 5/0/0 |
| `train_tokens_per_sec` | `gdn - swax4` | -603.6 | [-807.1, -400.0] | [-859.8, -347.3] | -8.233 | 0.00119 | **0.00237** | **Yes** | 0/5/0 |
| `train_tokens_per_sec` | `tmt0x3+swa - swax4` | +122.0 | [-75.6, +319.6] | [-75.6, +319.6] | +1.714 | 0.16168 | 0.16168 | No | 4/1/0 |

---

## Honest Negatives, Nulls & Tradeoffs

- **Variant scope & no advantage over `greedy_local_ce_k2` at `~42.5K` base params:** This `diffusion_blocks_k2` implementation is a lightweight per-stage auxiliary denoising-bridge approximation (`z_tau = f(embed(tgt))`, training-only with zero eval leakage) rather than full Sakana `arXiv:2506.14202` noise-level partitioning across blocks. Accordingly, the null quality finding vs `greedy_local_ce_k2` applies specifically to this variant: while it halves the inter-stage activation communication and activation memory proxies vs `e2e_bptt`, its auxiliary bridge head does not yield a statistically significant quality gain over a simple stage-local cross-entropy head (`greedy_local_ce_k2`) and incurs a consistent CPU throughput penalty (`-18.3` to `-524.8 tok/s`).
- **Auxiliary head & step confounds:** The `0.91%` parameter parity (`42,257–42,641`) covers base stacks only; auxiliary heads (`DiffusionBridgeHead`, `LocalCEHead`) add uncounted training-only parameters. Decoupled regimes also clip gradients per stage whereas `e2e_bptt` clips globally across all model parameters, and Stage 1 is forwarded twice per training step (once inside Stage 1 gradient computation and once detached to feed Stage 2), contributing to CPU throughput slowdown beyond the bridge pass alone.
- **Communication proxy scope:** The `86.7%–92.5%` communication reduction contrasts data-parallel `diloco_int8` outer parameter-delta sync (`33.7–34.0 B/tok`) against a pipeline-parallel activation boundary proxy (`2*dim*4` per token for `e2e_bptt`, `dim*4` per token for decoupled `K=2`) that excludes `enc` bytes consumed by `tmt0`/`gdn` Stage 2.
- **Dev-to-held-out sign flip on `tmt0`:** `tmt0` diffusion BPB was worse than `e2e_bptt` (`2.596` vs `2.286`) and `greedy_local_ce_k2` (`2.209`) on dev before flipping nonsignificantly on held-out (`2.233` vs `2.454`, `p_holm = 0.25228`).
- **`gdn` (`GatedDeltaNet`) is sensitive to stage decoupling:** Unlike `tmt0`, `gdn` degrades sharply when cross-stage gradients are cut (`+0.563` BPB for `diffusion_blocks_k2`, `+0.653` BPB for `greedy_local_ce_k2`), suggesting its delta-rule state updates rely heavily on end-to-end gradient coordination across stages.
- **Associative recall on attention-bearing stacks (`tmt0x3+swa`, `swax4`) drops under `K=2` decoupling:** `swax4` drops from `80.62%` (`e2e_bptt`) to `58.13%` (`diffusion_blocks_k2`) and `49.69%` (`greedy_local_ce_k2`), and `tmt0x3+swa` drops from `51.25%` to `41.88%` / `40.00%`. Conversely, `diloco_int8` preserves `80.94%` on `swax4` and `44.69%` on `tmt0x3+swa` while using `34.0 B/tok` (vs `128–192 B/tok`).
- **Single-process sequential vs pipeline-parallel wall-clock:** On a single CPU host, `K=2` decoupled training does not overlap stage 1 and stage 2 across separate accelerators, so the extra bridge pass and double Stage-1 forward lower `train_tokens_per_sec` relative to `e2e_bptt`. Its primary systems benefit here is the `50%` reduction in activation memory proxy and inter-stage activation communication proxy bytes.

---

## Per-Seed Held-Out Results

| Seed | Arch | Regime | Prose BPB | 1-Hop Assoc | Live Recall | Comm B/tok | ActMem KB | Peak RSS MB | Train tok/s |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26101 | `tmt0` | `e2e_bptt` | 2.156 | 40.6% | 41.4% | 448.0 | 315.0 | 64.1 | 3760.7 |
| 26101 | `tmt0` | `diffusion_blocks_k2` | 2.195 | 32.8% | 35.2% | 224.0 | 157.5 | 69.2 | 1760.5 |
| 26101 | `tmt0` | `greedy_local_ce_k2` | 2.285 | 39.1% | 36.7% | 224.0 | 157.5 | 69.2 | 2280.4 |
| 26101 | `tmt0` | `diloco_int8` | 2.386 | 31.2% | 29.7% | 33.7 | 157.5 | 69.2 | 3006.4 |
| 26101 | `gdn` | `e2e_bptt` | 1.885 | 23.4% | 25.8% | 392.0 | 275.6 | 73.4 | 919.8 |
| 26101 | `gdn` | `diffusion_blocks_k2` | 2.482 | 25.0% | 26.6% | 196.0 | 137.8 | 73.4 | 202.6 |
| 26101 | `gdn` | `greedy_local_ce_k2` | 2.497 | 29.7% | 30.5% | 196.0 | 137.8 | 73.4 | 222.6 |
| 26101 | `gdn` | `diloco_int8` | 1.974 | 20.3% | 20.3% | 34.0 | 137.8 | 73.4 | 153.7 |
| 26101 | `tmt0x3+swa` | `e2e_bptt` | 2.373 | 45.3% | 38.3% | 384.0 | 270.0 | 73.4 | 2018.4 |
| 26101 | `tmt0x3+swa` | `diffusion_blocks_k2` | 2.978 | 46.9% | 43.8% | 192.0 | 135.0 | 73.4 | 950.8 |
| 26101 | `tmt0x3+swa` | `greedy_local_ce_k2` | 2.392 | 39.1% | 42.2% | 192.0 | 135.0 | 73.4 | 1022.3 |
| 26101 | `tmt0x3+swa` | `diloco_int8` | 2.304 | 51.6% | 39.8% | 34.0 | 135.0 | 73.4 | 1120.5 |
| 26101 | `swax4` | `e2e_bptt` | 3.172 | 76.6% | 57.8% | 256.0 | 180.0 | 73.4 | 1241.4 |
| 26101 | `swax4` | `diffusion_blocks_k2` | 4.018 | 42.2% | 32.8% | 128.0 | 90.0 | 73.4 | 718.3 |
| 26101 | `swax4` | `greedy_local_ce_k2` | 3.420 | 59.4% | 41.4% | 128.0 | 90.0 | 73.4 | 1230.8 |
| 26101 | `swax4` | `diloco_int8` | 3.364 | 90.6% | 71.1% | 34.0 | 90.0 | 73.4 | 997.9 |
| 26112 | `tmt0` | `e2e_bptt` | 3.193 | 35.9% | 33.6% | 448.0 | 308.0 | 63.9 | 3802.0 |
| 26112 | `tmt0` | `diffusion_blocks_k2` | 2.388 | 37.5% | 32.8% | 224.0 | 154.0 | 68.5 | 1756.9 |
| 26112 | `tmt0` | `greedy_local_ce_k2` | 2.626 | 35.9% | 36.7% | 224.0 | 154.0 | 68.5 | 2290.5 |
| 26112 | `tmt0` | `diloco_int8` | 2.560 | 34.4% | 31.2% | 33.7 | 154.0 | 68.5 | 2995.2 |
| 26112 | `gdn` | `e2e_bptt` | 1.679 | 29.7% | 25.8% | 392.0 | 269.5 | 73.7 | 924.7 |
| 26112 | `gdn` | `diffusion_blocks_k2` | 2.310 | 23.4% | 23.4% | 196.0 | 134.8 | 73.7 | 201.6 |
| 26112 | `gdn` | `greedy_local_ce_k2` | 2.315 | 25.0% | 28.9% | 196.0 | 134.8 | 73.7 | 219.8 |
| 26112 | `gdn` | `diloco_int8` | 1.981 | 25.0% | 28.1% | 34.0 | 134.8 | 73.7 | 154.6 |
| 26112 | `tmt0x3+swa` | `e2e_bptt` | 2.480 | 53.1% | 53.9% | 384.0 | 264.0 | 73.7 | 1821.7 |
| 26112 | `tmt0x3+swa` | `diffusion_blocks_k2` | 2.359 | 42.2% | 39.1% | 192.0 | 132.0 | 74.0 | 908.7 |
| 26112 | `tmt0x3+swa` | `greedy_local_ce_k2` | 2.398 | 43.8% | 42.2% | 192.0 | 132.0 | 74.0 | 1041.0 |
| 26112 | `tmt0x3+swa` | `diloco_int8` | 2.473 | 39.1% | 41.4% | 34.0 | 132.0 | 74.0 | 1072.4 |
| 26112 | `swax4` | `e2e_bptt` | 3.028 | 56.2% | 47.7% | 256.0 | 176.0 | 74.0 | 1216.1 |
| 26112 | `swax4` | `diffusion_blocks_k2` | 3.929 | 35.9% | 34.4% | 128.0 | 88.0 | 74.0 | 753.4 |
| 26112 | `swax4` | `greedy_local_ce_k2` | 3.589 | 50.0% | 37.5% | 128.0 | 88.0 | 74.0 | 1251.1 |
| 26112 | `swax4` | `diloco_int8` | 2.981 | 46.9% | 40.6% | 34.0 | 88.0 | 74.0 | 1069.5 |
| 26123 | `tmt0` | `e2e_bptt` | 2.495 | 26.6% | 30.5% | 448.0 | 315.0 | 63.6 | 3779.6 |
| 26123 | `tmt0` | `diffusion_blocks_k2` | 2.242 | 31.2% | 33.6% | 224.0 | 157.5 | 68.5 | 1758.2 |
| 26123 | `tmt0` | `greedy_local_ce_k2` | 1.972 | 28.1% | 35.9% | 224.0 | 157.5 | 68.5 | 2284.9 |
| 26123 | `tmt0` | `diloco_int8` | 2.527 | 25.0% | 26.6% | 33.7 | 157.5 | 68.5 | 3000.4 |
| 26123 | `gdn` | `e2e_bptt` | 1.534 | 26.6% | 23.4% | 392.0 | 275.6 | 74.1 | 914.6 |
| 26123 | `gdn` | `diffusion_blocks_k2` | 2.275 | 23.4% | 22.7% | 196.0 | 137.8 | 74.1 | 201.7 |
| 26123 | `gdn` | `greedy_local_ce_k2` | 2.705 | 26.6% | 25.8% | 196.0 | 137.8 | 74.1 | 217.9 |
| 26123 | `gdn` | `diloco_int8` | 1.775 | 29.7% | 21.9% | 34.0 | 137.8 | 74.1 | 154.0 |
| 26123 | `tmt0x3+swa` | `e2e_bptt` | 1.991 | 54.7% | 42.2% | 384.0 | 270.0 | 74.7 | 1811.2 |
| 26123 | `tmt0x3+swa` | `diffusion_blocks_k2` | 2.440 | 43.8% | 38.3% | 192.0 | 135.0 | 75.4 | 903.2 |
| 26123 | `tmt0x3+swa` | `greedy_local_ce_k2` | 2.354 | 43.8% | 41.4% | 192.0 | 135.0 | 75.4 | 1025.6 |
| 26123 | `tmt0x3+swa` | `diloco_int8` | 1.961 | 51.6% | 48.4% | 34.0 | 135.0 | 75.4 | 1090.0 |
| 26123 | `swax4` | `e2e_bptt` | 3.263 | 100.0% | 99.2% | 256.0 | 180.0 | 75.4 | 1224.5 |
| 26123 | `swax4` | `diffusion_blocks_k2` | 3.311 | 50.0% | 42.2% | 128.0 | 90.0 | 75.4 | 735.7 |
| 26123 | `swax4` | `greedy_local_ce_k2` | 3.974 | 82.8% | 66.4% | 128.0 | 90.0 | 75.4 | 1229.8 |
| 26123 | `swax4` | `diloco_int8` | 3.291 | 70.3% | 51.6% | 34.0 | 90.0 | 75.4 | 1025.3 |
| 26134 | `tmt0` | `e2e_bptt` | 2.421 | 35.9% | 34.4% | 448.0 | 308.0 | 61.3 | 3787.6 |
| 26134 | `tmt0` | `diffusion_blocks_k2` | 2.186 | 39.1% | 34.4% | 224.0 | 154.0 | 68.1 | 1785.4 |
| 26134 | `tmt0` | `greedy_local_ce_k2` | 2.310 | 35.9% | 28.9% | 224.0 | 154.0 | 68.9 | 2288.9 |
| 26134 | `tmt0` | `diloco_int8` | 2.245 | 42.2% | 37.5% | 33.7 | 154.0 | 69.8 | 2986.6 |
| 26134 | `gdn` | `e2e_bptt` | 1.673 | 25.0% | 25.0% | 392.0 | 269.5 | 73.5 | 923.1 |
| 26134 | `gdn` | `diffusion_blocks_k2` | 2.365 | 25.0% | 25.8% | 196.0 | 134.8 | 73.5 | 202.9 |
| 26134 | `gdn` | `greedy_local_ce_k2` | 2.081 | 21.9% | 28.1% | 196.0 | 134.8 | 73.5 | 220.4 |
| 26134 | `gdn` | `diloco_int8` | 1.828 | 32.8% | 30.5% | 34.0 | 134.8 | 73.5 | 153.2 |
| 26134 | `tmt0x3+swa` | `e2e_bptt` | 2.447 | 54.7% | 46.9% | 384.0 | 264.0 | 74.7 | 1919.5 |
| 26134 | `tmt0x3+swa` | `diffusion_blocks_k2` | 2.520 | 39.1% | 35.2% | 192.0 | 132.0 | 75.0 | 935.4 |
| 26134 | `tmt0x3+swa` | `greedy_local_ce_k2` | 2.340 | 45.3% | 38.3% | 192.0 | 132.0 | 77.4 | 1014.0 |
| 26134 | `tmt0x3+swa` | `diloco_int8` | 2.521 | 42.2% | 39.8% | 34.0 | 132.0 | 77.4 | 1117.6 |
| 26134 | `swax4` | `e2e_bptt` | 3.407 | 85.9% | 61.7% | 256.0 | 176.0 | 77.4 | 1235.0 |
| 26134 | `swax4` | `diffusion_blocks_k2` | 4.189 | 79.7% | 54.7% | 128.0 | 88.0 | 77.4 | 723.5 |
| 26134 | `swax4` | `greedy_local_ce_k2` | 3.754 | 31.2% | 29.7% | 128.0 | 88.0 | 77.4 | 1233.0 |
| 26134 | `swax4` | `diloco_int8` | 3.089 | 98.4% | 88.3% | 34.0 | 88.0 | 77.4 | 1001.4 |
| 26145 | `tmt0` | `e2e_bptt` | 2.003 | 20.3% | 25.0% | 448.0 | 315.0 | 62.1 | 3759.8 |
| 26145 | `tmt0` | `diffusion_blocks_k2` | 2.152 | 26.6% | 25.8% | 224.0 | 157.5 | 69.1 | 1754.0 |
| 26145 | `tmt0` | `greedy_local_ce_k2` | 2.661 | 23.4% | 27.3% | 224.0 | 157.5 | 69.1 | 2294.1 |
| 26145 | `tmt0` | `diloco_int8` | 2.266 | 25.0% | 30.5% | 33.7 | 157.5 | 69.6 | 2944.0 |
| 26145 | `gdn` | `e2e_bptt` | 2.192 | 21.9% | 22.7% | 392.0 | 275.6 | 73.9 | 924.3 |
| 26145 | `gdn` | `diffusion_blocks_k2` | 2.345 | 25.0% | 27.3% | 196.0 | 137.8 | 73.9 | 201.9 |
| 26145 | `gdn` | `greedy_local_ce_k2` | 2.634 | 23.4% | 23.4% | 196.0 | 137.8 | 73.9 | 221.5 |
| 26145 | `gdn` | `diloco_int8` | 2.101 | 23.4% | 25.8% | 34.0 | 137.8 | 73.9 | 154.5 |
| 26145 | `tmt0x3+swa` | `e2e_bptt` | 1.950 | 48.4% | 43.0% | 384.0 | 270.0 | 75.8 | 1813.9 |
| 26145 | `tmt0x3+swa` | `diffusion_blocks_k2` | 2.501 | 37.5% | 35.9% | 192.0 | 135.0 | 76.6 | 940.6 |
| 26145 | `tmt0x3+swa` | `greedy_local_ce_k2` | 2.228 | 28.1% | 30.5% | 192.0 | 135.0 | 76.6 | 1155.3 |
| 26145 | `tmt0x3+swa` | `diloco_int8` | 2.192 | 39.1% | 39.1% | 34.0 | 135.0 | 76.6 | 1170.2 |
| 26145 | `swax4` | `e2e_bptt` | 3.205 | 84.4% | 71.1% | 256.0 | 180.0 | 76.6 | 1571.5 |
| 26145 | `swax4` | `diffusion_blocks_k2` | 3.822 | 82.8% | 61.7% | 128.0 | 90.0 | 76.6 | 1097.7 |
| 26145 | `swax4` | `greedy_local_ce_k2` | 3.683 | 25.0% | 25.0% | 128.0 | 90.0 | 76.6 | 1062.7 |
| 26145 | `swax4` | `diloco_int8` | 3.466 | 98.4% | 96.1% | 34.0 | 90.0 | 76.6 | 965.9 |

---

## Reproduce Commands

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/local/bin:/usr/bin:/bin
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp

# 1. Full unit test suite
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# 2. Dev calibration (DEV_SEEDS = 11, 22, 33)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_d51_benchmark.py \
  --mode dev --workers 3 --updates 160 --batch-mult 2 --lr 5e-3 --inner-steps 10 \
  --output runs/dev_w26_d51_u160_lr5e3.json

# 3. Single held-out evaluation (HELDOUT_SEEDS = 26101..26145, O_EXCL locked)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_d51_benchmark.py \
  --mode held_out --workers 5 --updates 160 --batch-mult 2 --lr 5e-3 --inner-steps 10 \
  --lock-path runs/held_out_w26_d51.lock --output runs/held_out_w26_d51.json
```

---

## LF-Normalized Git-Blob & Output SHA-256 Digests

Tracked code/test/script LF git-blob digests at freeze commit `5a59caca26df5e68323a358934eba67816f29883` (`git show 5a59caca26df5e68323a358934eba67816f29883:<path> | sha256sum`):

| File | LF-Normalized SHA-256 |
| --- | --- |
| `src/tmt/runtime/d51_diffusion_blocks.py` | `51c370d547c761f8a5d8a6e64e96fcceecf9f280a2fe724665d8529c070707d2` |
| `scripts/run_d51_benchmark.py` | `5deaae74fed70178ca5bb2400fa4d3e1a7b33b1f0c0a063901e4768bf93d844b` |
| `test/runtime/test_d51_diffusion_blocks.py` | `fd32da8908e6dfaec4ded2d4ca2c37e098e19d81c0b1c7439ec71baad1a323b7` |

Local gitignored `runs/` outputs (from the original benchmark host):

| File | SHA-256 |
| --- | --- |
| `runs/dev_w26_d51_u160_lr5e3.json` *(local gitignored artifact from original benchmark host)* | `658de03afff38b8df9ad9647080928d96260b051b5c18dee9eda30b3de621bc1` |
| `runs/held_out_w26_d51.json` *(local gitignored artifact from original benchmark host)* | `d65828baf77d107351cfde50a1c399695e84b41bcd9bdb6c18bd359a92d8d51c` |
