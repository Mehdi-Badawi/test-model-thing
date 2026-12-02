# Wave 29 (`R-W29-HYDROGEN-D41-PARTIAL-HYBRID-TYING`) Preregistration

**Base commit:** `33b9cd3d206c46edff27cffbacadf9e84df658c4` (Wave 28 held-out report; Wave 27/28 files left untouched)  
**Branch:** `feat/w29-d41-partial-hybrid-tying`  
**Dev seeds (calibration only):** `(11, 22, 33)`  
**Held-out seeds (single locked run, not used in this document's selection):** `(27601, 27612, 27623, 27634, 27645)`  
**Atomic lock path:** `runs/held_out_w29_d41_partial_hybrid_tying.lock`  
**Held-out output artifact (gitignored):** `runs/held_out_w29_d41_partial_hybrid_tying.json`  
**Dev sweep artifact (gitignored):** `runs/dev_cal_w29_sweep.json`

This file is the selection protocol. Dev measurements are appended in section 4 before the freeze commit. Held-out seeds are not read, trained, or summarized until after that commit.

## 1. Research Objective

Wave 28 (`33b9cd3d`) showed that decoupled tied heads with `< 2%` extra parameters (`tied_rmsnorm_scale`, `tied_lowrank_proj` at `r = 4`) could not simultaneously close the `byte` prose-BPB regression (`+0.399` to `+0.894` vs `untied` on the held-out panels) and the `bpe1025:tmt0x3+swa` live-recall drop (`-36.1 pp` vs `untied` `92.66%`). The hypothesis is that full weight tying forces the input-embedding geometry to fight the output-logit geometry under associative-recall pressure. Wave 29 tests two opt-in relaxations that still keep at least `35%` total-parameter savings on `bpe1025`:

1. A higher-rank residual output bottleneck, `tied_lowrank_hi`: `(h + (h A) B) E^T + b` with `r ∈ {12, 16, 24}` (about `4–6%` extra parameters vs `untied` on `byte`, still `>= 40%` savings on `bpe1025`).
2. A gradient-decoupled tied output, `tied_grad_decoupled`: the forward value of the shared matrix stays `E`, while the LM-head backward into `E` is `alpha * E + (1 - alpha) * stop_gradient(E)` for `alpha ∈ {0.0, 0.25, 0.5}`, plus an optional residual adapter of rank `8`.

## 2. Formulations

Let `h` be the pre-head hidden state and `E` the token embedding (`encoder.embed.weight`, shape `(V, dim)`). `alpha` is a Python float, not a parameter.

1. **`untied`:** `tie_weights=False`. Separate linear head. Quality and memory reference.
2. **`tied_plain`:** `tie_weights=True`, `tied_head_mode='plain'`. Logits are `h E^T`. Wave 27 baseline. `tied_head_mode` stays out of the saved config, matching Wave 27 checkpoints.
3. **`tied_lowrank_hi`:** `tied_head_mode='lowrank_proj'`, `tied_head_rank = r`, `tied_head_init_scale = 0.5` (the Wave 28 selected scale; not re-swept).
4. **`tied_grad_decoupled`:** `tied_head_mode='grad_decoupled'`, `tied_head_alpha = alpha`. If `adapter_rank = 8`, the same residual factors as the low-rank head are applied to `h` before the scaled embedding multiply, with `tied_head_init_scale = 0.5`. If `adapter_rank = 0`, those factors are absent. An output bias of shape `(V,)` is the only always-on head parameter. The shared embedding is stored once (`decoder._tied` is a tuple) so trainable parameters do not double-count `E`.

`tie_weights=False` and the default plain tie remain behaviorally unchanged. Unknown modes still fail validation. `grad_decoupled` requires `tied_head_alpha ∈ [0, 1]`.

## 3. Parameter Budget (computed, not trained)

`estimate_stack_params` matches `Model.count()` on every arm below. The `>= 35%` gate is applied only to `bpe1025`. Every listed candidate passes it. `lowrank_init_scale` and `adapter_init_scale` do not change the count. `alpha` does not change the count, so the six gradient settings collapse to two parameter rows.

| Regime | Arch (`dim`) | Mode | Params | Savings vs untied | Extra vs untied (vs `tied_plain`) |
| --- | --- | --- | ---: | ---: | ---: |
| `byte` (`V=257`) | `tmt0` (`48`) | `untied` | 34,721 | 0.00% | 0.00% |
| `byte` | `tmt0` (`48`) | `tied_plain` | 22,128 | 36.27% | 0.00% |
| `byte` | `tmt0` (`48`) | `lowrank r=12` | 23,537 | 32.21% | 4.06% |
| `byte` | `tmt0` (`48`) | `lowrank r=16` | 23,921 | 31.11% | 5.16% |
| `byte` | `tmt0` (`48`) | `lowrank r=24` | 24,689 | 28.89% | 7.38% |
| `byte` | `tmt0` (`48`) | `grad`, no adapter | 22,385 | 35.53% | 0.74% |
| `byte` | `tmt0` (`48`) | `grad`, `r=8` adapter | 23,153 | 33.32% | 2.95% |
| `byte` | `tmt0x3+swa` (`40`) | `untied` | 34,329 | 0.00% | 0.00% |
| `byte` | `tmt0x3+swa` (`40`) | `tied_plain` | 23,792 | 30.69% | 0.00% |
| `byte` | `tmt0x3+swa` (`40`) | `lowrank r=12` | 25,009 | 27.15% | 3.55% |
| `byte` | `tmt0x3+swa` (`40`) | `lowrank r=16` | 25,329 | 26.22% | 4.48% |
| `byte` | `tmt0x3+swa` (`40`) | `lowrank r=24` | 25,969 | 24.35% | 6.34% |
| `byte` | `tmt0x3+swa` (`40`) | `grad`, no adapter | 24,049 | 29.95% | 0.75% |
| `byte` | `tmt0x3+swa` (`40`) | `grad`, `r=8` adapter | 24,689 | 28.08% | 2.61% |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `untied` | 109,217 | 0.00% | 0.00% |
| `bpe1025` | `tmt0` (`48`) | `tied_plain` | 58,992 | 45.99% | 0.00% |
| `bpe1025` | `tmt0` (`48`) | `lowrank r=12` | 61,169 | 43.99% | 1.99% |
| `bpe1025` | `tmt0` (`48`) | `lowrank r=16` | 61,553 | 43.64% | 2.34% |
| `bpe1025` | `tmt0` (`48`) | `lowrank r=24` | 62,321 | 42.94% | 3.05% |
| `bpe1025` | `tmt0` (`48`) | `grad`, no adapter | 60,017 | 45.05% | 0.94% |
| `bpe1025` | `tmt0` (`48`) | `grad`, `r=8` adapter | 60,785 | 44.34% | 1.64% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `untied` | 109,352 | 0.00% | 0.00% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `tied_plain` | 62,202 | 43.12% | 0.00% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `lowrank r=12` | 64,307 | 41.19% | 1.92% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `lowrank r=16` | 64,667 | 40.86% | 2.25% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `lowrank r=24` | 65,387 | 40.21% | 2.91% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `grad`, no adapter | 63,227 | 42.18% | 0.94% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `grad`, `r=8` adapter | 63,947 | 41.52% | 1.60% |

Smallest `bpe1025` savings in the candidate set: `40.21%` (`lowrank r=24`, `tmt0x3+swa`).

## 4. Dev Selection Rule

All tuning uses seeds `(11, 22, 33)`, `opt_step = 320`, and the Wave 27 data pipeline (`W27Hyperparams` schedule, batch, and probes). The sweep is:

- baselines: `untied`, `tied_plain` on all 4 panels
- `tied_lowrank_hi` at `r ∈ {12, 16, 24}` on all 4 panels
- `tied_grad_decoupled` at `alpha ∈ {0.0, 0.25, 0.5}` × `adapter_rank ∈ {0, 8}` on all 4 panels

`select_lowrank_hi` / `select_grad_decoupled` then freeze one rank and one `(alpha, adapter_rank)`:

1. Reject any row whose `bpe1025` savings on either arch are `< 35%` (none of the preregistered grid fails this).
2. Keep rows whose mean `byte` prose BPB is `<=` the paired `tied_plain` mean on **both** `byte:tmt0` and `byte:tmt0x3+swa` (tolerance `0.0`).
3. In that pool, maximize mean `live_recall_choice` on `bpe1025:tmt0x3+swa`.
4. Ties within `1.0` percentage point absolute recall: smaller rank; for the gradient arm, `adapter_rank = 0`, then higher `alpha`.
5. If no row is byte-safe, fall back to the smallest worst-panel byte BPB increase versus `tied_plain`, then the same tie breaks, and record `fallback_no_byte_safe = true`.

The frozen `W29Hyperparams` defaults written into the freeze commit are exactly that selection. Held-out mode refuses any other hyperparameter object.

### 4.1 Dev measurements

Sweep wall time `3660.3 s` (`--workers 1`). Baselines alone `586.3 s`. No held-out seed was trained.

**Baselines (seeds 11, 22, 33).** `bpe1025:tmt0x3+swa` live recall is `97.14%` untied vs `50.52%` tied_plain (gap `46.61 pp`).

| Arm | Params | Save % | Prose BPB | Live recall (`1h / 2h`) | B8 / B32 tok/s | Param+opt MB |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `byte:tmt0:untied` | 34,721 | 0.00% | 2.412 ± 0.515 | 46.35% (47.4% / 45.3%) | 8,792 / 13,951 | 0.397 |
| `byte:tmt0:tied_plain` | 22,128 | 36.27% | 2.879 ± 0.550 | 40.62% (40.6% / 40.6%) | 11,313 / 14,859 | 0.253 |
| `byte:tmt0x3+swa:untied` | 34,329 | 0.00% | 2.507 ± 0.318 | 99.74% (100.0% / 99.5%) | 10,470 / 12,703 | 0.393 |
| `byte:tmt0x3+swa:tied_plain` | 23,792 | 30.69% | 2.941 ± 0.333 | 99.48% (100.0% / 99.0%) | 10,480 / 12,680 | 0.272 |
| `bpe1025:tmt0:untied` | 109,217 | 0.00% | 1.027 ± 0.051 | 48.96% (49.5% / 48.4%) | 3,550 / 3,792 | 1.250 |
| `bpe1025:tmt0:tied_plain` | 58,992 | 45.99% | 0.987 ± 0.058 | 38.80% (40.6% / 37.0%) | 5,222 / 6,176 | 0.675 |
| `bpe1025:tmt0x3+swa:untied` | 109,352 | 0.00% | 1.083 ± 0.029 | 97.14% (100.0% / 94.3%) | 4,907 / 5,754 | 1.251 |
| `bpe1025:tmt0x3+swa:tied_plain` | 62,202 | 43.12% | 1.081 ± 0.073 | 50.52% (53.6% / 47.4%) | 5,219 / 5,880 | 0.712 |

**Low-rank grid.** Byte BPB vs `tied_plain` (`2.879` / `2.941`):

| `r` | `byte:tmt0` BPB | `byte:tmt0x3+swa` BPB | `bpe1025:tmt0x3+swa` live | `bpe` BPB (`tmt0` / `swa`) | `bpe` save (`tmt0` / `swa`) | Byte-safe |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 12 | 3.239 ± 0.768 | 2.722 ± 0.110 | 50.78% | 1.079 / 1.024 | 43.99% / 41.19% | no (`tmt0` +0.360) |
| 16 | 3.382 ± 0.623 | 2.944 ± 0.260 | 43.23% | 1.100 / 1.026 | 43.64% / 40.86% | no (`tmt0` +0.503) |
| 24 | 3.358 ± 0.535 | 2.714 ± 0.189 | 33.85% | 1.060 / 1.042 | 42.94% / 40.21% | no (`tmt0` +0.478) |

No rank is byte-safe. Fallback (smallest worst-panel byte BPB increase) selects **`r = 12`**. Dev recovery of the live-recall gap is `0.56%` (`50.78%` vs `50.52%` plain, `97.14%` untied). Raising rank past 12 lowered `bpe1025:tmt0x3+swa` live recall.

**Gradient grid.** Same byte reference.

| `alpha` | adapter | `byte:tmt0` BPB | `byte:tmt0x3+swa` BPB | `bpe1025:tmt0x3+swa` live | `bpe` BPB (`tmt0` / `swa`) | Worst byte Δ | Byte-safe |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.0 | 0 | 3.384 ± 0.278 | 3.060 ± 0.436 | 50.52% | 0.881 / 0.895 | +0.505 | no |
| 0.0 | 8 | 3.338 ± 0.651 | 3.034 ± 0.351 | 44.79% | 0.863 / 0.899 | +0.458 | no |
| **0.25** | **0** | **2.998 ± 0.254** | **2.711 ± 0.254** | **68.23%** | **1.050 / 1.061** | **+0.119** | **no** |
| 0.25 | 8 | 3.138 ± 0.934 | 2.640 ± 0.207 | 53.12% | 1.093 / 1.024 | +0.259 | no |
| 0.5 | 0 | 3.006 ± 0.422 | 2.918 ± 0.274 | 51.82% | 1.018 / 1.046 | +0.127 | no |
| 0.5 | 8 | 3.033 ± 0.750 | 2.705 ± 0.055 | 49.22% | 1.059 / 1.044 | +0.154 | no |

No gradient setting is byte-safe: every row raises `byte:tmt0` BPB. Fallback selects **`alpha = 0.25`, `adapter_rank = 0`** (smallest worst-panel increase, and also the highest live recall). Dev recovery is `37.99%` (`68.23%` vs `50.52%` plain). That is under the `50%` held-out bar; it is still the preregistered pick. The rank-8 adapter did not beat the adapter-free twin at the same alpha. Full detach (`alpha = 0`, no adapter) improved `bpe` BPB (`0.881` / `0.895`) but left live recall at `50.52%` and had a larger byte regression, so the rule did not select it.

### 4.2 Frozen hyperparameters (`W29Hyperparams`)

- `lowrank_rank = 12` (`fallback_no_byte_safe = true`)
- `lowrank_init_scale = 0.5`
- `grad_alpha = 0.25` (`fallback_no_byte_safe = true`)
- `adapter_rank = 0`
- `adapter_init_scale = 0.5`
- `min_bpe_param_savings_pct = 0.35`
- Inherited schedule: `updates = 320` (`opt_step = 320`), Wave 27 batch, LR, and B8/B32 throughput measurement.

Honest dev limit, recorded before held-out: neither frozen arm met the byte-BPB non-regression clause on dev, and the low-rank arm did not move live recall. Held-out still uses these frozen values and the section 5 criterion unchanged.

## 5. Held-Out Plan

One uninterrupted command, after the freeze commit:

`python -m tmt.runtime.w29_partial_hybrid_tying_benchmark --mode held_out --workers 1 --lock runs/held_out_w29_d41_partial_hybrid_tying.lock --output runs/held_out_w29_d41_partial_hybrid_tying.json`

- Arms (`4`): `untied`, `tied_plain`, `tied_lowrank_hi` (frozen `r`), `tied_grad_decoupled` (frozen `alpha` and adapter).
- Panels (`4`): `byte:tmt0`, `byte:tmt0x3+swa`, `bpe1025:tmt0`, `bpe1025:tmt0x3+swa`.
- Seeds (`5`): `(27601, 27612, 27623, 27634, 27645)`. `4 × 4 × 5 = 80` runs. `opt_step = 320`.
- `--workers 1` on WSL1. Lock is `O_CREAT | O_EXCL`. The output path must not already exist.
- Statistics: two-sided paired Student-t, `df = 4`, Holm-Bonferroni within each metric family. Family size `m = 24` = `4` panels × `6` pairwise contrasts (`tied_plain−untied`, `tied_lowrank_hi−untied`, `tied_grad_decoupled−untied`, `tied_lowrank_hi−tied_plain`, `tied_grad_decoupled−tied_plain`, `tied_grad_decoupled−tied_lowrank_hi`). Families: `prose_bpb`, `live_recall_choice`, `assoc_choice`, `multihop_choice`, `train_tokens_per_sec`, `tput_b1_tok_s`, `tput_b8_tok_s`, `tput_b32_tok_s`, `train_peak_mlx_mb`, `peak_mlx_mb_b32`.

### Primary criterion (both candidate arms scored separately; the wave succeeds if either arm meets every bullet)

On `bpe1025:tmt0x3+swa`:

- Recovery `(live_candidate − live_tied_plain) / (live_untied − live_tied_plain) >= 0.50`.
- That same live-recall contrast has mean difference `> 0` and `p_holm < 0.05` inside the `m = 24` live-recall family.

And:

- Mean `byte` prose BPB is `<=` `tied_plain` on both `byte:tmt0` and `byte:tmt0x3+swa`.
- `bpe1025` total-parameter savings `>= 35%` on both arches, and `param_opt_mb` is lower than `untied` on those arms.

Also reported, not gated: B8/B32 tok/s, `peak_mlx_mb`, unit-test causality (`0.0` on the shared prefix), checkpoint round-trip, no embedding double-count, and any null or tradeoff the held-out numbers show.

## 6. Held-Out Seed Freshness

Audited before the held-out run and recorded in the final report. Dev work must not cite these seeds as training results.
