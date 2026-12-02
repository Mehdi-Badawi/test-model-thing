# Wave 29 (`I#48` × `I#10` × `D#52`): Content-Addressed KV Memory + Dense Causal SWA vs the Beyond-Window Recall Wall

## Executive Summary

Wave 28 left a wall: every fixed-lag arm sat at `~50–54%` recall beyond a `W = 24` window. Wave 29 pairs **dense local causal SWA (`W = 24`)** with a **bounded causal write-gated KV memory bank (`M = 16` slots, `≤ 40` keys per step, `O(T·(W+M))` attention)** (`SalienceKVSWABlock`). Five parameter-matched arms (spread `0.24%`) were trained to identical token/update budgets and evaluated **once** on fresh held-out seeds `(27401, 27412, 27423, 27434, 27445)` (`n = 5`, paired Student-*t* `df = 4`, Holm over 7 comparisons per metric). Chance is `25%`.

**Preregistered verdict: the wall is broken — both `salience_kv` arms pass every clause** (beats `tmt0_multiscalex3+swa` and the `stride_kv` control with Holm `p < 0.05`; beyond-window recall `> 60%`; `@16 ≥ 90%`; prose BPB not collapsed).

1. **Beyond-window recall.** `tmt0_multiscalex3+swa+salience_kv` `99.7%` (`@48/80/128`: `99.8 / 99.7 / 99.5`) vs `51.8%` for dense SWA (`+47.9 pp`, `p_holm < 0.00001`), `52.5%` for the stride control (`+47.2 pp`, `p_holm = 0.00001`) and `52.7%` for dilated SWA (`+47.0 pp`, `p_holm = 0.00002`). The narrow-trunk arm `tmt0x3+swa+salience_kv` reaches `97.1%` (`+45.3 pp` / `+44.7 pp` vs dense / stride, `p_holm = 0.0005`).
2. **No in-window sacrifice.** `@16 = 100.00%` for both salience arms (Wave 28's dilated arm paid `−41.7 pp`). Salience vs dilated at `@16`: `+46.3 pp`, `p_holm < 0.00001`.
3. **The control is not content-addressed and it shows.** The stride bank never holds the queried value (`0.0%` bank hit at every span) and gains nothing beyond the window (`+0.6 pp` vs dense, `p_holm = 0.58`); its `@16` is noisy (`66.7 ± 16.2%`).
4. **Prose BPB** is not collapsed: `0.454` (multiscale) / `0.407` (narrow) vs `0.485` for dense SWA (multiscale arm `−0.031`, `p_holm = 0.011`; narrow arm `−0.078`, `p_holm = 0.13`). It is `+0.020` worse than dilated SWA (`p_holm = 0.040`).
5. **Costs.** Training throughput is about `−2%` (multiscale, n.s.) / `−6.6%` (narrow, `p_holm = 0.022`) vs dense; streaming (step-by-step) eval throughput is `−40%` / `−45%` vs dense (`p_holm < 0.0001`) because step mode maintains the bank per token. The recall gain is across seeds nearly uniform (`5/0/0` wins), though the narrow-trunk arm has one weak seed (`27412`: `94.5 / 85.2 / 80.5` at `@48/80/128`).

### Caveats (read before citing)

- **Near-ceiling, synthetic task.** The recall benchmark is a 4-choice synthetic key-value task with `4` bindings and `16` bank slots, so a bank that keeps digit-like tokens is almost sufficient; the result shows the *mechanism* works, not that it transfers to natural long-range dependencies. Prose BPB is on templated prose.
- **The bank diagnostic undercounts.** The queried value token is in the bank at the answer position only `85–94%` of the time, yet recall is `95–100%`; recall therefore also comes from other routes (the key letter's 2-tap key token and the TMT0 trunk), so `bank hit` is a sufficient-not-necessary indicator.
- **Variant choice used dev seeds only** (`salience` `96.7%` vs `slot` `91.6%` mean over `@16/48/80/128` on `(11, 22, 33)`; seed 11 was seen before the rule was evaluated over all three). The `slot` variant was not run on held-out seeds.
- **Selection-training coupling.** Top-`M` selection is discrete; the gradient to the salience scorer flows only through the gate on already-selected tokens. It trains well on this task but could be fragile elsewhere (seed `27412`, narrow trunk, is the weakest run).
- **Shared host.** Another benchmark job ran on Host R during the run; absolute tok/s are load-dependent, within-seed arm ratios are comparable.
- `n = 5` seeds, `df = 4`; zero-variance cells (`100.00 ± 0.00%`) make some `t` statistics infinite — their Holm-adjusted `p` is still `< 0.00001`.

## Design

Block, arms, dev calibration and the preregistered criterion are in `docs/w29-i48-d52-content-addressed-kv-swa-prereg.md` (committed in the freeze commit). No Wave 26 or Wave 28 file was modified: `forward_logits` handles `tmt0` + `salience_kv` and defers to the Wave 28 (→ 25/26) code otherwise.

## Frozen Held-Out Results

Executed **once** on freeze commit `ced434c91fbab879217247b1345f16ee3443c9de` (`runs/held_out_w29_i48_d52_kv_swa.json`, wall `2,824.6 s`, `3` workers, `O_EXCL` lock consumed, exact-cohort guard enforced). Tables below are generated verbatim by `scripts/w29_report.py runs/held_out_w29_i48_d52_kv_swa.json --per-seed`.

#### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.00% |
| `tmt0_multiscalex3+dilated_swa` | tmt0 + tmt0 + tmt0 + dilated_swa | 48 | 42,545 | +0.00% |
| `tmt0_multiscalex3+swa+stride_kv` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,609 | +0.15% |
| `tmt0_multiscalex3+swa+salience_kv` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |
| `tmt0x3+swa+salience_kv` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |

Parameter spread: **0.24%**; seeds [27401, 27412, 27423, 27434, 27445]; wall 2824.6s; workers 3.

Bank variant for the `salience_kv` arms: `salience` (slots 16, local window 24, control stride 8). Dilated baseline schedule `geometric` (24 taps, max lag 128).

#### Aggregate 4-choice recall (mean ± SD over 5 seeds; chance 25%)

| Arm | recall @16 | recall @48 | recall @80 | recall @128 | recall @51 | recall @75 | recall @99 | beyond (@48/80/128) | off-lattice (@51/75/99) | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa` | 53.12 ± 4.35% | 52.66 ± 3.77% | 51.88 ± 2.85% | 50.94 ± 4.57% | 50.94 ± 6.55% | 55.16 ± 5.32% | 52.81 ± 4.41% | 51.82 ± 1.74% | 52.97 ± 3.60% | 0.485 ± 0.025 | 4,594 ± 138 | 588 ± 11 |
| `tmt0_multiscalex3+dilated_swa` | 53.75 ± 2.24% | 49.22 ± 4.06% | 51.72 ± 2.43% | 57.19 ± 9.61% | 57.34 ± 6.73% | 59.53 ± 2.02% | 50.78 ± 5.41% | 52.71 ± 3.02% | 55.89 ± 3.49% | 0.435 ± 0.022 | 5,232 ± 127 | 465 ± 41 |
| `tmt0_multiscalex3+swa+stride_kv` | 66.72 ± 16.24% | 51.56 ± 4.38% | 51.72 ± 2.43% | 54.06 ± 3.80% | 51.41 ± 4.73% | 56.72 ± 2.68% | 55.31 ± 4.80% | 52.45 ± 2.34% | 54.48 ± 3.63% | 0.412 ± 0.040 | 4,572 ± 71 | 413 ± 12 |
| `tmt0_multiscalex3+swa+salience_kv` | 100.00 ± 0.00% | 99.84 ± 0.35% | 99.69 ± 0.70% | 99.53 ± 0.70% | 100.00 ± 0.00% | 99.53 ± 1.05% | 99.69 ± 0.43% | 99.69 ± 0.56% | 99.74 ± 0.45% | 0.454 ± 0.019 | 4,497 ± 125 | 351 ± 16 |
| `tmt0x3+swa+salience_kv` | 100.00 ± 0.00% | 98.91 ± 2.45% | 97.03 ± 6.64% | 95.47 ± 8.44% | 98.91 ± 2.45% | 96.72 ± 6.50% | 96.09 ± 7.89% | 97.14 ± 5.83% | 97.24 ± 5.61% | 0.407 ± 0.042 | 4,291 ± 33 | 326 ± 15 |

#### Bank diagnostic: queried value token present in the memory bank at the answer position (mean over seeds)

| Arm | @16 | @48 | @51 | @75 | @80 | @99 | @128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa+stride_kv` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `tmt0_multiscalex3+swa+salience_kv` | 0.0% | 93.6% | 92.7% | 88.8% | 90.6% | 88.6% | 88.3% |
| `tmt0x3+swa+salience_kv` | 0.0% | 93.0% | 93.3% | 86.7% | 89.1% | 85.5% | 84.7% |

In-window spans (@16) are served by the dense local window, so the bank rate is not meaningful there.

#### Preregistered criterion

| Clause | `tmt0_multiscalex3+swa+salience_kv` | `tmt0x3+swa+salience_kv` |
| --- | :---: | :---: |
| beats `tmt0_multiscalex3+swa` (Holm p<0.05) | PASS | PASS |
| beats `stride_kv` control (Holm p<0.05) | PASS | PASS |
| mean beyond-window recall > 60% | PASS | PASS |
| in-window @16 ≥ 90% | PASS | PASS |
| prose BPB ≤ `tmt0_multiscalex3+swa` + 0.10 | PASS | PASS |
| **all clauses** | **PASS** | **PASS** |

**Wall broken (any `salience_kv` arm passes every clause): YES**

#### `recall_span16` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +75.00 | [+75.00, +75.00] | [+75.00, +75.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +75.00 | [+75.00, +75.00] | [+75.00, +75.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +28.75 | [+25.97, +31.53] | [+24.79, +32.71] | +28.736 | <0.00001 | 0.00003 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +28.12 | [+22.72, +33.53] | [+21.33, +34.92] | +14.458 | 0.00013 | 0.00027 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +41.72 | [+21.55, +61.89] | [+21.55, +61.89] | +5.743 | 0.00456 | 0.00456 | Yes | 5/0/0 |

#### `recall_span48` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +74.84 | [+74.41, +75.28] | [+74.12, +75.56] | +479.000 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +73.91 | [+70.87, +76.94] | [+69.19, +78.63] | +67.571 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +27.66 | [+22.97, +32.34] | [+20.98, +34.34] | +16.399 | 0.00008 | 0.00024 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +26.56 | [+21.12, +32.01] | [+19.71, +33.42] | +13.546 | 0.00017 | 0.00034 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +24.22 | [+19.18, +29.26] | [+19.18, +29.26] | +13.340 | 0.00018 | 0.00034 | Yes | 5/0/0 |

#### `recall_span51` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +75.00 | [+75.00, +75.00] | [+75.00, +75.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +73.91 | [+70.87, +76.94] | [+69.19, +78.63] | +67.571 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +26.41 | [+20.53, +32.28] | [+18.02, +34.79] | +12.476 | 0.00024 | 0.00071 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +32.34 | [+23.98, +40.71] | [+21.82, +42.87] | +10.740 | 0.00043 | 0.00085 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +25.94 | [+17.81, +34.07] | [+17.81, +34.07] | +8.860 | 0.00090 | 0.00090 | Yes | 5/0/0 |

#### `recall_span75` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +74.53 | [+73.23, +75.83] | [+72.37, +76.69] | +159.000 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +34.53 | [+32.02, +37.04] | [+30.63, +38.43] | +38.183 | <0.00001 | 0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +31.72 | [+28.39, +35.05] | [+26.97, +36.47] | +26.428 | 0.00001 | 0.00004 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +71.72 | [+63.65, +79.79] | [+61.56, +81.88] | +24.676 | 0.00002 | 0.00004 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +30.16 | [+23.56, +36.76] | [+23.56, +36.76] | +12.685 | 0.00022 | 0.00022 | Yes | 5/0/0 |

#### `recall_span80` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +74.69 | [+73.82, +75.56] | [+73.25, +76.13] | +239.000 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +26.72 | [+23.70, +29.74] | [+22.02, +31.41] | +24.554 | 0.00002 | 0.00007 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +26.72 | [+23.70, +29.74] | [+22.41, +31.03] | +24.554 | 0.00002 | 0.00007 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +72.03 | [+63.79, +80.27] | [+61.65, +82.41] | +24.263 | 0.00002 | 0.00007 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +26.88 | [+23.34, +30.41] | [+23.34, +30.41] | +21.092 | 0.00003 | 0.00007 | Yes | 5/0/0 |

#### `recall_span99` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +74.69 | [+74.16, +75.22] | [+73.81, +75.57] | +390.285 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +71.09 | [+61.30, +80.89] | [+55.87, +86.32] | +20.148 | 0.00004 | 0.00014 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +30.31 | [+24.36, +36.27] | [+21.82, +38.81] | +14.130 | 0.00015 | 0.00044 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +27.81 | [+22.34, +33.28] | [+20.93, +34.70] | +14.116 | 0.00015 | 0.00044 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +25.78 | [+19.06, +32.50] | [+19.06, +32.50] | +10.651 | 0.00044 | 0.00044 | Yes | 5/0/0 |

#### `recall_span128` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - chance` | +74.53 | [+73.66, +75.40] | [+73.09, +75.97] | +238.500 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - chance` | +70.47 | [+59.99, +80.95] | [+54.18, +86.75] | +18.671 | 0.00005 | 0.00019 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - chance` | +29.06 | [+24.34, +33.78] | [+22.33, +35.80] | +17.087 | 0.00007 | 0.00021 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +25.94 | [+20.26, +31.61] | [+18.80, +33.08] | +12.694 | 0.00022 | 0.00044 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +32.19 | [+20.26, +44.12] | [+20.26, +44.12] | +7.492 | 0.00170 | 0.00170 | Yes | 5/0/0 |

#### In-window recall @16 (pp, higher better): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +46.25 | [+43.47, +49.03] | [+41.18, +51.32] | +46.227 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +46.88 | [+41.47, +52.28] | [+37.44, +56.31] | +24.097 | 0.00002 | 0.00011 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +46.88 | [+41.47, +52.28] | [+37.92, +55.83] | +24.097 | 0.00002 | 0.00011 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +33.28 | [+13.11, +53.45] | [+1.94, +64.62] | +4.581 | 0.01017 | 0.04069 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +33.28 | [+13.11, +53.45] | [+4.51, +62.05] | +4.581 | 0.01017 | 0.04069 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | +13.59 | [−3.49, +30.68] | [−7.92, +35.11] | +2.209 | 0.09176 | 0.18351 | No | 4/1/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |

#### Beyond-window recall @48 (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +50.62 | [+45.34, +55.91] | [+40.98, +60.27] | +26.588 | 0.00001 | 0.00008 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +47.19 | [+42.12, +52.26] | [+38.33, +56.04] | +25.849 | 0.00001 | 0.00008 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +48.28 | [+42.44, +54.12] | [+38.60, +57.96] | +22.968 | 0.00002 | 0.00011 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +46.25 | [+38.75, +53.75] | [+34.60, +57.90] | +17.132 | 0.00007 | 0.00027 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +47.34 | [+39.07, +55.62] | [+35.54, +59.15] | +15.882 | 0.00009 | 0.00028 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | −1.09 | [−3.89, +1.70] | [−4.61, +2.42] | -1.087 | 0.33831 | 0.67661 | No | 1/3/1 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −0.94 | [−3.54, +1.67] | [−3.54, +1.67] | -1.000 | 0.37390 | 0.67661 | No | 0/1/4 |

#### Beyond-window recall @80 (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +47.97 | [+45.53, +50.40] | [+43.52, +52.41] | +54.699 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +47.97 | [+45.35, +50.59] | [+43.39, +52.55] | +50.815 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +47.81 | [+44.64, +50.99] | [+42.55, +53.07] | +41.835 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +45.31 | [+38.35, +52.27] | [+34.49, +56.13] | +18.072 | 0.00006 | 0.00022 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +45.16 | [+38.08, +52.23] | [+35.06, +55.25] | +17.720 | 0.00006 | 0.00022 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −2.66 | [−10.03, +4.72] | [−11.94, +6.63] | -1.000 | 0.37390 | 0.74780 | No | 0/1/4 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | −0.16 | [−4.18, +3.87] | [−4.18, +3.87] | -0.108 | 0.91932 | 0.91932 | No | 2/2/1 |

#### Deep beyond-window recall @128 (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +45.47 | [+40.80, +50.14] | [+36.94, +54.00] | +27.019 | 0.00001 | 0.00008 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +48.59 | [+42.52, +54.67] | [+37.98, +59.21] | +22.214 | 0.00002 | 0.00015 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +41.41 | [+31.03, +51.79] | [+24.19, +58.62] | +11.075 | 0.00038 | 0.00189 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +42.34 | [+30.57, +54.11] | [+24.05, +60.63] | +9.989 | 0.00056 | 0.00226 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +44.53 | [+31.39, +57.67] | [+25.79, +63.28] | +9.409 | 0.00071 | 0.00226 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | +3.12 | [+0.06, +6.19] | [−0.74, +6.99] | +2.828 | 0.04742 | 0.09484 | No | 4/1/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −4.06 | [−13.80, +5.67] | [−13.80, +5.67] | -1.159 | 0.31104 | 0.31104 | No | 0/2/3 |

#### Mean beyond-window recall (@48, @80, @128) (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +47.86 | [+45.19, +50.53] | [+42.99, +52.74] | +49.767 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +47.24 | [+44.06, +50.42] | [+41.68, +52.80] | +41.227 | <0.00001 | 0.00001 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +46.98 | [+43.25, +50.71] | [+40.79, +53.17] | +34.939 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +44.69 | [+36.28, +53.10] | [+31.62, +57.76] | +14.755 | 0.00012 | 0.00049 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +45.31 | [+36.55, +54.07] | [+32.82, +57.81] | +14.361 | 0.00014 | 0.00049 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | +0.62 | [−0.80, +2.05] | [−1.16, +2.41] | +1.222 | 0.28894 | 0.57788 | No | 3/2/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −2.55 | [−9.11, +4.00] | [−9.11, +4.00] | -1.081 | 0.34066 | 0.57788 | No | 0/2/3 |

#### Mean off-lattice diagnostic recall (@51, @75, @99) (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +43.85 | [+40.04, +47.66] | [+36.90, +50.81] | +31.962 | <0.00001 | 0.00004 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | +46.77 | [+42.40, +51.14] | [+39.13, +54.41] | +29.703 | <0.00001 | 0.00005 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +45.26 | [+40.85, +49.67] | [+37.95, +52.57] | +28.519 | <0.00001 | 0.00005 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | +44.27 | [+36.96, +51.58] | [+32.92, +55.62] | +16.824 | 0.00007 | 0.00029 | Yes | 5/0/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +42.76 | [+34.97, +50.56] | [+31.64, +53.88] | +15.230 | 0.00011 | 0.00033 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | +1.51 | [−2.31, +5.33] | [−3.30, +6.32] | +1.097 | 0.33414 | 0.66828 | No | 3/1/1 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −2.50 | [−8.93, +3.93] | [−8.93, +3.93] | -1.080 | 0.34104 | 0.66828 | No | 1/2/2 |

#### Streaming prose BPB (lower better): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | −0.031 | [−0.042, −0.020] | [−0.051, −0.010] | -7.656 | 0.00156 | 0.01095 | Yes | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | +0.020 | [+0.009, +0.030] | [+0.001, +0.038] | +5.149 | 0.00675 | 0.04049 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | −0.073 | [−0.118, −0.028] | [−0.148, +0.001] | -4.512 | 0.01072 | 0.05360 | No | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | −0.078 | [−0.146, −0.011] | [−0.184, +0.027] | -3.211 | 0.03257 | 0.13029 | No | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | +0.042 | [−0.009, +0.093] | [−0.030, +0.115] | +2.308 | 0.08221 | 0.24664 | No | 4/1/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −0.048 | [−0.110, +0.015] | [−0.127, +0.031] | -2.112 | 0.10224 | 0.24664 | No | 1/4/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | −0.005 | [−0.081, +0.071] | [−0.081, +0.071] | -0.196 | 0.85444 | 0.85444 | No | 2/3/0 |

#### Training throughput (tok/s): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | −281.3 | [−377.9, −184.7] | [−457.7, −105.0] | -8.083 | 0.00127 | 0.00891 | Yes | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | −735.4 | [−1,012.7, −458.1] | [−1,219.9, −250.8] | -7.362 | 0.00181 | 0.01088 | Yes | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | −303.4 | [−448.7, −158.2] | [−544.3, −62.6] | -5.800 | 0.00439 | 0.02197 | Yes | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −206.5 | [−368.9, −44.1] | [−458.8, +45.9] | -3.530 | 0.02423 | 0.09691 | No | 1/4/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | −74.8 | [−160.7, +11.0] | [−197.3, +47.7] | -2.420 | 0.07279 | 0.21836 | No | 1/4/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | −97.0 | [−400.6, +206.6] | [−479.2, +285.3] | -0.887 | 0.42533 | 0.85065 | No | 3/2/0 |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | −22.1 | [−260.7, +216.5] | [−260.7, +216.5] | -0.258 | 0.80942 | 0.85065 | No | 3/2/0 |

#### Streaming eval throughput (tok/s): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa+stride_kv - tmt0_multiscalex3+swa` | −175.6 | [−178.4, −172.9] | [−180.6, −170.6] | -177.396 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa` | −237.0 | [−248.1, −225.9] | [−256.4, −217.6] | -59.246 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa` | −262.6 | [−294.6, −230.6] | [−315.6, −209.5] | -22.775 | 0.00002 | 0.00011 | Yes | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | −61.4 | [−72.4, −50.4] | [−78.5, −44.3] | -15.502 | 0.00010 | 0.00040 | Yes | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+stride_kv` | −86.9 | [−120.3, −53.6] | [−134.5, −39.3] | -7.236 | 0.00194 | 0.00581 | Yes | 0/5/0 |
| `tmt0_multiscalex3+swa+salience_kv - tmt0_multiscalex3+dilated_swa` | −113.7 | [−183.7, −43.6] | [−201.9, −25.4] | -4.504 | 0.01079 | 0.02158 | Yes | 0/5/0 |
| `tmt0x3+swa+salience_kv - tmt0_multiscalex3+swa+salience_kv` | −25.5 | [−63.5, +12.4] | [−63.5, +12.4] | -1.871 | 0.13471 | 0.13471 | No | 1/4/0 |

#### Per-seed

| Seed | Arm | @16 | @48 | @80 | @128 | @51 | @75 | @99 | BPB | train tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27401 | `tmt0_multiscalex3+swa` | 57.03% | 51.56% | 53.91% | 52.34% | 46.09% | 53.12% | 46.09% | 0.443 | 4,464 |
| 27401 | `tmt0_multiscalex3+dilated_swa` | 53.91% | 43.75% | 53.91% | 69.53% | 62.50% | 60.16% | 45.31% | 0.404 | 5,150 |
| 27401 | `tmt0_multiscalex3+swa+stride_kv` | 64.84% | 49.22% | 55.47% | 56.25% | 47.66% | 53.12% | 49.22% | 0.387 | 4,625 |
| 27401 | `tmt0_multiscalex3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.423 | 4,518 |
| 27401 | `tmt0x3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.433 | 4,258 |
| 27412 | `tmt0_multiscalex3+swa` | 49.22% | 58.59% | 49.22% | 53.91% | 45.31% | 57.03% | 50.78% | 0.504 | 4,584 |
| 27412 | `tmt0_multiscalex3+dilated_swa` | 55.47% | 53.12% | 48.44% | 55.47% | 46.09% | 57.81% | 46.09% | 0.447 | 5,202 |
| 27412 | `tmt0_multiscalex3+swa+stride_kv` | 71.88% | 58.59% | 49.22% | 53.12% | 48.44% | 57.81% | 53.91% | 0.482 | 4,615 |
| 27412 | `tmt0_multiscalex3+swa+salience_kv` | 100.00% | 99.22% | 98.44% | 98.44% | 100.00% | 97.66% | 99.22% | 0.460 | 4,586 |
| 27412 | `tmt0x3+swa+salience_kv` | 100.00% | 94.53% | 85.16% | 80.47% | 94.53% | 85.16% | 82.03% | 0.411 | 4,309 |
| 27423 | `tmt0_multiscalex3+swa` | 58.59% | 53.91% | 48.44% | 53.91% | 55.47% | 46.88% | 55.47% | 0.500 | 4,466 |
| 27423 | `tmt0_multiscalex3+dilated_swa` | 52.34% | 53.12% | 50.00% | 63.28% | 62.50% | 57.03% | 57.81% | 0.461 | 5,084 |
| 27423 | `tmt0_multiscalex3+swa+stride_kv` | 91.41% | 51.56% | 52.34% | 58.59% | 53.91% | 59.38% | 62.50% | 0.384 | 4,556 |
| 27423 | `tmt0_multiscalex3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.471 | 4,556 |
| 27423 | `tmt0x3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.450 | 4,256 |
| 27434 | `tmt0_multiscalex3+swa` | 50.00% | 50.00% | 54.69% | 42.97% | 60.16% | 58.59% | 54.69% | 0.498 | 4,667 |
| 27434 | `tmt0_multiscalex3+dilated_swa` | 50.78% | 46.88% | 53.91% | 44.53% | 57.03% | 60.94% | 54.69% | 0.440 | 5,358 |
| 27434 | `tmt0_multiscalex3+swa+stride_kv` | 49.22% | 46.88% | 50.00% | 48.44% | 58.59% | 58.59% | 56.25% | 0.400 | 4,610 |
| 27434 | `tmt0_multiscalex3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.467 | 4,547 |
| 27434 | `tmt0x3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 97.66% | 100.00% | 98.44% | 98.44% | 0.341 | 4,331 |
| 27445 | `tmt0_multiscalex3+swa` | 50.78% | 49.22% | 53.12% | 51.56% | 47.66% | 60.16% | 57.03% | 0.482 | 4,789 |
| 27445 | `tmt0_multiscalex3+dilated_swa` | 56.25% | 49.22% | 52.34% | 53.12% | 58.59% | 61.72% | 50.00% | 0.423 | 5,368 |
| 27445 | `tmt0_multiscalex3+swa+stride_kv` | 56.25% | 51.56% | 51.56% | 53.91% | 48.44% | 54.69% | 54.69% | 0.408 | 4,454 |
| 27445 | `tmt0_multiscalex3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 99.22% | 100.00% | 100.00% | 99.22% | 0.452 | 4,278 |
| 27445 | `tmt0x3+swa+salience_kv` | 100.00% | 100.00% | 100.00% | 99.22% | 100.00% | 100.00% | 100.00% | 0.399 | 4,299 |


## Reproducibility and Verification

- **Freeze commit:** `ced434c91fbab879217247b1345f16ee3443c9de` (full WSL1 compiled CPU pytest at freeze: `254 passed`, 0 failures, 0 skips; re-run after the report: `254 passed`).
- **Post-freeze code diff:** `git diff --binary ced434c91fbab879217247b1345f16ee3443c9de..HEAD -- src/ test/ scripts/` is **0 bytes**; this report is docs-only.
- **Hygiene:** 0 `.local` author emails across `origin/experiments..HEAD`; 0 tracked `runs/` files; pushed only to `origin feat/w29-i48-d52-content-addressed-kv-swa` (no PR, `upstream` untouched).
- **Run:** `PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/w29_kv_swa_run.py held_out runs/held_out_w29_i48_d52_kv_swa.json` (frozen defaults, 3 workers, `nice 10`).
- **Digest convention:** LF-normalized git-blob SHA-256, `git show ced434c91fbab879217247b1345f16ee3443c9de:<path> | sha256sum` (`scripts/w29_digests.sh`). `runs/` artifacts are gitignored and hashed as stored on disk.

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/salience_kv.py` | `76972bec813554b40bbdef390ebe30936ad5af9bcb4ea8e632af55a7c891771f` |
| `src/tmt/runtime/w29_kv_swa_benchmark.py` | `8d12a57e82ac7b01db58c4d83ef906e63c54c4adf3a91e7da251fb6300ef6934` |
| `test/model/test_salience_kv.py` | `1f9b6a7721305d9c2537c32e8b1d630e5ed9074f9009405d05c2061f7b72a60b` |
| `test/runtime/test_w29_kv_swa_benchmark.py` | `6a3f90527f9613a3c042ef0ea64a158c8efb952edf699ec64680202731a56f98` |
| `scripts/w29_kv_swa_run.py` | `129c4e29437c5fe6c821d7e2faa63318e08f7af8cab7e47638ded3d7f00aad20` |
| `scripts/w29_digests.sh` | `f18e79c042e90b03b2aa5e0cc71f06849f4b24341a4a8b485ea317e9604d0509` |
| `scripts/w29_report.py` | `c604df6e7e179fb5888c4c3fb821ab2b174546baffe175e4dd75fdd0253146b2` |
| `docs/w29-i48-d52-content-addressed-kv-swa-prereg.md` | `6a21e17aff52d920b0244012b248a0f372ae4ef9807ab7572ea64a0c60d023a3` |
| `runs/held_out_w29_i48_d52_kv_swa.json` | `a2d447af593cd3a42fe5ac5212424aa832ae40695c08811fb414b1ac07f84580` |
