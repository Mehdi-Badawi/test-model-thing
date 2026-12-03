# Wave 30 (`R-W30-GROK-D41-PARTIAL-VOCAB-SPLIT-TYING-V2`) Preregistration

**Base commit:** `bce56a1e` (Wave 29 held-out report; Wave 27/28/29 benchmark and prereg files left untouched)
**Branch:** `feat/w30-d41-partial-vocab-split-tying-v2`
**Dev seeds (calibration only):** `(11, 22, 33)`
**Held-out seeds (single locked run, not used for selection):** `(28301, 28312, 28323, 28334, 28345)`
**Atomic lock path:** `runs/held_out_w30_d41_partial_vocab_split_tying.lock`
**Held-out output artifact (gitignored):** `runs/held_out_w30_d41_partial_vocab_split_tying.json`
**Dev artifact (gitignored):** `runs/dev_w30_d41_partial_vocab_split_tying.json`

This file is the selection protocol. Parameter counts below are from `estimate_stack_params`, checked against `Model.count()` before any held-out seed is trained. Dev quality measurements are appended in section 4 before the freeze commit. Held-out seeds are not read, trained, or summarized until after that commit.

## 1. Research Objective

Wave 29 (`bce56a1e`) showed that `tied_grad_decoupled` (`alpha = 0.25`, no adapter) lifted `bpe1025:tmt0x3+swa` live recall by `+11.25 pp` (`55.31%` to `66.56%`, `5/5` seeds, `42.1%` of the gap versus untied `82.03%`) and was not significant under Holm `m = 24`. The higher-rank adapter (`r = 12`) did not help (`54.37%`). Full tying still asks every token, including the byte/control/syntax prefix, to share one input and output geometry.

Wave 30 tests an opt-in partial-vocabulary split. `tied_head_mode='partial_vocab'` keeps a dedicated untied output matrix on the prefix `[0, K)` and shares the embedding on the tail `[K, V)`. `K = 256` on `bpe1025` leaves `75.02%` of the vocabulary tied. `K = 64` on `byte` leaves `75.10%` tied. An optional `tied_head_alpha` applies the Wave 29 straight-through scale only on the tail. `tie_weights=False` and the plain / Wave 28 / Wave 29 modes are unchanged.

## 2. Formulations

Let `h` be the pre-head hidden state and `E` the token embedding (`encoder.embed.weight`, shape `(V, dim)`). `K` is `untied_vocab_prefix`. `alpha` is a Python float, not a parameter. The untied prefix is initialized as a detached copy of `E[:K]`, so step 0 matches plain tying, and it is stored once as `decoder.untied_prefix`.

1. **`untied`:** `tie_weights=False`. Separate linear head. Quality and memory reference.
2. **`tied_plain`:** `tie_weights=True`, `tied_head_mode='plain'`. Logits are `h E^T`. Wave 27 baseline.
3. **`tied_grad_decoupled`:** `tied_head_mode='grad_decoupled'`, `tied_head_alpha=0.25`, no residual adapter. Same arm as the frozen Wave 29 pick, including its output bias of shape `(V,)`. Forward value is `E`. LM-head backward into `E` is `alpha * E + (1 - alpha) * stop_gradient(E)`.
4. **`tied_partial_vocab`:** `tied_head_mode='partial_vocab'`, `untied_vocab_prefix=K`, no `tied_head_alpha` (tail backward scale is `1`). Logits are `concat(h W_prefix^T, h E[K:]^T)`. `E[:K]` receives embedding-lookup gradient only. `W_prefix` receives the prefix output gradient. The shared tail is not a second parameter.
5. **`tied_partial_vocab_grad_decoupled`:** the same split, plus `tied_head_alpha=0.25` on the tail only. Forward tail value is still `E[K:]`. Tail backward into `E[K:]` is scaled by `0.25`. `E[:K]` stays embedding-only. `W_prefix` still receives the prefix output gradient. No output bias and no residual adapter, so the parameter count matches arm 4.

`count()` / `estimate_stack_params` add `K * dim` for the untied prefix and `2 * dim * rank` when a residual adapter is configured. The frozen arms use rank `0`. The shared tail is not added again. `alpha` is not a parameter.

## 3. Parameter Budget (computed, not trained)

`K = 256` / `K = 64` are the requested prefixes. Both `bpe1025` partial arms clear the `30%` savings floor and the `75%` tied-vocabulary floor, so the prefix was not retuned. They do **not** clear the Wave 29 `35%` bar (`34.74%` and `32.58%`). The largest `K` that would still clear `35%` is below `256` on both `bpe1025` arches; shrinking `K` would drop the byte/control prefix the experiment is about, so it is not the frozen setting. The hard gate in `W30Hyperparams.min_bpe_param_savings_pct` is `0.30`.

| Regime | Arch (`dim`) | Mode | Params | Savings vs untied | Tied vocab |
| --- | --- | --- | ---: | ---: | ---: |
| `byte` (`V=257`) | `tmt0` (`48`) | `untied` | 34,721 | 0.00% | — |
| `byte` | `tmt0` (`48`) | `tied_plain` | 22,128 | 36.27% | 100% |
| `byte` | `tmt0` (`48`) | `tied_grad_decoupled` | 22,385 | 35.53% | 100% |
| `byte` | `tmt0` (`48`) | `partial`, `K=64` | 25,200 | 27.42% | 75.10% |
| `byte` | `tmt0x3+swa` (`40`) | `untied` | 34,329 | 0.00% | — |
| `byte` | `tmt0x3+swa` (`40`) | `tied_plain` | 23,792 | 30.69% | 100% |
| `byte` | `tmt0x3+swa` (`40`) | `tied_grad_decoupled` | 24,049 | 29.95% | 100% |
| `byte` | `tmt0x3+swa` (`40`) | `partial`, `K=64` | 26,352 | 23.24% | 75.10% |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `untied` | 109,217 | 0.00% | — |
| `bpe1025` | `tmt0` (`48`) | `tied_plain` | 58,992 | 45.99% | 100% |
| `bpe1025` | `tmt0` (`48`) | `tied_grad_decoupled` | 60,017 | 45.05% | 100% |
| `bpe1025` | `tmt0` (`48`) | `partial`, `K=256` | 71,280 | 34.74% | 75.02% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `untied` | 109,352 | 0.00% | — |
| `bpe1025` | `tmt0x3+swa` (`45`) | `tied_plain` | 62,202 | 43.12% | 100% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `tied_grad_decoupled` | 63,227 | 42.18% | 100% |
| `bpe1025` | `tmt0x3+swa` (`45`) | `partial`, `K=256` | 73,722 | 32.58% | 75.02% |

`tied_partial_vocab_grad_decoupled` has the same counts as `tied_partial_vocab`. Smallest `bpe1025` partial-arm savings: `32.58%` (`tmt0x3+swa`).

## 4. Dev Protocol

Seeds `(11, 22, 33)` only. `opt_step = 320`. Same data pipeline as Wave 27 (`W27Hyperparams` schedule, batch, and probes). The dev run is the frozen five-arm matrix, not a search over `K` or `alpha`:

- `untied`
- `tied_plain`
- `tied_grad_decoupled` (`alpha = 0.25`)
- `tied_partial_vocab` (`K = 256` on `bpe1025`, `K = 64` on `byte`)
- `tied_partial_vocab_grad_decoupled` (same `K`, `alpha = 0.25` on the tail)

`W30Hyperparams` defaults written into the freeze commit are exactly those constants. Held-out mode refuses any other hyperparameter object and refuses any arm filter.

### 4.1 Dev measurements

Wall `3457.0 s`, `--workers 1`, `nice -n 10`. `60` runs, `0` exact-choice mismatches. No held-out seed was trained. Baselines match the Wave 29 dev table (`bpe1025:tmt0x3+swa` live `97.14%` untied vs `50.52%` tied_plain; `tied_grad_decoupled` live `68.23%`, recovery `37.99%`).

`bpe1025:tmt0x3+swa` live recall by seed (`plain / grad / partial / partial+grad / untied`): `11` `57.8 / 89.1 / 100.0 / 100.0 / 91.4`, `22` `46.1 / 64.8 / 71.9 / 100.0 / 100.0`, `33` `47.7 / 50.8 / 43.8 / 59.4 / 100.0`.

| Arm | Params | Save % | Prose BPB | Live recall (`1h / 2h`) | B8 / B32 tok/s | Param+opt MB |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `byte:tmt0:untied` | 34,721 | 0.00% | 2.412 ± 0.515 | 46.35% (47.4% / 45.3%) | 3,889 / 6,554 | 0.397 |
| `byte:tmt0:tied_plain` | 22,128 | 36.27% | 2.879 ± 0.550 | 40.62% (40.6% / 40.6%) | 3,994 / 6,148 | 0.253 |
| `byte:tmt0:tied_grad_decoupled` | 22,385 | 35.53% | 2.998 ± 0.254 | 43.49% (46.9% / 40.1%) | 4,070 / 6,346 | 0.256 |
| `byte:tmt0:tied_partial_vocab` | 25,200 | 27.42% | 2.926 ± 0.652 | 47.14% (46.9% / 47.4%) | 3,967 / 6,215 | 0.288 |
| `byte:tmt0:tied_partial_vocab_grad_decoupled` | 25,200 | 27.42% | 2.801 ± 0.663 | 43.75% (46.4% / 41.1%) | 4,730 / 6,551 | 0.288 |
| `byte:tmt0x3+swa:untied` | 34,329 | 0.00% | 2.507 ± 0.318 | 99.74% (100.0% / 99.5%) | 4,464 / 6,403 | 0.393 |
| `byte:tmt0x3+swa:tied_plain` | 23,792 | 30.69% | 2.941 ± 0.333 | 99.48% (100.0% / 99.0%) | 3,378 / 5,718 | 0.272 |
| `byte:tmt0x3+swa:tied_grad_decoupled` | 24,049 | 29.95% | 2.711 ± 0.254 | 99.74% (100.0% / 99.5%) | 3,664 / 5,537 | 0.275 |
| `byte:tmt0x3+swa:tied_partial_vocab` | 26,352 | 23.24% | 2.736 ± 0.335 | 98.70% (100.0% / 97.4%) | 4,224 / 6,128 | 0.302 |
| `byte:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 26,352 | 23.24% | 2.698 ± 0.143 | 98.70% (99.5% / 97.9%) | 4,382 / 6,151 | 0.302 |
| `bpe1025:tmt0:untied` | 109,217 | 0.00% | 1.027 ± 0.051 | 48.96% (49.5% / 48.4%) | 1,894 / 2,182 | 1.250 |
| `bpe1025:tmt0:tied_plain` | 58,992 | 45.99% | 0.987 ± 0.058 | 38.80% (40.6% / 37.0%) | 2,562 / 3,178 | 0.675 |
| `bpe1025:tmt0:tied_grad_decoupled` | 60,017 | 45.05% | 1.050 ± 0.026 | 46.09% (50.5% / 41.7%) | 2,368 / 3,122 | 0.687 |
| `bpe1025:tmt0:tied_partial_vocab` | 71,280 | 34.74% | 0.992 ± 0.044 | 46.88% (49.5% / 44.3%) | 2,466 / 3,232 | 0.816 |
| `bpe1025:tmt0:tied_partial_vocab_grad_decoupled` | 71,280 | 34.74% | 1.048 ± 0.036 | 47.40% (50.0% / 44.8%) | 2,133 / 2,891 | 0.816 |
| `bpe1025:tmt0x3+swa:untied` | 109,352 | 0.00% | 1.083 ± 0.029 | 97.14% (100.0% / 94.3%) | 2,144 / 2,846 | 1.251 |
| `bpe1025:tmt0x3+swa:tied_plain` | 62,202 | 43.12% | 1.081 ± 0.073 | 50.52% (53.6% / 47.4%) | 2,212 / 2,936 | 0.712 |
| `bpe1025:tmt0x3+swa:tied_grad_decoupled` | 63,227 | 42.18% | 1.061 ± 0.053 | 68.23% (77.6% / 58.9%) | 2,247 / 2,920 | 0.724 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab` | 73,722 | 32.58% | 1.040 ± 0.040 | 71.88% (76.6% / 67.2%) | 2,331 / 2,945 | 0.844 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 73,722 | 32.58% | 1.027 ± 0.034 | 86.46% (89.1% / 83.9%) | 2,455 / 2,958 | 0.844 |

Dev paired tests use `df = 2` and are not the held-out gate. On `bpe1025:tmt0x3+swa` live recall, `tied_partial_vocab − tied_plain` is `+21.35 pp`, 95% Paired CI `[−36.68, +79.39]`, `t_2 = +1.583`, `p_raw = 0.254`, `p_holm = 1` (`2/1/0`). Recovery is `45.81%`, under the `50%` bar, and seed `33` is below plain (`43.8%` vs `47.7%`). `tied_partial_vocab_grad_decoupled − tied_plain` is `+35.94 pp` on `3/3` seeds, 95% Paired CI `[−18.16, +90.03]`, `t_2 = +2.858`, `p_raw = 0.104`, `p_holm = 1`. Recovery is `77.09%`. The interval still covers zero. Versus `tied_grad_decoupled` the same arm is `+18.23 pp`, 95% Paired CI `[−18.30, +54.76]`, `t_2 = +2.147`, `p_holm = 1`, also `3/3` seeds.

Byte prose BPB versus `tied_plain`: `tied_partial_vocab` is `+0.047` on `byte:tmt0` and `−0.205` on `byte:tmt0x3+swa`, so it misses the byte non-regression clause. `tied_partial_vocab_grad_decoupled` is `−0.079` and `−0.243`, so it meets that clause on these three seeds. Neither contrast is Holm-significant (`p_holm = 1`). Param+opt MB stays under untied (`0.816` / `0.844` vs `1.250` / `1.251`). Train peak on `bpe1025:tmt0x3+swa` rises (`15.93 MB` vs plain `12.83 MB`) because the prefix output matrix is a separate GEMM.

### 4.2 Frozen hyperparameters (`W30Hyperparams`)

Dev did not move these. The prefix was not retuned, and `alpha` was not re-swept.

- `grad_alpha = 0.25`
- `bpe_untied_prefix = 256`
- `byte_untied_prefix = 64`
- `min_bpe_param_savings_pct = 0.30`
- `min_tied_vocab_fraction = 0.75`
- Inherited schedule: `updates = 320` (`opt_step = 320`), Wave 27 batch, LR, and B8/B32 throughput measurement.

Honest dev limit, recorded before held-out: the combined arm's point estimate clears the `50%` recovery bar and the byte-BPB clause, and the prefix-only arm does neither. With `n = 3` the combined arm's 95% Paired CI still covers zero. Held-out uses the section 5 criterion unchanged.

## 5. Held-Out Plan

One uninterrupted command, after the freeze commit, under `nice -n 10`:

`python -m tmt.runtime.w30_partial_vocab_split_tying_benchmark --mode held_out --workers 1 --lock runs/held_out_w30_d41_partial_vocab_split_tying.lock --output runs/held_out_w30_d41_partial_vocab_split_tying.json`

- Arms (`5`): the frozen matrix in section 4.
- Panels (`4`): `byte:tmt0`, `byte:tmt0x3+swa`, `bpe1025:tmt0`, `bpe1025:tmt0x3+swa`.
- Seeds (`5`): `(28301, 28312, 28323, 28334, 28345)`. `5 × 4 × 5 = 100` runs. `opt_step = 320`.
- `--workers 1` on WSL1 distro `Ubuntu`. Lock is `O_CREAT | O_EXCL`. The output path must not already exist.
- Statistics: two-sided paired Student-t, `df = 4`. Intervals quoted in the report are the unadjusted **95% Paired CI** (`ci95_low`, `ci95_high`). They are not Holm-adjusted confidence intervals. Holm-Bonferroni is applied inside each metric family and is reported as `p_holm`. Family size `m = 40` = `4` panels × `10` pairwise contrasts (every pair among the five arms, candidate minus baseline as listed in the benchmark). Families: `prose_bpb`, `live_recall_choice`, `assoc_choice`, `multihop_choice`, `train_tokens_per_sec`, `tput_b1_tok_s`, `tput_b8_tok_s`, `tput_b32_tok_s`, `train_peak_mlx_mb`, `peak_mlx_mb_b32`.

### Primary criterion (scored separately for `tied_partial_vocab` and `tied_partial_vocab_grad_decoupled`; the wave succeeds if either arm meets every bullet)

On `bpe1025:tmt0x3+swa`:

- Recovery `(live_candidate − live_tied_plain) / (live_untied − live_tied_plain) >= 0.50`.
- That same live-recall contrast versus `tied_plain` has mean difference `> 0` and `p_holm < 0.05` inside the `m = 40` live-recall family.

And:

- Mean `byte` prose BPB is `<=` `tied_plain` on both `byte:tmt0` and `byte:tmt0x3+swa`.
- `bpe1025` total-parameter savings `>= 30%` on both arches, and `param_opt_mb` is lower than `untied` on those arms.

Also reported, not gated: the same live-recall contrast versus `tied_grad_decoupled`, B8/B32 tok/s, peak memory, and any null or tradeoff the numbers show.

## 6. Held-Out Seed Freshness

`(28301, 28312, 28323, 28334, 28345)` is disjoint from the dev seeds and from the Wave 27 `(26601…)` and Wave 29 `(27601…)` held-out cohorts. Dev work must not cite these seeds as training results.
