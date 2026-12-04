# Wave 56 · D#41 × I#48 × D#52

The combined intervention **missed the preregistered joint criterion**. Its mean beyond-window recall was **34.62%** with **7/8** collapses below 40%. The Wave 56 ResHead baseline reached 31.57% and pure GDN reached 24.79%. The paired 90% prose interval upper endpoint against the ResHead baseline was +0.071440 BPB. The supervised in-place writer reached 100.00%, a gap of +65.38 percentage points.

The curriculum-only and combined arms reached 928/928 and 927/928 respectively on seed 9994045. Their other seven seeds all collapsed. The combined arm gained 3.06 percentage points over the ResHead baseline and 9.83 over pure GDN in paired means, with Holm-adjusted p = 1.0 for both contrasts. Normalized keys with orthogonal initialization alone collapsed on all eight seeds. The supervised writer recovered all 7,417 beyond-window queries and predicted the stale value on zero of 4,096 revised probes.

## Held-out results

| Arm | 16–24 | 25–64 | 65–104 | 105–156 | Beyond-window mean ± SD | Collapses | Latest-4 | Stale-4 | Latest-2 | Prose BPB mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 25.18% | 25.03% | 24.35% | 24.93% | 24.79% ± 0.70 pp | 8/8 | 24.66% | 25.71% | 49.66% | 3.5269 ± 0.0792 |
| `reshead_s16_baseline` | 30.56% | 32.45% | 31.44% | 30.50% | 31.57% ± 18.53 pp | 7/8 | 30.79% | 24.15% | 53.15% | 3.3841 ± 0.0731 |
| `reshead_s16_normkey_ortho` | 21.01% | 25.43% | 24.46% | 25.32% | 25.09% ± 0.87 pp | 8/8 | 24.56% | 25.49% | 49.54% | 3.4034 ± 0.0687 |
| `reshead_s16_lag_curriculum` | 34.15% | 34.92% | 33.58% | 33.86% | 34.21% ± 26.59 pp | 7/8 | 34.18% | 23.02% | 55.71% | 3.3841 ± 0.0405 |
| `reshead_s16_normkey_curriculum` | 34.97% | 34.48% | 34.78% | 34.60% | 34.62% ± 26.41 pp | 7/8 | 34.45% | 22.39% | 56.05% | 3.3912 ± 0.0610 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% ± 0.00 pp | 0/8 | 100.00% | 0.00% | 100.00% | 3.3577 ± 0.0400 |

Training-only add-0.5 baselines were 4.864044 BPB for the byte unigram and 4.089213 BPB for the contextual byte bigram.

| Primary condition | Outcome |
| --- | --- |
| Mean beyond-window recall ≥65% | Miss |
| At most 2/8 seeds below 40% | Miss |
| Mean paired recall gain over the ResHead baseline | Pass |
| Mean paired recall gain over pure GDN | Pass |
| Paired 90% BPB upper endpoint below +0.05 | Miss |

The normalization intervention changes projected and stored key normalization, learned read scale, and the initial slot basis together. The curriculum changes the distribution and realization of the training layouts while leaving evaluation fixed. Compared with the combined arm, the oracle uses exact lexical writes, auxiliary labels and a different read rule, and trains on the full range from the start. The gap bundles all of those changes. The pure GDN comparison also changes depth and output-head tying. Wave 54 used minimum lag 2 and different seed streams. Its published rates describe that earlier protocol.

## Per-seed beyond-window counts

| Seed | Pure GDN | Baseline | Normkey + ortho | Lag curriculum | Combined | Oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9994001 | 239/942 (25.37%) | 234/942 (24.84%) | 221/942 (23.46%) | 239/942 (25.37%) | 237/942 (25.16%) | 942/942 (100.00%) |
| 9994012 | 233/943 (24.71%) | 241/943 (25.56%) | 247/943 (26.19%) | 226/943 (23.97%) | 233/943 (24.71%) | 943/943 (100.00%) |
| 9994023 | 227/906 (25.06%) | 233/906 (25.72%) | 227/906 (25.06%) | 227/906 (25.06%) | 224/906 (24.72%) | 906/906 (100.00%) |
| 9994034 | 234/934 (25.05%) | 234/934 (25.05%) | 235/934 (25.16%) | 239/934 (25.59%) | 235/934 (25.16%) | 934/934 (100.00%) |
| 9994045 | 223/928 (24.03%) | 231/928 (24.89%) | 240/928 (25.86%) | 928/928 (100.00%) | 927/928 (99.89%) | 928/928 (100.00%) |
| 9994056 | 237/931 (25.46%) | 229/931 (24.60%) | 227/931 (24.38%) | 229/931 (24.60%) | 222/931 (23.85%) | 931/931 (100.00%) |
| 9994067 | 216/921 (23.45%) | 713/921 (77.42%) | 230/921 (24.97%) | 232/921 (25.19%) | 232/921 (25.19%) | 921/921 (100.00%) |
| 9994078 | 230/912 (25.22%) | 223/912 (24.45%) | 234/912 (25.66%) | 218/912 (23.90%) | 258/912 (28.29%) | 912/912 (100.00%) |

| Seed | Pure GDN | Baseline | Normkey + ortho | Lag curriculum | Combined | Oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9994001 | 128/134 · 3.5257 | 124/132 · 3.3806 | 120/128 · 3.4110 | 125/136 · 3.4384 | 126/146 · 3.3628 | 512/0 · 3.3832 |
| 9994012 | 125/132 · 3.4815 | 129/132 · 3.2541 | 131/132 · 3.3428 | 123/131 · 3.3187 | 129/119 · 3.4362 | 512/0 · 3.3652 |
| 9994023 | 128/133 · 3.5335 | 125/130 · 3.4147 | 123/132 · 3.3266 | 125/130 · 3.3724 | 123/128 · 3.2696 | 512/0 · 3.3624 |
| 9994034 | 126/136 · 3.6906 | 127/144 · 3.3945 | 128/143 · 3.3801 | 133/144 · 3.3844 | 128/143 · 3.4076 | 512/0 · 3.3530 |
| 9994045 | 119/131 · 3.4171 | 126/125 · 3.3519 | 130/132 · 3.3985 | 512/0 · 3.4058 | 512/0 · 3.3560 | 512/0 · 3.2681 |
| 9994056 | 134/123 · 3.5448 | 122/117 · 3.3986 | 127/117 · 3.4876 | 125/132 · 3.3587 | 121/126 · 3.4564 | 512/0 · 3.3844 |
| 9994067 | 121/130 · 3.5435 | 383/68 · 3.5169 | 123/118 · 3.3594 | 128/140 · 3.3609 | 128/140 · 3.4425 | 512/0 · 3.3477 |
| 9994078 | 129/134 · 3.4783 | 125/141 · 3.3614 | 124/142 · 3.5210 | 129/130 · 3.4338 | 144/115 · 3.3984 | 512/0 · 3.3979 |

Cells above give Latest-4 hits / Stale-4 hits out of 512 each, followed by prose BPB.

## Paired tests

Each row uses eight seeds (df = 7) with paired two-sided Student t. Confidence intervals below are unadjusted 95% intervals. Holm p-values are adjusted over the full 72-test recall family or the separate nine-test prose family.

### Prose effects (BPB)

| Left − right | Metric | Mean difference | 95% CI | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline − Pure GDN | prose_bpb | -0.142810 | [-0.214498, -0.071123] | 0.0021812157216 | 0.019630941494 |
| Normkey + ortho − Baseline | prose_bpb | +0.019301 | [-0.066755, +0.105358] | 0.61226495682 | 1 |
| Lag curriculum − Baseline | prose_bpb | +0.000046 | [-0.065836, +0.065928] | 0.99872670805 | 1 |
| Combined − Baseline | prose_bpb | +0.007117 | [-0.073166, +0.087399] | 0.83993989255 | 1 |
| Combined − Pure GDN | prose_bpb | -0.135694 | [-0.212529, -0.058858] | 0.0041579700136 | 0.033263760109 |
| Combined − Normkey + ortho | prose_bpb | -0.012185 | [-0.074245, +0.049876] | 0.65655300774 | 1 |
| Combined − Lag curriculum | prose_bpb | +0.007071 | [-0.063681, +0.077822] | 0.81995838031 | 1 |
| Oracle − Combined | prose_bpb | -0.033461 | [-0.088185, +0.021262] | 0.1914563321 | 1 |
| Oracle − Baseline | prose_bpb | -0.026344 | [-0.095906, +0.043217] | 0.40024642502 | 1 |

### Recall effects (percentage points)

| Left − right | Metric | Mean difference | 95% CI | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline − Pure GDN | in_window | +5.377033 | [-9.235569, +19.989635] | 0.41307737741 | 1 |
| Normkey + ortho − Baseline | in_window | -9.546846 | [-25.865416, +6.771723] | 0.20905949152 | 1 |
| Lag curriculum − Baseline | in_window | +3.596388 | [-26.947268, +34.140043] | 0.78873156255 | 1 |
| Combined − Baseline | in_window | +4.416291 | [-26.001822, +34.834404] | 0.74144463349 | 1 |
| Combined − Pure GDN | in_window | +9.793324 | [-14.311707, +33.898355] | 0.36870767354 | 1 |
| Combined − Normkey + ortho | in_window | +13.963137 | [-8.446077, +36.372352] | 0.18413446683 | 1 |
| Combined − Lag curriculum | in_window | +0.819904 | [-1.096594, +2.736402] | 0.34540331254 | 1 |
| Oracle − Combined | in_window | +65.026157 | [+42.980498, +87.071817] | 0.00021636662068 | 0.013459872144 |
| Oracle − Baseline | in_window | +69.442449 | [+52.203942, +86.680955] | 2.9449275795e-05 | 0.0019142029267 |
| Baseline − Pure GDN | mid | +7.415728 | [-9.227232, +24.058689] | 0.32705951096 | 1 |
| Normkey + ortho − Baseline | mid | -7.019171 | [-23.225088, +9.186747] | 0.33983674267 | 1 |
| Lag curriculum − Baseline | mid | +2.471808 | [-26.093528, +31.037143] | 0.84369519492 | 1 |
| Combined − Baseline | mid | +2.027532 | [-26.588081, +30.643145] | 0.87168026322 | 1 |
| Combined − Pure GDN | mid | +9.443260 | [-12.716900, +31.603420] | 0.3471754787 | 1 |
| Combined − Normkey + ortho | mid | +9.046702 | [-12.610078, +30.703482] | 0.3561676272 | 1 |
| Combined − Lag curriculum | mid | -0.444276 | [-1.677700, +0.789149] | 0.42254242723 | 1 |
| Oracle − Combined | mid | +65.522371 | [+43.365203, +87.679539] | 0.00021295472908 | 0.013459872144 |
| Oracle − Baseline | mid | +67.549902 | [+51.767355, +83.332450] | 1.9766408311e-05 | 0.0013243493568 |
| Baseline − Pure GDN | far | +7.089663 | [-9.411873, +23.591199] | 0.34348427842 | 1 |
| Normkey + ortho − Baseline | far | -6.981389 | [-23.265850, +9.303071] | 0.34445347759 | 1 |
| Lag curriculum − Baseline | far | +2.144471 | [-27.365236, +31.654179] | 0.86842769315 | 1 |
| Combined − Baseline | far | +3.345967 | [-26.108520, +32.800454] | 0.79596937708 | 1 |
| Combined − Pure GDN | far | +10.435630 | [-12.419135, +33.290395] | 0.31606571837 | 1 |
| Combined − Normkey + ortho | far | +10.327356 | [-11.450717, +32.105429] | 0.29913737957 | 1 |
| Combined − Lag curriculum | far | +1.201495 | [-1.524083, +3.927074] | 0.33189275307 | 1 |
| Oracle − Combined | far | +65.216527 | [+43.024764, +87.408291] | 0.00022137320303 | 0.013459872144 |
| Oracle − Baseline | far | +68.562494 | [+52.002371, +85.122617] | 2.4601864773e-05 | 0.001623723075 |
| Baseline − Pure GDN | deep | +5.572637 | [-9.127249, +20.272523] | 0.39980800998 | 1 |
| Normkey + ortho − Baseline | deep | -5.178349 | [-19.207494, +8.850796] | 0.41170102015 | 1 |
| Lag curriculum − Baseline | deep | +3.354069 | [-25.366521, +32.074658] | 0.79041010215 | 1 |
| Combined − Baseline | deep | +4.094893 | [-24.473890, +32.663676] | 0.74460092623 | 1 |
| Combined − Pure GDN | deep | +9.667530 | [-12.716588, +32.051648] | 0.34112135623 | 1 |
| Combined − Normkey + ortho | deep | +9.273241 | [-12.948190, +31.494673] | 0.3566216061 | 1 |
| Combined − Lag curriculum | deep | +0.740824 | [-0.163335, +1.644983] | 0.093885735929 | 1 |
| Oracle − Combined | deep | +65.404047 | [+43.331276, +87.476819] | 0.00021031050225 | 0.013459872144 |
| Oracle − Baseline | deep | +69.498940 | [+55.260940, +83.736939] | 8.2510480023e-06 | 0.00057757336016 |
| Baseline − Pure GDN | beyond_window | +6.772268 | [-9.179924, +22.724459] | 0.34887495924 | 1 |
| Normkey + ortho − Baseline | beyond_window | -6.472602 | [-22.018070, +9.072867] | 0.35764456762 | 1 |
| Lag curriculum − Baseline | beyond_window | +2.643359 | [-26.173220, +31.459937] | 0.83446625595 | 1 |
| Combined − Baseline | beyond_window | +3.055475 | [-25.723503, +31.834454] | 0.80898318135 | 1 |
| Combined − Pure GDN | beyond_window | +9.827743 | [-12.510456, +32.165941] | 0.33278293824 | 1 |
| Combined − Normkey + ortho | beyond_window | +9.528077 | [-12.287909, +31.344063] | 0.33607907093 | 1 |
| Combined − Lag curriculum | beyond_window | +0.412117 | [-0.977650, +1.801884] | 0.50581451183 | 1 |
| Oracle − Combined | beyond_window | +65.378834 | [+43.303368, +87.454300] | 0.00021097569039 | 0.013459872144 |
| Oracle − Baseline | beyond_window | +68.434309 | [+52.941694, +83.926925] | 1.6044252425e-05 | 0.0010910091649 |
| Baseline − Pure GDN | overwrite_latest | +6.127930 | [-9.117295, +21.373154] | 0.37352390549 | 1 |
| Normkey + ortho − Baseline | overwrite_latest | -6.225586 | [-21.284667, +8.833495] | 0.36085830573 | 1 |
| Lag curriculum − Baseline | overwrite_latest | +3.393555 | [-25.002798, +31.789908] | 0.78566566368 | 1 |
| Combined − Baseline | overwrite_latest | +3.662109 | [-24.725901, +32.050120] | 0.7692049511 | 1 |
| Combined − Pure GDN | overwrite_latest | +9.790039 | [-12.872520, +32.452598] | 0.34101754723 | 1 |
| Combined − Normkey + ortho | overwrite_latest | +9.887695 | [-12.012539, +31.787929] | 0.32113028044 | 1 |
| Combined − Lag curriculum | overwrite_latest | +0.268555 | [-0.785824, +1.322933] | 0.56597825079 | 1 |
| Oracle − Combined | overwrite_latest | +65.551758 | [+43.379465, +87.724051] | 0.00021326482205 | 0.013459872144 |
| Oracle − Baseline | overwrite_latest | +69.213867 | [+54.340442, +84.087293] | 1.1349742177e-05 | 0.00078313221022 |
| Baseline − Pure GDN | overwrite_stale | -1.562500 | [-5.229286, +2.104286] | 0.34719060874 | 1 |
| Normkey + ortho − Baseline | overwrite_stale | +1.342773 | [-1.547275, +4.232822] | 0.3082655533 | 1 |
| Lag curriculum − Baseline | overwrite_stale | -1.123047 | [-10.046834, +7.800741] | 0.77465776023 | 1 |
| Combined − Baseline | overwrite_stale | -1.757812 | [-10.762437, +7.246812] | 0.65836747998 | 1 |
| Combined − Pure GDN | overwrite_stale | -3.320312 | [-11.054790, +4.414165] | 0.34385130805 | 1 |
| Combined − Normkey + ortho | overwrite_stale | -3.100586 | [-11.197129, +4.995957] | 0.39527913023 | 1 |
| Combined − Lag curriculum | overwrite_stale | -0.634766 | [-1.907823, +0.638292] | 0.27690080302 | 1 |
| Oracle − Combined | overwrite_stale | -22.387695 | [-30.169763, -14.605627] | 0.00025260343595 | 0.014398395849 |
| Oracle − Baseline | overwrite_stale | -24.145508 | [-28.067210, -20.223806] | 1.7218386786e-06 | 0.00012397238486 |
| Baseline − Pure GDN | overwrite_pair | +3.491211 | [-6.415874, +13.398296] | 0.43219497568 | 1 |
| Normkey + ortho − Baseline | overwrite_pair | -3.613281 | [-13.315862, +6.089299] | 0.40775168606 | 1 |
| Lag curriculum − Baseline | overwrite_pair | +2.563477 | [-16.525737, +21.652690] | 0.76009343055 | 1 |
| Combined − Baseline | overwrite_pair | +2.905273 | [-16.335381, +22.145928] | 0.73157559008 | 1 |
| Combined − Pure GDN | overwrite_pair | +6.396484 | [-9.106351, +21.899319] | 0.36174285362 | 1 |
| Combined − Normkey + ortho | overwrite_pair | +6.518555 | [-8.144676, +21.181785] | 0.32809799755 | 1 |
| Combined − Lag curriculum | overwrite_pair | +0.341797 | [-1.387905, +2.071499] | 0.65450969986 | 1 |
| Oracle − Combined | overwrite_pair | +43.945312 | [+28.994478, +58.896147] | 0.00022111604752 | 0.013459872144 |
| Oracle − Baseline | overwrite_pair | +46.850586 | [+37.281835, +56.419337] | 8.0836504026e-06 | 0.00057393917859 |

## Corpus and execution

- Direct-child freeze `903a70c054ea6036a6d589578cf373a5be65beb6` over Showcase `a727d0f7bd3fee62075cf13c8da885d647fe8e66`.
- One locked 48-cell run, two workers under nice 10. Projection 1771.752002 s, actual 1524.622803 s, cap 2,400 s.
- Training corpus SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`.
- Scoring corpus SHA-256 `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`.
- BPE merge SHA-256 `cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac`.
- Controls LF SHA-256 `8c04a68b143a1270a2be22a3a225a3c3a3f7f00fdf552e723d37337dfeaf770b`.
- Dev LF SHA-256 `d0aee3da04fd5f2bba70979e31c26d74ad421a30e5d3f44749840705069a02d4`.
- Key-blind LF SHA-256 `84737e6942ed8ba6a3e0c9ecd44f776ff8112c3463edcf8e2d466cef806d6a3c`.
- journal_sha256 `f14999a2ce7167db7257481ca5c6d45f4886adb366f0ae51b2401b4cb83e8c88`
- payload_sha256 `084ea17e04c95a2c94e466f6c52d59c147d725cbedd489e7631131bfb78477a2`

The two held-out prose documents contributed 11 paragraphs after one overlap exclusion. The score covers 3,374 bytes, 1,463 scored tokens and 1,474 total sequence tokens. The BPE refit used the eight pinned training documents and reproduced all 768 merges.

| Arm | Total parameters | Backbone | Attention state bytes | Recurrent state bytes | Streaming token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 31,087 | 1,334 | 0 | 448 | 612.03 |
| `reshead_s16_baseline` | 17,268 | 1,739 | 2,168 | 156 | 416.03 |
| `reshead_s16_normkey_ortho` | 17,525 | 1,996 | 2,168 | 156 | 395.85 |
| `reshead_s16_lag_curriculum` | 17,268 | 1,739 | 2,168 | 156 | 435.64 |
| `reshead_s16_normkey_curriculum` | 17,525 | 1,996 | 2,168 | 156 | 409.07 |
| `sup_inplace_s16_reshead` | 17,268 | 1,739 | 2,176 | 156 | 447.32 |

## Verification

The Wave 56 regression suite passed all 238 checks. The unprivileged user passed the permission suite under global umasks 0077 and 0022, including raw 0177 and 0277 fixture cases.
The inherited optimizer trace-count test also fails on a clean checkout of the pinned Showcase base on this WSL1 CPU runtime (20 calls, maximum expected 2). The experiment branch preserves the existing source and test.

```text
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed, 3488 passed, 1 skipped, 1 warning in 1104.90s (0:18:24)
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed in 0.37s
```

## Reproduction commands

```bash
cd /root/tmt-w56
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/root/tmt-w56/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w56_bpe_reshead_zero_pos_cue_symmetry.py \
  --mode held-out --workers 2 --freeze 903a70c054ea6036a6d589578cf373a5be65beb6 \
  --controls /var/tmp/tmt-w56-dev/controls.json --dev-artifact /var/tmp/tmt-w56-dev/dev.json \
  --out /var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry/held_out.json --lock /var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry/held_out_w56.lock
/root/tmt-venv-cpu/bin/python scripts/run_w56_bpe_reshead_zero_pos_cue_symmetry.py --mode audit
```

The held-out command records the one execution. The audit command reads the retained artifacts after that execution.

## Verbatim runner and audit output

```text
held_out 9994001/pure_gdn_untied 47.79s
held_out 9994001/reshead_s16_baseline 75.27s
held_out 9994001/reshead_s16_normkey_ortho 78.83s
held_out 9994001/reshead_s16_lag_curriculum 77.82s
held_out 9994001/reshead_s16_normkey_curriculum 70.12s
held_out 9994001/sup_inplace_s16_reshead 55.03s
held_out 9994012/pure_gdn_untied 45.70s
held_out 9994012/reshead_s16_baseline 72.66s
held_out 9994012/reshead_s16_normkey_ortho 70.22s
held_out 9994012/reshead_s16_lag_curriculum 72.11s
held_out 9994012/reshead_s16_normkey_curriculum 69.42s
held_out 9994012/sup_inplace_s16_reshead 53.82s
held_out 9994023/pure_gdn_untied 47.01s
held_out 9994023/reshead_s16_baseline 67.66s
held_out 9994023/reshead_s16_normkey_ortho 71.64s
held_out 9994023/reshead_s16_lag_curriculum 73.10s
held_out 9994023/reshead_s16_normkey_curriculum 72.21s
held_out 9994023/sup_inplace_s16_reshead 53.76s
held_out 9994034/pure_gdn_untied 47.03s
held_out 9994034/reshead_s16_baseline 66.36s
held_out 9994034/reshead_s16_normkey_ortho 67.55s
held_out 9994034/reshead_s16_lag_curriculum 65.65s
held_out 9994034/reshead_s16_normkey_curriculum 68.02s
held_out 9994034/sup_inplace_s16_reshead 52.39s
held_out 9994045/pure_gdn_untied 45.64s
held_out 9994045/reshead_s16_baseline 65.79s
held_out 9994045/reshead_s16_normkey_ortho 72.84s
held_out 9994045/reshead_s16_lag_curriculum 69.77s
held_out 9994045/reshead_s16_normkey_curriculum 69.66s
held_out 9994045/sup_inplace_s16_reshead 51.25s
held_out 9994056/pure_gdn_untied 44.27s
held_out 9994056/reshead_s16_baseline 65.14s
held_out 9994056/reshead_s16_normkey_ortho 74.03s
held_out 9994056/reshead_s16_lag_curriculum 65.49s
held_out 9994056/reshead_s16_normkey_curriculum 70.47s
held_out 9994056/sup_inplace_s16_reshead 51.32s
held_out 9994067/pure_gdn_untied 44.40s
held_out 9994067/reshead_s16_baseline 63.88s
held_out 9994067/reshead_s16_normkey_ortho 72.16s
held_out 9994067/reshead_s16_lag_curriculum 65.61s
held_out 9994067/reshead_s16_normkey_curriculum 75.25s
held_out 9994067/sup_inplace_s16_reshead 52.36s
held_out 9994078/pure_gdn_untied 45.90s
held_out 9994078/reshead_s16_baseline 65.25s
held_out 9994078/reshead_s16_normkey_ortho 74.69s
held_out 9994078/reshead_s16_lag_curriculum 65.75s
held_out 9994078/sup_inplace_s16_reshead 52.54s
held_out 9994078/reshead_s16_normkey_curriculum 76.82s
Published /var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry/held_out.json after 1524.62s
Full launcher wall time 1525.61s
Byte-for-byte reconstruction SHA-256 084ea17e04c95a2c94e466f6c52d59c147d725cbedd489e7631131bfb78477a2
Maximum absolute independent Student-t and Holm p-value error 4.44e-16
```

Raw journal, canonical payload, exclusive lock and logs are retained on Host R in `/var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry`.
