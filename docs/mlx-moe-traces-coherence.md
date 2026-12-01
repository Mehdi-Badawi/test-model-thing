# Sparse MoE traces: partial Metal evaluation

The single held-out attempt **did not complete**. It saved 90 of 108 planned arm–seed results: all 36 arms for each of seeds 1201 and 1212, and the 18 TMT-style arms for seed 1223. During the first GDN-style arm for seed 1223, `tokenize.generate_tokens` raised `UnicodeDecodeError` while scoring generated prose. That arm did not produce a result row. The one-attempt marker was retained and the experiment was not rerun. The frozen code therefore has a known unhandled generated-text case; the passing tests do not cover it.

The available evidence does not establish an MoE speedup or useful code completion. TMT-style sparse routing materializes selected expert matrices and consumed much more memory than matched dense models. All 90 saved rows had zero exact Python completions for both decoding modes; greedy syntax validity was zero in every saved row. Two sampled rows each parsed one of three completions. The small synthetic corpus and eight optimizer updates make this a feasibility study, not a realistic coding benchmark.

## Provenance and protocol

- Code/test freeze: `c4889f629061557f5977cf8e90a5fcaeaf3697a6`; the worktree and exact HEAD were checked immediately before the held-out attempt and again in its failure path.
- Partial held-out JSONL SHA-256: `ebb762d03856f67dc5ef77465b6e2f300466fe7757a7e5b9bdd075daf27077fc` (90 complete rows; ignored local artifact).
- Final dev calibration JSON SHA-256: `ae776d2d266116afdd86e72cf7083204eceec48a084c0cef6f2ecb7bff882844`; full dev rehearsal JSON SHA-256: `cc3cb697842e58b6acc004d938edcf39ec02babb8976855518c7bb7df288493b`; dim-512 check JSON SHA-256: `1097ed480e358c697a4e6b58e70599d09134d48a29bd62b56d7026a5adfc3945`. These artifacts are ignored local files, not part of the commits.
- Development seeds 11, 22, and 33 selected router temperature 1.3 and auxiliary coefficient 0.001 by lowest mean dev prose BPB across the four fixed combinations. Evaluation prose and code prompts were separate from development prompts. The held-out seeds were 1201, 1212, and 1223. A search of available worktree files and Git history found no earlier exact use of these seed values; this cannot establish freshness outside those accessible records.
- One layer at dim 256, byte-level BPE with 32 merges learned only from training text, 16 lanes, windows of up to eight tokens, and eight training updates. Document-end targets include the stop token. Each architecture and parameter match receives the same seed-specific sampled training schedule. Held-out prose has three synthetic sentences; the completion test has three fixed multiline Python prompts, with greedy and temperature-0.8 sampled decoding capped at 24 tokens. AST checks parse the prompt plus generated suffix without execution.
- Both MoE variants use 2 of 8 experts per token. TMT-style experts carry diagonal state; GDN-style experts carry a rank-4 gated-delta matrix. Unselected experts retain state. CMS adds three timescale FFN memory levels. Gradients propagate through each window but are truncated across window boundaries; recurrent state itself carries across windows. This is not the original TMT eligibility-trace gradient algorithm.
- Active parameter counts include all shared weights and 2/8 of per-expert weights; total counts include all eight. Dense FFN widths are selected to minimize the count difference from each corresponding MoE active or total target. Token throughput is synchronized inference over three eight-token windows after a warmup, with batch sizes 1, 16, and 64. Peak values are MLX process peak allocations after a reset, not exclusively attributed GPU memory.
- Balanced delimiters count literal bracket characters, including inside strings. Indentation validity uses tokenization and parser-detectable indentation errors; other syntax errors may prevent later lines being inspected. Repetition flags three immediately repeated word trigrams; distinct-n uses whitespace-delimited word n-grams. Routing entropy and dead experts are measured on the first held-out prose sentence only.

Final calibration:

| Temperature | Aux coefficient | Dev BPB, seed order 11/22/33 | Mean BPB |
|---:|---:|---|---:|
| 0.7 | 0.001 | 5.4244, 5.2477, 5.6220 | 5.4313 |
| 0.7 | 0.01 | 5.3169, 5.2631, 5.7683 | 5.4494 |
| 1.3 | 0.001 | 5.2991, 5.2543, 5.6596 | 5.4043 |
| 1.3 | 0.01 | 5.3468, 5.2519, 5.6947 | 5.4312 |

## Saved throughput and BPB

Each value is the mean over the indicated saved seeds; peak is the maximum of their recorded B=64 MLX peaks. GDN-style rows have only two seeds. Parameter counts are constant within each row.

| Arm | n | Active | Total | BPB | B=1 tok/s | B=16 tok/s | B=64 tok/s | B=64 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| moe_trace:tmt0 | 3 | 412,451 | 1,198,889 | 5.261 | 3,909 | 9,853 | 12,185 | 571.0 |
| moe_trace:tmt0:active:tmt0 | 3 | 412,705 | 412,705 | 4.764 | 9,029 | 134,398 | 316,743 | 52.5 |
| moe_trace:tmt0:active:tmt1 | 3 | 412,449 | 412,449 | 4.794 | 8,187 | 108,260 | 201,184 | 57.4 |
| moe_trace:tmt0:active:gdn | 3 | 412,195 | 412,195 | 4.942 | 4,480 | 63,575 | 168,368 | 58.4 |
| moe_trace:tmt0:active:cms | 3 | 412,199 | 412,199 | 4.698 | 3,662 | 64,213 | 166,478 | 50.1 |
| moe_trace:tmt0:total:tmt0 | 3 | 1,199,137 | 1,199,137 | 6.049 | 6,107 | 70,120 | 172,790 | 58.6 |
| moe_trace:tmt0:total:tmt1 | 3 | 1,198,881 | 1,198,881 | 6.074 | 6,600 | 63,642 | 137,235 | 69.4 |
| moe_trace:tmt0:total:gdn | 3 | 1,199,139 | 1,199,139 | 5.621 | 3,941 | 51,333 | 115,001 | 77.5 |
| moe_trace:tmt0:total:cms | 3 | 1,199,143 | 1,199,143 | 5.651 | 3,999 | 60,909 | 109,164 | 94.1 |
| moe_trace_cms:tmt0 | 3 | 419,881 | 1,206,319 | 4.977 | 2,265 | 8,520 | 11,026 | 619.4 |
| moe_trace_cms:tmt0:active:tmt0 | 3 | 419,873 | 419,873 | 4.746 | 8,749 | 113,678 | 268,735 | 54.2 |
| moe_trace_cms:tmt0:active:tmt1 | 3 | 420,129 | 420,129 | 4.750 | 7,451 | 84,636 | 220,647 | 59.1 |
| moe_trace_cms:tmt0:active:gdn | 3 | 419,875 | 419,875 | 4.959 | 4,288 | 61,168 | 162,757 | 53.3 |
| moe_trace_cms:tmt0:active:cms | 3 | 419,879 | 419,879 | 4.895 | 4,348 | 60,817 | 150,158 | 64.5 |
| moe_trace_cms:tmt0:total:tmt0 | 3 | 1,206,305 | 1,206,305 | 6.168 | 5,881 | 74,946 | 144,587 | 71.9 |
| moe_trace_cms:tmt0:total:tmt1 | 3 | 1,206,561 | 1,206,561 | 5.988 | 6,205 | 70,236 | 133,519 | 82.7 |
| moe_trace_cms:tmt0:total:gdn | 3 | 1,206,307 | 1,206,307 | 5.778 | 3,532 | 44,828 | 124,445 | 64.0 |
| moe_trace_cms:tmt0:total:cms | 3 | 1,206,311 | 1,206,311 | 5.481 | 3,825 | 46,848 | 98,741 | 79.1 |
| moe_trace:gdn | 2 | 158,501 | 183,089 | 6.104 | 2,345 | 31,372 | 71,875 | 77.4 |
| moe_trace:gdn:active:tmt0 | 2 | 158,753 | 158,753 | 5.073 | 7,629 | 93,795 | 310,203 | 40.3 |
| moe_trace:gdn:active:tmt1 | 2 | 158,497 | 158,497 | 4.982 | 8,395 | 103,608 | 377,589 | 43.3 |
| moe_trace:gdn:active:gdn | 2 | 158,755 | 158,755 | 5.115 | 3,863 | 72,356 | 189,338 | 42.9 |
| moe_trace:gdn:active:cms | 2 | 158,247 | 158,247 | 4.753 | 4,205 | 61,091 | 211,041 | 49.4 |
| moe_trace:gdn:total:tmt0 | 2 | 183,329 | 183,329 | 4.831 | 7,789 | 87,231 | 269,936 | 43.4 |
| moe_trace:gdn:total:tmt1 | 2 | 183,073 | 183,073 | 4.790 | 8,876 | 100,070 | 265,988 | 46.6 |
| moe_trace:gdn:total:gdn | 2 | 183,331 | 183,331 | 5.049 | 4,287 | 66,186 | 195,887 | 46.7 |
| moe_trace:gdn:total:cms | 2 | 183,335 | 183,335 | 4.634 | 5,614 | 54,085 | 157,382 | 46.7 |
| moe_trace_cms:gdn | 2 | 165,931 | 190,519 | 5.079 | 2,008 | 20,163 | 59,502 | 58.7 |
| moe_trace_cms:gdn:active:tmt0 | 2 | 165,921 | 165,921 | 4.848 | 7,987 | 140,028 | 420,503 | 41.8 |
| moe_trace_cms:gdn:active:tmt1 | 2 | 166,177 | 166,177 | 5.057 | 8,656 | 130,492 | 294,905 | 37.3 |
| moe_trace_cms:gdn:active:gdn | 2 | 165,923 | 165,923 | 5.278 | 3,972 | 54,395 | 187,904 | 37.4 |
| moe_trace_cms:gdn:active:cms | 2 | 165,927 | 165,927 | 4.542 | 4,357 | 60,688 | 174,794 | 46.2 |
| moe_trace_cms:gdn:total:tmt0 | 2 | 190,497 | 190,497 | 4.878 | 6,730 | 118,350 | 425,430 | 40.2 |
| moe_trace_cms:gdn:total:tmt1 | 2 | 190,753 | 190,753 | 4.707 | 6,967 | 100,760 | 300,978 | 43.4 |
| moe_trace_cms:gdn:total:gdn | 2 | 190,499 | 190,499 | 5.019 | 4,263 | 51,400 | 194,187 | 43.7 |
| moe_trace_cms:gdn:total:cms | 2 | 190,503 | 190,503 | 4.698 | 4,360 | 64,006 | 173,094 | 45.3 |

## Paired comparisons

Differences are MoE minus its corresponding matched dense arm, paired by seed. Intervals are two-sided 95% Student-t intervals, using df=2 for n=3 and df=1 for n=2. Two-seed intervals are extremely unstable and reflect the incomplete attempt. Positive BPB is worse; positive throughput is faster. Throughput differences below are in thousands of tokens per second.

| MoE / matching mode / dense | n | Δ BPB [95% CI] | Δ B=64 tok/s × 1,000 [95% CI] |
|---|---:|---:|---:|
| moe_trace:tmt0:active:tmt0 | 3 | +0.497 [+0.267, +0.728] | -304.557 [-516.555, -92.559] |
| moe_trace:tmt0:active:tmt1 | 3 | +0.467 [+0.366, +0.569] | -188.999 [-300.223, -77.775] |
| moe_trace:tmt0:active:gdn | 3 | +0.319 [-0.094, +0.732] | -156.182 [-164.733, -147.632] |
| moe_trace:tmt0:active:cms | 3 | +0.563 [+0.294, +0.832] | -154.292 [-223.948, -84.636] |
| moe_trace:tmt0:total:tmt0 | 3 | -0.787 [-1.443, -0.132] | -160.605 [-338.804, +17.594] |
| moe_trace:tmt0:total:tmt1 | 3 | -0.813 [-1.415, -0.210] | -125.050 [-178.243, -71.856] |
| moe_trace:tmt0:total:gdn | 3 | -0.360 [-0.692, -0.028] | -102.816 [-153.531, -52.100] |
| moe_trace:tmt0:total:cms | 3 | -0.390 [-0.588, -0.191] | -96.979 [-138.098, -55.859] |
| moe_trace_cms:tmt0:active:tmt0 | 3 | +0.232 [-0.472, +0.935] | -257.709 [-560.614, +45.197] |
| moe_trace_cms:tmt0:active:tmt1 | 3 | +0.227 [-0.311, +0.766] | -209.621 [-244.545, -174.697] |
| moe_trace_cms:tmt0:active:gdn | 3 | +0.018 [-1.118, +1.154] | -151.731 [-174.762, -128.701] |
| moe_trace_cms:tmt0:active:cms | 3 | +0.082 [-0.500, +0.664] | -139.132 [-180.670, -97.594] |
| moe_trace_cms:tmt0:total:tmt0 | 3 | -1.191 [-1.835, -0.546] | -133.561 [-188.140, -78.983] |
| moe_trace_cms:tmt0:total:tmt1 | 3 | -1.010 [-1.557, -0.464] | -122.493 [-176.827, -68.159] |
| moe_trace_cms:tmt0:total:gdn | 3 | -0.801 [-1.434, -0.168] | -113.419 [-172.724, -54.113] |
| moe_trace_cms:tmt0:total:cms | 3 | -0.504 [-1.653, +0.645] | -87.715 [-109.352, -66.079] |
| moe_trace:gdn:active:tmt0 | 2 | +1.031 [+0.223, +1.840] | -238.327 [-1516.063, +1039.409] |
| moe_trace:gdn:active:tmt1 | 2 | +1.122 [+0.611, +1.633] | -305.714 [-1006.949, +395.521] |
| moe_trace:gdn:active:gdn | 2 | +0.989 [-0.194, +2.172] | -117.463 [-248.665, +13.738] |
| moe_trace:gdn:active:cms | 2 | +1.351 [-0.524, +3.226] | -139.166 [-350.475, +72.144] |
| moe_trace:gdn:total:tmt0 | 2 | +1.273 [-1.150, +3.696] | -198.061 [-1203.068, +806.946] |
| moe_trace:gdn:total:tmt1 | 2 | +1.314 [+1.237, +1.391] | -194.113 [-492.098, +103.873] |
| moe_trace:gdn:total:gdn | 2 | +1.055 [-0.742, +2.851] | -124.012 [-271.405, +23.381] |
| moe_trace:gdn:total:cms | 2 | +1.470 [-1.090, +4.031] | -85.507 [-473.821, +302.807] |
| moe_trace_cms:gdn:active:tmt0 | 2 | +0.231 [-2.863, +3.325] | -361.001 [-1120.539, +398.538] |
| moe_trace_cms:gdn:active:tmt1 | 2 | +0.023 [-1.871, +1.917] | -235.403 [-340.764, -130.041] |
| moe_trace_cms:gdn:active:gdn | 2 | -0.199 [-4.984, +4.586] | -128.402 [-173.674, -83.131] |
| moe_trace_cms:gdn:active:cms | 2 | +0.538 [-1.894, +2.969] | -115.292 [-405.311, +174.727] |
| moe_trace_cms:gdn:total:tmt0 | 2 | +0.201 [-3.909, +4.311] | -365.928 [-915.605, +183.748] |
| moe_trace_cms:gdn:total:tmt1 | 2 | +0.372 [-1.675, +2.419] | -241.476 [-545.706, +62.754] |
| moe_trace_cms:gdn:total:gdn | 2 | +0.061 [-4.384, +4.506] | -134.685 [-296.024, +26.654] |
| moe_trace_cms:gdn:total:cms | 2 | +0.381 [-4.238, +5.000] | -113.592 [-362.408, +135.224] |

### Paired code-completion differences

All greedy exact-match, sampled exact-match, and greedy syntax differences are 0 percentage points with [0, 0] intervals for the saved seed pairs. Sampled syntax differences are below. Intervals use the same Student-t method as above; n=2 reflects missing results.

| MoE / matching mode / dense | n | Δ sampled syntax, percentage points [95% CI] |
|---|---:|---:|
| moe_trace:tmt0:active:tmt0 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:active:tmt1 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:active:gdn | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:active:cms | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:total:tmt0 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:total:tmt1 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:total:gdn | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:tmt0:total:cms | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:active:tmt0 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:active:tmt1 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:active:gdn | 3 | -11.1 [-58.9, +36.7] |
| moe_trace_cms:tmt0:active:cms | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:total:tmt0 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:total:tmt1 | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:total:gdn | 3 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:tmt0:total:cms | 3 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:active:tmt0 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:active:tmt1 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:active:gdn | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:active:cms | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:total:tmt0 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:total:tmt1 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:total:gdn | 2 | +0.0 [+0.0, +0.0] |
| moe_trace:gdn:total:cms | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:active:tmt0 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:active:tmt1 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:active:gdn | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:active:cms | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:total:tmt0 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:total:tmt1 | 2 | +0.0 [+0.0, +0.0] |
| moe_trace_cms:gdn:total:gdn | 2 | -16.7 [-228.4, +195.1] |
| moe_trace_cms:gdn:total:cms | 2 | +0.0 [+0.0, +0.0] |

## Routing and output coherence

| MoE variant | n | Normalized routing entropy | Dead experts |
|---|---:|---:|---:|
| moe_trace:tmt0 | 3 | 0.942 | 0.00 |
| moe_trace_cms:tmt0 | 3 | 0.957 | 0.00 |
| moe_trace:gdn | 2 | 0.950 | 0.00 |
| moe_trace_cms:gdn | 2 | 0.925 | 0.00 |

The following percentages are means of per-seed rates. Prose measures are calculated on each generated suffix. Code exactness and syntax are over three completions per seed.

| Arm | n | Greedy exact | Greedy syntax | Sampled exact | Sampled syntax | Greedy balanced | Greedy indent | Greedy loop | Greedy distinct-1 / 2 | Sampled balanced | Sampled indent | Sampled loop | Sampled distinct-1 / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| moe_trace:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.36 / 0.46 | 100.0% | 100.0% | 0.0% | 0.96 / 1.00 |
| moe_trace:tmt0:active:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.65 / 0.77 | 100.0% | 100.0% | 0.0% | 0.87 / 0.97 |
| moe_trace:tmt0:active:tmt1 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.75 / 0.85 | 100.0% | 100.0% | 0.0% | 0.85 / 0.93 |
| moe_trace:tmt0:active:gdn | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 66.7% | 0.0% | 0.54 / 0.24 | 100.0% | 66.7% | 0.0% | 0.95 / 1.00 |
| moe_trace:tmt0:active:cms | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.83 / 0.53 | 100.0% | 66.7% | 0.0% | 1.00 / 0.33 |
| moe_trace:tmt0:total:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% | 100.0% | 0.0% | 0.97 / 1.00 | 0.0% | 66.7% | 0.0% | 1.00 / 1.00 |
| moe_trace:tmt0:total:tmt1 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.91 / 1.00 | 66.7% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:tmt0:total:gdn | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.33 | 100.0% | 100.0% | 0.0% | 0.96 / 1.00 |
| moe_trace:tmt0:total:cms | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.67 | 100.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.33 | 66.7% | 66.7% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:tmt0:active:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% | 66.7% | 0.0% | 0.71 / 0.78 | 100.0% | 100.0% | 0.0% | 0.85 / 0.97 |
| moe_trace_cms:tmt0:active:tmt1 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% | 66.7% | 0.0% | 0.73 / 0.85 | 100.0% | 100.0% | 0.0% | 0.78 / 0.95 |
| moe_trace_cms:tmt0:active:gdn | 3 | 0.0% | 0.0% | 0.0% | 11.1% | 100.0% | 100.0% | 0.0% | 0.93 / 0.67 | 66.7% | 100.0% | 0.0% | 1.00 / 0.67 |
| moe_trace_cms:tmt0:active:cms | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.77 / 0.93 | 66.7% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:tmt0:total:tmt0 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.93 / 1.00 | 100.0% | 100.0% | 0.0% | 0.92 / 1.00 |
| moe_trace_cms:tmt0:total:tmt1 | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.85 / 1.00 | 66.7% | 66.7% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:tmt0:total:gdn | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.67 / 0.40 | 100.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:tmt0:total:cms | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.67 | 33.3% | 100.0% | 0.0% | 0.95 / 1.00 |
| moe_trace:gdn | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 50.0% | 100.0% | 0.0% | 0.43 / 0.48 | 100.0% | 0.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:gdn:active:tmt0 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.69 / 0.36 | 50.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:gdn:active:tmt1 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 50.0% | 50.0% | 0.58 / 0.09 | 100.0% | 50.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:gdn:active:gdn | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.50 / 0.00 | 100.0% | 100.0% | 0.0% | 0.92 / 1.00 |
| moe_trace:gdn:active:cms | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.00 | 100.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:gdn:total:tmt0 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.94 / 1.00 | 50.0% | 100.0% | 0.0% | 0.94 / 1.00 |
| moe_trace:gdn:total:tmt1 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.83 / 1.00 | 100.0% | 100.0% | 0.0% | 0.91 / 1.00 |
| moe_trace:gdn:total:gdn | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 50.0% | 50.0% | 0.54 / 0.55 | 100.0% | 50.0% | 0.0% | 1.00 / 1.00 |
| moe_trace:gdn:total:cms | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.83 / 0.44 | 50.0% | 50.0% | 0.0% | 0.90 / 1.00 |
| moe_trace_cms:gdn | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0.83 / 0.90 | 100.0% | 50.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:gdn:active:tmt0 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.88 / 0.50 | 100.0% | 50.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:gdn:active:tmt1 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.50 | 100.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:gdn:active:gdn | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.50 | 100.0% | 100.0% | 0.0% | 1.00 / 0.00 |
| moe_trace_cms:gdn:active:cms | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.44 / 0.57 | 100.0% | 100.0% | 0.0% | 1.00 / 0.50 |
| moe_trace_cms:gdn:total:tmt0 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 1.00 / 0.50 | 50.0% | 100.0% | 0.0% | 0.94 / 1.00 |
| moe_trace_cms:gdn:total:tmt1 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.80 / 0.50 | 50.0% | 100.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:gdn:total:gdn | 2 | 0.0% | 0.0% | 0.0% | 16.7% | 100.0% | 100.0% | 0.0% | 1.00 / 0.50 | 100.0% | 50.0% | 0.0% | 1.00 / 1.00 |
| moe_trace_cms:gdn:total:cms | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 50.0% | 100.0% | 0.0% | 0.76 / 0.88 | 100.0% | 100.0% | 0.0% | 1.00 / 1.00 |

Code indentation and delimiter rates are retained per arm in the JSONL; they use the prompt plus suffix, unlike the prose-only columns above.

## Dim-512 development feasibility check

This is an untrained, unmatched seed-11 inference check using two-token windows, not a held-out comparison and not directly comparable to the eight-token results above.

| Arm | Active | Total | B=1 tok/s | B=16 tok/s | B=64 tok/s | B=64 peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| tmt0 | 559,905 | 559,905 | 2,421 | 4,744 | 102,172 | 5.1 |
| tmt1 | 561,441 | 561,441 | 2,479 | 38,941 | 131,936 | 6.1 |
| gdn | 569,123 | 569,123 | 1,637 | 30,937 | 89,982 | 5.0 |
| cms | 574,247 | 574,247 | 2,061 | 29,582 | 89,015 | 9.6 |
| moe_trace:tmt0 | 1,348,899 | 4,494,633 | 1,258 | 2,910 | 2,903 | 535.3 |
| moe_trace_cms:tmt0 | 1,363,753 | 4,509,487 | 1,046 | 1,618 | 2,859 | 539.4 |
| moe_trace:gdn | 316,709 | 365,873 | 1,155 | 21,224 | 62,382 | 13.0 |
| moe_trace_cms:gdn | 331,563 | 380,727 | 1,096 | 14,741 | 46,514 | 16.4 |

## Process contention

There were 180 `ps` samples in the saved rows. Other Python/Metal-named processes were present in 81 process observations. The module `tmt.runtime.metal_function_recall` appeared in 80 observations, with a maximum sampled CPU usage of 37.5%. `ps` does not establish per-process GPU utilization, and the experiment was not isolated; throughput can therefore include contention and ordering effects.

## Verification and limitation

The full suite passed on forced CPU before freeze (316 passed, zero skipped) and on Metal after the held-out attempt (316 passed, zero skipped). The source/test tree remains identical to the freeze. The unhandled Unicode error and missing third-seed GDN rows remain unresolved under the required freeze and single-attempt rules; no estimate should be treated as if those rows existed.
