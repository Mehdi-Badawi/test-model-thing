# Wave 48 results · D#41 × I#48 × D#52

Every binding used `K:V` with keys A–H. The twelve bindings and twelve unbound value bytes competed for eight memory slots. The colon identifies binding syntax and carries no query-relevance or stale-write label. Key repetition and write order remain meaningful for overwrite recall.

The stabilized label-free arm reached **44.71%** beyond-window recall versus **25.34%** for hard label-free KV (+19.38 pp, raw p = 0.00843023015, Holm p = 0.488953349). The registered barrier-break criterion failed. The direct comparison with baseline soft KV was -1.41 pp (raw p = 0.899198433, Holm p = 1).

Baseline soft KV had the highest mean beyond-window recall, 46.12%. Every arm beat both prose references, and every arm fell below the 60% recall threshold for a joint pass. Supervised in-place exceeded hard KV by 19.04 pp beyond-window (raw p = 0.000235756531, Holm p = 0.0165029572). The ideal in-place capacity ceiling is 100%, and the observed supervised mean was 44.38%.

The stabilized-to-baseline beyond-window sample variance ratio was 0.432482. The descriptive 25% reduction criterion passed.
Sample SDs and ranges cover ten paired seeds, and the variance decision is descriptive. The stabilized arm changes the anchors, temperature and gate together. Wave 46 used a different key load, episode layout and seed cohort. Prose BPB varies across training seeds on the same two documents. The t procedures use seeds as replicates.

[Preregistration](w48-d41-i48-d52-zero-role-cue-allcolon-prereg.md)

## Held-out arms

Each recall lag has 1,280 probes, and each revision metric uses 2,560 revised probes. Chance is 25% for four choices and 50% for two. Lower stale selection and BPB are favorable.

| Arm | @16 | @48 | @80 | @128 | Beyond | Latest of 4 | Stale of 4 | Latest of 2 | BPB | Unigram gain | Bigram gain | Joint pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 24.69% | 23.83% | 23.98% | 24.45% | 24.09% | 24.38% | 24.61% | 49.49% | 3.513303 | +1.336226 | +0.570962 | No |
| `tmt0_global_attn` | 35.78% | 34.77% | 35.31% | 34.92% | 35.00% | 31.56% | 29.80% | 51.88% | 3.692430 | +1.157099 | +0.391835 | No |
| `gdn_salience_kv_e2e` | 25.00% | 25.16% | 25.47% | 25.39% | 25.34% | 25.62% | 25.27% | 50.16% | 3.610460 | +1.239068 | +0.473805 | No |
| `gdn_soft_kv_e2e` | 48.05% | 46.64% | 45.47% | 46.25% | 46.12% | 46.37% | 17.38% | 65.51% | 3.561274 | +1.288255 | +0.522991 | No |
| `gdn_soft_kv_e2e_ortho` | 54.14% | 48.36% | 44.61% | 41.17% | 44.71% | 46.99% | 18.98% | 65.59% | 3.563287 | +1.286242 | +0.520978 | No |
| `gdn_salience_kv_sup_inplace` | 49.84% | 47.97% | 44.14% | 41.02% | 44.38% | 44.61% | 24.65% | 60.27% | 3.619284 | +1.230245 | +0.464981 | No |

| Arm | Backbone params | Total params | Attention/KV B | Recurrent B | Pooled tokens/s | Beyond SD (pp) | Beyond range | Held-out untrained max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 2572 | 15213 | 0 | 384 | 417.5 | 1.38 | 21.35%–25.26% | 32.03% |
| `tmt0_global_attn` | 2545 | 15186 | 20580 | 288 | 524.6 | 12.71 | 25.00%–59.11% | 28.12% |
| `gdn_salience_kv_e2e` | 2594 | 15235 | 888 | 240 | 261.2 | 1.37 | 23.70%–27.86% | 32.03% |
| `gdn_soft_kv_e2e` | 2594 | 15235 | 768 | 240 | 328.7 | 28.27 | 24.74%–100.00% | 32.03% |
| `gdn_soft_kv_e2e_ortho` | 2595 | 15236 | 768 | 240 | 339.2 | 18.59 | 23.96%–78.39% | 31.25% |
| `gdn_salience_kv_sup_inplace` | 2594 | 15235 | 888 | 240 | 273.5 | 9.99 | 27.86%–57.55% | 32.03% |

Backbone and total spreads were **1.9646%** and **0.3293%**. The ortho total includes one trainable scalar, `log_temperature`. Hadamard anchors are fixed. Global attention includes its trainable scalar output scale. KV bytes are peak persistent attention arrays over a 256-byte stream. Throughput pools tokens/seconds across cells during the three-worker run.

| Seed | Pure | Global | Hard | Soft | Ortho | In-place |
| --- | --- | --- | --- | --- | --- | --- |
| 9911001 | 25.26% | 38.02% | 23.70% | 25.52% | 23.96% | 43.23% |
| 9911012 | 21.35% | 59.11% | 25.26% | 70.83% | 55.21% | 51.82% |
| 9911023 | 23.96% | 28.91% | 27.34% | 24.74% | 24.74% | 32.29% |
| 9911034 | 24.74% | 30.47% | 25.26% | 25.00% | 63.02% | 52.34% |
| 9911045 | 23.96% | 33.85% | 26.04% | 25.52% | 78.39% | 38.54% |
| 9911056 | 25.00% | 26.04% | 27.86% | 26.82% | 50.78% | 44.79% |
| 9911067 | 25.00% | 56.51% | 24.48% | 62.76% | 33.59% | 39.58% |
| 9911078 | 25.00% | 25.00% | 24.74% | 100.00% | 55.21% | 57.55% |
| 9911089 | 24.74% | 26.56% | 24.74% | 25.00% | 36.72% | 55.73% |
| 9911100 | 21.88% | 25.52% | 23.96% | 75.00% | 25.52% | 27.86% |

## Prose corpus

The two held-out documents had 3,363 scored transitions in 11 retained paragraphs. Filtering removed 1 paragraph(s) for overlap. Training-only add-0.5 references were **4.849528671 BPB** (unigram) and **4.084264981 BPB** (bigram).

| Document | Paragraphs | Scored bytes | Normalized LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

Normalized training corpus LF SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`.

## Gates and run evidence

All 78 untrained seed–arm controls passed. The maximum across 312 lag counts was **35.16%**, below 45%. Held-out untrained counts matched the frozen controls. Seed 11 used 550 updates and produced a **1713.16 s** three-worker estimate. Dev references were 4.812775249 and 4.047317753 BPB. The single held-out run took **1245.37 s** on Host R WSL1 at nice 10.

| Dev arm | @16 | @48 | @80 | @128 | Beyond | BPB | Unigram gain | Bigram gain | Cell seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 26.56% | 25.00% | 24.22% | 25.78% | 25.00% | 3.600151 | +1.212624 | +0.447167 | 77.64 |
| `tmt0_global_attn` | 62.50% | 62.50% | 63.28% | 60.16% | 61.98% | 3.781329 | +1.031447 | +0.265989 | 79.88 |
| `gdn_salience_kv_e2e` | 25.00% | 25.78% | 25.78% | 25.00% | 25.52% | 3.621359 | +1.191417 | +0.425959 | 83.18 |
| `gdn_soft_kv_e2e` | 25.78% | 22.66% | 25.78% | 23.44% | 23.96% | 3.542983 | +1.269792 | +0.504335 | 84.98 |
| `gdn_soft_kv_e2e_ortho` | 23.44% | 21.88% | 26.56% | 22.66% | 23.70% | 3.617335 | +1.195440 | +0.429982 | 84.47 |
| `gdn_salience_kv_sup_inplace` | 53.91% | 55.47% | 42.97% | 45.31% | 47.92% | 3.628066 | +1.184710 | +0.419252 | 88.81 |

The initial 900-update calibration passed both quality gates and projected 2,723.65 s, above the runtime cap. Wave 48 froze the first tested candidate that passed all gates.

The 60 held-out cells and one terminal record were published under a mode-0700 directory. The mode-0600 execution lock was consumed once.

| Umask | Pre-freeze Wave 48 tests | Post-run Wave 48 tests | Post-run full suite |
| --- | --- | --- | --- |
| 0077 | 142 passed in 39.46s | 142 passed in 21.09s | 1 failed, 2216 passed, 1 skipped, 1 warning in 643.71s (0:10:43) |
| 0022 | 142 passed in 39.50s | 142 passed in 20.42s | 1 failed, 2216 passed, 1 skipped, 1 warning in 709.58s (0:11:49) |

The optimizer trace-count failure reproduced under both umasks on a clean checkout of Showcase `5b68ae13602e2ac337f71461ed7f3b8e40486727` with the same WSL1 interpreter. The assertion allows at most 2 traces and observed 20. The Wave 48-specific suites passed.

- Freeze `b121a56df17b5b5247da4d3292d82c3ac34bd0c3`
- Controls LF SHA-256 `674f6cb843e2bcf81312d34b2d1f2b33ef2e919ffe25c8f02e2cc2185cb92386`
- Dev LF SHA-256 `41d43bfc39a001b2ca55591c86e5498c516739e7137ed2889fe7d9aee9d2dce7`
- Journal LF SHA-256 `6149b4ce93308f86486288b52f17ca9d4d7a4eba81bf4d30a1788e40c6c20498`
- Published payload LF SHA-256 `f39961e39c023d30fa270f5ff09a11b0a509079babc8cf1fd607e8054127c162`

Byte-for-byte reconstruction SHA-256 f39961e39c023d30fa270f5ff09a11b0a509079babc8cf1fd607e8054127c162

Maximum absolute independent Student-t and Holm p-value error 2.98e-13

## All registered contrasts

Paired two-sided Student t, n = 10 and df = 9. Recall family m = 72 and prose family m = 9. Differences are left minus right, in percentage points for recall and BPB for prose. Intervals are unadjusted 95% paired t intervals.

### Prose (m = 9)

| Metric | Contrast | Mean Δ | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- |
| prose_bpb | Ortho − Hard | -0.047174 | [-0.097986, +0.003638] | 0.0650990748 | 0.195297224 |
| prose_bpb | Ortho − Soft | +0.002013 | [-0.042081, +0.046107] | 0.920013284 | 1 |
| prose_bpb | Soft − Hard | -0.049187 | [-0.094906, -0.003467] | 0.0377523023 | 0.151009209 |
| prose_bpb | Hard − Pure | +0.097157 | [+0.051155, +0.143159] | 0.00100446634 | 0.00703126436 |
| prose_bpb | Soft − Pure | +0.047971 | [+0.023847, +0.072094] | 0.00149225101 | 0.00895350607 |
| prose_bpb | Global − Pure | +0.179127 | [+0.146670, +0.211584] | 5.49202829e-07 | 4.94282546e-06 |
| prose_bpb | Ortho − Global | -0.129143 | [-0.159163, -0.099124] | 4.48518643e-06 | 3.58814914e-05 |
| prose_bpb | In-place − Ortho | +0.055997 | [+0.012213, +0.099781] | 0.0177922969 | 0.0889614843 |
| prose_bpb | In-place − Hard | +0.008823 | [-0.022721, +0.040368] | 0.542629026 | 1 |

### Recall (m = 72)

| Metric | Contrast | Mean Δ | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- |
| recall@16 | Ortho − Hard | +29.140625 | [+13.197675, +45.083575] | 0.0025413012 | 0.165184578 |
| recall@16 | Ortho − Soft | +6.093750 | [-19.970732, +32.158232] | 0.609681364 | 1 |
| recall@16 | Soft − Hard | +23.046875 | [+1.343790, +44.749960] | 0.0397527213 | 1 |
| recall@16 | Hard − Pure | +0.312500 | [-0.956468, +1.581468] | 0.591051232 | 1 |
| recall@16 | Soft − Pure | +23.359375 | [+1.128310, +45.590440] | 0.041432942 | 1 |
| recall@16 | Global − Pure | +11.093750 | [+1.529932, +20.657568] | 0.0276274801 | 1 |
| recall@16 | Ortho − Global | +18.359375 | [+1.740288, +34.978462] | 0.0339151117 | 1 |
| recall@16 | In-place − Ortho | -4.296875 | [-19.666153, +11.072403] | 0.54282821 | 1 |
| recall@16 | In-place − Hard | +24.843750 | [+15.898684, +33.788816] | 0.00014388886 | 0.0102161091 |
| recall@48 | Ortho − Hard | +23.203125 | [+8.172211, +38.234039] | 0.00680785264 | 0.415279011 |
| recall@48 | Ortho − Soft | +1.718750 | [-22.685779, +26.123279] | 0.876936283 | 1 |
| recall@48 | Soft − Hard | +21.484375 | [-0.119342, +43.088092] | 0.0510315408 | 1 |
| recall@48 | Hard − Pure | +1.328125 | [-0.554243, +3.210493] | 0.144933172 | 1 |
| recall@48 | Soft − Pure | +22.812500 | [+1.459959, +44.165041] | 0.0388118818 | 1 |
| recall@48 | Global − Pure | +10.937500 | [+1.460439, +20.414561] | 0.0282354864 | 1 |
| recall@48 | Ortho − Global | +13.593750 | [-3.472364, +30.659864] | 0.105076443 | 1 |
| recall@48 | In-place − Ortho | -0.390625 | [-14.734416, +13.953166] | 0.952223478 | 1 |
| recall@48 | In-place − Hard | +22.812500 | [+15.455544, +30.169456] | 6.22429604e-05 | 0.00448149315 |
| recall@80 | Ortho − Hard | +19.140625 | [+5.993584, +32.287666] | 0.00932688064 | 0.531632196 |
| recall@80 | Ortho − Soft | -0.859375 | [-25.279044, +23.560294] | 0.938289774 | 1 |
| recall@80 | Soft − Hard | +20.000000 | [-0.385362, +40.385362] | 0.0536170794 | 1 |
| recall@80 | Hard − Pure | +1.484375 | [+0.264205, +2.704545] | 0.0224039125 | 1 |
| recall@80 | Soft − Pure | +21.484375 | [+1.492579, +41.476171] | 0.0379172685 | 1 |
| recall@80 | Global − Pure | +11.328125 | [+2.467062, +20.189188] | 0.0178267476 | 0.98047112 |
| recall@80 | Ortho − Global | +9.296875 | [-6.985095, +25.578845] | 0.228653484 | 1 |
| recall@80 | In-place − Ortho | -0.468750 | [-11.436837, +10.499337] | 0.925099797 | 1 |
| recall@80 | In-place − Hard | +18.671875 | [+10.214803, +27.128947] | 0.000744553158 | 0.0506296147 |
| recall@128 | Ortho − Hard | +15.781250 | [+3.668619, +27.893881] | 0.0162920219 | 0.912353225 |
| recall@128 | Ortho − Soft | -5.078125 | [-30.306956, +20.150706] | 0.659655479 | 1 |
| recall@128 | Soft − Hard | +20.859375 | [+0.679594, +41.039156] | 0.0441401364 | 1 |
| recall@128 | Hard − Pure | +0.937500 | [-1.263572, +3.138572] | 0.360460368 | 1 |
| recall@128 | Soft − Pure | +21.796875 | [+1.157310, +42.436440] | 0.0406238104 | 1 |
| recall@128 | Global − Pure | +10.468750 | [+0.220382, +20.717118] | 0.0461757863 | 1 |
| recall@128 | Ortho − Global | +6.250000 | [-9.413949, +21.913949] | 0.390248972 | 1 |
| recall@128 | In-place − Ortho | -0.156250 | [-13.553141, +13.240641] | 0.9795269 | 1 |
| recall@128 | In-place − Hard | +15.625000 | [+7.935000, +23.315000] | 0.00129717985 | 0.0856138698 |
| beyond_window | Ortho − Hard | +19.375000 | [+6.318623, +32.431377] | 0.00843023015 | 0.488953349 |
| beyond_window | Ortho − Soft | -1.406250 | [-25.821205, +23.008705] | 0.899198433 | 1 |
| beyond_window | Soft − Hard | +20.781250 | [+0.124178, +41.438322] | 0.0489006933 | 1 |
| beyond_window | Hard − Pure | +1.250000 | [-0.078352, +2.578352] | 0.0621501882 | 1 |
| beyond_window | Soft − Pure | +22.031250 | [+1.416333, +42.646167] | 0.0387643556 | 1 |
| beyond_window | Global − Pure | +10.911458 | [+1.481529, +20.341387] | 0.0279222956 | 1 |
| beyond_window | Ortho − Global | +9.713542 | [-6.251065, +25.678148] | 0.20197339 | 1 |
| beyond_window | In-place − Ortho | -0.338542 | [-12.460672, +11.783589] | 0.95100679 | 1 |
| beyond_window | In-place − Hard | +19.036458 | [+11.708781, +26.364136] | 0.000235756531 | 0.0165029572 |
| overwrite_latest | Ortho − Hard | +21.367188 | [+7.836359, +34.898016] | 0.00600277221 | 0.372171877 |
| overwrite_latest | Ortho − Soft | +0.625000 | [-24.079865, +25.329865] | 0.955612797 | 1 |
| overwrite_latest | Soft − Hard | +20.742188 | [-0.744527, +42.228902] | 0.0568241314 | 1 |
| overwrite_latest | Hard − Pure | +1.250000 | [-0.221580, +2.721580] | 0.0868422905 | 1 |
| overwrite_latest | Soft − Pure | +21.992188 | [+0.621430, +43.362945] | 0.0448985125 | 1 |
| overwrite_latest | Global − Pure | +7.187500 | [+1.539783, +12.835217] | 0.0182104089 | 0.983362083 |
| overwrite_latest | Ortho − Global | +15.429688 | [+1.846254, +29.013121] | 0.0302061997 | 1 |
| overwrite_latest | In-place − Ortho | -2.382812 | [-15.053638, +10.288013] | 0.680529118 | 1 |
| overwrite_latest | In-place − Hard | +18.984375 | [+11.555830, +26.412920] | 0.000265677441 | 0.0183317434 |
| overwrite_stale | Ortho − Hard | -6.289063 | [-11.260708, -1.317417] | 0.0187315415 | 0.9927717 |
| overwrite_stale | Ortho − Soft | +1.601562 | [-5.131312, +8.334437] | 0.603555897 | 1 |
| overwrite_stale | Soft − Hard | -7.890625 | [-14.890552, -0.890698] | 0.0311946014 | 1 |
| overwrite_stale | Hard − Pure | +0.664062 | [-0.499696, +1.827821] | 0.228933705 | 1 |
| overwrite_stale | Soft − Pure | -7.226562 | [-14.296110, -0.157015] | 0.046055257 | 1 |
| overwrite_stale | Global − Pure | +5.195312 | [+1.747547, +8.643078] | 0.00776481308 | 0.458123971 |
| overwrite_stale | Ortho − Global | -10.820312 | [-16.815073, -4.825552] | 0.0027452122 | 0.175693581 |
| overwrite_stale | In-place − Ortho | +5.664062 | [+0.884967, +10.443158] | 0.0251627059 | 1 |
| overwrite_stale | In-place − Hard | -0.625000 | [-2.446464, +1.196464] | 0.457534437 | 1 |
| overwrite_pair | Ortho − Hard | +15.429688 | [+6.566421, +24.292954] | 0.00341582275 | 0.215196833 |
| overwrite_pair | Ortho − Soft | +0.078125 | [-14.685822, +14.842072] | 0.990710345 | 1 |
| overwrite_pair | Soft − Hard | +15.351562 | [+1.834848, +28.868277] | 0.0302255927 | 1 |
| overwrite_pair | Hard − Pure | +0.664062 | [-0.927880, +2.256005] | 0.369996237 | 1 |
| overwrite_pair | Soft − Pure | +16.015625 | [+2.160418, +29.870832] | 0.0280448926 | 1 |
| overwrite_pair | Global − Pure | +2.382812 | [-0.058415, +4.824040] | 0.0546207855 | 1 |
| overwrite_pair | Ortho − Global | +13.710938 | [+4.760781, +22.661094] | 0.00709954598 | 0.425972759 |
| overwrite_pair | In-place − Ortho | -5.312500 | [-14.455188, +3.830188] | 0.221200813 | 1 |
| overwrite_pair | In-place − Hard | +10.117188 | [+5.233577, +15.000798] | 0.0011418105 | 0.0765013032 |
