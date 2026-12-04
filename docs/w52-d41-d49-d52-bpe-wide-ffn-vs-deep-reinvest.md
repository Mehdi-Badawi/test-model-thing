# Wave 52 results · D#41 × D#49 × D#52

Across eight paired seeds the compact ResHead scored 67.19% beyond-window recall at 3.447044 BPB. The deep arm scored 52.57% and 3.358554 BPB. Wide FFN scored 51.99% and 3.424765 BPB. Wide GDN scored 25.91% and 3.685751 BPB.

[Preregistration](w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest-prereg.md). Freeze `0ac5a6a455c3838e7b6e4c60c8fc29735235e643`, direct child of `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. The 48-cell run used two workers at nice 10 on Host R WSL1 and recorded 1977.20 s against the 2,400 s ceiling. All six arms used zero auxiliary labels.

## Q1 · Width versus depth

- **Wide FFN** versus deep was -0.59 pp beyond-window (Holm p = 1), with 4/8 collapses versus 4/8. Prose versus untied soft KV was -0.051014 BPB (Holm p = 0.306403). Versus compact ResHead the differences were -15.20 pp and -0.022278 BPB. Streaming ran at 420.3 versus deep's 250.7 tok/s. Registered recall, prose, compact and speed criteria were **fail / fail / fail / pass**, with a joint **fail**.
- **Wide GDN** versus deep was -26.66 pp beyond-window (Holm p = 1), with 8/8 collapses versus 4/8. Prose versus untied soft KV was +0.209971 BPB (Holm p = 0.000822453). Versus compact ResHead the differences were -41.28 pp and +0.238707 BPB. Streaming ran at 261.2 versus deep's 250.7 tok/s. Registered recall, prose, compact and speed criteria were **fail / fail / fail / pass**, with a joint **fail**.

Deep gave the lowest prose BPB, beating untied soft KV by 0.117225 BPB (Holm p = 0.006495). Untied soft KV had the highest recall and exceeded pure GDN by 50.49 pp beyond-window (Holm p = 0.014739). The compact ResHead used 16,848 parameters with 67.19% beyond-window recall and two collapses.

## Q2 · Feed-forward versus recurrent width

- **Wide FFN versus Wide GDN**. +26.07 pp recall (Holm p = 1), -0.260985 BPB (Holm p = 9.32177e-05), 4/8 versus 8/8 collapses and 420.3 versus 261.2 tok/s.
- **Wide FFN versus Compact ResHead**. -15.20 pp recall (Holm p = 1), -0.022278 BPB (Holm p = 0.479985), 4/8 versus 2/8 collapses and 420.3 versus 399.5 tok/s.
- **Wide GDN versus Compact ResHead**. -41.28 pp recall (Holm p = 0.234023), +0.238707 BPB (Holm p = 9.32177e-05), 8/8 versus 2/8 collapses and 261.2 versus 399.5 tok/s.

Target bindings use `:` and decoys use `;`. The delimiter can carry relevance information. Wave 48 and Wave 51 use matched delimiters for both roles and contextualise the absolute recall rates. The Wave 52 effects are paired on the same cue. The design compares complete architectures, including the deep stack's stabilisation and wide GDN's head count and retention schedule. The unit of replication is the training seed, with two fixed scoring documents. The earlier Wave 49 results used 900 updates. Wave 52 used 500 on every arm, so its collapse rates apply to this training budget.

## Arm results

Unigram reference 4.864044 BPB. Bigram reference 4.089213 BPB. Scoring uses 3,374 bytes, 1,474 tokens and 11 paragraphs after excluding one overlapping paragraph. Counts are paired by seed.

| Arm | @16 | @48 | @80 | @128 | Beyond | Latest/4 | Stale/4 | Latest/2 | BPB | Bigram gain | Collapse count | Tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 25.10% | 25.49% | 25.78% | 26.95% | 26.07% | 26.46% | 23.58% | 52.39% | 3.433281 | +0.655932 | 8/8 | 546.8 |
| Untied soft KV | 85.16% | 78.32% | 77.05% | 74.32% | 76.56% | 76.12% | 10.45% | 84.77% | 3.475780 | +0.613434 | 1/8 | 409.5 |
| Compact ResHead | 76.66% | 70.31% | 67.48% | 63.77% | 67.19% | 66.65% | 14.50% | 78.71% | 3.447044 | +0.642170 | 2/8 | 399.5 |
| Deep | 57.91% | 54.88% | 55.08% | 47.75% | 52.57% | 51.95% | 18.95% | 67.24% | 3.358554 | +0.730659 | 4/8 | 250.7 |
| Wide FFN | 58.59% | 54.49% | 54.10% | 47.36% | 51.99% | 52.98% | 16.26% | 69.68% | 3.424765 | +0.664448 | 4/8 | 420.3 |
| Wide GDN | 25.78% | 26.46% | 26.56% | 24.71% | 25.91% | 25.29% | 25.78% | 48.97% | 3.685751 | +0.403463 | 8/8 | 261.2 |

| Arm | Parameters | Backbone | KV bytes | Recurrent bytes | Untrained max | Collapsed seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 31087 | 1334 | 0 | 448 | 31.25% | 9941001, 9941012, 9941023, 9941034, 9941045, 9941056, 9941067, 9941078 |
| Untied soft KV | 31072 | 1319 | 728 | 156 | 32.81% | 9941078 |
| Compact ResHead | 16848 | 1319 | 728 | 156 | 32.81% | 9941001, 9941056 |
| Deep | 30992 | 15463 | 728 | 644 | 30.47% | 9941001, 9941034, 9941045, 9941056 |
| Wide FFN | 31051 | 15522 | 728 | 156 | 32.81% | 9941001, 9941034, 9941067, 9941078 |
| Wide GDN | 31056 | 15527 | 728 | 4956 | 33.59% | 9941001, 9941012, 9941023, 9941034, 9941045, 9941056, 9941067, 9941078 |

## Per-seed scores

| Seed | Arm | Beyond recall | Prose BPB | Tok/s | Train s | Wall s |
| --- | --- | --- | --- | --- | --- | --- |
| 9941001 | Pure GDN | 28.91% | 3.458517 | 506.1 | 26.22 | 27.92 |
| 9941001 | Untied soft KV | 89.84% | 3.541744 | 384.1 | 23.01 | 25.05 |
| 9941001 | Compact ResHead | 26.82% | 3.460119 | 426.1 | 21.80 | 23.55 |
| 9941001 | Deep | 26.82% | 3.446706 | 296.2 | 66.12 | 72.83 |
| 9941001 | Wide FFN | 35.68% | 3.433009 | 371.2 | 27.56 | 32.92 |
| 9941001 | Wide GDN | 28.39% | 3.681913 | 216.0 | 287.73 | 313.76 |
| 9941012 | Pure GDN | 26.82% | 3.448003 | 522.0 | 26.27 | 27.93 |
| 9941012 | Untied soft KV | 83.59% | 3.487707 | 433.6 | 22.92 | 24.75 |
| 9941012 | Compact ResHead | 83.85% | 3.440143 | 424.1 | 21.82 | 23.47 |
| 9941012 | Deep | 79.17% | 3.341725 | 296.4 | 65.92 | 72.53 |
| 9941012 | Wide FFN | 89.06% | 3.438644 | 409.2 | 27.65 | 32.94 |
| 9941012 | Wide GDN | 25.78% | 3.602991 | 208.9 | 290.55 | 315.94 |
| 9941023 | Pure GDN | 24.74% | 3.434878 | 564.9 | 27.00 | 28.55 |
| 9941023 | Untied soft KV | 85.16% | 3.393102 | 416.8 | 24.18 | 26.17 |
| 9941023 | Compact ResHead | 74.48% | 3.412664 | 407.1 | 21.74 | 23.49 |
| 9941023 | Deep | 89.06% | 3.346501 | 271.3 | 62.61 | 68.67 |
| 9941023 | Wide FFN | 83.07% | 3.414588 | 398.5 | 33.13 | 38.53 |
| 9941023 | Wide GDN | 27.86% | 3.724703 | 267.3 | 290.84 | 317.50 |
| 9941034 | Pure GDN | 25.26% | 3.383454 | 589.3 | 27.00 | 28.54 |
| 9941034 | Untied soft KV | 82.81% | 3.459031 | 451.1 | 24.11 | 25.88 |
| 9941034 | Compact ResHead | 84.90% | 3.448189 | 413.6 | 21.84 | 23.51 |
| 9941034 | Deep | 25.78% | 3.273114 | 293.9 | 62.64 | 68.63 |
| 9941034 | Wide FFN | 22.14% | 3.498985 | 395.9 | 33.21 | 38.74 |
| 9941034 | Wide GDN | 22.40% | 3.724759 | 256.0 | 289.78 | 314.73 |
| 9941045 | Pure GDN | 27.60% | 3.410335 | 514.3 | 24.54 | 26.20 |
| 9941045 | Untied soft KV | 85.94% | 3.505738 | 415.3 | 24.51 | 26.42 |
| 9941045 | Compact ResHead | 75.26% | 3.437323 | 361.9 | 23.35 | 25.13 |
| 9941045 | Deep | 26.04% | 3.292840 | 214.1 | 57.98 | 65.27 |
| 9941045 | Wide FFN | 85.42% | 3.412713 | 444.9 | 28.58 | 33.60 |
| 9941045 | Wide GDN | 26.04% | 3.637689 | 270.3 | 287.58 | 313.96 |
| 9941056 | Pure GDN | 28.12% | 3.410610 | 520.6 | 24.65 | 26.29 |
| 9941056 | Untied soft KV | 76.30% | 3.449161 | 392.6 | 24.36 | 26.32 |
| 9941056 | Compact ResHead | 27.86% | 3.372831 | 442.2 | 23.44 | 25.10 |
| 9941056 | Deep | 25.00% | 3.328159 | 221.9 | 58.18 | 65.33 |
| 9941056 | Wide FFN | 54.69% | 3.471462 | 449.3 | 28.60 | 33.65 |
| 9941056 | Wide GDN | 29.17% | 3.696523 | 261.1 | 292.77 | 319.87 |
| 9941067 | Pure GDN | 22.14% | 3.486896 | 586.5 | 23.50 | 25.06 |
| 9941067 | Untied soft KV | 82.03% | 3.478166 | 401.8 | 25.63 | 27.60 |
| 9941067 | Compact ResHead | 80.99% | 3.537173 | 432.8 | 22.98 | 24.82 |
| 9941067 | Deep | 85.94% | 3.408868 | 225.0 | 61.13 | 67.85 |
| 9941067 | Wide FFN | 22.14% | 3.366768 | 457.0 | 28.40 | 33.34 |
| 9941067 | Wide GDN | 24.74% | 3.717016 | 324.2 | 285.12 | 307.36 |
| 9941078 | Pure GDN | 25.00% | 3.433556 | 587.7 | 23.47 | 25.02 |
| 9941078 | Untied soft KV | 26.82% | 3.491588 | 389.7 | 25.53 | 27.50 |
| 9941078 | Compact ResHead | 83.33% | 3.467908 | 321.6 | 23.03 | 25.18 |
| 9941078 | Deep | 62.76% | 3.430522 | 224.6 | 60.94 | 67.69 |
| 9941078 | Wide FFN | 23.70% | 3.361954 | 455.4 | 28.36 | 33.43 |
| 9941078 | Wide GDN | 22.92% | 3.700413 | 338.6 | 278.86 | 301.71 |

## All paired contrasts

Differences are left minus right. CIs are unadjusted paired 95% intervals. Holm adjustment is across the 88 recall tests and separately across the 11 prose tests. There are eight pairs and seven degrees of freedom throughout.

### Recall (percentage points)

| Outcome | Left | Right | Difference | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| recall@16 | Wide FFN | Deep | +0.683594 | [-41.723107, +43.090294] | 0.9706582069 | 1 |
| recall@16 | Wide GDN | Deep | -32.128906 | [-63.428014, -0.829798] | 0.0455998908 | 1 |
| recall@16 | Wide FFN | Wide GDN | +32.812500 | [+2.337014, +63.287986] | 0.03832924156 | 1 |
| recall@16 | Wide FFN | Untied soft KV | -26.562500 | [-55.070776, +1.945776] | 0.06342774406 | 1 |
| recall@16 | Wide GDN | Untied soft KV | -59.375000 | [-76.743438, -42.006562] | 8.528988531e-05 | 0.007505509907 |
| recall@16 | Deep | Untied soft KV | -27.246094 | [-67.893227, +13.401040] | 0.1569792517 | 1 |
| recall@16 | Wide FFN | Compact ResHead | -18.066406 | [-57.736247, +21.603434] | 0.317234655 | 1 |
| recall@16 | Wide GDN | Compact ResHead | -50.878906 | [-79.630773, -22.127039] | 0.004114607127 | 0.2756786775 |
| recall@16 | Deep | Compact ResHead | -18.750000 | [-45.114822, +7.614822] | 0.1365175541 | 1 |
| recall@16 | Compact ResHead | Untied soft KV | -8.496094 | [-43.724990, +26.732802] | 0.5863227479 | 1 |
| recall@16 | Untied soft KV | Pure GDN | +60.058594 | [+40.644210, +79.472978] | 0.0001606789059 | 0.01324847538 |
| recall@48 | Wide FFN | Deep | -0.390625 | [-35.188850, +34.407600] | 0.9795643768 | 1 |
| recall@48 | Wide GDN | Deep | -28.417969 | [-55.290900, -1.545038] | 0.0409576599 | 1 |
| recall@48 | Wide FFN | Wide GDN | +28.027344 | [+3.126005, +52.928683] | 0.03239802824 | 1 |
| recall@48 | Wide FFN | Untied soft KV | -23.828125 | [-50.418508, +2.762258] | 0.071829314 | 1 |
| recall@48 | Wide GDN | Untied soft KV | -51.855469 | [-70.548609, -33.162328] | 0.0003159941093 | 0.02338356408 |
| recall@48 | Deep | Untied soft KV | -23.437500 | [-56.715676, +9.840676] | 0.1397796197 | 1 |
| recall@48 | Wide FFN | Compact ResHead | -15.820312 | [-49.802946, +18.162321] | 0.3073787642 | 1 |
| recall@48 | Wide GDN | Compact ResHead | -43.847656 | [-69.284107, -18.411206] | 0.004712407446 | 0.306306484 |
| recall@48 | Deep | Compact ResHead | -15.429688 | [-39.414297, +8.554922] | 0.1720177955 | 1 |
| recall@48 | Compact ResHead | Untied soft KV | -8.007812 | [-40.930190, +24.914565] | 0.5831925706 | 1 |
| recall@48 | Untied soft KV | Pure GDN | +52.832031 | [+35.341435, +70.322627] | 0.0001865672174 | 0.01473881018 |
| recall@80 | Wide FFN | Deep | -0.976562 | [-32.186586, +30.233461] | 0.9430889494 | 1 |
| recall@80 | Wide GDN | Deep | -28.515625 | [-54.634280, -2.396970] | 0.03638571361 | 1 |
| recall@80 | Wide FFN | Wide GDN | +27.539062 | [+3.892227, +51.185898] | 0.02834668862 | 1 |
| recall@80 | Wide FFN | Untied soft KV | -22.949219 | [-46.227710, +0.329273] | 0.05252281174 | 1 |
| recall@80 | Wide GDN | Untied soft KV | -50.488281 | [-65.568988, -35.407574] | 9.746220428e-05 | 0.008479211772 |
| recall@80 | Deep | Untied soft KV | -21.972656 | [-53.487149, +9.541837] | 0.1432040667 | 1 |
| recall@80 | Wide FFN | Compact ResHead | -13.378906 | [-44.280229, +17.522416] | 0.3400119086 | 1 |
| recall@80 | Wide GDN | Compact ResHead | -40.917969 | [-63.364803, -18.471134] | 0.003521225056 | 0.2394433038 |
| recall@80 | Deep | Compact ResHead | -12.402344 | [-31.907547, +7.102859] | 0.1764062108 | 1 |
| recall@80 | Compact ResHead | Untied soft KV | -9.570312 | [-39.628503, +20.487878] | 0.4760742838 | 1 |
| recall@80 | Untied soft KV | Pure GDN | +51.269531 | [+34.479361, +68.059702] | 0.0001743280696 | 0.01412057364 |
| recall@128 | Wide FFN | Deep | -0.390625 | [-31.051519, +30.270269] | 0.9768077241 | 1 |
| recall@128 | Wide GDN | Deep | -23.046875 | [-45.534566, -0.559184] | 0.04586110163 | 1 |
| recall@128 | Wide FFN | Wide GDN | +22.656250 | [-1.719639, +47.032139] | 0.06393758243 | 1 |
| recall@128 | Wide FFN | Untied soft KV | -26.953125 | [-50.166239, -3.740011] | 0.02868529919 | 1 |
| recall@128 | Wide GDN | Untied soft KV | -49.609375 | [-65.187270, -34.031480] | 0.0001338441508 | 0.01137675282 |
| recall@128 | Deep | Untied soft KV | -26.562500 | [-57.919116, +4.794116] | 0.08522919212 | 1 |
| recall@128 | Wide FFN | Compact ResHead | -16.406250 | [-47.375660, +14.563160] | 0.2505491921 | 1 |
| recall@128 | Wide GDN | Compact ResHead | -39.062500 | [-59.190641, -18.934359] | 0.002516740092 | 0.1761718064 |
| recall@128 | Deep | Compact ResHead | -16.015625 | [-39.650216, +7.618966] | 0.1531119397 | 1 |
| recall@128 | Compact ResHead | Untied soft KV | -10.546875 | [-37.992138, +16.898388] | 0.3937198655 | 1 |
| recall@128 | Untied soft KV | Pure GDN | +47.363281 | [+30.468180, +64.258383] | 0.0002962457886 | 0.02221843414 |
| beyond_window | Wide FFN | Deep | -0.585938 | [-32.539733, +31.367858] | 0.9666253615 | 1 |
| beyond_window | Wide GDN | Deep | -26.660156 | [-51.687080, -1.633232] | 0.03987243426 | 1 |
| beyond_window | Wide FFN | Wide GDN | +26.074219 | [+1.904084, +50.244353] | 0.03805328042 | 1 |
| beyond_window | Wide FFN | Untied soft KV | -24.576823 | [-48.812285, -0.341361] | 0.04761070748 | 1 |
| beyond_window | Wide GDN | Untied soft KV | -50.651042 | [-66.869936, -34.432148] | 0.0001513891528 | 0.01271668883 |
| beyond_window | Deep | Untied soft KV | -23.990885 | [-55.873758, +7.891987] | 0.1184147788 | 1 |
| beyond_window | Wide FFN | Compact ResHead | -15.201823 | [-46.977369, +16.573723] | 0.2952058844 | 1 |
| beyond_window | Wide GDN | Compact ResHead | -41.276042 | [-63.759517, -18.792566] | 0.003391636965 | 0.2340229506 |
| beyond_window | Deep | Compact ResHead | -14.615885 | [-36.731772, +7.500001] | 0.1620900712 | 1 |
| beyond_window | Compact ResHead | Untied soft KV | -9.375000 | [-39.421305, +20.671305] | 0.4846252431 | 1 |
| beyond_window | Untied soft KV | Pure GDN | +50.488281 | [+33.705775, +67.270787] | 0.0001913458672 | 0.01473881018 |
| overwrite_latest | Wide FFN | Deep | +1.025391 | [-33.299363, +35.350144] | 0.9456608798 | 1 |
| overwrite_latest | Wide GDN | Deep | -26.660156 | [-51.985556, -1.334756] | 0.04164226751 | 1 |
| overwrite_latest | Wide FFN | Wide GDN | +27.685547 | [+1.718154, +53.652940] | 0.03974764563 | 1 |
| overwrite_latest | Wide FFN | Untied soft KV | -23.144531 | [-48.366850, +2.077787] | 0.06663384702 | 1 |
| overwrite_latest | Wide GDN | Untied soft KV | -50.830078 | [-67.689692, -33.970465] | 0.0001887792086 | 0.01473881018 |
| overwrite_latest | Deep | Untied soft KV | -24.169922 | [-57.677790, +9.337947] | 0.1318408459 | 1 |
| overwrite_latest | Wide FFN | Compact ResHead | -13.671875 | [-44.983271, +17.639521] | 0.3361878432 | 1 |
| overwrite_latest | Wide GDN | Compact ResHead | -41.357422 | [-61.941693, -20.773151] | 0.002081224417 | 0.1477669336 |
| overwrite_latest | Deep | Compact ResHead | -14.697266 | [-36.880003, +7.485472] | 0.161170158 | 1 |
| overwrite_latest | Compact ResHead | Untied soft KV | -9.472656 | [-38.652671, +19.707358] | 0.4678085116 | 1 |
| overwrite_latest | Untied soft KV | Pure GDN | +49.658203 | [+33.324597, +65.991809] | 0.0001791552757 | 0.01433242205 |
| overwrite_stale | Wide FFN | Deep | -2.685547 | [-13.501803, +8.130709] | 0.5755699466 | 1 |
| overwrite_stale | Wide GDN | Deep | +6.835938 | [-0.798915, +14.470790] | 0.07201984967 | 1 |
| overwrite_stale | Wide FFN | Wide GDN | -9.521484 | [-17.588956, -1.454013] | 0.02687722632 | 1 |
| overwrite_stale | Wide FFN | Untied soft KV | +5.810547 | [-0.754458, +12.375552] | 0.07465202017 | 1 |
| overwrite_stale | Wide GDN | Untied soft KV | +15.332031 | [+10.610047, +20.054015] | 0.0001183940087 | 0.01018188475 |
| overwrite_stale | Deep | Untied soft KV | +8.496094 | [-2.075562, +19.067750] | 0.09915189782 | 1 |
| overwrite_stale | Wide FFN | Compact ResHead | +1.757812 | [-8.237903, +11.753528] | 0.6899828088 | 1 |
| overwrite_stale | Wide GDN | Compact ResHead | +11.279297 | [+4.826648, +17.731946] | 0.004385332697 | 0.289431958 |
| overwrite_stale | Deep | Compact ResHead | +4.443359 | [-3.086885, +11.973603] | 0.2055959951 | 1 |
| overwrite_stale | Compact ResHead | Untied soft KV | +4.052734 | [-5.280786, +13.386255] | 0.3387040793 | 1 |
| overwrite_stale | Untied soft KV | Pure GDN | -13.134766 | [-17.870241, -8.399290] | 0.0003162331107 | 0.02338356408 |
| overwrite_pair | Wide FFN | Deep | +2.441406 | [-21.162061, +26.044873] | 0.813793899 | 1 |
| overwrite_pair | Wide GDN | Deep | -18.261719 | [-34.742333, -1.781105] | 0.03440040672 | 1 |
| overwrite_pair | Wide FFN | Wide GDN | +20.703125 | [+1.684964, +39.721286] | 0.03678601685 | 1 |
| overwrite_pair | Wide FFN | Untied soft KV | -15.087891 | [-30.332569, +0.156787] | 0.05182171354 | 1 |
| overwrite_pair | Wide GDN | Untied soft KV | -35.791016 | [-47.701975, -23.880057] | 0.0001927436492 | 0.01473881018 |
| overwrite_pair | Deep | Untied soft KV | -17.529297 | [-40.485305, +5.426712] | 0.113940522 | 1 |
| overwrite_pair | Wide FFN | Compact ResHead | -9.033203 | [-31.578704, +13.512298] | 0.3749734826 | 1 |
| overwrite_pair | Wide GDN | Compact ResHead | -29.736328 | [-44.274554, -15.198103] | 0.001885158159 | 0.1357313875 |
| overwrite_pair | Deep | Compact ResHead | -11.474609 | [-26.664221, +3.715002] | 0.1172110127 | 1 |
| overwrite_pair | Compact ResHead | Untied soft KV | -6.054688 | [-27.526909, +15.417534] | 0.5262777031 | 1 |
| overwrite_pair | Untied soft KV | Pure GDN | +32.373047 | [+21.919232, +42.826861] | 0.0001596201853 | 0.01324847538 |

### Prose (BPB)

| Outcome | Left | Right | Difference | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| prose_bpb | Wide FFN | Deep | +0.066211 | [-0.018307, +0.150729] | 0.1063858147 | 0.319157444 |
| prose_bpb | Wide GDN | Deep | +0.327196 | [+0.266785, +0.387608] | 4.103123085e-06 | 4.513435394e-05 |
| prose_bpb | Wide FFN | Wide GDN | -0.260985 | [-0.315438, -0.206533] | 9.321773521e-06 | 9.321773521e-05 |
| prose_bpb | Wide FFN | Untied soft KV | -0.051014 | [-0.109137, +0.007109] | 0.07660081319 | 0.3064032528 |
| prose_bpb | Wide GDN | Untied soft KV | +0.209971 | [+0.146725, +0.273217] | 0.0001028066343 | 0.0008224530745 |
| prose_bpb | Deep | Untied soft KV | -0.117225 | [-0.167826, -0.066624] | 0.0009279175891 | 0.006495423124 |
| prose_bpb | Wide FFN | Compact ResHead | -0.022278 | [-0.092898, +0.048342] | 0.4799849892 | 0.4799849892 |
| prose_bpb | Wide GDN | Compact ResHead | +0.238707 | [+0.188698, +0.288716] | 9.581256625e-06 | 9.321773521e-05 |
| prose_bpb | Deep | Compact ResHead | -0.088489 | [-0.136393, -0.040586] | 0.00328186114 | 0.01969116684 |
| prose_bpb | Compact ResHead | Untied soft KV | -0.028736 | [-0.070380, +0.012908] | 0.1467670611 | 0.319157444 |
| prose_bpb | Untied soft KV | Pure GDN | +0.042499 | [+0.003104, +0.081893] | 0.03805207969 | 0.1902603984 |

## Evidence and independent audit

- Run JSON LF SHA-256 `943b5937405a93fe8698cdaa471395c1ba742669bc10584a3f9575a54505ba59`.
- Journal LF SHA-256 `0b6f1e7f9b1c3875bd06b9031f03b1cbcd635778937b9211267e25dcbda2121f`.
- Controls LF SHA-256 `00a5d3ad9dbf53ca6184ff67c136c885d22cb7c3d424ed465a930af8845d0775`. Dev LF SHA-256 `ed70631956f2c190063ef25e1bb8a6ef3ec541a30de8d5d3bba717cd0ff81918`.
- Training and scoring prose SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6` and `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`. The refit merge digest is `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`.
- Independent audit output

  > Byte-for-byte reconstruction SHA-256 943b5937405a93fe8698cdaa471395c1ba742669bc10584a3f9575a54505ba59
  > Maximum absolute independent Student-t and Holm p-value error 1.29e-13

The float64 boundary was 0.0 drift and the float32 bounds were 1e-5 at initialisation and 1e-3 after σ = 0.5 parameter noise. All six arms gave exactly 0.0 measured future influence. Per-arm parity is listed in the preregistration. The 116 targeted tests passed under each of umask 0077 and 0022. Full Linux CPU validation is deferred to VPS audit for the WSL1 optimiser-trace quirk on Showcase `3c28e2c`.

| Scoring document | Records | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1065 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2309 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |
