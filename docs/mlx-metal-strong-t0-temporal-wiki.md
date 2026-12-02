# Strong-T0 disjoint synthetic TemporalWiki: Metal development and held-out results

Freeze commit: `32467c134ae984dc53c2a80e52b6a272a4c4a303`. The held-out evaluation ran once on seeds 308, 319 and 330 using MLX 0.32.5 on `Device(gpu, 0)`. These synthetic data are not Wikipedia and the measurements are not real-world retention results.

The strong pre-shift objective was not achieved: across all 15 held-out runs, T1 cohort accuracies range from 25.00% to 53.125%, with none reaching 75%. Even cms/256, the only configuration that cleared both dev cohorts on both seeds, reached only 25.00%, 25.00%, and 50.00% unchanged and 25.00%, 25.00%, and 53.125% revised-old on the held-out seeds. The mandatory tmt0/tmt1 fallback is included despite its failed development gate. These results do not support a strong-model retention conclusion.

## Development calibration

All combinations below use 32 background updates, 1,536 fact updates, an extra completion CE weight of 8 (total weight 9), located using the known supervised training format, a fixed initial AdamW learning rate of 0.0005 with no LR warmup, batch 16 and four layers. Each entry is unchanged / revised-old accuracy (%); brackets are the two template scores. All 16 facts in each cohort are tested against all four answers for each template.

| Dim | Architecture | Seed 11 | Seed 22 |
|---:|---|---|---|
| 256 | tmt0 | 75.000 [100.0, 50.0] / 75.000 [100.0, 50.0] | 62.500 [75.0, 50.0] / 62.500 [75.0, 50.0] |
| 256 | tmt1 | 40.625 [31.25, 50.0] / 43.750 [37.5, 50.0] | 62.500 [75.0, 50.0] / 62.500 [75.0, 50.0] |
| 256 | gdn | 62.500 [100.0, 25.0] / 62.500 [100.0, 25.0] | 62.500 [100.0, 25.0] / 53.125 [81.25, 25.0] |
| 256 | cms | 75.000 [100.0, 50.0] / 75.000 [100.0, 50.0] | 87.500 [100.0, 75.0] / 87.500 [100.0, 75.0] |
| 512 | tmt0 | 53.125 [56.25, 50.0] / 50.000 [50.0, 50.0] | 75.000 [100.0, 50.0] / 75.000 [100.0, 50.0] |
| 512 | tmt1 | 75.000 [75.0, 75.0] / 75.000 [75.0, 75.0] | 62.500 [75.0, 50.0] / 62.500 [75.0, 50.0] |
| 512 | gdn | 62.500 [100.0, 25.0] / 62.500 [100.0, 25.0] | 56.250 [75.0, 37.5] / 43.750 [56.25, 31.25] |
| 512 | cms | 59.375 [93.75, 25.0] / 50.000 [75.0, 25.0] | 50.000 [75.0, 25.0] / 50.000 [75.0, 25.0] |

Only cms at dimension 256 cleared 75% for both cohorts on both dev seeds at the selected settings. The held-out set therefore includes cms/256 plus tmt0 and tmt1 at both dimensions as the explicitly requested fallback; all other combinations were excluded.

A second learning rate (0.001) was tested for tmt0 at both dimensions and both dev seeds. It lowered the worst cohort score across the two seeds at both dimensions, so 0.0005 was retained. The table gives unchanged / revised-old accuracy, with per-template scores in brackets.

| Dim | Seed | Unchanged % | Revised-old % |
|---:|---:|---|---|
| 256 | 11 | 62.500 [100.0, 25.0] | 62.500 [100.0, 25.0] |
| 256 | 22 | 50.000 [75.0, 25.0] | 50.000 [75.0, 25.0] |
| 512 | 11 | 46.875 [68.75, 25.0] | 43.750 [62.5, 25.0] |
| 512 | 22 | 50.000 [75.0, 25.0] | 40.625 [56.25, 25.0] |

An unweighted tmt0 pilot used seed 11 at dimension 256 through 1,536 updates. A separate weighted tmt0 pilot tested both development seeds and both dimensions at checkpoints through 4,096 updates. The main calibration comprised all 16 architecture/dimension/seed combinations at 1,536 updates; the additional learning-rate trial comprised four tmt0 combinations. A seed-11 end-to-end dev run exercised all five selected configurations. Their scripts and output hashes are listed below. Only development seeds and development wording were used for tuning. Timing is not isolated: other Python/Metal-named processes may have been active.

## Protocol and interpretation

The background, fact training templates, development templates, held-out templates and unseen prose have zero pairwise intersections in exact 8-byte spans and NFKC/casefolded four-word n-grams over every identifier and every candidate answer. Entity names and answer values are intentionally shared. The seeds reshuffle a common identifier universe rather than providing novel entity names. BPE is learned from the prior facts and background only. Fact-weighted T1 training uses known completion spans from the synthetic training format; the replay selection rule does not. Each method starts from the same T1 parameters and optimizer state. The arriving stream contains revised and new facts; revised accuracy uses the new answer at T2.

Each arm uses 32 updates with 16 optimization rows per update. Online consumes arriving rows; Joint CE mixes eight prior and eight arriving rows; 1:1 CE Replay alternates all-prior and all-arriving batches; selective LwF uses a frozen T1 teacher only where it predicts the observed target. Micro-replay retains four observed token sequences ranked by their observed mean next-token surprisal and substitutes two lanes; only the remaining fourteen arrival lanes are admitted after each training step, and the displaced arrivals are dropped. It uses no token-ID, delimiter, regex, or positional rule for selection. A full-vocabulary permutation test covers the selection primitive. Full Sleep stores wake episodes for prior and arriving documents, then runs 32 batched sleep updates, uniformly sampling token episodes without replacement per pass. Each sleep target uses CE plus unit-weight KL to the stored fast teacher and arrival anchor; context prefills do not carry gradients. Its rows are sampled token contexts, not full document rows, so matched row counts do not imply matched tokens, compute, or data exposure.

Micro buffer sizes estimate Python objects and owned packed 32-bit token arrays; CE buffer sizes count the tuple and byte objects; sleep sizes are logical context/target bytes plus two FP16 logit vectors per token, excluding Python overhead. The simulator holds the entire corpus separately; CE counts its referenced byte objects as retained memory even though the corpus already owns them. These estimates exclude allocator overhead, model, optimizer, and temporary tensors. MLX peaks are process-wide active allocations, not isolated incremental buffer memory; sleep includes a worker alongside the original model. Measurements after per-arm peak reset omit any transient setup peak; the sleep peak includes its evaluation whereas the other arm peaks stop after training. Thus ratios are payload comparisons, not total-memory reductions.

Each held-out metric is mean ± sample SD [seed 308, 319, 330]. T1 revised values score the old answer; T2 revised values score the new answer. BPB is reported separately on unseen prose and previously trained background prose.

T2 replay-method comparisons across all three held-out seeds are exploratory. Held-out T1 accuracy fell to 25%–53.125% on the 16-fact cohorts, near the 25% chance floor for four answers. The weak T1 baseline limits what T2 differences can establish about retention.

T1 mean BPB values across unseen and learned prose range from about 7 to 41 bits per byte, with individual unseen runs reaching about 55. Most T1 scores exceed the 8 bits/byte uniform-byte baseline, indicating severely miscalibrated token distributions under weighted fact training.

## Held-out T1

| Dim | Arch | Unchanged % | Revised-old % | Unseen BPB | Learned BPB |
|---:|---|---|---|---|---|
| 256 | cms | 33.333 ± 14.434 [25.000, 25.000, 50.000] | 34.375 ± 16.238 [25.000, 25.000, 53.125] | 34.979 ± 16.386 [24.277, 26.816, 53.843] | 26.885 ± 13.567 [17.640, 20.554, 42.461] |
| 256 | tmt0 | 29.167 ± 7.217 [37.500, 25.000, 25.000] | 29.167 ± 7.217 [37.500, 25.000, 25.000] | 23.094 ± 2.213 [24.565, 20.549, 24.168] | 7.891 ± 2.928 [8.200, 10.652, 4.821] |
| 256 | tmt1 | 33.333 ± 7.217 [25.000, 37.500, 37.500] | 33.333 ± 7.217 [25.000, 37.500, 37.500] | 23.378 ± 3.533 [25.288, 19.300, 25.544] | 7.230 ± 2.033 [9.557, 5.796, 6.337] |
| 512 | tmt0 | 29.167 ± 7.217 [25.000, 37.500, 25.000] | 31.250 ± 10.825 [25.000, 43.750, 25.000] | 41.068 ± 12.139 [36.017, 32.269, 54.917] | 22.820 ± 8.279 [15.830, 20.667, 31.962] |
| 512 | tmt1 | 31.250 ± 10.825 [25.000, 43.750, 25.000] | 32.292 ± 12.630 [25.000, 46.875, 25.000] | 39.070 ± 10.733 [42.281, 27.098, 47.831] | 27.704 ± 6.620 [25.499, 22.467, 35.144] |

## Held-out T2

| Dim | Arch | Method | Unchanged % | Revised-new % | Unseen BPB | Learned BPB |
|---:|---|---|---|---|---|---|
| 256 | cms | Joint CE Online | 29.167 ± 7.217 [25.000, 25.000, 37.500] | 33.333 ± 3.608 [37.500, 31.250, 31.250] | 22.368 ± 4.813 [18.191, 21.281, 27.631] | 16.220 ± 4.220 [11.862, 16.512, 20.288] |
| 256 | cms | Online | 32.292 ± 6.505 [25.000, 34.375, 37.500] | 31.250 ± 8.268 [37.500, 34.375, 21.875] | 21.180 ± 5.440 [17.920, 18.160, 27.460] | 15.406 ± 4.171 [12.013, 14.141, 20.062] |
| 256 | cms | CE Replay (1:1) | 25.000 ± 0.000 [25.000, 25.000, 25.000] | 31.250 ± 6.250 [37.500, 31.250, 25.000] | 21.755 ± 5.509 [17.618, 19.638, 28.008] | 15.676 ± 4.321 [11.494, 15.412, 20.123] |
| 256 | cms | Selective Rolling LwF | 26.042 ± 1.804 [25.000, 25.000, 28.125] | 30.208 ± 7.864 [37.500, 31.250, 21.875] | 22.626 ± 6.674 [18.100, 19.486, 30.291] | 16.904 ± 5.079 [12.304, 16.052, 22.354] |
| 256 | cms | Salience Micro-Replay | 25.000 ± 0.000 [25.000, 25.000, 25.000] | 28.125 ± 8.268 [37.500, 25.000, 21.875] | 22.036 ± 4.638 [17.866, 21.211, 27.032] | 16.627 ± 3.647 [12.825, 16.959, 20.097] |
| 256 | cms | Full Sleep Uniform KL | 25.000 ± 0.000 [25.000, 25.000, 25.000] | 38.542 ± 7.864 [37.500, 31.250, 46.875] | 23.411 ± 11.548 [21.344, 13.036, 35.853] | 17.156 ± 6.445 [17.435, 10.575, 23.456] |
| 256 | tmt0 | Joint CE Online | 37.500 ± 0.000 [37.500, 37.500, 37.500] | 19.792 ± 3.608 [15.625, 21.875, 21.875] | 26.222 ± 2.402 [26.691, 23.621, 28.355] | 13.613 ± 1.382 [12.600, 13.052, 15.188] |
| 256 | tmt0 | Online | 37.500 ± 0.000 [37.500, 37.500, 37.500] | 23.958 ± 4.774 [18.750, 25.000, 28.125] | 28.168 ± 2.514 [28.868, 25.379, 30.258] | 16.130 ± 1.803 [15.169, 15.011, 18.210] |
| 256 | tmt0 | CE Replay (1:1) | 37.500 ± 0.000 [37.500, 37.500, 37.500] | 18.750 ± 3.125 [15.625, 18.750, 21.875] | 25.739 ± 2.329 [26.091, 23.255, 27.872] | 13.110 ± 1.254 [12.152, 12.647, 14.529] |
| 256 | tmt0 | Selective Rolling LwF | 37.500 ± 0.000 [37.500, 37.500, 37.500] | 22.917 ± 3.608 [18.750, 25.000, 25.000] | 26.495 ± 2.755 [27.026, 23.514, 28.946] | 14.319 ± 1.550 [13.428, 13.419, 16.109] |
| 256 | tmt0 | Salience Micro-Replay | 35.417 ± 3.608 [31.250, 37.500, 37.500] | 21.875 ± 3.125 [18.750, 25.000, 21.875] | 29.526 ± 2.421 [30.448, 26.779, 31.350] | 18.313 ± 1.916 [17.009, 17.417, 20.512] |
| 256 | tmt0 | Full Sleep Uniform KL | 37.500 ± 9.375 [46.875, 28.125, 37.500] | 15.625 ± 13.622 [0.000, 25.000, 21.875] | 24.731 ± 5.635 [31.199, 20.892, 22.101] | 13.468 ± 7.303 [21.594, 11.355, 7.454] |
| 256 | tmt1 | Joint CE Online | 29.167 ± 7.217 [25.000, 37.500, 25.000] | 17.708 ± 4.774 [12.500, 18.750, 21.875] | 25.983 ± 2.676 [26.157, 23.225, 28.568] | 13.379 ± 1.287 [12.215, 13.160, 14.761] |
| 256 | tmt1 | Online | 30.208 ± 6.505 [25.000, 28.125, 37.500] | 18.750 ± 6.250 [12.500, 18.750, 25.000] | 28.126 ± 3.054 [27.900, 25.191, 31.287] | 16.212 ± 1.765 [14.850, 15.580, 18.206] |
| 256 | tmt1 | CE Replay (1:1) | 29.167 ± 7.217 [25.000, 37.500, 25.000] | 17.708 ± 4.774 [12.500, 18.750, 21.875] | 25.838 ± 2.438 [26.107, 23.278, 28.130] | 13.200 ± 1.016 [12.381, 12.881, 14.337] |
| 256 | tmt1 | Selective Rolling LwF | 32.292 ± 6.505 [25.000, 34.375, 37.500] | 17.708 ± 4.774 [12.500, 18.750, 21.875] | 26.148 ± 4.074 [25.970, 22.165, 30.308] | 13.713 ± 2.561 [12.489, 11.994, 16.657] |
| 256 | tmt1 | Salience Micro-Replay | 36.458 ± 1.804 [34.375, 37.500, 37.500] | 18.750 ± 5.413 [12.500, 21.875, 21.875] | 29.844 ± 2.446 [29.905, 27.368, 32.259] | 18.564 ± 1.247 [17.145, 19.060, 19.487] |
| 256 | tmt1 | Full Sleep Uniform KL | 38.542 ± 20.807 [25.000, 62.500, 28.125] | 15.625 ± 5.413 [12.500, 12.500, 21.875] | 26.779 ± 5.078 [32.526, 22.898, 24.914] | 16.069 ± 5.790 [21.897, 15.994, 10.317] |
| 512 | tmt0 | Joint CE Online | 40.625 ± 17.399 [25.000, 59.375, 37.500] | 26.042 ± 4.774 [25.000, 31.250, 21.875] | 38.195 ± 4.294 [34.112, 37.800, 42.673] | 27.274 ± 3.704 [23.246, 28.044, 30.533] |
| 512 | tmt0 | Online | 36.458 ± 1.804 [34.375, 37.500, 37.500] | 29.167 ± 3.608 [31.250, 31.250, 25.000] | 37.694 ± 3.622 [33.832, 38.236, 41.014] | 29.915 ± 5.668 [24.276, 29.855, 35.612] |
| 512 | tmt0 | CE Replay (1:1) | 39.583 ± 15.729 [25.000, 56.250, 37.500] | 25.000 ± 3.125 [25.000, 28.125, 21.875] | 36.768 ± 4.707 [31.693, 37.618, 40.992] | 27.194 ± 3.908 [22.766, 28.655, 30.161] |
| 512 | tmt0 | Selective Rolling LwF | 37.500 ± 3.125 [34.375, 40.625, 37.500] | 30.208 ± 4.774 [31.250, 34.375, 25.000] | 38.272 ± 3.895 [33.813, 39.995, 41.007] | 30.206 ± 5.716 [23.826, 31.935, 34.858] |
| 512 | tmt0 | Salience Micro-Replay | 32.292 ± 6.505 [25.000, 37.500, 34.375] | 26.042 ± 4.774 [25.000, 31.250, 21.875] | 39.183 ± 3.471 [35.269, 41.887, 40.394] | 31.548 ± 4.468 [26.738, 35.567, 32.339] |
| 512 | tmt0 | Full Sleep Uniform KL | 30.208 ± 6.505 [25.000, 28.125, 37.500] | 22.917 ± 9.547 [12.500, 31.250, 25.000] | 42.802 ± 13.569 [27.142, 50.192, 51.072] | 41.587 ± 19.777 [19.709, 58.195, 46.857] |
| 512 | tmt1 | Joint CE Online | 37.500 ± 14.321 [25.000, 53.125, 34.375] | 23.958 ± 12.630 [37.500, 21.875, 12.500] | 41.142 ± 3.657 [38.726, 39.351, 45.350] | 31.346 ± 1.562 [29.999, 30.982, 33.058] |
| 512 | tmt1 | Online | 29.167 ± 7.217 [25.000, 25.000, 37.500] | 23.958 ± 11.831 [37.500, 18.750, 15.625] | 42.993 ± 3.681 [41.321, 40.445, 47.214] | 34.078 ± 4.459 [31.233, 31.784, 39.217] |
| 512 | tmt1 | CE Replay (1:1) | 36.458 ± 12.630 [25.000, 50.000, 34.375] | 20.833 ± 14.434 [37.500, 12.500, 12.500] | 41.542 ± 4.949 [39.364, 38.057, 47.207] | 31.954 ± 2.289 [30.551, 30.714, 34.596] |
| 512 | tmt1 | Selective Rolling LwF | 27.083 ± 3.608 [25.000, 25.000, 31.250] | 22.917 ± 13.010 [37.500, 18.750, 12.500] | 43.108 ± 2.732 [40.818, 42.375, 46.132] | 34.435 ± 3.492 [31.346, 33.737, 38.223] |
| 512 | tmt1 | Salience Micro-Replay | 33.333 ± 7.217 [25.000, 37.500, 37.500] | 26.042 ± 10.045 [37.500, 21.875, 18.750] | 45.041 ± 4.068 [40.631, 45.845, 48.647] | 35.839 ± 4.480 [31.293, 35.973, 40.250] |
| 512 | tmt1 | Full Sleep Uniform KL | 31.250 ± 10.825 [25.000, 43.750, 25.000] | 18.750 ± 16.536 [37.500, 12.500, 6.250] | 35.830 ± 6.505 [28.748, 37.206, 41.537] | 31.413 ± 12.973 [17.711, 33.022, 43.506] |

## Buffer and MLX memory

| Dim | Arch | Micro resident bytes | CE resident bytes | Sleep episode bytes | Micro / CE % | Micro / Sleep % | Micro MLX peak bytes | Sleep MLX peak bytes |
|---:|---|---|---|---|---|---|---|---|
| 256 | cms | 1224.000 ± 8.000 [1232.000, 1224.000, 1216.000] | 4392.000 ± 0.000 [4392.000, 4392.000, 4392.000] | 1729192.000 ± 1538.061 [1727416.000, 1730080.000, 1730080.000] | 27.869 ± 0.182 [28.051, 27.869, 27.687] | 0.071 ± 0.001 [0.071, 0.071, 0.070] | 105130874.000 ± 40188271.284 [149521134.000, 71221404.000, 94650084.000] | 101727650.000 ± 43794135.614 [148518678.000, 61722618.000, 94941654.000] |
| 256 | tmt0 | 1272.000 ± 8.000 [1280.000, 1272.000, 1264.000] | 4392.000 ± 0.000 [4392.000, 4392.000, 4392.000] | 1729192.000 ± 1538.061 [1727416.000, 1730080.000, 1730080.000] | 28.962 ± 0.182 [29.144, 28.962, 28.780] | 0.074 ± 0.001 [0.074, 0.074, 0.073] | 84192802.667 ± 7775069.485 [76471352.000, 84086652.000, 92020404.000] | 73353835.333 ± 4830928.534 [70003890.000, 78891614.000, 71166002.000] |
| 256 | tmt1 | 1248.000 ± 8.000 [1256.000, 1248.000, 1240.000] | 4392.000 ± 0.000 [4392.000, 4392.000, 4392.000] | 1729192.000 ± 1538.061 [1727416.000, 1730080.000, 1730080.000] | 28.415 ± 0.182 [28.597, 28.415, 28.233] | 0.072 ± 0.001 [0.073, 0.072, 0.072] | 122437772.000 ± 11845356.774 [109505952.000, 125045120.000, 132762244.000] | 115063040.667 ± 12006762.688 [102033434.000, 117474874.000, 125680814.000] |
| 512 | tmt0 | 1200.000 ± 8.000 [1208.000, 1200.000, 1192.000] | 4392.000 ± 0.000 [4392.000, 4392.000, 4392.000] | 1729192.000 ± 1538.061 [1727416.000, 1730080.000, 1730080.000] | 27.322 ± 0.182 [27.505, 27.322, 27.140] | 0.069 ± 0.001 [0.070, 0.069, 0.069] | 329610077.333 ± 42601554.492 [292401776.000, 320347596.000, 376080860.000] | 311516639.333 ± 85731116.204 [219569574.000, 325723410.000, 389256934.000] |
| 512 | tmt1 | 1176.000 ± 8.000 [1184.000, 1176.000, 1168.000] | 4392.000 ± 0.000 [4392.000, 4392.000, 4392.000] | 1729192.000 ± 1538.061 [1727416.000, 1730080.000, 1730080.000] | 26.776 ± 0.182 [26.958, 26.776, 26.594] | 0.068 ± 0.001 [0.069, 0.068, 0.068] | 441942372.000 ± 14942362.205 [434017364.000, 432631976.000, 459177776.000] | 433287512.667 ± 15362999.462 [443836654.000, 440364398.000, 415661486.000] |

| Dim | Arch | Method | Process-wide MLX peak active bytes |
|---:|---|---|---|
| 256 | cms | Joint CE Online | 88591826.667 ± 31952252.152 [124334404.000, 62796048.000, 78645028.000] |
| 256 | cms | Online | 88546474.667 ± 31876069.959 [124198248.000, 62796124.000, 78645052.000] |
| 256 | cms | CE Replay (1:1) | 96520354.667 ± 31923922.355 [132221872.000, 70720504.000, 86618688.000] |
| 256 | cms | Selective Rolling LwF | 103836482.667 ± 33270550.747 [141977188.000, 80779340.000, 88752920.000] |
| 256 | cms | Salience Micro-Replay | 105130874.000 ± 40188271.284 [149521134.000, 71221404.000, 94650084.000] |
| 256 | cms | Full Sleep Uniform KL | 101727650.000 ± 43794135.614 [148518678.000, 61722618.000, 94941654.000] |
| 256 | tmt0 | Joint CE Online | 68624300.000 ± 7685591.610 [60881580.000, 68739860.000, 76251460.000] |
| 256 | tmt0 | Online | 68730298.667 ± 7850490.820 [60790880.000, 68911284.000, 76488732.000] |
| 256 | tmt0 | CE Replay (1:1) | 76399990.667 ± 7679102.964 [68663380.000, 76516328.000, 84020264.000] |
| 256 | tmt0 | Selective Rolling LwF | 76933149.333 ± 7856138.442 [69078532.000, 76930108.000, 84790808.000] |
| 256 | tmt0 | Salience Micro-Replay | 84192802.667 ± 7775069.485 [76471352.000, 84086652.000, 92020404.000] |
| 256 | tmt0 | Full Sleep Uniform KL | 73353835.333 ± 4830928.534 [70003890.000, 78891614.000, 71166002.000] |
| 256 | tmt1 | Joint CE Online | 109466290.667 ± 7727663.571 [101735784.000, 109471980.000, 117191108.000] |
| 256 | tmt1 | Online | 117219762.667 ± 7776397.518 [109423916.000, 117258808.000, 124976564.000] |
| 256 | tmt1 | CE Replay (1:1) | 117252621.333 ± 7726837.965 [109522604.000, 117258984.000, 124976276.000] |
| 256 | tmt1 | Selective Rolling LwF | 125516292.000 ± 7743024.428 [117737564.000, 125588200.000, 133223112.000] |
| 256 | tmt1 | Salience Micro-Replay | 122437772.000 ± 11845356.774 [109505952.000, 125045120.000, 132762244.000] |
| 256 | tmt1 | Full Sleep Uniform KL | 115063040.667 ± 12006762.688 [102033434.000, 117474874.000, 125680814.000] |
| 512 | tmt0 | Joint CE Online | 273136062.667 ± 59012520.821 [206923616.000, 292299132.000, 320185440.000] |
| 512 | tmt0 | Online | 282272122.667 ± 42264100.094 [236198508.000, 291374416.000, 319243444.000] |
| 512 | tmt0 | CE Replay (1:1) | 300826786.667 ± 58225901.738 [235604040.000, 319304844.000, 347571476.000] |
| 512 | tmt0 | Selective Rolling LwF | 307888256.000 ± 42208717.439 [264190592.000, 311043200.000, 348430976.000] |
| 512 | tmt0 | Salience Micro-Replay | 329610077.333 ± 42601554.492 [292401776.000, 320347596.000, 376080860.000] |
| 512 | tmt0 | Full Sleep Uniform KL | 311516639.333 ± 85731116.204 [219569574.000, 325723410.000, 389256934.000] |
| 512 | tmt1 | Joint CE Online | 376088930.667 ± 27429906.034 [349922768.000, 373715664.000, 404628360.000] |
| 512 | tmt1 | Online | 402015258.667 ± 25204766.243 [376517052.000, 402612764.000, 426915960.000] |
| 512 | tmt1 | CE Replay (1:1) | 404489918.667 ± 27358799.776 [377853068.000, 403099076.000, 432517612.000] |
| 512 | tmt1 | Selective Rolling LwF | 434158761.333 ± 26259702.326 [408022208.000, 433914172.000, 460539904.000] |
| 512 | tmt1 | Salience Micro-Replay | 441942372.000 ± 14942362.205 [434017364.000, 432631976.000, 459177776.000] |
| 512 | tmt1 | Full Sleep Uniform KL | 433287512.667 ± 15362999.462 [443836654.000, 440364398.000, 415661486.000] |

During held-out execution, a one-second process-name sampler recorded 496 samples: 496 included another Python-named process, and 145 included a Metal/MTL-named process. Names do not show GPU usage or establish whether the other processes competed for the GPU; wall times are not isolated throughput measurements.

Full Metal pytest: 294 passed, 0 failed, 0 skipped in 66.44 seconds. Three ancestor commits (`e50a855`, `f9e217d`, `84cfb17`) contain `.local` author metadata and require an owner-authorized squash before an upstream PR. The sprint commits use the requested noreply identity.

Claude audit `R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI` reviewed `045fb0266cd9689a65d6f95c1e30a4bb5c49ba95` and returned `NEEDS FIXES` (0 critical or high, 1 medium, 3 low). Its Host R WSL1 CPU run reported `1 failed, 293 passed in 296.43s`. The held-out marker test now simulates Metal availability at the CLI gate so it can exercise the second-attempt rejection on CPU.

## Artifacts and reproduction

The held-out command checked that HEAD equaled the freeze and the tracked tree was clean before and after evaluation. An ignored marker prevents a second attempt in the same worktree. The artifacts are untracked under git-ignored `runs/`.

The calibration commands used `tee` to copy their JSONL output to the corresponding `.log` files. Each of the `calibration-1536` and `calibration-lr-001` pairs therefore contains identical bytes and shares a SHA-256 digest.

SHA-256:

- `benchmark-pid.txt`: `2f3c3019c1b44cf8b97b34faa9121ae6d503532df9c12066ff12e0b63dc06f60`
- `calibration-1536.jsonl`: `6a50e98b347a7bb0f357303c4f3822f20a4b1098600981979fa55dd3f589b761`
- `calibration-1536.log`: `6a50e98b347a7bb0f357303c4f3822f20a4b1098600981979fa55dd3f589b761`
- `calibration-lr-001.jsonl`: `6a82e5d144535d2545d284ffca717abf0f71af357c90e90eeef83725b4ec140c`
- `calibration-lr-001.log`: `6a82e5d144535d2545d284ffca717abf0f71af357c90e90eeef83725b4ec140c`
- `dev-harness.jsonl`: `10d9867fb576bf30e79656e7cd7ad5b99db19791519904c80356b7fd161610d2`
- `dev-harness.log`: `f21c442e81243d62fea773280908fa96e2c2c1ac5ec049ed83ae0312cf39db81`
- `dev_harness.py`: `981f9da4fc8a1580019da1211fb742506240cf0b10fb556c78b1a5b2a3677dcc`
- `heldout-started`: `e38c0532ebf1671d36d2f648563ea70b18c54aff5ffa435abb9c67ba6b79cf96`
- `heldout.jsonl`: `e1be347fa47625cbece94427546b0449fbfd7bd52d0eeffa7457c4192e8a1265`
- `heldout.log`: `96ed5776679e40da991d8906307e5dc1f4684bdf20e7fc3af5ec558768436ae6`
- `pilot.log`: `dfb91a9c74b322fcd1d713501c15c1a48d28d6b5e235513efe4fc524a3f5f39e`
- `pilot.py`: `6469143830a10e5fbda97954cd21241dd68a8208411039f222abc63c62c41f79`
- `process-samples.txt`: `a0f61525e593e1b111f1891ca07ed8e24a98d7fa4e260bbeac124aee4237d78d`
- `pytest-postfreeze.log`: `e0e01fcf10db26082482572940e5b1dc69a7105cb589c4564c968ba90c777b77`
- `pytest-prefreeze.log`: `2f0a203653b3914313d8070fd091b8d4294524e668394ce648d81a6aa0d0f909`
- `render_report.py`: `b1d7626587f91846c0f5bb93a8cd8a87fe9c93b9e6b988add744b3b7de45ff01`
- `run-heldout.sh`: `32f450d4b427b28a24d466fcaaef70cc2d06eabd40c6991b8478c753e2285a2b`
- `weighted-11-256.log`: `cba610c296508a842634eebdb60be10d8ba8e67e05608d1980505ef38d02fde3`
- `weighted-11-512.log`: `d084acb52c8c500c7b9ba2f25fc6a843daf8dd41f923a0f1924bf057103aa1be`
- `weighted-22-256.log`: `f0deda76156dcfb0f8db45c722ff1e8fb1049cf97c775087e0fa820d978b260a`
- `weighted-22-512.log`: `7e643e62f3c406e1568f9ebd171c4239803cf92251f17f6b5bdd96d62276824f`
- `weighted_pilot.py`: `03b958f80acf45ae2efdb2d84bf2daea1c396f6b35db57d599523b8d71b1e3d4`

From a fresh worktree at the clean freeze commit, in a native Apple Silicon Python environment with MLX and test dependencies:

```sh
mkdir -p runs/strong-t0
freeze=32467c134ae984dc53c2a80e52b6a272a4c4a303
PYTHONPATH=src python -m tmt.runtime.strong_temporal_wiki --output runs/strong-t0/heldout.jsonl --freeze "$freeze"
PYTHONPATH=src python -c 'import mlx.core as mx, pytest; assert mx.default_device() == mx.gpu and mx.metal.is_available(); raise SystemExit(pytest.main(["-q"]))'
```
