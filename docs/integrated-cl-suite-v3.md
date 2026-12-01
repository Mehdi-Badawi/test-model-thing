# Multi-Night Epoch-Matched Unified CL Suite v3

The five unseen seeds were `99`, `110`, `121`, `132`, and `143`. The Host R WSL CPU run used Python 3.14.4 and MLX CPU 0.32.5. The code was frozen at `00519e51a2e32b96d342acfaee913e2560d27da4` over v2 base `9cb60183f1a7c2cb4861b482e9f7def2cee71d12` after full pytest reported `260 passed in 343.48s (0:05:43)`. The five seed shards ran concurrently for 3,560 seconds. The matrix contains 455 distinct trajectories and 3,640 measured adaptation nights. All 520 modular-adapter nights had an exact `0.0` maximum absolute detach logit delta and unchanged base parameters and optimizer step.

## M1 and the three budgets

The 16-step view keeps the v2 optimizer budget. The one- and two-epoch views give every method the specified number of exposures to **each** of the 64 incoming documents per night. A document has 16 next-byte targets including the stop target, so one shift epoch is 1,024 shift targets. Each optimizer update has 16 lanes by eight targets. The scheduler checks individual exposure counts and the trainer checks actual optimizer steps and replay targets.

| Method family | 16-step shift epochs | 16-step shift / replay documents | 1-epoch steps | 2-epoch steps |
| --- | ---: | ---: | ---: | ---: |
| Online, Plain LwF, Selective Rolling LwF | 2 | 128 / 0 | 8 | 16 |
| 1:1 CE Replay, Uniform KL | 1 | 64 / 64 | 16 | 32 |
| 10%-Buffer Streaming Hybrid | 1.609375 | 103 / 25 | 10 | 20 |

The 16-step view uses 2,048 optimized targets for every method. In the two exposure-matched views, the three method families use respectively 1,024, 2,048, and 1,280 total targets at one epoch and 2,048, 4,096, and 2,560 at two epochs. Replay lanes are part of those totals. The Hybrid replays 16 historical documents per 64 optimized shift documents in complete five-batch cycles with historical lane counts `3, 3, 3, 3, 4`. The 16-step Hybrid uses one such cycle and the first three batches of a second. It repeats all 32 Save documents and the first seven Read documents. Matching both step and document exposure within one comparison would require changing the replay mix or batch shape. Identical method budgets share a trajectory. The epoch-matched comparisons leave variation in optimizer steps, replay content, and wake compute. The nightly optimizer step and target counts are checked during training. The report flags summarize successful completion of those checks.

## Stream and methods

- The five architectures use dimension 128 and two layers. Each configuration starts with 32 optimizer updates on the two warmup cohorts. Each subsequent night introduces 16 facts and revises 16 facts. Odd nights revise the mutable warmup cohort and even nights revise the preceding night's new cohort. The 16 stable warmup facts stay fixed. Each current fact appears once in a Save document and once in a Read document. The probe template starts with Rave by design and tests transfer to different wording for the same synthetic facts. Night 4 is the prefix of the same run measured again at night 8.
- Online uses current CE. CE Replay uses current and historical CE. Replay and Uniform KL draw from the same deterministic, fixed-capacity reservoir of 64 documents sampled from all prior arrivals. A historical document enters the arrival stream once regardless of the number of optimizer epochs. The reservoir can retain earlier values for facts later revised.
- Uniform KL adds unit-weight wake-teacher and arrival KL on every optimized target. It captures historical documents and the current night in separate wake passes from the pre-night model, resetting the fast decoder between passes. Each pass counts one wake visit per document and leaves the optimizer step unchanged.
- Plain LwF anchors to the warmup model. Selective Rolling LwF anchors to the pre-night model and attenuates KL using the v2 observed-target opposition mask with gamma 2. Both use unit KL weight.
- The Hybrid keeps a six-document reservoir (9.375% of 64 slots) with the FP16 wake-teacher logits recorded at arrival. It optimizes CE, wake-teacher KL at weight 0.5, and mean warmup and rolling anchor KL at temperature 0.5 with weight `4 × T²`. The warmup and rolling anchors share the initial reference at N1. Its replay lane share is 20% over a complete cycle. In the one-epoch view, it reads the six historical slots three, three, three, three, two, and two times in reservoir slot order.
- Both variants share TMT0's warmup settings and initialization. The K=8 configuration truncates adaptation gradients at window boundaries. The modular configuration freezes the warmup base and updates a single rank-8 decoder residual per trajectory. Its pre-night wake model and rolling teacher include the corresponding adapter. Detachment checks all returned logits on the held-out prefixes against the frozen warmup base at each night.

## Scoring and bytes

Latest recall is four-choice accuracy over all facts seen through the reporting night, with a 25% uniform-guessing baseline. Retained recall excludes the current night's new and revised facts and includes previously revised facts when they are outside the current shift. New and updated recall use their respective current cohorts. Obsolete recall counts current revision probes whose top choice is the immediately superseded code. Reversal counts paired increases from a strictly obsolete-favoring pre-night margin to a strictly replacement-favoring post-night margin and divides by the pre-night obsolete-favoring count. This denominator can differ by method and seed. Undefined per-seed rates are omitted from the mean and shown by the reported sample size. The results are descriptive across five paired synthetic seeds.

Parameter bytes count base weights and any adapter tensors. The largest total parameter count is 3.09% above the smallest. In the modular configuration only 3,080 parameters, or 12,320 bytes, are optimized. Buffer bytes count the packed historical payload at the start of a night. Replay and Uniform KL persist 1,024 bytes of documents. The Hybrid persists 49,440 bytes of documents and FP16 logits. Its 9.375% capacity refers to document slots. Anchor bytes count the logical payload of frozen slow teacher weights and any residual tensors, excluding teacher recurrent states. The shared frozen base appears once in the adapter Hybrid's two-teacher payload, even though those weights also belong to the active model. Wake-anchor bytes count the episode-logit tensors used by the optimizer during the night, including copies of the Hybrid's historical logits already represented in Buffer B. Read each byte column separately. Raw JSON also records active-model recurrent, optimizer, and fast-decoder tensors. It counts wake targets separately from optimizer targets. Per-night time excludes scoring and the Hybrid's initial calibration wake, which is included in total runtime. The byte measurements describe payloads and exclude allocator overhead, Python containers, and peak workspace.

## What changes under matched exposure

At 8N, averaging the seven configurations equally, Online led CE Replay on revised-fact recall in the 16-step view (45.00% versus 33.21%). CE Replay reached 49.64% with both methods on two shift epochs, compared with 45.00% for Online. Mean latest recall for CE Replay was 37.32% in the 16-step view and 41.52% at two shift epochs. Uniform KL rose from 35.79% to 39.11% over the same comparison. In both replay methods the extra shift epoch also adds a historical replay epoch and 16 optimizer steps. The measured changes capture that combined budget increase.

## Latest recall by architecture and method

Cells show the mean percentage at **4N / 8N** across the five unseen seeds.

### 16 steps

| Architecture | Online | 1:1 CE Replay | Uniform KL | Plain LwF | Selective Rolling LwF | 10%-Buffer Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | 41.88 / 38.38 | 42.29 / 40.88 | 32.92 / 39.25 | 38.54 / 37.38 | 46.25 / 38.25 | 37.50 / 37.75 |
| tmt1 | 44.58 / 38.12 | 41.46 / 39.50 | 34.58 / 38.00 | 37.50 / 37.12 | 47.92 / 38.88 | 35.42 / 39.38 |
| gdn | 38.96 / 31.75 | 38.75 / 35.62 | 35.00 / 31.25 | 35.21 / 35.62 | 36.67 / 32.62 | 31.25 / 32.38 |
| cms | 37.50 / 33.50 | 35.83 / 35.12 | 32.50 / 33.50 | 36.04 / 36.75 | 38.33 / 35.75 | 32.71 / 34.50 |
| titans | 40.42 / 32.25 | 37.71 / 35.12 | 37.50 / 34.50 | 37.71 / 34.38 | 39.38 / 36.00 | 32.50 / 34.88 |
| TMT0 + TBPTT (K=8) | 41.46 / 37.62 | 42.50 / 40.88 | 33.33 / 39.38 | 38.54 / 36.88 | 46.46 / 37.88 | 37.50 / 37.25 |
| TMT0 + Modular Adapter | 33.12 / 37.00 | 31.04 / 34.12 | 31.25 / 34.62 | 35.62 / 36.38 | 33.54 / 36.38 | 30.62 / 35.75 |

### 1 shift epoch

| Architecture | Online | 1:1 CE Replay | Uniform KL | Plain LwF | Selective Rolling LwF | 10%-Buffer Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | 37.71 / 35.88 | 42.29 / 40.88 | 32.92 / 39.25 | 37.08 / 35.88 | 38.33 / 36.25 | 35.00 / 37.50 |
| tmt1 | 36.46 / 35.25 | 41.46 / 39.50 | 34.58 / 38.00 | 36.67 / 36.62 | 37.08 / 36.25 | 34.58 / 37.38 |
| gdn | 34.17 / 31.62 | 38.75 / 35.62 | 35.00 / 31.25 | 31.04 / 30.12 | 36.67 / 32.12 | 29.38 / 31.38 |
| cms | 35.83 / 30.25 | 35.83 / 35.12 | 32.50 / 33.50 | 32.08 / 32.38 | 36.25 / 32.00 | 31.46 / 35.25 |
| titans | 36.25 / 33.25 | 37.71 / 35.12 | 37.50 / 34.50 | 34.79 / 35.25 | 38.33 / 35.25 | 32.92 / 34.12 |
| TMT0 + TBPTT (K=8) | 38.96 / 35.62 | 42.50 / 40.88 | 33.33 / 39.38 | 37.71 / 35.88 | 37.71 / 36.38 | 34.38 / 38.00 |
| TMT0 + Modular Adapter | 33.75 / 32.50 | 31.04 / 34.12 | 31.25 / 34.62 | 30.83 / 36.25 | 31.88 / 33.50 | 33.54 / 34.62 |

### 2 shift epochs

| Architecture | Online | 1:1 CE Replay | Uniform KL | Plain LwF | Selective Rolling LwF | 10%-Buffer Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | 41.88 / 38.38 | 53.54 / 47.75 | 47.92 / 44.75 | 38.54 / 37.38 | 46.25 / 38.25 | 36.88 / 40.00 |
| tmt1 | 44.58 / 38.12 | 52.92 / 47.75 | 46.04 / 45.00 | 37.50 / 37.12 | 47.92 / 38.88 | 37.29 / 39.62 |
| gdn | 38.96 / 31.75 | 41.67 / 37.88 | 34.58 / 34.62 | 35.21 / 35.62 | 36.67 / 32.62 | 35.00 / 35.12 |
| cms | 37.50 / 33.50 | 41.88 / 38.88 | 40.00 / 35.62 | 36.04 / 36.75 | 38.33 / 35.75 | 36.25 / 35.38 |
| titans | 40.42 / 32.25 | 40.62 / 34.12 | 39.79 / 33.88 | 37.71 / 34.38 | 39.38 / 36.00 | 32.92 / 34.75 |
| TMT0 + TBPTT (K=8) | 41.46 / 37.62 | 53.12 / 48.25 | 47.71 / 44.38 | 38.54 / 36.88 | 46.46 / 37.88 | 36.88 / 40.12 |
| TMT0 + Modular Adapter | 33.12 / 37.00 | 36.25 / 36.00 | 34.38 / 35.50 | 35.62 / 36.38 | 33.54 / 36.38 | 32.71 / 37.50 |

## Highest observed mean latest recall

| Horizon | Budget | Architecture | Method | Latest recall % |
| --- | --- | --- | --- | ---: |
| 4N | 16 steps | tmt1 | Selective Rolling LwF | 47.92 |
| 4N | 1 shift epoch | TMT0 + TBPTT (K=8) | 1:1 CE Replay | 42.50 |
| 4N | 2 shift epochs | tmt0 | 1:1 CE Replay | 53.54 |
| 8N | 16 steps | tmt0 | 1:1 CE Replay | 40.88 |
| 8N | 16 steps | TMT0 + TBPTT (K=8) | 1:1 CE Replay | 40.88 |
| 8N | 1 shift epoch | tmt0 | 1:1 CE Replay | 40.88 |
| 8N | 1 shift epoch | TMT0 + TBPTT (K=8) | 1:1 CE Replay | 40.88 |
| 8N | 2 shift epochs | TMT0 + TBPTT (K=8) | 1:1 CE Replay | 48.25 |

## Full endpoint results

Scores are mean ± sample standard deviation across seeds. Byte and update columns give exact per-night counts.

### 4N · 16 steps

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 41.88 ± 2.80 (n=5) | 33.75 ± 5.70 (n=5) | 61.25 ± 12.02 (n=5) | 55.00 ± 11.18 (n=5) | 22.50 ± 10.46 (n=5) | 63.50 ± 12.60 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 | 1:1 CE Replay | 42.29 ± 5.08 (n=5) | 43.44 ± 5.23 (n=5) | 41.25 ± 7.13 (n=5) | 38.75 ± 8.15 (n=5) | 31.25 ± 12.50 (n=5) | 31.88 ± 15.05 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 | Uniform KL | 32.92 ± 3.58 (n=5) | 33.75 ± 3.92 (n=5) | 33.75 ± 12.18 (n=5) | 28.75 ± 5.59 (n=5) | 33.75 ± 11.35 (n=5) | 25.08 ± 10.02 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 | Plain LwF | 38.54 ± 4.83 (n=5) | 35.31 ± 0.86 (n=5) | 45.00 ± 10.27 (n=5) | 45.00 ± 23.96 (n=5) | 17.50 ± 13.55 (n=5) | 54.04 ± 18.40 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | Selective Rolling LwF | 46.25 ± 4.33 (n=5) | 42.81 ± 3.60 (n=5) | 56.25 ± 15.93 (n=5) | 50.00 ± 18.75 (n=5) | 32.50 ± 13.55 (n=5) | 48.90 ± 17.92 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 37.50 ± 1.04 (n=5) | 34.06 ± 4.34 (n=5) | 46.25 ± 7.13 (n=5) | 42.50 ± 18.43 (n=5) | 15.00 ± 9.48 (n=5) | 44.00 ± 14.34 (n=5) | 398340 | 49440 | 796680 | 575680 | 16 | 1.60938 | — |
| tmt1 | Online | 44.58 ± 2.49 (n=5) | 39.06 ± 5.18 (n=5) | 55.00 ± 14.92 (n=5) | 56.25 ± 6.25 (n=5) | 15.00 ± 11.35 (n=5) | 63.31 ± 12.57 (n=5) | 401412 | 0 | 0 | 0 | 16 | 2 | — |
| tmt1 | 1:1 CE Replay | 41.46 ± 6.52 (n=5) | 43.44 ± 6.57 (n=5) | 36.25 ± 6.85 (n=5) | 38.75 ± 10.27 (n=5) | 31.25 ± 9.88 (n=5) | 40.11 ± 22.42 (n=5) | 401412 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt1 | Uniform KL | 34.58 ± 2.00 (n=5) | 35.31 ± 3.60 (n=5) | 33.75 ± 10.46 (n=5) | 32.50 ± 2.80 (n=5) | 31.25 ± 8.84 (n=5) | 31.00 ± 18.18 (n=5) | 401412 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt1 | Plain LwF | 37.50 ± 3.12 (n=5) | 31.88 ± 3.42 (n=5) | 50.00 ± 11.69 (n=5) | 47.50 ± 21.01 (n=5) | 18.75 ± 17.12 (n=5) | 53.83 ± 19.06 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | Selective Rolling LwF | 47.92 ± 3.61 (n=5) | 43.75 ± 5.85 (n=5) | 57.50 ± 16.18 (n=5) | 55.00 ± 11.18 (n=5) | 25.00 ± 11.69 (n=5) | 55.91 ± 11.19 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 35.42 ± 2.44 (n=5) | 32.19 ± 5.48 (n=5) | 45.00 ± 8.15 (n=5) | 38.75 ± 14.92 (n=5) | 20.00 ± 11.18 (n=5) | 38.30 ± 17.91 (n=5) | 401412 | 49440 | 802824 | 575680 | 16 | 1.60938 | — |
| gdn | Online | 38.96 ± 6.36 (n=5) | 32.19 ± 3.24 (n=5) | 56.25 ± 13.26 (n=5) | 48.75 ± 18.43 (n=5) | 22.50 ± 7.13 (n=5) | 60.17 ± 22.63 (n=5) | 400404 | 0 | 0 | 0 | 16 | 2 | — |
| gdn | 1:1 CE Replay | 38.75 ± 3.86 (n=5) | 36.56 ± 4.22 (n=5) | 37.50 ± 9.88 (n=5) | 48.75 ± 8.15 (n=5) | 20.00 ± 8.15 (n=5) | 63.29 ± 12.73 (n=5) | 400404 | 1024 | 0 | 0 | 16 | 1 | — |
| gdn | Uniform KL | 35.00 ± 2.72 (n=5) | 33.44 ± 1.78 (n=5) | 41.25 ± 12.18 (n=5) | 35.00 ± 12.18 (n=5) | 26.25 ± 14.25 (n=5) | 54.07 ± 14.26 (n=5) | 400404 | 1024 | 0 | 2105344 | 16 | 1 | — |
| gdn | Plain LwF | 35.21 ± 5.18 (n=5) | 28.75 ± 3.60 (n=5) | 52.50 ± 15.05 (n=5) | 43.75 ± 8.84 (n=5) | 25.00 ± 9.88 (n=5) | 48.99 ± 18.34 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | Selective Rolling LwF | 36.67 ± 5.07 (n=5) | 32.19 ± 4.07 (n=5) | 43.75 ± 15.31 (n=5) | 47.50 ± 15.69 (n=5) | 22.50 ± 10.46 (n=5) | 48.61 ± 20.87 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | 10%-Buffer Streaming Hybrid | 31.25 ± 4.60 (n=5) | 30.00 ± 4.34 (n=5) | 35.00 ± 11.35 (n=5) | 32.50 ± 8.15 (n=5) | 26.25 ± 9.27 (n=5) | 31.68 ± 13.82 (n=5) | 400404 | 49440 | 800808 | 575680 | 16 | 1.60938 | — |
| cms | Online | 37.50 ± 7.97 (n=5) | 31.88 ± 6.86 (n=5) | 55.00 ± 8.15 (n=5) | 42.50 ± 17.90 (n=5) | 31.25 ± 15.31 (n=5) | 57.70 ± 17.21 (n=5) | 404532 | 0 | 0 | 0 | 16 | 2 | — |
| cms | 1:1 CE Replay | 35.83 ± 2.72 (n=5) | 34.06 ± 3.73 (n=5) | 38.75 ± 9.27 (n=5) | 40.00 ± 7.13 (n=5) | 30.00 ± 8.15 (n=5) | 44.44 ± 12.83 (n=5) | 404532 | 1024 | 0 | 0 | 16 | 1 | — |
| cms | Uniform KL | 32.50 ± 2.89 (n=5) | 31.88 ± 1.78 (n=5) | 35.00 ± 9.48 (n=5) | 32.50 ± 8.15 (n=5) | 31.25 ± 7.65 (n=5) | 36.51 ± 25.67 (n=5) | 404532 | 1024 | 0 | 2105344 | 16 | 1 | — |
| cms | Plain LwF | 36.04 ± 5.19 (n=5) | 32.50 ± 3.73 (n=5) | 42.50 ± 8.15 (n=5) | 43.75 ± 13.98 (n=5) | 21.25 ± 9.48 (n=5) | 57.38 ± 18.95 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | Selective Rolling LwF | 38.33 ± 8.94 (n=5) | 34.69 ± 8.37 (n=5) | 48.75 ± 12.02 (n=5) | 42.50 ± 14.92 (n=5) | 26.25 ± 12.02 (n=5) | 60.57 ± 14.27 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | 10%-Buffer Streaming Hybrid | 32.71 ± 6.14 (n=5) | 30.00 ± 7.28 (n=5) | 41.25 ± 5.59 (n=5) | 35.00 ± 9.48 (n=5) | 20.00 ± 5.23 (n=5) | 31.30 ± 15.96 (n=5) | 404532 | 49440 | 809064 | 575680 | 16 | 1.60938 | — |
| titans | Online | 40.42 ± 3.49 (n=5) | 40.62 ± 3.49 (n=5) | 43.75 ± 8.84 (n=5) | 36.25 ± 15.56 (n=5) | 36.25 ± 23.55 (n=5) | 38.64 ± 21.40 (n=5) | 398364 | 0 | 0 | 0 | 16 | 2 | — |
| titans | 1:1 CE Replay | 37.71 ± 3.93 (n=5) | 39.69 ± 5.01 (n=5) | 31.25 ± 4.42 (n=5) | 36.25 ± 12.81 (n=5) | 30.00 ± 6.85 (n=5) | 34.17 ± 10.96 (n=5) | 398364 | 1024 | 0 | 0 | 16 | 1 | — |
| titans | Uniform KL | 37.50 ± 4.83 (n=5) | 38.75 ± 5.78 (n=5) | 31.25 ± 4.42 (n=5) | 38.75 ± 12.02 (n=5) | 25.00 ± 6.25 (n=5) | 42.71 ± 18.65 (n=5) | 398364 | 1024 | 0 | 2105344 | 16 | 1 | — |
| titans | Plain LwF | 37.71 ± 1.71 (n=5) | 35.62 ± 4.04 (n=5) | 40.00 ± 5.59 (n=5) | 43.75 ± 13.98 (n=5) | 26.25 ± 12.81 (n=5) | 39.53 ± 17.96 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | Selective Rolling LwF | 39.38 ± 2.80 (n=5) | 38.75 ± 2.57 (n=5) | 43.75 ± 11.69 (n=5) | 37.50 ± 13.26 (n=5) | 37.50 ± 13.26 (n=5) | 35.94 ± 10.28 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | 10%-Buffer Streaming Hybrid | 32.50 ± 3.24 (n=5) | 29.38 ± 3.39 (n=5) | 37.50 ± 4.42 (n=5) | 40.00 ± 10.46 (n=5) | 23.75 ± 13.55 (n=5) | 31.33 ± 19.18 (n=5) | 398364 | 49440 | 796728 | 575680 | 16 | 1.60938 | — |
| tmt0 + TBPTT (K=8) | Online | 41.46 ± 3.64 (n=5) | 33.12 ± 5.68 (n=5) | 61.25 ± 12.02 (n=5) | 55.00 ± 9.27 (n=5) | 23.75 ± 9.27 (n=5) | 62.38 ± 11.22 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 42.50 ± 5.38 (n=5) | 43.75 ± 5.30 (n=5) | 41.25 ± 7.13 (n=5) | 38.75 ± 8.15 (n=5) | 31.25 ± 13.26 (n=5) | 33.55 ± 17.78 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 33.33 ± 3.04 (n=5) | 33.75 ± 2.61 (n=5) | 33.75 ± 12.18 (n=5) | 31.25 ± 4.42 (n=5) | 32.50 ± 6.85 (n=5) | 33.28 ± 7.73 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 38.54 ± 4.54 (n=5) | 36.25 ± 1.71 (n=5) | 42.50 ± 9.27 (n=5) | 43.75 ± 22.96 (n=5) | 18.75 ± 11.69 (n=5) | 56.78 ± 15.78 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 46.46 ± 6.06 (n=5) | 43.44 ± 6.19 (n=5) | 56.25 ± 15.93 (n=5) | 48.75 ± 16.18 (n=5) | 30.00 ± 12.81 (n=5) | 51.90 ± 9.38 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 37.50 ± 1.95 (n=5) | 33.75 ± 5.59 (n=5) | 46.25 ± 10.46 (n=5) | 43.75 ± 21.19 (n=5) | 16.25 ± 11.35 (n=5) | 42.00 ± 18.59 (n=5) | 398340 | 49440 | 796680 | 575680 | 16 | 1.60938 | — |
| tmt0 + Modular Adapter | Online | 33.12 ± 5.12 (n=5) | 30.62 ± 6.01 (n=5) | 43.75 ± 12.50 (n=5) | 32.50 ± 2.80 (n=5) | 30.00 ± 5.23 (n=5) | 46.57 ± 4.80 (n=5) | 410660 | 0 | 0 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 31.04 ± 3.78 (n=5) | 30.94 ± 4.19 (n=5) | 28.75 ± 9.48 (n=5) | 33.75 ± 5.59 (n=5) | 20.00 ± 8.15 (n=5) | 33.27 ± 25.92 (n=5) | 410660 | 1024 | 0 | 0 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 31.25 ± 4.17 (n=5) | 32.19 ± 4.07 (n=5) | 31.25 ± 7.65 (n=5) | 27.50 ± 9.48 (n=5) | 21.25 ± 7.13 (n=5) | 25.81 ± 13.58 (n=5) | 410660 | 1024 | 0 | 2105344 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 35.62 ± 3.93 (n=5) | 33.12 ± 6.94 (n=5) | 42.50 ± 8.15 (n=5) | 38.75 ± 12.81 (n=5) | 17.50 ± 12.02 (n=5) | 42.16 ± 26.57 (n=5) | 410660 | 0 | 398340 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 33.54 ± 5.63 (n=5) | 31.25 ± 6.35 (n=5) | 42.50 ± 10.27 (n=5) | 33.75 ± 14.39 (n=5) | 26.25 ± 5.23 (n=5) | 42.76 ± 22.42 (n=5) | 410660 | 0 | 410660 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 30.62 ± 4.27 (n=5) | 29.69 ± 8.91 (n=5) | 33.75 ± 8.39 (n=5) | 31.25 ± 15.93 (n=5) | 20.00 ± 11.18 (n=5) | 20.67 ± 18.59 (n=5) | 410660 | 49440 | 410660 | 575680 | 16 | 1.60938 | 0.0 |

### 4N · 1 shift epoch

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 37.71 ± 2.70 (n=5) | 39.69 ± 3.24 (n=5) | 37.50 ± 6.25 (n=5) | 30.00 ± 12.81 (n=5) | 40.00 ± 12.96 (n=5) | 26.21 ± 8.75 (n=5) | 398340 | 0 | 0 | 0 | 8 | 1 | — |
| tmt0 | 1:1 CE Replay | 42.29 ± 5.08 (n=5) | 43.44 ± 5.23 (n=5) | 41.25 ± 7.13 (n=5) | 38.75 ± 8.15 (n=5) | 31.25 ± 12.50 (n=5) | 31.88 ± 15.05 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 | Uniform KL | 32.92 ± 3.58 (n=5) | 33.75 ± 3.92 (n=5) | 33.75 ± 12.18 (n=5) | 28.75 ± 5.59 (n=5) | 33.75 ± 11.35 (n=5) | 25.08 ± 10.02 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 | Plain LwF | 37.08 ± 4.69 (n=5) | 36.56 ± 7.70 (n=5) | 35.00 ± 9.48 (n=5) | 41.25 ± 18.54 (n=5) | 25.00 ± 18.22 (n=5) | 30.98 ± 24.71 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 | Selective Rolling LwF | 38.33 ± 2.38 (n=5) | 42.19 ± 4.94 (n=5) | 36.25 ± 8.15 (n=5) | 25.00 ± 17.68 (n=5) | 47.50 ± 18.54 (n=5) | 24.54 ± 12.87 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 35.00 ± 5.64 (n=5) | 33.44 ± 3.60 (n=5) | 40.00 ± 9.48 (n=5) | 36.25 ± 14.92 (n=5) | 25.00 ± 15.31 (n=5) | 23.22 ± 10.63 (n=5) | 398340 | 49440 | 796680 | 575680 | 10 | 1 | — |
| tmt1 | Online | 36.46 ± 5.00 (n=5) | 39.69 ± 5.13 (n=5) | 32.50 ± 9.27 (n=5) | 27.50 ± 12.96 (n=5) | 43.75 ± 9.88 (n=5) | 39.96 ± 15.53 (n=5) | 401412 | 0 | 0 | 0 | 8 | 1 | — |
| tmt1 | 1:1 CE Replay | 41.46 ± 6.52 (n=5) | 43.44 ± 6.57 (n=5) | 36.25 ± 6.85 (n=5) | 38.75 ± 10.27 (n=5) | 31.25 ± 9.88 (n=5) | 40.11 ± 22.42 (n=5) | 401412 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt1 | Uniform KL | 34.58 ± 2.00 (n=5) | 35.31 ± 3.60 (n=5) | 33.75 ± 10.46 (n=5) | 32.50 ± 2.80 (n=5) | 31.25 ± 8.84 (n=5) | 31.00 ± 18.18 (n=5) | 401412 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt1 | Plain LwF | 36.67 ± 3.41 (n=5) | 38.75 ± 4.34 (n=5) | 31.25 ± 15.93 (n=5) | 33.75 ± 12.96 (n=5) | 27.50 ± 21.01 (n=5) | 33.29 ± 27.78 (n=5) | 401412 | 0 | 401412 | 0 | 8 | 1 | — |
| tmt1 | Selective Rolling LwF | 37.08 ± 2.61 (n=5) | 40.94 ± 3.01 (n=5) | 26.25 ± 10.27 (n=5) | 32.50 ± 13.55 (n=5) | 35.00 ± 12.96 (n=5) | 22.04 ± 18.37 (n=5) | 401412 | 0 | 401412 | 0 | 8 | 1 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 34.58 ± 3.07 (n=5) | 32.81 ± 2.47 (n=5) | 38.75 ± 5.23 (n=5) | 37.50 ± 18.22 (n=5) | 22.50 ± 14.39 (n=5) | 23.83 ± 9.71 (n=5) | 401412 | 49440 | 802824 | 575680 | 10 | 1 | — |
| gdn | Online | 34.17 ± 3.86 (n=5) | 33.12 ± 5.11 (n=5) | 38.75 ± 8.15 (n=5) | 33.75 ± 10.46 (n=5) | 28.75 ± 10.46 (n=5) | 72.37 ± 23.38 (n=5) | 400404 | 0 | 0 | 0 | 8 | 1 | — |
| gdn | 1:1 CE Replay | 38.75 ± 3.86 (n=5) | 36.56 ± 4.22 (n=5) | 37.50 ± 9.88 (n=5) | 48.75 ± 8.15 (n=5) | 20.00 ± 8.15 (n=5) | 63.29 ± 12.73 (n=5) | 400404 | 1024 | 0 | 0 | 16 | 1 | — |
| gdn | Uniform KL | 35.00 ± 2.72 (n=5) | 33.44 ± 1.78 (n=5) | 41.25 ± 12.18 (n=5) | 35.00 ± 12.18 (n=5) | 26.25 ± 14.25 (n=5) | 54.07 ± 14.26 (n=5) | 400404 | 1024 | 0 | 2105344 | 16 | 1 | — |
| gdn | Plain LwF | 31.04 ± 6.65 (n=5) | 29.69 ± 6.15 (n=5) | 28.75 ± 9.48 (n=5) | 38.75 ± 12.02 (n=5) | 22.50 ± 9.48 (n=5) | 53.90 ± 22.84 (n=5) | 400404 | 0 | 400404 | 0 | 8 | 1 | — |
| gdn | Selective Rolling LwF | 36.67 ± 5.28 (n=5) | 35.62 ± 6.39 (n=5) | 40.00 ± 9.48 (n=5) | 37.50 ± 6.25 (n=5) | 21.25 ± 7.13 (n=5) | 45.70 ± 16.92 (n=5) | 400404 | 0 | 400404 | 0 | 8 | 1 | — |
| gdn | 10%-Buffer Streaming Hybrid | 29.38 ± 1.86 (n=5) | 28.75 ± 4.36 (n=5) | 31.25 ± 7.65 (n=5) | 30.00 ± 5.23 (n=5) | 28.75 ± 10.46 (n=5) | 34.95 ± 16.05 (n=5) | 400404 | 49440 | 800808 | 575680 | 10 | 1 | — |
| cms | Online | 35.83 ± 4.33 (n=5) | 36.56 ± 6.11 (n=5) | 37.50 ± 7.65 (n=5) | 31.25 ± 18.22 (n=5) | 31.25 ± 9.88 (n=5) | 44.78 ± 23.36 (n=5) | 404532 | 0 | 0 | 0 | 8 | 1 | — |
| cms | 1:1 CE Replay | 35.83 ± 2.72 (n=5) | 34.06 ± 3.73 (n=5) | 38.75 ± 9.27 (n=5) | 40.00 ± 7.13 (n=5) | 30.00 ± 8.15 (n=5) | 44.44 ± 12.83 (n=5) | 404532 | 1024 | 0 | 0 | 16 | 1 | — |
| cms | Uniform KL | 32.50 ± 2.89 (n=5) | 31.88 ± 1.78 (n=5) | 35.00 ± 9.48 (n=5) | 32.50 ± 8.15 (n=5) | 31.25 ± 7.65 (n=5) | 36.51 ± 25.67 (n=5) | 404532 | 1024 | 0 | 2105344 | 16 | 1 | — |
| cms | Plain LwF | 32.08 ± 3.64 (n=5) | 32.19 ± 2.61 (n=5) | 32.50 ± 12.02 (n=5) | 31.25 ± 13.98 (n=5) | 26.25 ± 10.27 (n=5) | 34.38 ± 5.41 (n=5) | 404532 | 0 | 404532 | 0 | 8 | 1 | — |
| cms | Selective Rolling LwF | 36.25 ± 7.12 (n=5) | 36.88 ± 8.31 (n=5) | 38.75 ± 9.27 (n=5) | 31.25 ± 9.88 (n=5) | 30.00 ± 5.23 (n=5) | 33.69 ± 14.15 (n=5) | 404532 | 0 | 404532 | 0 | 8 | 1 | — |
| cms | 10%-Buffer Streaming Hybrid | 31.46 ± 6.73 (n=5) | 30.00 ± 6.94 (n=5) | 35.00 ± 9.48 (n=5) | 33.75 ± 9.48 (n=5) | 32.50 ± 16.18 (n=5) | 20.83 ± 20.65 (n=5) | 404532 | 49440 | 809064 | 575680 | 10 | 1 | — |
| titans | Online | 36.25 ± 4.06 (n=5) | 40.31 ± 7.44 (n=5) | 30.00 ± 5.23 (n=5) | 26.25 ± 10.27 (n=5) | 36.25 ± 13.55 (n=5) | 14.83 ± 5.98 (n=5) | 398364 | 0 | 0 | 0 | 8 | 1 | — |
| titans | 1:1 CE Replay | 37.71 ± 3.93 (n=5) | 39.69 ± 5.01 (n=5) | 31.25 ± 4.42 (n=5) | 36.25 ± 12.81 (n=5) | 30.00 ± 6.85 (n=5) | 34.17 ± 10.96 (n=5) | 398364 | 1024 | 0 | 0 | 16 | 1 | — |
| titans | Uniform KL | 37.50 ± 4.83 (n=5) | 38.75 ± 5.78 (n=5) | 31.25 ± 4.42 (n=5) | 38.75 ± 12.02 (n=5) | 25.00 ± 6.25 (n=5) | 42.71 ± 18.65 (n=5) | 398364 | 1024 | 0 | 2105344 | 16 | 1 | — |
| titans | Plain LwF | 34.79 ± 3.73 (n=5) | 36.25 ± 8.93 (n=5) | 32.50 ± 8.15 (n=5) | 31.25 ± 7.65 (n=5) | 32.50 ± 8.15 (n=5) | 12.95 ± 15.66 (n=5) | 398364 | 0 | 398364 | 0 | 8 | 1 | — |
| titans | Selective Rolling LwF | 38.33 ± 3.24 (n=5) | 40.94 ± 8.52 (n=5) | 36.25 ± 11.18 (n=5) | 30.00 ± 8.15 (n=5) | 37.50 ± 6.25 (n=5) | 16.03 ± 10.92 (n=5) | 398364 | 0 | 398364 | 0 | 8 | 1 | — |
| titans | 10%-Buffer Streaming Hybrid | 32.92 ± 3.50 (n=5) | 32.19 ± 5.59 (n=5) | 35.00 ± 3.42 (n=5) | 33.75 ± 9.48 (n=5) | 26.25 ± 11.18 (n=5) | 20.33 ± 17.01 (n=5) | 398364 | 49440 | 796728 | 575680 | 10 | 1 | — |
| tmt0 + TBPTT (K=8) | Online | 38.96 ± 5.19 (n=5) | 40.94 ± 5.11 (n=5) | 40.00 ± 7.13 (n=5) | 30.00 ± 17.34 (n=5) | 40.00 ± 12.96 (n=5) | 29.20 ± 8.07 (n=5) | 398340 | 0 | 0 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 42.50 ± 5.38 (n=5) | 43.75 ± 5.30 (n=5) | 41.25 ± 7.13 (n=5) | 38.75 ± 8.15 (n=5) | 31.25 ± 13.26 (n=5) | 33.55 ± 17.78 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 33.33 ± 3.04 (n=5) | 33.75 ± 2.61 (n=5) | 33.75 ± 12.18 (n=5) | 31.25 ± 4.42 (n=5) | 32.50 ± 6.85 (n=5) | 33.28 ± 7.73 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 37.71 ± 5.18 (n=5) | 37.50 ± 8.34 (n=5) | 35.00 ± 8.39 (n=5) | 41.25 ± 18.54 (n=5) | 25.00 ± 18.22 (n=5) | 31.44 ± 26.37 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 37.71 ± 1.86 (n=5) | 41.25 ± 3.24 (n=5) | 37.50 ± 9.88 (n=5) | 23.75 ± 15.56 (n=5) | 48.75 ± 17.34 (n=5) | 21.54 ± 10.35 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 34.38 ± 5.05 (n=5) | 32.81 ± 4.13 (n=5) | 38.75 ± 5.23 (n=5) | 36.25 ± 14.92 (n=5) | 26.25 ± 14.25 (n=5) | 20.22 ± 8.18 (n=5) | 398340 | 49440 | 796680 | 575680 | 10 | 1 | — |
| tmt0 + Modular Adapter | Online | 33.75 ± 8.61 (n=5) | 33.75 ± 8.31 (n=5) | 37.50 ± 7.65 (n=5) | 30.00 ± 20.92 (n=5) | 30.00 ± 9.27 (n=5) | 27.39 ± 10.75 (n=5) | 410660 | 0 | 0 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 31.04 ± 3.78 (n=5) | 30.94 ± 4.19 (n=5) | 28.75 ± 9.48 (n=5) | 33.75 ± 5.59 (n=5) | 20.00 ± 8.15 (n=5) | 33.27 ± 25.92 (n=5) | 410660 | 1024 | 0 | 0 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 31.25 ± 4.17 (n=5) | 32.19 ± 4.07 (n=5) | 31.25 ± 7.65 (n=5) | 27.50 ± 9.48 (n=5) | 21.25 ± 7.13 (n=5) | 25.81 ± 13.58 (n=5) | 410660 | 1024 | 0 | 2105344 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 30.83 ± 0.93 (n=5) | 31.56 ± 5.11 (n=5) | 30.00 ± 8.15 (n=5) | 28.75 ± 14.39 (n=5) | 20.00 ± 16.18 (n=5) | 18.79 ± 21.18 (n=5) | 410660 | 0 | 398340 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 31.88 ± 6.01 (n=5) | 30.62 ± 4.50 (n=5) | 33.75 ± 7.13 (n=5) | 35.00 ± 18.01 (n=5) | 31.25 ± 12.50 (n=5) | 19.00 ± 5.48 (n=5) | 410660 | 0 | 410660 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 33.54 ± 4.38 (n=5) | 34.69 ± 5.34 (n=5) | 31.25 ± 8.84 (n=5) | 31.25 ± 14.66 (n=5) | 20.00 ± 10.27 (n=5) | 20.19 ± 8.58 (n=5) | 410660 | 49440 | 410660 | 575680 | 10 | 1 | 0.0 |

### 4N · 2 shift epochs

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 41.88 ± 2.80 (n=5) | 33.75 ± 5.70 (n=5) | 61.25 ± 12.02 (n=5) | 55.00 ± 11.18 (n=5) | 22.50 ± 10.46 (n=5) | 63.50 ± 12.60 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 | 1:1 CE Replay | 53.54 ± 5.29 (n=5) | 48.12 ± 3.73 (n=5) | 67.50 ± 13.55 (n=5) | 61.25 ± 15.56 (n=5) | 25.00 ± 11.69 (n=5) | 70.90 ± 14.52 (n=5) | 398340 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt0 | Uniform KL | 47.92 ± 6.21 (n=5) | 46.88 ± 4.94 (n=5) | 50.00 ± 11.69 (n=5) | 50.00 ± 13.98 (n=5) | 28.75 ± 11.35 (n=5) | 53.65 ± 10.66 (n=5) | 398340 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt0 | Plain LwF | 38.54 ± 4.83 (n=5) | 35.31 ± 0.86 (n=5) | 45.00 ± 10.27 (n=5) | 45.00 ± 23.96 (n=5) | 17.50 ± 13.55 (n=5) | 54.04 ± 18.40 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | Selective Rolling LwF | 46.25 ± 4.33 (n=5) | 42.81 ± 3.60 (n=5) | 56.25 ± 15.93 (n=5) | 50.00 ± 18.75 (n=5) | 32.50 ± 13.55 (n=5) | 48.90 ± 17.92 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 36.88 ± 5.54 (n=5) | 34.06 ± 3.20 (n=5) | 43.75 ± 11.69 (n=5) | 41.25 ± 19.57 (n=5) | 21.25 ± 12.18 (n=5) | 49.33 ± 28.85 (n=5) | 398340 | 49440 | 796680 | 575680 | 20 | 2 | — |
| tmt1 | Online | 44.58 ± 2.49 (n=5) | 39.06 ± 5.18 (n=5) | 55.00 ± 14.92 (n=5) | 56.25 ± 6.25 (n=5) | 15.00 ± 11.35 (n=5) | 63.31 ± 12.57 (n=5) | 401412 | 0 | 0 | 0 | 16 | 2 | — |
| tmt1 | 1:1 CE Replay | 52.92 ± 7.49 (n=5) | 48.12 ± 7.19 (n=5) | 62.50 ± 12.50 (n=5) | 62.50 ± 10.83 (n=5) | 22.50 ± 10.46 (n=5) | 71.72 ± 8.20 (n=5) | 401412 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt1 | Uniform KL | 46.04 ± 4.85 (n=5) | 44.06 ± 6.39 (n=5) | 53.75 ± 12.96 (n=5) | 46.25 ± 12.96 (n=5) | 27.50 ± 9.48 (n=5) | 59.15 ± 8.67 (n=5) | 401412 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt1 | Plain LwF | 37.50 ± 3.12 (n=5) | 31.88 ± 3.42 (n=5) | 50.00 ± 11.69 (n=5) | 47.50 ± 21.01 (n=5) | 18.75 ± 17.12 (n=5) | 53.83 ± 19.06 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | Selective Rolling LwF | 47.92 ± 3.61 (n=5) | 43.75 ± 5.85 (n=5) | 57.50 ± 16.18 (n=5) | 55.00 ± 11.18 (n=5) | 25.00 ± 11.69 (n=5) | 55.91 ± 11.19 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 37.29 ± 6.65 (n=5) | 32.81 ± 2.21 (n=5) | 47.50 ± 14.39 (n=5) | 45.00 ± 23.96 (n=5) | 22.50 ± 18.54 (n=5) | 44.67 ± 33.22 (n=5) | 401412 | 49440 | 802824 | 575680 | 20 | 2 | — |
| gdn | Online | 38.96 ± 6.36 (n=5) | 32.19 ± 3.24 (n=5) | 56.25 ± 13.26 (n=5) | 48.75 ± 18.43 (n=5) | 22.50 ± 7.13 (n=5) | 60.17 ± 22.63 (n=5) | 400404 | 0 | 0 | 0 | 16 | 2 | — |
| gdn | 1:1 CE Replay | 41.67 ± 5.80 (n=5) | 37.50 ± 6.15 (n=5) | 53.75 ± 7.13 (n=5) | 46.25 ± 18.54 (n=5) | 22.50 ± 7.13 (n=5) | 68.63 ± 17.93 (n=5) | 400404 | 1024 | 0 | 0 | 32 | 2 | — |
| gdn | Uniform KL | 34.58 ± 1.55 (n=5) | 32.50 ± 3.89 (n=5) | 40.00 ± 8.39 (n=5) | 37.50 ± 8.84 (n=5) | 28.75 ± 9.48 (n=5) | 48.28 ± 22.14 (n=5) | 400404 | 1024 | 0 | 2105344 | 32 | 2 | — |
| gdn | Plain LwF | 35.21 ± 5.18 (n=5) | 28.75 ± 3.60 (n=5) | 52.50 ± 15.05 (n=5) | 43.75 ± 8.84 (n=5) | 25.00 ± 9.88 (n=5) | 48.99 ± 18.34 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | Selective Rolling LwF | 36.67 ± 5.07 (n=5) | 32.19 ± 4.07 (n=5) | 43.75 ± 15.31 (n=5) | 47.50 ± 15.69 (n=5) | 22.50 ± 10.46 (n=5) | 48.61 ± 20.87 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | 10%-Buffer Streaming Hybrid | 35.00 ± 3.34 (n=5) | 30.00 ± 4.47 (n=5) | 51.25 ± 5.23 (n=5) | 38.75 ± 5.23 (n=5) | 28.75 ± 15.05 (n=5) | 31.14 ± 13.13 (n=5) | 400404 | 49440 | 800808 | 575680 | 20 | 2 | — |
| cms | Online | 37.50 ± 7.97 (n=5) | 31.88 ± 6.86 (n=5) | 55.00 ± 8.15 (n=5) | 42.50 ± 17.90 (n=5) | 31.25 ± 15.31 (n=5) | 57.70 ± 17.21 (n=5) | 404532 | 0 | 0 | 0 | 16 | 2 | — |
| cms | 1:1 CE Replay | 41.88 ± 4.68 (n=5) | 39.38 ± 7.44 (n=5) | 46.25 ± 8.39 (n=5) | 47.50 ± 7.13 (n=5) | 22.50 ± 7.13 (n=5) | 65.13 ± 3.44 (n=5) | 404532 | 1024 | 0 | 0 | 32 | 2 | — |
| cms | Uniform KL | 40.00 ± 5.64 (n=5) | 37.81 ± 4.87 (n=5) | 42.50 ± 8.15 (n=5) | 46.25 ± 16.30 (n=5) | 30.00 ± 2.80 (n=5) | 56.25 ± 12.47 (n=5) | 404532 | 1024 | 0 | 2105344 | 32 | 2 | — |
| cms | Plain LwF | 36.04 ± 5.19 (n=5) | 32.50 ± 3.73 (n=5) | 42.50 ± 8.15 (n=5) | 43.75 ± 13.98 (n=5) | 21.25 ± 9.48 (n=5) | 57.38 ± 18.95 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | Selective Rolling LwF | 38.33 ± 8.94 (n=5) | 34.69 ± 8.37 (n=5) | 48.75 ± 12.02 (n=5) | 42.50 ± 14.92 (n=5) | 26.25 ± 12.02 (n=5) | 60.57 ± 14.27 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | 10%-Buffer Streaming Hybrid | 36.25 ± 6.85 (n=5) | 34.69 ± 4.74 (n=5) | 40.00 ± 12.96 (n=5) | 38.75 ± 16.77 (n=5) | 16.25 ± 7.13 (n=5) | 42.42 ± 12.86 (n=5) | 404532 | 49440 | 809064 | 575680 | 20 | 2 | — |
| titans | Online | 40.42 ± 3.49 (n=5) | 40.62 ± 3.49 (n=5) | 43.75 ± 8.84 (n=5) | 36.25 ± 15.56 (n=5) | 36.25 ± 23.55 (n=5) | 38.64 ± 21.40 (n=5) | 398364 | 0 | 0 | 0 | 16 | 2 | — |
| titans | 1:1 CE Replay | 40.62 ± 5.66 (n=5) | 37.19 ± 6.09 (n=5) | 42.50 ± 8.15 (n=5) | 52.50 ± 9.48 (n=5) | 18.75 ± 4.42 (n=5) | 59.63 ± 10.26 (n=5) | 398364 | 1024 | 0 | 0 | 32 | 2 | — |
| titans | Uniform KL | 39.79 ± 5.18 (n=5) | 36.25 ± 4.87 (n=5) | 40.00 ± 7.13 (n=5) | 53.75 ± 12.96 (n=5) | 20.00 ± 5.23 (n=5) | 53.36 ± 13.79 (n=5) | 398364 | 1024 | 0 | 2105344 | 32 | 2 | — |
| titans | Plain LwF | 37.71 ± 1.71 (n=5) | 35.62 ± 4.04 (n=5) | 40.00 ± 5.59 (n=5) | 43.75 ± 13.98 (n=5) | 26.25 ± 12.81 (n=5) | 39.53 ± 17.96 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | Selective Rolling LwF | 39.38 ± 2.80 (n=5) | 38.75 ± 2.57 (n=5) | 43.75 ± 11.69 (n=5) | 37.50 ± 13.26 (n=5) | 37.50 ± 13.26 (n=5) | 35.94 ± 10.28 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | 10%-Buffer Streaming Hybrid | 32.92 ± 2.81 (n=5) | 30.00 ± 2.57 (n=5) | 41.25 ± 3.42 (n=5) | 36.25 ± 12.02 (n=5) | 25.00 ± 13.26 (n=5) | 38.67 ± 17.04 (n=5) | 398364 | 49440 | 796728 | 575680 | 20 | 2 | — |
| tmt0 + TBPTT (K=8) | Online | 41.46 ± 3.64 (n=5) | 33.12 ± 5.68 (n=5) | 61.25 ± 12.02 (n=5) | 55.00 ± 9.27 (n=5) | 23.75 ± 9.27 (n=5) | 62.38 ± 11.22 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 53.12 ± 6.42 (n=5) | 48.44 ± 4.69 (n=5) | 65.00 ± 11.35 (n=5) | 60.00 ± 15.69 (n=5) | 25.00 ± 11.69 (n=5) | 69.75 ± 14.34 (n=5) | 398340 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 47.71 ± 5.86 (n=5) | 46.88 ± 4.56 (n=5) | 50.00 ± 11.69 (n=5) | 48.75 ± 13.55 (n=5) | 26.25 ± 10.27 (n=5) | 54.11 ± 9.92 (n=5) | 398340 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 38.54 ± 4.54 (n=5) | 36.25 ± 1.71 (n=5) | 42.50 ± 9.27 (n=5) | 43.75 ± 22.96 (n=5) | 18.75 ± 11.69 (n=5) | 56.78 ± 15.78 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 46.46 ± 6.06 (n=5) | 43.44 ± 6.19 (n=5) | 56.25 ± 15.93 (n=5) | 48.75 ± 16.18 (n=5) | 30.00 ± 12.81 (n=5) | 51.90 ± 9.38 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 36.88 ± 4.52 (n=5) | 34.06 ± 1.71 (n=5) | 42.50 ± 10.27 (n=5) | 42.50 ± 20.44 (n=5) | 21.25 ± 12.18 (n=5) | 51.33 ± 27.49 (n=5) | 398340 | 49440 | 796680 | 575680 | 20 | 2 | — |
| tmt0 + Modular Adapter | Online | 33.12 ± 5.12 (n=5) | 30.62 ± 6.01 (n=5) | 43.75 ± 12.50 (n=5) | 32.50 ± 2.80 (n=5) | 30.00 ± 5.23 (n=5) | 46.57 ± 4.80 (n=5) | 410660 | 0 | 0 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 36.25 ± 4.50 (n=5) | 35.94 ± 6.44 (n=5) | 35.00 ± 8.39 (n=5) | 38.75 ± 10.27 (n=5) | 21.25 ± 7.13 (n=5) | 43.28 ± 17.12 (n=5) | 410660 | 1024 | 0 | 0 | 32 | 2 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 34.38 ± 3.45 (n=5) | 34.69 ± 5.78 (n=5) | 33.75 ± 7.13 (n=5) | 33.75 ± 18.54 (n=5) | 25.00 ± 6.25 (n=5) | 20.36 ± 12.38 (n=5) | 410660 | 1024 | 0 | 2105344 | 32 | 2 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 35.62 ± 3.93 (n=5) | 33.12 ± 6.94 (n=5) | 42.50 ± 8.15 (n=5) | 38.75 ± 12.81 (n=5) | 17.50 ± 12.02 (n=5) | 42.16 ± 26.57 (n=5) | 410660 | 0 | 398340 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 33.54 ± 5.63 (n=5) | 31.25 ± 6.35 (n=5) | 42.50 ± 10.27 (n=5) | 33.75 ± 14.39 (n=5) | 26.25 ± 5.23 (n=5) | 42.76 ± 22.42 (n=5) | 410660 | 0 | 410660 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 32.71 ± 3.09 (n=5) | 31.56 ± 4.87 (n=5) | 33.75 ± 7.13 (n=5) | 36.25 ± 18.43 (n=5) | 20.00 ± 2.80 (n=5) | 25.33 ± 8.93 (n=5) | 410660 | 49440 | 410660 | 575680 | 20 | 2 | 0.0 |

### 8N · 16 steps

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 38.38 ± 3.21 (n=5) | 35.78 ± 2.02 (n=5) | 48.75 ± 2.80 (n=5) | 48.75 ± 14.92 (n=5) | 32.50 ± 10.27 (n=5) | 55.46 ± 15.12 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 | 1:1 CE Replay | 40.88 ± 3.02 (n=5) | 41.41 ± 2.65 (n=5) | 36.25 ± 6.85 (n=5) | 41.25 ± 12.96 (n=5) | 31.25 ± 11.69 (n=5) | 44.29 ± 18.54 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 | Uniform KL | 39.25 ± 1.28 (n=5) | 40.94 ± 2.04 (n=5) | 32.50 ± 5.23 (n=5) | 32.50 ± 13.55 (n=5) | 35.00 ± 5.59 (n=5) | 31.48 ± 22.36 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 | Plain LwF | 37.38 ± 2.81 (n=5) | 36.88 ± 3.60 (n=5) | 38.75 ± 8.15 (n=5) | 40.00 ± 19.57 (n=5) | 17.50 ± 10.27 (n=5) | 31.90 ± 17.68 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | Selective Rolling LwF | 38.25 ± 3.99 (n=5) | 37.81 ± 3.69 (n=5) | 42.50 ± 9.27 (n=5) | 37.50 ± 12.50 (n=5) | 35.00 ± 11.35 (n=5) | 45.97 ± 12.44 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 37.75 ± 2.85 (n=5) | 38.28 ± 2.97 (n=5) | 36.25 ± 6.85 (n=5) | 35.00 ± 9.48 (n=5) | 18.75 ± 9.88 (n=5) | 24.27 ± 18.68 (n=5) | 398340 | 49440 | 796680 | 575680 | 16 | 1.60938 | — |
| tmt1 | Online | 38.12 ± 3.51 (n=5) | 35.16 ± 4.17 (n=5) | 52.50 ± 12.18 (n=5) | 47.50 ± 8.39 (n=5) | 27.50 ± 5.59 (n=5) | 52.84 ± 11.25 (n=5) | 401412 | 0 | 0 | 0 | 16 | 2 | — |
| tmt1 | 1:1 CE Replay | 39.50 ± 1.79 (n=5) | 40.78 ± 1.40 (n=5) | 36.25 ± 9.27 (n=5) | 32.50 ± 12.02 (n=5) | 36.25 ± 5.23 (n=5) | 34.36 ± 22.44 (n=5) | 401412 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt1 | Uniform KL | 38.00 ± 3.63 (n=5) | 39.53 ± 4.37 (n=5) | 33.75 ± 5.59 (n=5) | 30.00 ± 9.27 (n=5) | 36.25 ± 8.15 (n=5) | 33.89 ± 18.68 (n=5) | 401412 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt1 | Plain LwF | 37.12 ± 3.97 (n=5) | 37.34 ± 3.84 (n=5) | 36.25 ± 5.23 (n=5) | 36.25 ± 12.02 (n=5) | 15.00 ± 7.13 (n=5) | 47.84 ± 16.53 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | Selective Rolling LwF | 38.88 ± 3.41 (n=5) | 37.66 ± 2.78 (n=5) | 47.50 ± 9.48 (n=5) | 40.00 ± 20.06 (n=5) | 36.25 ± 16.18 (n=5) | 48.50 ± 23.08 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 39.38 ± 4.35 (n=5) | 41.09 ± 4.37 (n=5) | 31.25 ± 6.25 (n=5) | 33.75 ± 5.59 (n=5) | 13.75 ± 5.23 (n=5) | 38.14 ± 18.92 (n=5) | 401412 | 49440 | 802824 | 575680 | 16 | 1.60938 | — |
| gdn | Online | 31.75 ± 2.23 (n=5) | 28.91 ± 3.36 (n=5) | 42.50 ± 19.47 (n=5) | 43.75 ± 8.84 (n=5) | 25.00 ± 9.88 (n=5) | 57.46 ± 10.10 (n=5) | 400404 | 0 | 0 | 0 | 16 | 2 | — |
| gdn | 1:1 CE Replay | 35.62 ± 3.03 (n=5) | 35.78 ± 4.40 (n=5) | 38.75 ± 5.23 (n=5) | 31.25 ± 14.66 (n=5) | 33.75 ± 9.48 (n=5) | 44.28 ± 6.05 (n=5) | 400404 | 1024 | 0 | 0 | 16 | 1 | — |
| gdn | Uniform KL | 31.25 ± 1.82 (n=5) | 30.47 ± 3.36 (n=5) | 33.75 ± 12.96 (n=5) | 35.00 ± 5.59 (n=5) | 32.50 ± 5.23 (n=5) | 26.45 ± 4.17 (n=5) | 400404 | 1024 | 0 | 2105344 | 16 | 1 | — |
| gdn | Plain LwF | 35.62 ± 6.06 (n=5) | 34.53 ± 7.13 (n=5) | 38.75 ± 11.18 (n=5) | 41.25 ± 14.39 (n=5) | 32.50 ± 8.15 (n=5) | 32.27 ± 17.31 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | Selective Rolling LwF | 32.62 ± 2.70 (n=5) | 30.31 ± 1.40 (n=5) | 42.50 ± 13.55 (n=5) | 41.25 ± 14.39 (n=5) | 38.75 ± 13.55 (n=5) | 39.78 ± 22.81 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | 10%-Buffer Streaming Hybrid | 32.38 ± 3.73 (n=5) | 33.12 ± 5.02 (n=5) | 32.50 ± 5.23 (n=5) | 26.25 ± 9.27 (n=5) | 35.00 ± 11.35 (n=5) | 22.95 ± 18.64 (n=5) | 400404 | 49440 | 800808 | 575680 | 16 | 1.60938 | — |
| cms | Online | 33.50 ± 4.06 (n=5) | 28.75 ± 6.64 (n=5) | 47.50 ± 14.39 (n=5) | 57.50 ± 16.77 (n=5) | 17.50 ± 9.27 (n=5) | 68.50 ± 14.91 (n=5) | 404532 | 0 | 0 | 0 | 16 | 2 | — |
| cms | 1:1 CE Replay | 35.12 ± 3.79 (n=5) | 34.69 ± 4.47 (n=5) | 37.50 ± 6.25 (n=5) | 36.25 ± 2.80 (n=5) | 21.25 ± 9.48 (n=5) | 41.13 ± 13.49 (n=5) | 404532 | 1024 | 0 | 0 | 16 | 1 | — |
| cms | Uniform KL | 33.50 ± 2.28 (n=5) | 35.00 ± 3.00 (n=5) | 30.00 ± 5.23 (n=5) | 25.00 ± 6.25 (n=5) | 28.75 ± 14.39 (n=5) | 25.98 ± 12.43 (n=5) | 404532 | 1024 | 0 | 2105344 | 16 | 1 | — |
| cms | Plain LwF | 36.75 ± 4.95 (n=5) | 35.62 ± 7.07 (n=5) | 45.00 ± 11.18 (n=5) | 37.50 ± 11.69 (n=5) | 22.50 ± 12.18 (n=5) | 45.37 ± 22.27 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | Selective Rolling LwF | 35.75 ± 5.37 (n=5) | 33.28 ± 7.13 (n=5) | 48.75 ± 15.56 (n=5) | 42.50 ± 18.43 (n=5) | 33.75 ± 15.69 (n=5) | 48.64 ± 26.34 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | 10%-Buffer Streaming Hybrid | 34.50 ± 3.86 (n=5) | 35.47 ± 5.86 (n=5) | 35.00 ± 9.48 (n=5) | 26.25 ± 5.23 (n=5) | 20.00 ± 12.02 (n=5) | 22.50 ± 11.99 (n=5) | 404532 | 49440 | 809064 | 575680 | 16 | 1.60938 | — |
| titans | Online | 32.25 ± 3.08 (n=5) | 31.56 ± 3.93 (n=5) | 38.75 ± 5.23 (n=5) | 31.25 ± 8.84 (n=5) | 43.75 ± 13.98 (n=5) | 17.28 ± 9.79 (n=5) | 398364 | 0 | 0 | 0 | 16 | 2 | — |
| titans | 1:1 CE Replay | 35.12 ± 1.62 (n=5) | 36.88 ± 2.84 (n=5) | 32.50 ± 13.55 (n=5) | 23.75 ± 5.23 (n=5) | 36.25 ± 2.80 (n=5) | 11.64 ± 12.78 (n=5) | 398364 | 1024 | 0 | 0 | 16 | 1 | — |
| titans | Uniform KL | 34.50 ± 2.14 (n=5) | 35.31 ± 3.47 (n=5) | 35.00 ± 10.46 (n=5) | 27.50 ± 7.13 (n=5) | 31.25 ± 4.42 (n=5) | 17.65 ± 15.03 (n=5) | 398364 | 1024 | 0 | 2105344 | 16 | 1 | — |
| titans | Plain LwF | 34.38 ± 2.76 (n=5) | 35.62 ± 2.80 (n=5) | 33.75 ± 3.42 (n=5) | 25.00 ± 15.31 (n=5) | 33.75 ± 12.96 (n=5) | 19.95 ± 10.24 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | Selective Rolling LwF | 36.00 ± 2.01 (n=5) | 36.56 ± 2.24 (n=5) | 36.25 ± 5.23 (n=5) | 31.25 ± 17.12 (n=5) | 41.25 ± 12.96 (n=5) | 22.12 ± 8.17 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | 10%-Buffer Streaming Hybrid | 34.88 ± 2.36 (n=5) | 36.09 ± 2.56 (n=5) | 35.00 ± 7.13 (n=5) | 25.00 ± 13.26 (n=5) | 28.75 ± 12.18 (n=5) | 15.38 ± 12.11 (n=5) | 398364 | 49440 | 796728 | 575680 | 16 | 1.60938 | — |
| tmt0 + TBPTT (K=8) | Online | 37.62 ± 3.38 (n=5) | 35.00 ± 2.50 (n=5) | 45.00 ± 5.23 (n=5) | 51.25 ± 16.18 (n=5) | 30.00 ± 12.02 (n=5) | 57.41 ± 16.39 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 40.88 ± 3.11 (n=5) | 41.56 ± 3.00 (n=5) | 36.25 ± 5.23 (n=5) | 40.00 ± 11.35 (n=5) | 33.75 ± 11.35 (n=5) | 43.18 ± 11.90 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 39.38 ± 1.93 (n=5) | 40.62 ± 2.92 (n=5) | 32.50 ± 8.15 (n=5) | 36.25 ± 11.18 (n=5) | 32.50 ± 2.80 (n=5) | 32.40 ± 17.44 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 36.88 ± 2.38 (n=5) | 36.56 ± 2.89 (n=5) | 37.50 ± 8.84 (n=5) | 38.75 ± 17.34 (n=5) | 17.50 ± 10.27 (n=5) | 34.36 ± 18.13 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 37.88 ± 3.08 (n=5) | 37.66 ± 3.00 (n=5) | 41.25 ± 7.13 (n=5) | 36.25 ± 14.25 (n=5) | 36.25 ± 10.27 (n=5) | 43.99 ± 14.54 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 37.25 ± 3.24 (n=5) | 37.66 ± 3.05 (n=5) | 37.50 ± 8.84 (n=5) | 33.75 ± 10.46 (n=5) | 20.00 ± 12.02 (n=5) | 22.88 ± 16.55 (n=5) | 398340 | 49440 | 796680 | 575680 | 16 | 1.60938 | — |
| tmt0 + Modular Adapter | Online | 37.00 ± 4.97 (n=5) | 37.34 ± 5.31 (n=5) | 36.25 ± 11.18 (n=5) | 35.00 ± 10.46 (n=5) | 23.75 ± 8.15 (n=5) | 45.25 ± 22.50 (n=5) | 410660 | 0 | 0 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 34.12 ± 1.96 (n=5) | 35.31 ± 2.17 (n=5) | 31.25 ± 6.25 (n=5) | 27.50 ± 14.39 (n=5) | 21.25 ± 11.35 (n=5) | 24.29 ± 18.14 (n=5) | 410660 | 1024 | 0 | 0 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 34.62 ± 1.30 (n=5) | 36.25 ± 2.63 (n=5) | 33.75 ± 5.59 (n=5) | 22.50 ± 12.96 (n=5) | 26.25 ± 12.02 (n=5) | 21.79 ± 29.62 (n=5) | 410660 | 1024 | 0 | 2105344 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 36.38 ± 3.11 (n=5) | 37.97 ± 3.43 (n=5) | 32.50 ± 6.85 (n=5) | 27.50 ± 9.48 (n=5) | 23.75 ± 8.15 (n=5) | 25.35 ± 16.83 (n=5) | 410660 | 0 | 398340 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 36.38 ± 3.20 (n=5) | 36.72 ± 2.28 (n=5) | 31.25 ± 15.93 (n=5) | 38.75 ± 18.43 (n=5) | 20.00 ± 8.15 (n=5) | 41.25 ± 22.09 (n=5) | 410660 | 0 | 410660 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 35.75 ± 1.84 (n=5) | 37.19 ± 2.25 (n=5) | 32.50 ± 2.80 (n=5) | 27.50 ± 7.13 (n=5) | 21.25 ± 9.48 (n=5) | 20.33 ± 7.67 (n=5) | 410660 | 49440 | 410660 | 575680 | 16 | 1.60938 | 0.0 |

### 8N · 1 shift epoch

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 35.88 ± 2.40 (n=5) | 37.34 ± 3.64 (n=5) | 33.75 ± 12.18 (n=5) | 26.25 ± 12.81 (n=5) | 41.25 ± 3.42 (n=5) | 27.23 ± 17.44 (n=5) | 398340 | 0 | 0 | 0 | 8 | 1 | — |
| tmt0 | 1:1 CE Replay | 40.88 ± 3.02 (n=5) | 41.41 ± 2.65 (n=5) | 36.25 ± 6.85 (n=5) | 41.25 ± 12.96 (n=5) | 31.25 ± 11.69 (n=5) | 44.29 ± 18.54 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 | Uniform KL | 39.25 ± 1.28 (n=5) | 40.94 ± 2.04 (n=5) | 32.50 ± 5.23 (n=5) | 32.50 ± 13.55 (n=5) | 35.00 ± 5.59 (n=5) | 31.48 ± 22.36 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 | Plain LwF | 35.88 ± 1.63 (n=5) | 37.66 ± 2.02 (n=5) | 31.25 ± 9.88 (n=5) | 26.25 ± 6.85 (n=5) | 23.75 ± 5.23 (n=5) | 26.63 ± 8.26 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 | Selective Rolling LwF | 36.25 ± 3.16 (n=5) | 37.66 ± 5.01 (n=5) | 30.00 ± 8.15 (n=5) | 31.25 ± 17.68 (n=5) | 36.25 ± 12.02 (n=5) | 18.01 ± 9.92 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 37.50 ± 2.65 (n=5) | 39.06 ± 2.87 (n=5) | 33.75 ± 7.13 (n=5) | 28.75 ± 5.59 (n=5) | 20.00 ± 5.23 (n=5) | 23.39 ± 9.18 (n=5) | 398340 | 49440 | 796680 | 575680 | 10 | 1 | — |
| tmt1 | Online | 35.25 ± 2.36 (n=5) | 36.41 ± 3.93 (n=5) | 32.50 ± 12.02 (n=5) | 28.75 ± 7.13 (n=5) | 41.25 ± 10.46 (n=5) | 25.93 ± 9.03 (n=5) | 401412 | 0 | 0 | 0 | 8 | 1 | — |
| tmt1 | 1:1 CE Replay | 39.50 ± 1.79 (n=5) | 40.78 ± 1.40 (n=5) | 36.25 ± 9.27 (n=5) | 32.50 ± 12.02 (n=5) | 36.25 ± 5.23 (n=5) | 34.36 ± 22.44 (n=5) | 401412 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt1 | Uniform KL | 38.00 ± 3.63 (n=5) | 39.53 ± 4.37 (n=5) | 33.75 ± 5.59 (n=5) | 30.00 ± 9.27 (n=5) | 36.25 ± 8.15 (n=5) | 33.89 ± 18.68 (n=5) | 401412 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt1 | Plain LwF | 36.62 ± 2.01 (n=5) | 38.44 ± 1.78 (n=5) | 30.00 ± 2.80 (n=5) | 28.75 ± 7.13 (n=5) | 22.50 ± 7.13 (n=5) | 32.42 ± 23.18 (n=5) | 401412 | 0 | 401412 | 0 | 8 | 1 | — |
| tmt1 | Selective Rolling LwF | 36.25 ± 3.64 (n=5) | 38.91 ± 5.73 (n=5) | 23.75 ± 8.15 (n=5) | 27.50 ± 18.01 (n=5) | 45.00 ± 16.18 (n=5) | 8.94 ± 9.35 (n=5) | 401412 | 0 | 401412 | 0 | 8 | 1 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 37.38 ± 3.46 (n=5) | 39.84 ± 3.79 (n=5) | 28.75 ± 11.35 (n=5) | 26.25 ± 5.23 (n=5) | 23.75 ± 2.80 (n=5) | 23.89 ± 9.94 (n=5) | 401412 | 49440 | 802824 | 575680 | 10 | 1 | — |
| gdn | Online | 31.62 ± 5.50 (n=5) | 30.78 ± 6.31 (n=5) | 40.00 ± 7.13 (n=5) | 30.00 ± 2.80 (n=5) | 38.75 ± 11.18 (n=5) | 33.47 ± 14.00 (n=5) | 400404 | 0 | 0 | 0 | 8 | 1 | — |
| gdn | 1:1 CE Replay | 35.62 ± 3.03 (n=5) | 35.78 ± 4.40 (n=5) | 38.75 ± 5.23 (n=5) | 31.25 ± 14.66 (n=5) | 33.75 ± 9.48 (n=5) | 44.28 ± 6.05 (n=5) | 400404 | 1024 | 0 | 0 | 16 | 1 | — |
| gdn | Uniform KL | 31.25 ± 1.82 (n=5) | 30.47 ± 3.36 (n=5) | 33.75 ± 12.96 (n=5) | 35.00 ± 5.59 (n=5) | 32.50 ± 5.23 (n=5) | 26.45 ± 4.17 (n=5) | 400404 | 1024 | 0 | 2105344 | 16 | 1 | — |
| gdn | Plain LwF | 30.12 ± 4.41 (n=5) | 31.09 ± 5.48 (n=5) | 26.25 ± 11.18 (n=5) | 26.25 ± 9.27 (n=5) | 35.00 ± 9.48 (n=5) | 37.53 ± 23.70 (n=5) | 400404 | 0 | 400404 | 0 | 8 | 1 | — |
| gdn | Selective Rolling LwF | 32.12 ± 3.82 (n=5) | 32.97 ± 4.40 (n=5) | 30.00 ± 12.02 (n=5) | 27.50 ± 11.35 (n=5) | 33.75 ± 9.48 (n=5) | 27.12 ± 24.72 (n=5) | 400404 | 0 | 400404 | 0 | 8 | 1 | — |
| gdn | 10%-Buffer Streaming Hybrid | 31.38 ± 4.27 (n=5) | 32.66 ± 5.25 (n=5) | 28.75 ± 7.13 (n=5) | 23.75 ± 8.15 (n=5) | 37.50 ± 6.25 (n=5) | 9.32 ± 6.16 (n=5) | 400404 | 49440 | 800808 | 575680 | 10 | 1 | — |
| cms | Online | 30.25 ± 3.55 (n=5) | 30.31 ± 4.80 (n=5) | 30.00 ± 9.27 (n=5) | 30.00 ± 11.18 (n=5) | 32.50 ± 9.27 (n=5) | 45.14 ± 11.64 (n=5) | 404532 | 0 | 0 | 0 | 8 | 1 | — |
| cms | 1:1 CE Replay | 35.12 ± 3.79 (n=5) | 34.69 ± 4.47 (n=5) | 37.50 ± 6.25 (n=5) | 36.25 ± 2.80 (n=5) | 21.25 ± 9.48 (n=5) | 41.13 ± 13.49 (n=5) | 404532 | 1024 | 0 | 0 | 16 | 1 | — |
| cms | Uniform KL | 33.50 ± 2.28 (n=5) | 35.00 ± 3.00 (n=5) | 30.00 ± 5.23 (n=5) | 25.00 ± 6.25 (n=5) | 28.75 ± 14.39 (n=5) | 25.98 ± 12.43 (n=5) | 404532 | 1024 | 0 | 2105344 | 16 | 1 | — |
| cms | Plain LwF | 32.38 ± 6.27 (n=5) | 32.97 ± 7.68 (n=5) | 33.75 ± 7.13 (n=5) | 26.25 ± 9.27 (n=5) | 23.75 ± 5.23 (n=5) | 26.20 ± 11.36 (n=5) | 404532 | 0 | 404532 | 0 | 8 | 1 | — |
| cms | Selective Rolling LwF | 32.00 ± 4.11 (n=5) | 33.59 ± 4.72 (n=5) | 26.25 ± 2.80 (n=5) | 25.00 ± 11.69 (n=5) | 30.00 ± 12.81 (n=5) | 30.91 ± 12.61 (n=5) | 404532 | 0 | 404532 | 0 | 8 | 1 | — |
| cms | 10%-Buffer Streaming Hybrid | 35.25 ± 2.82 (n=5) | 36.41 ± 3.89 (n=5) | 36.25 ± 8.15 (n=5) | 25.00 ± 7.65 (n=5) | 23.75 ± 10.27 (n=5) | 18.14 ± 12.67 (n=5) | 404532 | 49440 | 809064 | 575680 | 10 | 1 | — |
| titans | Online | 33.25 ± 2.44 (n=5) | 35.62 ± 3.69 (n=5) | 27.50 ± 3.42 (n=5) | 20.00 ± 11.18 (n=5) | 42.50 ± 11.18 (n=5) | 17.33 ± 20.47 (n=5) | 398364 | 0 | 0 | 0 | 8 | 1 | — |
| titans | 1:1 CE Replay | 35.12 ± 1.62 (n=5) | 36.88 ± 2.84 (n=5) | 32.50 ± 13.55 (n=5) | 23.75 ± 5.23 (n=5) | 36.25 ± 2.80 (n=5) | 11.64 ± 12.78 (n=5) | 398364 | 1024 | 0 | 0 | 16 | 1 | — |
| titans | Uniform KL | 34.50 ± 2.14 (n=5) | 35.31 ± 3.47 (n=5) | 35.00 ± 10.46 (n=5) | 27.50 ± 7.13 (n=5) | 31.25 ± 4.42 (n=5) | 17.65 ± 15.03 (n=5) | 398364 | 1024 | 0 | 2105344 | 16 | 1 | — |
| titans | Plain LwF | 35.25 ± 2.78 (n=5) | 37.03 ± 3.11 (n=5) | 33.75 ± 5.59 (n=5) | 22.50 ± 14.39 (n=5) | 27.50 ± 3.42 (n=5) | 13.44 ± 12.40 (n=5) | 398364 | 0 | 398364 | 0 | 8 | 1 | — |
| titans | Selective Rolling LwF | 35.25 ± 3.17 (n=5) | 37.50 ± 3.27 (n=5) | 30.00 ± 5.23 (n=5) | 22.50 ± 20.54 (n=5) | 41.25 ± 12.96 (n=5) | 14.22 ± 15.95 (n=5) | 398364 | 0 | 398364 | 0 | 8 | 1 | — |
| titans | 10%-Buffer Streaming Hybrid | 34.12 ± 2.24 (n=5) | 35.16 ± 2.76 (n=5) | 33.75 ± 5.59 (n=5) | 26.25 ± 12.02 (n=5) | 26.25 ± 12.02 (n=5) | 13.95 ± 13.58 (n=5) | 398364 | 49440 | 796728 | 575680 | 10 | 1 | — |
| tmt0 + TBPTT (K=8) | Online | 35.62 ± 1.93 (n=5) | 37.19 ± 3.11 (n=5) | 32.50 ± 10.27 (n=5) | 26.25 ± 12.81 (n=5) | 40.00 ± 5.59 (n=5) | 27.23 ± 17.44 (n=5) | 398340 | 0 | 0 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 40.88 ± 3.11 (n=5) | 41.56 ± 3.00 (n=5) | 36.25 ± 5.23 (n=5) | 40.00 ± 11.35 (n=5) | 33.75 ± 11.35 (n=5) | 43.18 ± 11.90 (n=5) | 398340 | 1024 | 0 | 0 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 39.38 ± 1.93 (n=5) | 40.62 ± 2.92 (n=5) | 32.50 ± 8.15 (n=5) | 36.25 ± 11.18 (n=5) | 32.50 ± 2.80 (n=5) | 32.40 ± 17.44 (n=5) | 398340 | 1024 | 0 | 2105344 | 16 | 1 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 35.88 ± 2.67 (n=5) | 37.81 ± 3.11 (n=5) | 31.25 ± 9.88 (n=5) | 25.00 ± 11.69 (n=5) | 23.75 ± 5.23 (n=5) | 29.33 ± 14.37 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 36.38 ± 3.63 (n=5) | 37.66 ± 5.62 (n=5) | 30.00 ± 8.15 (n=5) | 32.50 ± 16.18 (n=5) | 35.00 ± 10.46 (n=5) | 18.01 ± 9.92 (n=5) | 398340 | 0 | 398340 | 0 | 8 | 1 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 38.00 ± 2.52 (n=5) | 39.53 ± 2.38 (n=5) | 35.00 ± 9.48 (n=5) | 28.75 ± 5.59 (n=5) | 20.00 ± 5.23 (n=5) | 31.01 ± 10.14 (n=5) | 398340 | 49440 | 796680 | 575680 | 10 | 1 | — |
| tmt0 + Modular Adapter | Online | 32.50 ± 2.38 (n=5) | 33.91 ± 3.15 (n=5) | 26.25 ± 6.85 (n=5) | 27.50 ± 8.39 (n=5) | 31.25 ± 8.84 (n=5) | 22.31 ± 7.87 (n=5) | 410660 | 0 | 0 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 34.12 ± 1.96 (n=5) | 35.31 ± 2.17 (n=5) | 31.25 ± 6.25 (n=5) | 27.50 ± 14.39 (n=5) | 21.25 ± 11.35 (n=5) | 24.29 ± 18.14 (n=5) | 410660 | 1024 | 0 | 0 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 34.62 ± 1.30 (n=5) | 36.25 ± 2.63 (n=5) | 33.75 ± 5.59 (n=5) | 22.50 ± 12.96 (n=5) | 26.25 ± 12.02 (n=5) | 21.79 ± 29.62 (n=5) | 410660 | 1024 | 0 | 2105344 | 16 | 1 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 36.25 ± 3.42 (n=5) | 38.44 ± 3.24 (n=5) | 30.00 ± 5.23 (n=5) | 25.00 ± 9.88 (n=5) | 20.00 ± 6.85 (n=5) | 26.33 ± 6.71 (n=5) | 410660 | 0 | 398340 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 33.50 ± 2.19 (n=5) | 35.31 ± 3.68 (n=5) | 23.75 ± 6.85 (n=5) | 28.75 ± 16.30 (n=5) | 26.25 ± 8.15 (n=5) | 20.77 ± 12.47 (n=5) | 410660 | 0 | 410660 | 0 | 8 | 1 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 34.62 ± 3.17 (n=5) | 36.09 ± 3.10 (n=5) | 30.00 ± 5.23 (n=5) | 27.50 ± 7.13 (n=5) | 21.25 ± 9.48 (n=5) | 19.73 ± 5.11 (n=5) | 410660 | 49440 | 410660 | 575680 | 10 | 1 | 0.0 |

### 8N · 2 shift epochs

| Architecture | Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % | Parameter B | Buffer B | Anchor B | Wake anchor B | Updates | Shift epochs | Detach Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 38.38 ± 3.21 (n=5) | 35.78 ± 2.02 (n=5) | 48.75 ± 2.80 (n=5) | 48.75 ± 14.92 (n=5) | 32.50 ± 10.27 (n=5) | 55.46 ± 15.12 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 | 1:1 CE Replay | 47.75 ± 2.95 (n=5) | 43.44 ± 3.89 (n=5) | 68.75 ± 7.65 (n=5) | 61.25 ± 11.18 (n=5) | 16.25 ± 12.18 (n=5) | 65.97 ± 20.31 (n=5) | 398340 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt0 | Uniform KL | 44.75 ± 3.89 (n=5) | 45.31 ± 2.65 (n=5) | 46.25 ± 10.46 (n=5) | 38.75 ± 16.18 (n=5) | 37.50 ± 8.84 (n=5) | 36.67 ± 23.77 (n=5) | 398340 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt0 | Plain LwF | 37.38 ± 2.81 (n=5) | 36.88 ± 3.60 (n=5) | 38.75 ± 8.15 (n=5) | 40.00 ± 19.57 (n=5) | 17.50 ± 10.27 (n=5) | 31.90 ± 17.68 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | Selective Rolling LwF | 38.25 ± 3.99 (n=5) | 37.81 ± 3.69 (n=5) | 42.50 ± 9.27 (n=5) | 37.50 ± 12.50 (n=5) | 35.00 ± 11.35 (n=5) | 45.97 ± 12.44 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 | 10%-Buffer Streaming Hybrid | 40.00 ± 4.78 (n=5) | 40.94 ± 5.78 (n=5) | 40.00 ± 5.59 (n=5) | 32.50 ± 6.85 (n=5) | 20.00 ± 5.23 (n=5) | 34.72 ± 17.09 (n=5) | 398340 | 49440 | 796680 | 575680 | 20 | 2 | — |
| tmt1 | Online | 38.12 ± 3.51 (n=5) | 35.16 ± 4.17 (n=5) | 52.50 ± 12.18 (n=5) | 47.50 ± 8.39 (n=5) | 27.50 ± 5.59 (n=5) | 52.84 ± 11.25 (n=5) | 401412 | 0 | 0 | 0 | 16 | 2 | — |
| tmt1 | 1:1 CE Replay | 47.75 ± 3.30 (n=5) | 42.34 ± 2.67 (n=5) | 73.75 ± 8.15 (n=5) | 65.00 ± 13.69 (n=5) | 17.50 ± 12.02 (n=5) | 72.13 ± 19.49 (n=5) | 401412 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt1 | Uniform KL | 45.00 ± 4.05 (n=5) | 44.06 ± 4.37 (n=5) | 50.00 ± 10.83 (n=5) | 47.50 ± 11.35 (n=5) | 27.50 ± 10.46 (n=5) | 51.33 ± 20.12 (n=5) | 401412 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt1 | Plain LwF | 37.12 ± 3.97 (n=5) | 37.34 ± 3.84 (n=5) | 36.25 ± 5.23 (n=5) | 36.25 ± 12.02 (n=5) | 15.00 ± 7.13 (n=5) | 47.84 ± 16.53 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | Selective Rolling LwF | 38.88 ± 3.41 (n=5) | 37.66 ± 2.78 (n=5) | 47.50 ± 9.48 (n=5) | 40.00 ± 20.06 (n=5) | 36.25 ± 16.18 (n=5) | 48.50 ± 23.08 (n=5) | 401412 | 0 | 401412 | 0 | 16 | 2 | — |
| tmt1 | 10%-Buffer Streaming Hybrid | 39.62 ± 3.82 (n=5) | 40.47 ± 4.60 (n=5) | 35.00 ± 7.13 (n=5) | 37.50 ± 7.65 (n=5) | 20.00 ± 5.23 (n=5) | 46.44 ± 15.03 (n=5) | 401412 | 49440 | 802824 | 575680 | 20 | 2 | — |
| gdn | Online | 31.75 ± 2.23 (n=5) | 28.91 ± 3.36 (n=5) | 42.50 ± 19.47 (n=5) | 43.75 ± 8.84 (n=5) | 25.00 ± 9.88 (n=5) | 57.46 ± 10.10 (n=5) | 400404 | 0 | 0 | 0 | 16 | 2 | — |
| gdn | 1:1 CE Replay | 37.88 ± 4.30 (n=5) | 35.62 ± 3.25 (n=5) | 48.75 ± 12.02 (n=5) | 45.00 ± 10.27 (n=5) | 27.50 ± 7.13 (n=5) | 57.88 ± 6.98 (n=5) | 400404 | 1024 | 0 | 0 | 32 | 2 | — |
| gdn | Uniform KL | 34.62 ± 3.87 (n=5) | 35.31 ± 4.19 (n=5) | 31.25 ± 6.25 (n=5) | 32.50 ± 6.85 (n=5) | 32.50 ± 5.23 (n=5) | 20.30 ± 8.30 (n=5) | 400404 | 1024 | 0 | 2105344 | 32 | 2 | — |
| gdn | Plain LwF | 35.62 ± 6.06 (n=5) | 34.53 ± 7.13 (n=5) | 38.75 ± 11.18 (n=5) | 41.25 ± 14.39 (n=5) | 32.50 ± 8.15 (n=5) | 32.27 ± 17.31 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | Selective Rolling LwF | 32.62 ± 2.70 (n=5) | 30.31 ± 1.40 (n=5) | 42.50 ± 13.55 (n=5) | 41.25 ± 14.39 (n=5) | 38.75 ± 13.55 (n=5) | 39.78 ± 22.81 (n=5) | 400404 | 0 | 400404 | 0 | 16 | 2 | — |
| gdn | 10%-Buffer Streaming Hybrid | 35.12 ± 4.89 (n=5) | 35.62 ± 5.32 (n=5) | 32.50 ± 11.18 (n=5) | 33.75 ± 18.01 (n=5) | 25.00 ± 12.50 (n=5) | 32.19 ± 23.47 (n=5) | 400404 | 49440 | 800808 | 575680 | 20 | 2 | — |
| cms | Online | 33.50 ± 4.06 (n=5) | 28.75 ± 6.64 (n=5) | 47.50 ± 14.39 (n=5) | 57.50 ± 16.77 (n=5) | 17.50 ± 9.27 (n=5) | 68.50 ± 14.91 (n=5) | 404532 | 0 | 0 | 0 | 16 | 2 | — |
| cms | 1:1 CE Replay | 38.88 ± 3.49 (n=5) | 35.78 ± 3.33 (n=5) | 53.75 ± 9.48 (n=5) | 48.75 ± 16.18 (n=5) | 20.00 ± 6.85 (n=5) | 63.34 ± 13.62 (n=5) | 404532 | 1024 | 0 | 0 | 32 | 2 | — |
| cms | Uniform KL | 35.62 ± 2.90 (n=5) | 34.69 ± 5.05 (n=5) | 41.25 ± 12.18 (n=5) | 37.50 ± 7.65 (n=5) | 26.25 ± 12.81 (n=5) | 29.82 ± 14.46 (n=5) | 404532 | 1024 | 0 | 2105344 | 32 | 2 | — |
| cms | Plain LwF | 36.75 ± 4.95 (n=5) | 35.62 ± 7.07 (n=5) | 45.00 ± 11.18 (n=5) | 37.50 ± 11.69 (n=5) | 22.50 ± 12.18 (n=5) | 45.37 ± 22.27 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | Selective Rolling LwF | 35.75 ± 5.37 (n=5) | 33.28 ± 7.13 (n=5) | 48.75 ± 15.56 (n=5) | 42.50 ± 18.43 (n=5) | 33.75 ± 15.69 (n=5) | 48.64 ± 26.34 (n=5) | 404532 | 0 | 404532 | 0 | 16 | 2 | — |
| cms | 10%-Buffer Streaming Hybrid | 35.38 ± 3.08 (n=5) | 35.78 ± 5.16 (n=5) | 37.50 ± 9.88 (n=5) | 30.00 ± 9.27 (n=5) | 22.50 ± 10.46 (n=5) | 31.53 ± 20.02 (n=5) | 404532 | 49440 | 809064 | 575680 | 20 | 2 | — |
| titans | Online | 32.25 ± 3.08 (n=5) | 31.56 ± 3.93 (n=5) | 38.75 ± 5.23 (n=5) | 31.25 ± 8.84 (n=5) | 43.75 ± 13.98 (n=5) | 17.28 ± 9.79 (n=5) | 398364 | 0 | 0 | 0 | 16 | 2 | — |
| titans | 1:1 CE Replay | 34.12 ± 2.71 (n=5) | 33.12 ± 4.23 (n=5) | 41.25 ± 5.59 (n=5) | 35.00 ± 5.59 (n=5) | 31.25 ± 9.88 (n=5) | 24.30 ± 12.13 (n=5) | 398364 | 1024 | 0 | 0 | 32 | 2 | — |
| titans | Uniform KL | 33.88 ± 1.35 (n=5) | 33.75 ± 2.73 (n=5) | 37.50 ± 6.25 (n=5) | 31.25 ± 7.65 (n=5) | 28.75 ± 7.13 (n=5) | 22.80 ± 8.63 (n=5) | 398364 | 1024 | 0 | 2105344 | 32 | 2 | — |
| titans | Plain LwF | 34.38 ± 2.76 (n=5) | 35.62 ± 2.80 (n=5) | 33.75 ± 3.42 (n=5) | 25.00 ± 15.31 (n=5) | 33.75 ± 12.96 (n=5) | 19.95 ± 10.24 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | Selective Rolling LwF | 36.00 ± 2.01 (n=5) | 36.56 ± 2.24 (n=5) | 36.25 ± 5.23 (n=5) | 31.25 ± 17.12 (n=5) | 41.25 ± 12.96 (n=5) | 22.12 ± 8.17 (n=5) | 398364 | 0 | 398364 | 0 | 16 | 2 | — |
| titans | 10%-Buffer Streaming Hybrid | 34.75 ± 2.15 (n=5) | 36.25 ± 2.80 (n=5) | 33.75 ± 7.13 (n=5) | 23.75 ± 12.81 (n=5) | 28.75 ± 12.18 (n=5) | 21.64 ± 14.92 (n=5) | 398364 | 49440 | 796728 | 575680 | 20 | 2 | — |
| tmt0 + TBPTT (K=8) | Online | 37.62 ± 3.38 (n=5) | 35.00 ± 2.50 (n=5) | 45.00 ± 5.23 (n=5) | 51.25 ± 16.18 (n=5) | 30.00 ± 12.02 (n=5) | 57.41 ± 16.39 (n=5) | 398340 | 0 | 0 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 1:1 CE Replay | 48.25 ± 2.63 (n=5) | 43.91 ± 3.80 (n=5) | 70.00 ± 2.80 (n=5) | 61.25 ± 12.02 (n=5) | 17.50 ± 10.27 (n=5) | 70.43 ± 19.08 (n=5) | 398340 | 1024 | 0 | 0 | 32 | 2 | — |
| tmt0 + TBPTT (K=8) | Uniform KL | 44.38 ± 4.74 (n=5) | 44.22 ± 3.15 (n=5) | 48.75 ± 11.18 (n=5) | 41.25 ± 21.01 (n=5) | 36.25 ± 12.81 (n=5) | 38.58 ± 24.12 (n=5) | 398340 | 1024 | 0 | 2105344 | 32 | 2 | — |
| tmt0 + TBPTT (K=8) | Plain LwF | 36.88 ± 2.38 (n=5) | 36.56 ± 2.89 (n=5) | 37.50 ± 8.84 (n=5) | 38.75 ± 17.34 (n=5) | 17.50 ± 10.27 (n=5) | 34.36 ± 18.13 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | Selective Rolling LwF | 37.88 ± 3.08 (n=5) | 37.66 ± 3.00 (n=5) | 41.25 ± 7.13 (n=5) | 36.25 ± 14.25 (n=5) | 36.25 ± 10.27 (n=5) | 43.99 ± 14.54 (n=5) | 398340 | 0 | 398340 | 0 | 16 | 2 | — |
| tmt0 + TBPTT (K=8) | 10%-Buffer Streaming Hybrid | 40.12 ± 5.05 (n=5) | 41.09 ± 6.02 (n=5) | 40.00 ± 5.59 (n=5) | 32.50 ± 6.85 (n=5) | 21.25 ± 5.59 (n=5) | 28.44 ± 16.98 (n=5) | 398340 | 49440 | 796680 | 575680 | 20 | 2 | — |
| tmt0 + Modular Adapter | Online | 37.00 ± 4.97 (n=5) | 37.34 ± 5.31 (n=5) | 36.25 ± 11.18 (n=5) | 35.00 ± 10.46 (n=5) | 23.75 ± 8.15 (n=5) | 45.25 ± 22.50 (n=5) | 410660 | 0 | 0 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 36.00 ± 1.69 (n=5) | 36.41 ± 1.80 (n=5) | 37.50 ± 8.84 (n=5) | 31.25 ± 12.50 (n=5) | 22.50 ± 12.18 (n=5) | 32.78 ± 20.45 (n=5) | 410660 | 1024 | 0 | 0 | 32 | 2 | 0.0 |
| tmt0 + Modular Adapter | Uniform KL | 35.50 ± 2.98 (n=5) | 37.03 ± 3.30 (n=5) | 30.00 ± 6.85 (n=5) | 28.75 ± 18.54 (n=5) | 28.75 ± 7.13 (n=5) | 18.71 ± 15.60 (n=5) | 410660 | 1024 | 0 | 2105344 | 32 | 2 | 0.0 |
| tmt0 + Modular Adapter | Plain LwF | 36.38 ± 3.11 (n=5) | 37.97 ± 3.43 (n=5) | 32.50 ± 6.85 (n=5) | 27.50 ± 9.48 (n=5) | 23.75 ± 8.15 (n=5) | 25.35 ± 16.83 (n=5) | 410660 | 0 | 398340 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | Selective Rolling LwF | 36.38 ± 3.20 (n=5) | 36.72 ± 2.28 (n=5) | 31.25 ± 15.93 (n=5) | 38.75 ± 18.43 (n=5) | 20.00 ± 8.15 (n=5) | 41.25 ± 22.09 (n=5) | 410660 | 0 | 410660 | 0 | 16 | 2 | 0.0 |
| tmt0 + Modular Adapter | 10%-Buffer Streaming Hybrid | 37.50 ± 1.98 (n=5) | 39.06 ± 3.45 (n=5) | 31.25 ± 6.25 (n=5) | 31.25 ± 13.98 (n=5) | 20.00 ± 8.15 (n=5) | 19.21 ± 7.60 (n=5) | 410660 | 49440 | 410660 | 575680 | 20 | 2 | 0.0 |

## Raw JSON and reproduction

The files below are gitignored. The hash for `runs/cl-suite-v3.json` identifies a locally merged summary produced after all five seed shards completed. Freeze `00519e5` provides the shard CLI and summary functions. The merge itself ran in a local publishing script outside the tracked CLI. Fresh runs vary in shard and batch timing fields, which changes the hashes.

| Local artifact | SHA-256 |
| --- | --- |
| `runs/cl-suite-v3-seed-99.json` | `d51005a443d15802099398d11b210b1cd4501f2242c0d4a895fb1ee1ab69a93b` |
| `runs/cl-suite-v3-seed-110.json` | `3688ca675b46ce2ae2c72c89b6ed9b56085413664fc14e0407891741eef86865` |
| `runs/cl-suite-v3-seed-121.json` | `745439f73251ca2af7bbd70a71dd756f3b85e9fd7e14a89c02d9953edf298439` |
| `runs/cl-suite-v3-seed-132.json` | `16db4e741a5b44964fe797bc6e51c0ac7290240e7404171a114c469aa0f4c4fc` |
| `runs/cl-suite-v3-seed-143.json` | `3c6cee89bfaa8dc6003bbc43cffec1b82c633f59ecdace52ea479e2d2d65505d` |
| `runs/cl-suite-v3.json` | `c8f72f549b87ce4580cab29dc20c062a31a7ada6cd5ed22b1ee08e23b5a0a1c9` |

Run from the repository root in the benchmark environment. The original shard batch ran concurrently, and its elapsed wall time was measured across the whole batch.

```bash
set -e
mkdir -p runs
start=$SECONDS
pids=()
for seed in 99 110 121 132 143; do
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m tmt cl-suite-v3 \
    --seeds "$seed" --json "runs/cl-suite-v3-seed-$seed.json" \
    --markdown "runs/cl-suite-v3-seed-$seed.md" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
test "$status" -eq 0
export SHARD_WALL_SECONDS=$((SECONDS - start))
```

After the shard loop, load the five JSON files in seed order. Keep the first shard's `schema_version`, `benchmark`, `horizons`, `protocol`, and `verification`. Replace `seeds` with the full list, concatenate the `runs` arrays in shard order, and recompute `summary` from those rows for horizons 4 and 8. Set `wall_seconds` to the elapsed seconds for the concurrent batch (3,560 for the archived run). Add `freeze_commit` and `source_sha256`, a mapping from shard basenames to SHA-256 hashes of their raw bytes. This reproduces the merge after successful shard runs.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from tmt.cli.handlers import atomic_report
from tmt.runtime import cl_suite, cl_suite_v3

folder = Path("runs")
shards = []
hashes = {}
for seed in cl_suite_v3.SEEDS:
    path = folder / f"cl-suite-v3-seed-{seed}.json"
    raw = path.read_bytes()
    shard = json.loads(raw)
    assert shard["seeds"] == [seed] and shard["horizons"] == [4, 8]
    shards.append(shard)
    hashes[path.name] = hashlib.sha256(raw).hexdigest()

for shard in shards:
    for key in ("schema_version", "benchmark", "protocol", "verification"):
        assert shard[key] == shards[0][key]

rows = [row for shard in shards for row in shard["runs"]]
report = {
    **shards[0],
    "seeds": cl_suite_v3.SEEDS,
    "runs": rows,
    "summary": cl_suite_v3.summarize(rows, cl_suite_v3.HORIZONS),
    "wall_seconds": int(os.environ["SHARD_WALL_SECONDS"]),
    "freeze_commit": "00519e51a2e32b96d342acfaee913e2560d27da4",
    "source_sha256": hashes,
}
atomic_report(folder / "cl-suite-v3.json", cl_suite.json_report(report))
PY
```

**Overwrite warning.** A single unsharded run using the default `--json` target overwrites any locally merged summary at `runs/cl-suite-v3.json`. Always pass an explicit `--json` path for standalone or shard runs. For a standalone report across all seeds, use `PYTHONPATH=./src python -m tmt cl-suite-v3 --json runs/cl-suite-v3-standalone.json --markdown runs/cl-suite-v3-standalone.md`.

### Report writes and verification

On Host R WSL, `atomic_report` stages a mode `0600` temporary file, so the replacement inherits those permissions instead of the usual umask-derived creation mode. The function fsyncs the file and leaves the parent directory unsynced. JSON and Markdown are replaced independently, so a failure between the two replacements can leave reports from different runs. The unit test exercises failure cleanup and preservation of the existing destination. Suite execution covers successful report replacement.

The raw JSON `verification` block contains boolean and zero attestation literals rather than per-night logged measurements. Runtime `RuntimeError` guards enforce the corresponding invariants during the benchmark. In particular, each adapter night's guard checks exact detach logits, frozen base parameters, and the base optimizer step. The `520/520` result rests on those guards passing across 13 distinct adapter trajectories per seed × 5 seeds × 8 nights. The per-night record includes the maximum detach logit delta, but the full invariant count cannot be recalculated from the top-level attestations.

### Audit provenance

Claude Sonnet 5.5 completed `R-AUDIT-CLAUDE-UNIFIED-CL-V3` at `9a9ac9f` with **APPROVED WITH RESERVATIONS** (0 Critical, 0 High, 1 Medium and 4 Low). The audit reported `260 passed in 151.87s (0:02:31)` on Host R WSL1 CPU.

The pre-wave ancestors `7613659feb7bd903a642a5afc167edccac3137b4` and `ccc6c331b69cfd27a3ec9bb2a920d30ebbb3d257` carry `Co-authored-by: Cursor` trailers. These tool attributions are non-PII metadata inherited from earlier branch history.
