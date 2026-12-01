# Metal scaling and contextual-prototype router

## Protocol and limits

The implementation and protocol were frozen at `14f32caef5c27e1095a4cfdacce831e7847188d4` before evaluating seeds 99, 110 and 121. These seeds do not overlap the previously reported 11–55 or 44–88 sets. MLX 0.32.5 used `Device(gpu, 0)`. Results are three-seed means ± sample standard deviations; they are synthetic experiments, not evidence of general language understanding.

The scaling matrix uses one revision, four layers, batch 16 and width 16. Each arm starts from the same independently initialized, 32-update warmup per architecture and seed. Each receives exactly 16 observed optimizer updates and 4,096 CE targets; replay substitutes prior examples within that budget. The hybrid uses six of 64 prior documents and 384 replay targets; 1:1 replay uses all 64 prior documents and 2,048 replay targets. Selective LwF and the hybrid add KL computation. Conditional revision is the proportion of updated facts initially preferring the old value that subsequently prefer the new value, averaged over eligible seeds; missing denominators are excluded. Therefore equal update and CE-target budgets do not imply equal compute.

For the multi-slot matrix arm the base is frozen and a four-slot rank-8 residual alone is optimized, so only gated examples contribute adapter gradients. LwF compares to the frozen base, which is also the initially zero-residual adapter teacher for this one-revision experiment. Prototype storage is reported separately from total model parameter counts. The per-sequence gate is applied to all target positions; active-target counts below reflect this and include replay. The four architecture baselines update their full model. This is a consequential difference in optimization, not a matched trainable-parameter comparison.

The router takes the frozen warmup model’s causal representation at the fixed symbol position and performs cosine nearest-prototype matching. All shift documents are available for unsupervised enrollment; their contextual vectors are clustered with farthest-first centers into K slots, and prototypes and slot assignments are stored. Inference consults vectors and a fixed cosine threshold of 0.99, never a key/slot label or key table. The threshold was selected using only dev seeds 11 and 22. The prior exact-key experiment remains in the repository as a historical baseline; the new experiment uses the contextual router. Retaining one prototype per enrollment document means memory grows with the enrollment set.

The stress prompts retain the same symbol and fixed position. `Save c0de` changes one context byte, while `Give code` substitutes the first word. This tests limited context noise and a template substitution, not arbitrary paraphrases, misspelled symbols, or out-of-distribution language. Evaluation-only identities map each fact to the slot assigned to its `Save` enrollment prompt; precision is correct-slot activations divided by all activations, and accuracy is correct-slot activations divided by all queries. Different enrollment contexts for a fact can themselves receive different slots. “Never seen” means absent as a key in both warmup and shift; the corresponding characters may still occur in the template text.

The eight-night router experiment uses the same eight-night synthetic revision stream as the prior report, with Online adapter updates only. The same updated values cycle every four nights. Each night has 16 observed updates and 4,096 CE targets; active targets can be lower. Detached comparisons test all held-out fact prompts against the warmup reference and require exact parameter equality and maximum absolute logit difference 0.0.

Throughput is optimized CE targets divided by training-arm elapsed time. Peak MLX active bytes are the mean of per-arm peaks and can include model, optimizer, teacher, intermediate and other live allocations; they are not buffer size. Background sampling observes the known competing benchmark process, not actual GPU utilization or every Metal client; wall times and throughput are not isolated.

## Matched-parameter scaling matrix

Each entry is a mean ± sample SD across seeds; a parenthesized number after conditional revision denotes the number of eligible seeds when fewer than three.

### Dimension 128

| Architecture | Method | Parameters | Unchanged % | New % | Updated % | Conditional revision % | CE targets/s | Peak active bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | Online | 263,169 | 47.9 ± 7.2 | 93.8 ± 6.2 | 85.4 ± 20.1 | 85.1 ± 19.9 | 22,138 ± 3,489 | 31,683,724 ± 11,882,015 |
| tmt0 | Selective Conflict-Masked LwF | 263,169 | 47.9 ± 13.0 | 91.7 ± 14.4 | 85.4 ± 25.3 | 89.6 ± 18.0 | 14,948 ± 2,314 | 37,200,005 ± 4,527,705 |
| tmt0 | 10%-Buffer Hybrid | 263,169 | 58.3 ± 9.5 | 93.8 ± 6.2 | 83.3 ± 23.7 | 85.1 ± 19.9 | 14,660 ± 3,845 | 32,812,228 ± 10,358,998 |
| tmt0 | 1:1 CE Replay | 263,169 | 87.5 ± 6.2 | 87.5 ± 10.8 | 52.1 ± 15.7 | 50.8 ± 15.5 | 19,811 ± 3,872 | 33,515,117 ± 10,350,155 |
| tmt1 | Online | 263,681 | 18.8 ± 6.2 | 89.6 ± 9.5 | 95.8 ± 7.2 | 97.9 ± 3.6 | 12,226 ± 2,845 | 36,130,228 ± 6,553,702 |
| tmt1 | Selective Conflict-Masked LwF | 263,681 | 35.4 ± 20.1 | 87.5 ± 6.2 | 87.5 ± 16.5 | 87.5 ± 16.5 | 9,551 ± 2,274 | 40,741,684 ± 5,396,927 |
| tmt1 | 10%-Buffer Hybrid | 263,681 | 50.0 ± 6.2 | 81.2 ± 10.8 | 77.1 ± 9.5 | 79.2 ± 9.5 | 10,631 ± 1,857 | 40,549,645 ± 5,396,465 |
| tmt1 | 1:1 CE Replay | 263,681 | 79.2 ± 30.8 | 72.9 ± 26.0 | 41.7 ± 18.0 | 45.8 ± 15.7 | 13,771 ± 1,429 | 41,713,995 ± 8,468,411 |
| gdn | Online | 263,177 | 29.2 ± 7.2 | 75.0 ± 12.5 | 85.4 ± 25.3 | 89.7 ± 17.8 | 6,171 ± 947 | 34,003,605 ± 2,229,458 |
| gdn | Selective Conflict-Masked LwF | 263,177 | 45.8 ± 9.5 | 62.5 ± 10.8 | 75.0 ± 16.5 | 81.9 ± 25.0 | 4,341 ± 884 | 36,550,781 ± 3,096,182 |
| gdn | 10%-Buffer Hybrid | 263,177 | 52.1 ± 9.5 | 68.8 ± 10.8 | 83.3 ± 3.6 | 92.8 ± 0.5 | 4,758 ± 1,331 | 36,549,984 ± 1,603,787 |
| gdn | 1:1 CE Replay | 263,177 | 77.1 ± 3.6 | 64.6 ± 19.1 | 37.5 ± 0.0 | 38.0 ± 10.4 | 7,116 ± 2,122 | 38,602,748 ± 2,347,952 |
| cms | Online | 263,193 | 39.6 ± 14.4 | 93.8 ± 10.8 | 85.4 ± 9.5 | 91.0 ± 9.4 | 8,764 ± 3,556 | 44,279,800 ± 15,723,391 |
| cms | Selective Conflict-Masked LwF | 263,193 | 39.6 ± 3.6 | 79.2 ± 9.5 | 79.2 ± 13.0 | 86.1 ± 12.7 | 6,246 ± 2,668 | 48,440,488 ± 13,728,844 |
| cms | 10%-Buffer Hybrid | 263,193 | 45.8 ± 15.7 | 81.2 ± 22.5 | 64.6 ± 29.5 | 76.4 ± 10.5 | 6,273 ± 2,387 | 49,983,448 ± 13,251,833 |
| cms | 1:1 CE Replay | 263,193 | 77.1 ± 9.5 | 85.4 ± 14.4 | 54.2 ± 15.7 | 55.6 ± 11.5 | 8,954 ± 3,569 | 47,969,973 ± 13,629,580 |
| tmt0 + Multi-Slot Adapter | Online | 275,489 | 89.6 ± 3.6 | 20.8 ± 20.1 | 58.3 ± 9.5 | 63.9 ± 19.0 | 19,205 ± 12,798 | 20,925,518 ± 11,836,084 |
| tmt0 + Multi-Slot Adapter | Selective Conflict-Masked LwF | 275,489 | 91.7 ± 3.6 | 20.8 ± 20.1 | 58.3 ± 3.6 | 57.5 ± 6.6 | 16,304 ± 6,475 | 21,401,792 ± 11,496,837 |
| tmt0 + Multi-Slot Adapter | 10%-Buffer Hybrid | 275,489 | 91.7 ± 7.2 | 20.8 ± 20.1 | 47.9 ± 3.6 | 51.1 ± 13.5 | 15,254 ± 6,383 | 21,402,060 ± 10,342,514 |
| tmt0 + Multi-Slot Adapter | 1:1 CE Replay | 275,489 | 95.8 ± 7.2 | 20.8 ± 15.7 | 12.5 ± 12.5 | 9.0 ± 10.1 | 21,830 ± 6,247 | 20,400,007 ± 10,745,250 |

Parameter range: 263,169–275,489; max/min spread 4.68%.

### Dimension 256

| Architecture | Method | Parameters | Unchanged % | New % | Updated % | Conditional revision % | CE targets/s | Peak active bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | Online | 921,345 | 64.6 ± 14.4 | 93.8 ± 6.2 | 68.8 ± 16.5 | 70.7 ± 21.3 | 16,719 ± 6,792 | 116,330,517 ± 20,123,869 |
| tmt0 | Selective Conflict-Masked LwF | 921,345 | 47.9 ± 9.5 | 81.2 ± 27.2 | 56.2 ± 28.6 | 68.1 ± 19.1 | 11,372 ± 2,685 | 129,374,256 ± 19,128,344 |
| tmt0 | 10%-Buffer Hybrid | 921,345 | 68.8 ± 6.2 | 89.6 ± 7.2 | 54.2 ± 31.5 | 63.9 ± 23.4 | 12,550 ± 3,301 | 130,988,467 ± 20,544,795 |
| tmt0 | 1:1 CE Replay | 921,345 | 81.2 ± 12.5 | 87.5 ± 10.8 | 20.8 ± 7.2 | 18.6 ± 16.4 | 13,968 ± 2,394 | 128,517,629 ± 23,185,101 |
| tmt1 | Online | 920,321 | 58.3 ± 15.7 | 91.7 ± 9.5 | 45.8 ± 15.7 | 54.4 ± 7.8 | 10,188 ± 2,694 | 117,976,923 ± 33,789,873 |
| tmt1 | Selective Conflict-Masked LwF | 920,321 | 56.2 ± 10.8 | 91.7 ± 9.5 | 31.2 ± 6.2 | 29.3 ± 17.6 | 7,090 ± 1,723 | 134,799,279 ± 35,449,613 |
| tmt1 | 10%-Buffer Hybrid | 920,321 | 47.9 ± 15.7 | 89.6 ± 9.5 | 33.3 ± 3.6 | 39.3 ± 12.6 | 6,230 ± 410 | 134,799,557 ± 35,449,486 |
| tmt1 | 1:1 CE Replay | 920,321 | 83.3 ± 3.6 | 87.5 ± 6.2 | 14.6 ± 3.6 | 18.8 ± 13.2 | 7,679 ± 1,761 | 137,915,461 ± 34,489,899 |
| gdn | Online | 921,353 | 18.8 ± 10.8 | 58.3 ± 9.5 | 66.7 ± 7.2 | 80.8 ± 0.7 | 4,920 ± 1,259 | 109,619,055 ± 29,934,711 |
| gdn | Selective Conflict-Masked LwF | 921,353 | 35.4 ± 7.2 | 64.6 ± 18.0 | 37.5 ± 16.5 | 65.0 ± 7.6 | 3,845 ± 689 | 95,814,544 ± 35,372,161 |
| gdn | 10%-Buffer Hybrid | 921,353 | 33.3 ± 20.1 | 60.4 ± 20.1 | 56.2 ± 6.2 | 57.5 ± 6.6 | 4,035 ± 760 | 95,814,977 ± 35,713,466 |
| gdn | 1:1 CE Replay | 921,353 | 79.2 ± 13.0 | 64.6 ± 3.6 | 29.2 ± 7.2 | 30.8 ± 6.3 | 5,166 ± 1,331 | 102,844,369 ± 35,569,078 |
| cms | Online | 921,369 | 41.7 ± 9.5 | 58.3 ± 3.6 | 52.1 ± 9.5 | 77.4 ± 14.2 | 6,860 ± 2,206 | 125,777,328 ± 35,576,968 |
| cms | Selective Conflict-Masked LwF | 921,369 | 37.5 ± 0.0 | 52.1 ± 7.2 | 41.7 ± 18.0 | 56.5 ± 18.5 | 5,679 ± 2,137 | 134,344,503 ± 35,571,021 |
| cms | 10%-Buffer Hybrid | 921,369 | 35.4 ± 7.2 | 54.2 ± 15.7 | 56.2 ± 0.0 | 69.7 ± 13.2 | 5,861 ± 2,127 | 126,909,299 ± 23,138,971 |
| cms | 1:1 CE Replay | 921,369 | 66.7 ± 9.5 | 56.2 ± 12.5 | 37.5 ± 18.8 | 40.0 ± 21.1 | 8,327 ± 3,603 | 113,312,872 ± 15,090,740 |
| tmt0 + Multi-Slot Adapter | Online | 937,761 | 70.8 ± 3.6 | 35.4 ± 7.2 | 56.2 ± 27.2 | 58.7 ± 35.8 | 16,357 ± 12,470 | 70,718,855 ± 15,084,436 |
| tmt0 + Multi-Slot Adapter | Selective Conflict-Masked LwF | 937,761 | 70.8 ± 3.6 | 33.3 ± 9.5 | 47.9 ± 29.5 | 51.9 ± 35.6 | 10,204 ± 6,898 | 66,545,241 ± 15,084,619 |
| tmt0 + Multi-Slot Adapter | 10%-Buffer Hybrid | 937,761 | 70.8 ± 3.6 | 31.2 ± 6.2 | 41.7 ± 19.1 | 44.2 ± 22.7 | 10,404 ± 7,243 | 64,664,639 ± 15,084,106 |
| tmt0 + Multi-Slot Adapter | 1:1 CE Replay | 937,761 | 75.0 ± 0.0 | 37.5 ± 12.5 | 16.7 ± 9.5 | 12.3 ± 9.3 | 16,404 ± 13,741 | 63,969,371 ± 15,083,914 |

Parameter range: 920,321–937,761; max/min spread 1.89%.

### Dimension 512

| Architecture | Method | Parameters | Unchanged % | New % | Updated % | Conditional revision % | CE targets/s | Peak active bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | Online | 3,415,297 | 29.2 ± 3.6 | 81.2 ± 6.2 | 22.9 ± 3.6 | 43.0 ± 1.4 | 9,146 ± 4,913 | 396,191,873 ± 133,167,222 |
| tmt0 | Selective Conflict-Masked LwF | 3,415,297 | 27.1 ± 3.6 | 75.0 ± 16.5 | 33.3 ± 9.5 | 53.3 ± 7.7 | 6,830 ± 2,429 | 424,666,669 ± 133,015,121 |
| tmt0 | 10%-Buffer Hybrid | 3,415,297 | 33.3 ± 9.5 | 83.3 ± 7.2 | 20.8 ± 3.6 | 40.2 ± 6.0 | 7,943 ± 3,899 | 453,215,876 ± 132,505,600 |
| tmt0 | 1:1 CE Replay | 3,415,297 | 37.5 ± 6.2 | 66.7 ± 20.1 | 29.2 ± 9.5 | 48.5 ± 8.5 | 11,480 ± 4,015 | 433,495,197 ± 138,931,369 |
| tmt1 | Online | 3,405,057 | 37.5 ± 18.8 | 79.2 ± 13.0 | 39.6 ± 13.0 | 44.2 ± 19.9 | 7,757 ± 2,433 | 346,727,109 ± 130,065,200 |
| tmt1 | Selective Conflict-Masked LwF | 3,405,057 | 43.8 ± 16.5 | 66.7 ± 14.4 | 35.4 ± 19.1 | 36.8 ± 8.0 | 5,280 ± 2,062 | 377,468,539 ± 130,232,004 |
| tmt1 | 10%-Buffer Hybrid | 3,405,057 | 37.5 ± 6.2 | 70.8 ± 3.6 | 41.7 ± 7.2 | 37.3 ± 11.3 | 4,508 ± 1,643 | 376,644,296 ± 135,468,837 |
| tmt1 | 1:1 CE Replay | 3,405,057 | 33.3 ± 14.4 | 66.7 ± 20.1 | 33.3 ± 9.5 | 27.8 ± 25.5 | 5,468 ± 687 | 402,365,113 ± 133,904,370 |
| gdn | Online | 3,378,441 | 39.6 ± 9.5 | 52.1 ± 3.6 | 52.1 ± 14.4 | 73.1 ± 25.2 | 3,379 ± 807 | 333,355,980 ± 99,946,352 |
| gdn | Selective Conflict-Masked LwF | 3,378,441 | 35.4 ± 7.2 | 35.4 ± 9.5 | 50.0 ± 0.0 | 56.6 ± 21.3 | 2,612 ± 928 | 280,541,343 ± 45,207,383 |
| gdn | 10%-Buffer Hybrid | 3,378,441 | 41.7 ± 3.6 | 35.4 ± 14.4 | 45.8 ± 3.6 | 50.9 ± 18.0 | 2,657 ± 793 | 280,527,711 ± 45,197,843 |
| gdn | 1:1 CE Replay | 3,378,441 | 56.2 ± 12.5 | 29.2 ± 3.6 | 29.2 ± 14.4 | 48.5 ± 21.3 | 3,964 ± 1,610 | 306,135,209 ± 46,209,126 |
| cms | Online | 3,357,977 | 20.8 ± 15.7 | 54.2 ± 19.1 | 41.7 ± 7.2 | 56.1 ± 15.1 | 3,992 ± 1,661 | 351,533,821 ± 45,468,683 |
| cms | Selective Conflict-Masked LwF | 3,357,977 | 20.8 ± 15.7 | 64.6 ± 9.5 | 47.9 ± 18.0 | 63.3 ± 32.1 | 2,880 ± 874 | 380,453,569 ± 45,360,098 |
| cms | 10%-Buffer Hybrid | 3,357,977 | 35.4 ± 9.5 | 66.7 ± 7.2 | 33.3 ± 7.2 | 45.0 ± 32.8 | 2,596 ± 514 | 378,963,863 ± 45,087,334 |
| cms | 1:1 CE Replay | 3,357,977 | 50.0 ± 22.5 | 64.6 ± 14.4 | 27.1 ± 3.6 | 32.2 ± 16.8 | 3,986 ± 1,440 | 404,087,632 ± 44,875,841 |
| tmt0 + Multi-Slot Adapter | Online | 3,439,905 | 27.1 ± 7.2 | 27.1 ± 3.6 | 39.6 ± 19.1 | 34.4 ± 28.2 | 8,350 ± 4,063 | 298,867,991 ± 45,161,124 |
| tmt0 + Multi-Slot Adapter | Selective Conflict-Masked LwF | 3,439,905 | 20.8 ± 3.6 | 29.2 ± 3.6 | 35.4 ± 9.5 | 43.9 ± 22.2 | 7,388 ± 5,453 | 296,340,331 ± 45,171,119 |
| tmt0 + Multi-Slot Adapter | 10%-Buffer Hybrid | 3,439,905 | 25.0 ± 0.0 | 29.2 ± 3.6 | 33.3 ± 9.5 | 38.4 ± 14.4 | 10,251 ± 1,576 | 273,871,447 ± 45,159,208 |
| tmt0 + Multi-Slot Adapter | 1:1 CE Replay | 3,439,905 | 31.2 ± 0.0 | 29.2 ± 3.6 | 31.2 ± 10.8 | 38.4 ± 14.4 | 11,768 ± 2,116 | 272,873,102 ± 45,200,201 |

Parameter range: 3,357,977–3,439,905; max/min spread 2.44%.

## Eight-night prototype-router results at dimension 512

| K | Query format | In-slot precision | In-slot accuracy | Activated |
| ---: | --- | ---: | ---: | ---: |
| 2 | `Rave code ->` | 96.9% (93/96) | 96.9% (93/96) | 100.0% (96/96) |
| 2 | `Read code ->` | 96.9% (93/96) | 96.9% (93/96) | 100.0% (96/96) |
| 2 | `Save c0de ->` | 100.0% (72/72) | 75.0% (72/96) | 75.0% (72/96) |
| 2 | `Give code ->` | 96.7% (88/91) | 91.7% (88/96) | 94.8% (91/96) |
| 4 | `Rave code ->` | 95.8% (92/96) | 95.8% (92/96) | 100.0% (96/96) |
| 4 | `Read code ->` | 87.5% (84/96) | 87.5% (84/96) | 100.0% (96/96) |
| 4 | `Save c0de ->` | 100.0% (72/72) | 75.0% (72/96) | 75.0% (72/96) |
| 4 | `Give code ->` | 97.8% (89/91) | 92.7% (89/96) | 94.8% (91/96) |

| K | All off-key false activations | Warmup-only key false activations | Never-seen key false activations | Night-8 unchanged % | Night-8 new % | Night-8 updated % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 41.7% (25/60) | 37.5% (18/48) | 58.3% (7/12) | 37.5 ± 10.8 | 41.7 ± 9.5 | 54.2 ± 9.5 |
| 4 | 41.7% (25/60) | 37.5% (18/48) | 58.3% (7/12) | 29.2 ± 3.6 | 43.8 ± 6.2 | 47.9 ± 9.5 |

K=2: adapter-active targets per night range from 4,096 to 4,096 of 4,096; prototype vector and assignment storage is 131,328 bytes per run.
K=4: adapter-active targets per night range from 4,096 to 4,096 of 4,096; prototype vector and assignment storage is 131,328 bytes per run.

The matrix adapter has 3,072–4,096 active targets per arm, versus 4,096 processed. All 12 matrix adapter arms at dimension 512 and all six eight-night router runs had detach max absolute logit difference exactly **0.0**; the same check also passed for the 128 and 256 matrix adapter arms.

## Concurrent load

The known competing Titans benchmark was present in 206 of 214 one-second matrix process samples.
The known competing Titans benchmark was present in 34 of 34 one-second router process samples.

## Verification

The full Metal pytest suite before the freeze completed with `261 passed in 81.56s (0:01:21)`.
