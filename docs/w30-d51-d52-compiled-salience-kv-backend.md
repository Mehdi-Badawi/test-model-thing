# Wave 30 — Compiled salience KV on Host R

Compiled salience streamed at **206.7 tok/s**, versus **110.4** for Wave 29 eager and **178.2** for dense SWA. That is **+87.2%** versus eager and **+16.0%** versus dense. Beyond-window recall was **84.74%**.

The streaming throughput target passed the point-estimate gate. The 99% beyond-window recall target missed the point-estimate gate.

Freeze `f3a163dceec0a630847be7c13216f1b2db552391`. The single held-out run used seeds `(28201, 28212, 28223, 28234, 28245)`, 2 workers, niceness 10, and 5281.1 s wall time.
MLX `0.32.5` on cpu.

## Interpretation

- **End-to-end streaming.** Compiled salience was faster than Wave 29 eager on all five seeds. The mean gain was 96.3 tok/s, with a 95% paired CI of [7.0, 185.5] and Holm `p = 0.08403`. Its gain over dense SWA was 28.5 tok/s, with a 95% paired CI of [−53.9, 110.9] and Holm `p = 0.39122`. The dense comparison remains inconclusive at this sample size. Across the measured arms and seeds, absolute streaming rates varied from 28.7 to 317.0 tok/s on shared Host R.
- **Batch size and memory.** At `B=1`, compiled fixed buffers still trailed dense streaming by 4.5–9.8% across the three lengths. At `B=8` they ran 1.66–1.95× as fast as dense, and at `B=32` they ran 3.65–3.76× as fast. At `B=1, T=128`, packed weights and cached projections increased persistent state from 9.2 KiB in Wave 29 eager to 39.6 KiB. At `B=32, T=192`, the compiled step reduced the measured incremental peak from 1,949 to 1,471 KiB, while batched forward peak rose from 126.1 to 130.1 MiB.
- **Recall and prose.** Compiled and eager salience matched at all 35 seed-by-span recall measurements. Their 84.74% beyond-window means reflect shared weak seeds 28212 and 28245, at 49.48% and 76.56%. Mean prose BPB was 0.43659 for both. Compiled training throughput was 2,507 tok/s versus 2,511 for eager.
- **Numerical verification.** The salience block tests passed the `0.0` leakage and `1e-5` forward and gradient gates. Trained full-stack step/batch logits reached a maximum delta of `1.34e-5` in the compiled and dense arms and `1.43e-5` in Wave 29 eager. All 35 sampled probe decisions matched within each arm. The 33 paired contrasts were independently checked using the closed-form two-sided Student-t probability for `df=4`, ordinary paired intervals and Holm's monotone p-value adjustment.

## Suite A — Controlled throughput and memory

Throughput and allocator peaks are medians over five seed workers. Step timings synchronize each token. Dense compiled uses the Wave 28 chunked path in batched forward and the same eager CausalSWABlock transition in streaming. The two dense streaming timings therefore measure the same operator.

| B | T | Arm | Step tok/s | vs eager | vs dense generic | Batch tok/s | Step state KiB | Step MLX peak KiB | Batch MLX peak KiB | Score elements | Rank elements |
| --: | --: | --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 64 | dense / generic | 777.5 | 2.345x | 1.000x | 15858.9 | 5.0 | 26.8 | 504.1 | 16384 | 0 |
| 1 | 64 | dense / compiled | 786.3 | 2.372x | 1.011x | 15272.3 | 5.0 | 30.4 | 290.8 | 9984 | 0 |
| 1 | 64 | Wave 29 eager | 331.5 | 1.000x | 0.426x | 13888.9 | 9.2 | 38.7 | 897.8 | 10240 | 4096 |
| 1 | 64 | fixed / generic | 434.7 | 1.311x | 0.559x | 13465.5 | 39.6 | 60.2 | 944.9 | 10240 | 4096 |
| 1 | 64 | fixed / compiled | 713.6 | 2.153x | 0.918x | 14383.0 | 39.6 | 66.7 | 1382.0 | 10240 | 4096 |
| 8 | 64 | dense / generic | 3541.2 | 2.016x | 1.000x | 25220.3 | 39.8 | 337.6 | 2826.1 | 131072 | 0 |
| 8 | 64 | dense / compiled | 3340.7 | 1.901x | 0.943x | 26348.0 | 39.8 | 348.6 | 2003.5 | 79872 | 0 |
| 8 | 64 | Wave 29 eager | 1757.0 | 1.000x | 0.496x | 20479.3 | 73.3 | 415.2 | 10101.8 | 81920 | 32768 |
| 8 | 64 | fixed / generic | 3470.2 | 1.975x | 0.980x | 20808.4 | 148.6 | 396.0 | 10091.1 | 81920 | 32768 |
| 8 | 64 | fixed / compiled | 5864.7 | 3.338x | 1.656x | 22653.6 | 148.6 | 379.9 | 10615.9 | 81920 | 32768 |
| 32 | 64 | dense / generic | 5712.9 | 1.381x | 1.000x | 25698.2 | 159.1 | 1270.7 | 11028.0 | 524288 | 0 |
| 32 | 64 | dense / compiled | 5566.4 | 1.346x | 0.974x | 28640.0 | 159.1 | 1279.5 | 7973.0 | 319488 | 0 |
| 32 | 64 | Wave 29 eager | 4135.4 | 1.000x | 0.724x | 20760.1 | 293.2 | 1946.9 | 41007.9 | 327680 | 131072 |
| 32 | 64 | fixed / generic | 13423.9 | 3.246x | 2.350x | 20983.3 | 522.2 | 1590.2 | 41001.9 | 327680 | 131072 |
| 32 | 64 | fixed / compiled | 20850.3 | 5.042x | 3.650x | 20530.1 | 522.2 | 1471.1 | 42345.9 | 327680 | 131072 |
| 1 | 128 | dense / generic | 793.4 | 2.319x | 1.000x | 13675.8 | 5.0 | 39.8 | 1487.6 | 65536 | 0 |
| 1 | 128 | dense / compiled | 791.9 | 2.314x | 0.998x | 18352.0 | 5.0 | 43.6 | 417.5 | 19968 | 0 |
| 1 | 128 | Wave 29 eager | 342.2 | 1.000x | 0.431x | 18028.9 | 9.2 | 63.0 | 2571.0 | 20480 | 16384 |
| 1 | 128 | fixed / generic | 434.6 | 1.270x | 0.548x | 17792.1 | 39.6 | 62.6 | 2566.2 | 20480 | 16384 |
| 1 | 128 | fixed / compiled | 715.9 | 2.092x | 0.902x | 17294.3 | 39.6 | 67.1 | 2777.2 | 20480 | 16384 |
| 8 | 128 | dense / generic | 3077.5 | 1.831x | 1.000x | 18268.0 | 39.8 | 337.4 | 7868.5 | 524288 | 0 |
| 8 | 128 | dense / compiled | 3291.9 | 1.958x | 1.070x | 27340.9 | 39.8 | 338.6 | 3560.7 | 159744 | 0 |
| 8 | 128 | Wave 29 eager | 1681.2 | 1.000x | 0.546x | 21075.5 | 73.3 | 424.0 | 20166.2 | 163840 | 131072 |
| 8 | 128 | fixed / generic | 3513.0 | 2.090x | 1.142x | 21420.0 | 148.6 | 402.6 | 20174.2 | 163840 | 131072 |
| 8 | 128 | fixed / compiled | 5990.4 | 3.563x | 1.947x | 21155.0 | 148.6 | 370.8 | 21738.8 | 163840 | 131072 |
| 32 | 128 | dense / generic | 5119.7 | 1.421x | 1.000x | 19134.3 | 159.1 | 1360.9 | 30484.0 | 2097152 | 0 |
| 32 | 128 | dense / compiled | 5294.3 | 1.470x | 1.034x | 28011.5 | 159.1 | 1371.8 | 16892.0 | 638976 | 0 |
| 32 | 128 | Wave 29 eager | 3602.3 | 1.000x | 0.704x | 20532.8 | 293.2 | 1947.8 | 80479.4 | 655360 | 524288 |
| 32 | 128 | fixed / generic | 12967.3 | 3.600x | 2.533x | 20558.8 | 522.2 | 1577.5 | 84055.4 | 655360 | 524288 |
| 32 | 128 | fixed / compiled | 19242.2 | 5.342x | 3.758x | 20501.1 | 522.2 | 1477.5 | 86747.4 | 655360 | 524288 |
| 1 | 192 | dense / generic | 761.6 | 2.292x | 1.000x | 10785.6 | 5.0 | 42.4 | 3017.6 | 147456 | 0 |
| 1 | 192 | dense / compiled | 775.2 | 2.333x | 1.018x | 18667.6 | 5.0 | 42.5 | 552.6 | 29952 | 0 |
| 1 | 192 | Wave 29 eager | 332.3 | 1.000x | 0.436x | 18269.0 | 9.2 | 57.6 | 3877.0 | 30720 | 36864 |
| 1 | 192 | fixed / generic | 449.2 | 1.352x | 0.590x | 17810.8 | 39.6 | 63.8 | 3878.4 | 30720 | 36864 |
| 1 | 192 | fixed / compiled | 727.3 | 2.189x | 0.955x | 19205.4 | 39.6 | 64.7 | 4277.4 | 30720 | 36864 |
| 8 | 192 | dense / generic | 3230.8 | 2.034x | 1.000x | 14955.2 | 39.8 | 341.6 | 15282.8 | 1179648 | 0 |
| 8 | 192 | dense / compiled | 3158.7 | 1.989x | 0.978x | 26578.4 | 39.8 | 336.6 | 4229.0 | 239616 | 0 |
| 8 | 192 | Wave 29 eager | 1588.0 | 1.000x | 0.492x | 20411.1 | 73.3 | 432.5 | 30244.1 | 245760 | 294912 |
| 8 | 192 | fixed / generic | 3344.9 | 2.106x | 1.035x | 20483.4 | 148.6 | 398.1 | 30250.1 | 245760 | 294912 |
| 8 | 192 | fixed / compiled | 5912.1 | 3.723x | 1.830x | 20414.5 | 148.6 | 376.0 | 33364.6 | 245760 | 294912 |
| 32 | 192 | dense / generic | 5259.6 | 1.434x | 1.000x | 15521.4 | 159.1 | 1358.8 | 58323.0 | 4718592 | 0 |
| 32 | 192 | dense / compiled | 5338.9 | 1.456x | 1.015x | 27328.0 | 159.1 | 1365.3 | 21472.0 | 958464 | 0 |
| 32 | 192 | Wave 29 eager | 3667.7 | 1.000x | 0.697x | 14799.7 | 293.2 | 1948.7 | 129156.4 | 983040 | 1179648 |
| 32 | 192 | fixed / generic | 13369.2 | 3.645x | 2.542x | 14167.4 | 522.2 | 1586.9 | 129153.4 | 983040 | 1179648 |
| 32 | 192 | fixed / compiled | 19518.0 | 5.322x | 3.711x | 14654.2 | 522.2 | 1471.4 | 133192.9 | 983040 | 1179648 |

Step state counts the stored window, bank, masks, counters, and readout. Fixed-buffer state also includes the derived local projections and packed projection weights. MLX peaks are incremental over the pre-call allocator reading and exclude native compiler and Python memory. Score and rank counts describe analytic tensor sizes. Dense compiled score elements use the chunk-width upper bound.

## Suite B — Recall, prose and model throughput

| Arm | @16 | @48 | @80 | @128 | @51 | @75 | @99 | Beyond | Prose BPB | Train tok/s | Stream tok/s | Max step/batch logit delta | Probe decisions matched |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| dense / generic | 52.969 | 53.125 | 49.375 | 54.219 | 54.844 | 54.375 | 51.562 | 52.240 | 0.47849 | 2621.8 | 178.2 | 1.34e-05 | 35/35 |
| Wave 29 eager | 91.719 | 88.125 | 82.500 | 83.594 | 87.344 | 83.750 | 85.000 | 84.740 | 0.43659 | 2511.3 | 110.4 | 1.43e-05 | 35/35 |
| fixed / compiled | 91.719 | 88.125 | 82.500 | 83.594 | 87.344 | 83.750 | 85.000 | 84.740 | 0.43659 | 2507.1 | 206.7 | 1.34e-05 | 35/35 |

Recall is percent and its contrasts below are percentage points. The model-level logit delta compares the Wave 29 vectorized training forward with streaming on the first episode at each span. It includes the three recurrent layers and decoder. The block-level acceptance bound is tested separately.

### Paired contrasts

Two-sided paired Student-t, df = 4. Holm step-down adjusts the three contrasts separately for each metric. The 95% paired intervals use the ordinary df = 4 t critical value.

| Metric | A minus B | Mean delta | 95% Paired CI | t | p_raw | p_holm |
| --- | --- | --: | --- | --: | --: | --: |
| @16 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @16 | fixed / compiled − dense / generic | 38.750 | [9.579, 67.921] | 3.688165603696767 | 0.021052564 | 0.063157693 |
| @16 | Wave 29 eager − dense / generic | 38.750 | [9.579, 67.921] | 3.688165603696767 | 0.021052564 | 0.063157693 |
| @48 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @48 | fixed / compiled − dense / generic | 35.000 | [8.796, 61.204] | 3.708436466736305 | 0.020682272 | 0.062046816 |
| @48 | Wave 29 eager − dense / generic | 35.000 | [8.796, 61.204] | 3.708436466736305 | 0.020682272 | 0.062046816 |
| @80 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @80 | fixed / compiled − dense / generic | 33.125 | [6.158, 60.092] | 3.4104940960652708 | 0.027015117 | 0.081045351 |
| @80 | Wave 29 eager − dense / generic | 33.125 | [6.158, 60.092] | 3.4104940960652708 | 0.027015117 | 0.081045351 |
| @128 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @128 | fixed / compiled − dense / generic | 29.375 | [-0.997, 59.747] | 2.6853033013533323 | 0.054925167 | 0.1647755 |
| @128 | Wave 29 eager − dense / generic | 29.375 | [-0.997, 59.747] | 2.6853033013533323 | 0.054925167 | 0.1647755 |
| @51 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @51 | fixed / compiled − dense / generic | 32.500 | [7.254, 57.746] | 3.5742736131701256 | 0.023286555 | 0.069859664 |
| @51 | Wave 29 eager − dense / generic | 32.500 | [7.254, 57.746] | 3.5742736131701256 | 0.023286555 | 0.069859664 |
| @75 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @75 | fixed / compiled − dense / generic | 29.375 | [2.999, 55.751] | 3.0921638172818087 | 0.036497557 | 0.10949267 |
| @75 | Wave 29 eager − dense / generic | 29.375 | [2.999, 55.751] | 3.0921638172818087 | 0.036497557 | 0.10949267 |
| @99 | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| @99 | fixed / compiled − dense / generic | 33.438 | [8.334, 58.541] | 3.698184906034788 | 0.020868558 | 0.062605674 |
| @99 | Wave 29 eager − dense / generic | 33.438 | [8.334, 58.541] | 3.698184906034788 | 0.020868558 | 0.062605674 |
| Beyond | fixed / compiled − Wave 29 eager | 0.000 | [0.000, 0.000] | 0.0 | 1 | 1 |
| Beyond | fixed / compiled − dense / generic | 32.500 | [5.444, 59.556] | 3.335134442651008 | 0.028966714 | 0.086900142 |
| Beyond | Wave 29 eager − dense / generic | 32.500 | [5.444, 59.556] | 3.335134442651008 | 0.028966714 | 0.086900142 |
| Prose BPB | fixed / compiled − Wave 29 eager | -0.00000 | [-0.00000, 0.00000] | -1.042474453887147 | 0.3560506 | 0.48503656 |
| Prose BPB | fixed / compiled − dense / generic | -0.04190 | [-0.10977, 0.02597] | -1.7140148254241985 | 0.16167885 | 0.48503656 |
| Prose BPB | Wave 29 eager − dense / generic | -0.04190 | [-0.10977, 0.02597] | -1.714014662261632 | 0.16167889 | 0.48503656 |
| Train tok/s | fixed / compiled − Wave 29 eager | -4.2 | [-233.6, 225.3] | -0.05024081094135623 | 0.96233919 | 0.96233919 |
| Train tok/s | fixed / compiled − dense / generic | -114.7 | [-371.1, 141.8] | -1.2415663024118702 | 0.28222648 | 0.63655551 |
| Train tok/s | Wave 29 eager − dense / generic | -110.5 | [-317.4, 96.4] | -1.4831419833785806 | 0.21218517 | 0.63655551 |
| Stream tok/s | fixed / compiled − Wave 29 eager | 96.3 | [7.0, 185.5] | 2.9956285196682555 | 0.040114583 | 0.084028028 |
| Stream tok/s | fixed / compiled − dense / generic | 28.5 | [-53.9, 110.9] | 0.9604561706749535 | 0.39121549 | 0.39121549 |
| Stream tok/s | Wave 29 eager − dense / generic | -67.7 | [-123.5, -12.0] | -3.3713249620138104 | 0.028009343 | 0.084028028 |

### Per-seed results

| Seed | Arm | @16 | @48 | @80 | @128 | @51 | @75 | @99 | Beyond | Prose BPB | Train tok/s | Stream tok/s |
| --: | --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 28201 | dense / generic | 48.438 | 58.594 | 47.656 | 50.000 | 52.344 | 64.062 | 54.688 | 52.083 | 0.45594 | 3054.5 | 317.0 |
| 28201 | Wave 29 eager | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 0.44179 | 2851.0 | 202.2 |
| 28201 | fixed / compiled | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 0.44180 | 2873.0 | 304.6 |
| 28212 | dense / generic | 61.719 | 51.562 | 42.969 | 53.906 | 53.906 | 50.000 | 54.688 | 49.479 | 0.49634 | 2858.1 | 313.7 |
| 28212 | Wave 29 eager | 59.375 | 53.125 | 41.406 | 53.906 | 53.125 | 46.875 | 57.031 | 49.479 | 0.40186 | 2919.7 | 203.4 |
| 28212 | fixed / compiled | 59.375 | 53.125 | 41.406 | 53.906 | 53.125 | 46.875 | 57.031 | 49.479 | 0.40186 | 2757.5 | 315.8 |
| 28223 | dense / generic | 51.562 | 47.656 | 52.344 | 52.344 | 60.938 | 51.562 | 47.656 | 50.781 | 0.42980 | 2348.9 | 54.1 |
| 28223 | Wave 29 eager | 100.000 | 99.219 | 96.875 | 98.438 | 100.000 | 96.094 | 96.094 | 98.177 | 0.43464 | 2189.3 | 42.8 |
| 28223 | fixed / compiled | 100.000 | 99.219 | 96.875 | 98.438 | 100.000 | 96.094 | 96.094 | 98.177 | 0.43464 | 2493.6 | 92.5 |
| 28234 | dense / generic | 58.594 | 47.656 | 53.906 | 54.688 | 51.562 | 50.781 | 50.000 | 52.083 | 0.45755 | 2511.4 | 92.3 |
| 28234 | Wave 29 eager | 100.000 | 100.000 | 98.438 | 100.000 | 100.000 | 100.000 | 97.656 | 99.479 | 0.45942 | 2199.0 | 28.7 |
| 28234 | fixed / compiled | 100.000 | 100.000 | 98.438 | 100.000 | 100.000 | 100.000 | 97.656 | 99.479 | 0.45942 | 2096.8 | 231.7 |
| 28245 | dense / generic | 44.531 | 60.156 | 50.000 | 60.156 | 55.469 | 55.469 | 50.781 | 56.771 | 0.55281 | 2335.9 | 113.9 |
| 28245 | Wave 29 eager | 99.219 | 88.281 | 75.781 | 65.625 | 83.594 | 75.781 | 74.219 | 76.562 | 0.44521 | 2397.4 | 75.1 |
| 28245 | fixed / compiled | 99.219 | 88.281 | 75.781 | 65.625 | 83.594 | 75.781 | 74.219 | 76.562 | 0.44521 | 2314.7 | 88.9 |

Observed fallback dispatches across the measured suites = 0.

## Freeze provenance

The binary Git diff from the freeze of `src/`, `test/`, `scripts/`, and the preregistration is **0 bytes**. The digests below are LF-normalized Git blobs and the as-written JSON artifact.

| Path | SHA-256 |
| --- | --- |
| `docs/w30-d51-d52-compiled-salience-kv-backend-prereg.md` | `9555a2d3fddbf981486c6513c5d5bafe54c4e9bc6180c8ac08180fc72a7d7004` |
| `scripts/w30_salience_backend_report.py` | `328d1f6d1155bb9afb13697b3f7978fd9e5c302b589d5aec0025a05a99577a56` |
| `scripts/w30_salience_backend_run.py` | `73588f832de21b553a096f87a78236bd49e2c684fd64e7bfa0fc73bf90231ce4` |
| `src/tmt/model/model.py` | `cc78ca5aeb5a3de2772ff9967e68006ad5e9e0648cd3fdd2bce940a32976d418` |
| `src/tmt/model/salience_kv.py` | `ba440dc473948f47f3ea69f5635e37738fdd0a83b18adf8e3f9800a67e09f4f7` |
| `src/tmt/ops/__init__.py` | `65d1c41c5da565e39f6e817f18980c40bc67f75fa5ad6288dc8ddd9c99843df2` |
| `src/tmt/ops/compiled.py` | `01ebaf2631c4b53fe4989788a18093ca42a58e4bd6f54ea6bf2bcb6ccd412a9e` |
| `src/tmt/ops/forward.py` | `58fda65cb7d5bdd859b76aaa5cab11c11fc9b4a63d27177b8734a13adfcfc4e1` |
| `src/tmt/ops/generic.py` | `7054a226927e41f7d50ebff259b91cdadbf0487b46f5ca24ee61eace028c380e` |
| `src/tmt/ops/registry.py` | `f2ad14aa66ab421655effa4a47e51e1c29f4150aced5109b9ecbed60af9db4c7` |
| `src/tmt/ops/salience.py` | `318215b4dd0ffab299effb5616c25ba59c30f4ffcf2eed059164a65f5ac5780b` |
| `src/tmt/runtime/i48_benchmark.py` | `fcc1546a6839f9ff9141b90f46af444c621fad8c627afb903bf2c9f73dafafb3` |
| `src/tmt/runtime/w26_benchmark.py` | `a79f296aebc44a0a0b7c856076acae454b69026dd1339bc01c9e9dd4062f7cdd` |
| `src/tmt/runtime/w28_benchmark.py` | `f02aaff8b3e59741ae35e65d2e419b83abcbf86603b101c79033097f3badded3` |
| `src/tmt/runtime/w29_kv_swa_benchmark.py` | `8d12a57e82ac7b01db58c4d83ef906e63c54c4adf3a91e7da251fb6300ef6934` |
| `src/tmt/runtime/w30_salience_backend_benchmark.py` | `d4d4387b12969405d1e62e446a47c779dc304d16f920e9924bc332be0ff41d97` |
| `test/model/test_salience_kv_backend.py` | `48eda88e78d460f18c1b023b61dbc39c183030c52528e781198f90dcff42f5b2` |
| `test/runtime/test_w30_salience_backend_benchmark.py` | `0d70ce0b257e2d268499e2a4d5dd022168b9416061bd22f7840ca0028e20d90e` |
| `runs/held_out_w30_d51_d52.json` | `302b98ef944406504518f498e2939f5704a382301c85dc6e3020e0d385259508` |

## Test verification

Full WSL1 Ubuntu `pytest -q` before the freeze reported **729 passed in 562.29s (0:09:22)**.
The same command after rendering this report reported **729 passed in 1059.82s (0:17:39)**.
