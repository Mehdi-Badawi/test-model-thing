# Three-tier sleep Pareto comparison

## Protocol

Every arm uses the Two-Stage Recovery wake gate from `091ac29`. It applies a 0.5-nat surprise threshold, a one-step learnability trial for first arrivals, and slow-model surprise for recurring context/target pairs. The fast learning rate is 4.0. The gate sees context and observed next tokens. The benchmark uses fact, format, routine and rare labels to count outcomes after each gate decision.

Every arm starts from the same warmup checkpoint for a given seed and takes exactly 128 slow optimizer updates in sleep. The unchanged `94/34` reference uses the saved immediate post-write wake teacher and the original prior anchors. Balanced CE replay trains on observed next tokens from the same bounded prior and wake reservoirs. The Prior Anchor KL arms rescore the prior contexts after warmup and capture wake logits with the final live `M` at sleep entry. Each KL step matches the distribution of its frozen replay source, using the respective temperature and a temperature-squared loss multiplier. Sleep trains the slow student and the post-sleep probe runs with `M=0`.

Development uses seeds `11, 22, 33` exclusively. The first sweep varies the prior quota, wake teacher weight, wake teacher temperature and wake deduplication. The second varies the prior temperature with wake temperature 1 and deduplication enabled. All arms share the gate, prior anchor weight of 0.25 and slow optimizer settings. The frozen comparison includes the prescribed CE splits and compares mean prior and post-sleep wake accuracy with targets of 85% and 72% respectively, subject to at least 65% fact writes and zero rare writes. The fixed gate also has a separate fact-write objective above 70%.

The dev sweep compared 98 Anchor KL settings. The frozen `94/34` KL arm (teacher weight 0.25) maximized mean wake accuracy among KL candidates with at least 85% mean prior accuracy, using higher prior accuracy to break the tie. The frozen `72/56` KL arm (teacher weight 0.5) maximized the smaller of prior accuracy divided by 85% and wake accuracy divided by 72%, using the larger wake quota to break the tie. Both use prior and wake temperatures of 1 and distinct wake contexts and targets. The test split is `44, 55, 66, 77, 88, 99, 111`.

Run from the repository root in an environment with the package and MLX available. The commands emit per-seed JSON, including write and promotion counts, live and reset scores, and realized sleep updates.

```bash
python -m tmt.runtime.three_tier_pareto search-dev
python -m tmt.runtime.three_tier_pareto search-prior-dev
python -m tmt.runtime.three_tier_pareto dev
python -m tmt.runtime.three_tier_pareto test
python -m pytest -q -p no:cacheprovider
```

## Results

The frozen code and configuration were committed in `26c55605106f08c90704d800117d42689c5e3555` before the single seven-seed test run. The `94/34` reference reproduced the previously reported per-seed fact and rare write counts and prior and wake accuracies on the five original test seeds. The two new seeds, 99 and 111, are included in the test aggregates.

Each arm completed 128 slow updates. The numbers are seed means ± sample SD. Write counts in parentheses are pooled within each split. Every accepted write was also a reservoir promotion.

### Shared wake gate

| Metric (%) | Dev (3 seeds) | Held-out (7 seeds) |
| --- | --- | --- |
| Fact writes | 69.79 ± 4.77 (67/96) | 75.00 ± 4.77 (168/224) |
| Rare writes | 0.00 ± 0.00 (0/48) | 0.00 ± 0.00 (0/112) |
| Routine writes | 3.47 ± 2.41 (5/144) | 1.49 ± 1.57 (5/336) |
| Format writes | 0.00 ± 0.00 (0/96) | 0.45 ± 1.18 (1/224) |
| Fact precision | 93.05 ± 4.81 | 96.61 ± 4.27 |
| Live wake accuracy | 83.33 ± 13.01 | 80.36 ± 9.15 |
| Reset wake accuracy before sleep | 12.50 ± 6.25 | 20.54 ± 6.95 |

### Dev sleep results

| Arm | Prior % | Post-sleep wake % (M=0) | Chatter NLL | Routine NLL | Rare NLL | Met all targets |
| --- | --- | --- | --- | --- | --- | --- |
| Recovery 94/34 | 85.42 ± 9.55 | 68.75 ± 16.54 | 4.16 ± 0.62 | 0.04 ± 0.04 | 16.50 ± 2.48 | No |
| CE 80/48 | 87.50 ± 12.50 | 68.75 ± 22.53 | 3.76 ± 0.69 | 0.24 ± 0.37 | 14.30 ± 1.93 | No |
| CE 76/52 | 75.00 ± 12.50 | 70.83 ± 7.22 | 3.61 ± 0.52 | 0.20 ± 0.29 | 13.84 ± 1.70 | No |
| CE 72/56 | 70.83 ± 7.22 | 79.17 ± 7.22 | 3.46 ± 0.49 | 0.26 ± 0.34 | 13.07 ± 1.58 | No |
| Anchor KL 94/34 | 89.58 ± 13.01 | 54.17 ± 28.87 | 4.97 ± 2.76 | 1.44 ± 1.81 | 15.55 ± 6.79 | No |
| Anchor KL 72/56 | 79.17 ± 7.22 | 64.58 ± 9.55 | 5.00 ± 3.07 | 2.09 ± 2.69 | 13.72 ± 4.93 | No |

### Held-out sleep results

| Arm | Prior % | Post-sleep wake % (M=0) | Chatter NLL | Routine NLL | Rare NLL | Met all targets |
| --- | --- | --- | --- | --- | --- | --- |
| Recovery 94/34 | 83.93 ± 13.91 | 61.61 ± 16.31 | 4.55 ± 1.86 | 0.04 ± 0.04 | 18.08 ± 7.44 | No |
| CE 80/48 | 78.57 ± 13.43 | 70.54 ± 12.35 | 3.82 ± 0.98 | 0.13 ± 0.14 | 14.90 ± 3.68 | No |
| CE 76/52 | 68.75 ± 9.55 | 81.25 ± 9.55 | 3.86 ± 0.91 | 0.13 ± 0.12 | 15.05 ± 3.64 | No |
| CE 72/56 | 65.18 ± 7.09 | 85.71 ± 8.63 | 3.99 ± 1.24 | 0.17 ± 0.21 | 15.44 ± 4.61 | No |
| Anchor KL 94/34 | 93.75 ± 9.55 | 51.79 ± 13.36 | 4.76 ± 2.32 | 0.06 ± 0.09 | 18.85 ± 9.37 | No |
| Anchor KL 72/56 | 64.29 ± 11.25 | 84.82 ± 12.94 | 4.26 ± 1.48 | 0.13 ± 0.14 | 16.64 ± 6.01 | No |

### Per-seed prior / post-sleep wake accuracy (%)

| Split | Seed | Fact writes | Rare writes | Fact precision % | Recovery 94/34 | CE 80/48 | CE 76/52 | CE 72/56 | Anchor KL 94/34 | Anchor KL 72/56 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 11 | 22/32 | 0/16 | 95.65 | 93.75 / 81.25 | 87.50 / 62.50 | 75.00 / 75.00 | 75.00 / 75.00 | 100.00 / 37.50 | 75.00 / 62.50 |
| Dev | 22 | 24/32 | 0/16 | 96.00 | 75.00 / 75.00 | 75.00 / 93.75 | 62.50 / 75.00 | 62.50 / 87.50 | 75.00 / 87.50 | 75.00 / 75.00 |
| Dev | 33 | 21/32 | 0/16 | 87.50 | 87.50 / 50.00 | 100.00 / 50.00 | 87.50 / 62.50 | 75.00 / 75.00 | 93.75 / 37.50 | 87.50 / 56.25 |
| Held-out | 44 | 23/32 | 0/16 | 100.00 | 75.00 / 56.25 | 68.75 / 68.75 | 75.00 / 75.00 | 62.50 / 75.00 | 87.50 / 50.00 | 62.50 / 81.25 |
| Held-out | 55 | 26/32 | 0/16 | 96.30 | 87.50 / 62.50 | 68.75 / 87.50 | 68.75 / 81.25 | 62.50 / 87.50 | 100.00 / 37.50 | 75.00 / 68.75 |
| Held-out | 66 | 24/32 | 0/16 | 96.00 | 100.00 / 50.00 | 100.00 / 56.25 | 75.00 / 75.00 | 62.50 / 100.00 | 100.00 / 50.00 | 75.00 / 75.00 |
| Held-out | 77 | 23/32 | 0/16 | 100.00 | 75.00 / 75.00 | 87.50 / 62.50 | 75.00 / 75.00 | 81.25 / 75.00 | 93.75 / 62.50 | 50.00 / 100.00 |
| Held-out | 88 | 26/32 | 0/16 | 100.00 | 87.50 / 62.50 | 75.00 / 68.75 | 62.50 / 87.50 | 62.50 / 87.50 | 100.00 / 50.00 | 75.00 / 75.00 |
| Held-out | 99 | 24/32 | 0/16 | 96.00 | 62.50 / 87.50 | 62.50 / 87.50 | 50.00 / 100.00 | 62.50 / 87.50 | 75.00 / 75.00 | 50.00 / 100.00 |
| Held-out | 111 | 22/32 | 0/16 | 88.00 | 100.00 / 37.50 | 87.50 / 62.50 | 75.00 / 75.00 | 62.50 / 87.50 | 100.00 / 37.50 | 62.50 / 93.75 |

### Trade-off

The fixed gate wrote more than 70% of facts on the seven-seed test split and wrote 0 of 112 rare arrivals. On dev it wrote 69.79% of facts and 0 of 48 rare arrivals. No frozen arm met all four targets on either split.

On test, CE `80/48` gained 8.93 percentage points in wake accuracy and lost 5.36 points in prior accuracy relative to the recovery reference. CE `72/56` achieved the highest wake accuracy (85.71%) with 65.18% prior accuracy. Anchor KL `94/34` achieved the highest prior accuracy (93.75%) with 51.79% wake accuracy. CE `72/56` had higher means on both accuracy probes than Anchor KL `72/56`.

## Verification

```text
........................................................................ [ 48%]
........................................................................ [ 97%]
....                                                                     [100%]
148 passed in 32.18s
```
