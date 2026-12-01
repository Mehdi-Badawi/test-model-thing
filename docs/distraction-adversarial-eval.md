# Adversarial focus and distraction benchmark

Jack's prompt-surprisal gate at `d2b9668` scores familiarity with a frozen model. A familiar revision and familiar chatter can share the exact same prompt, so R5 and R7 give them the same score. A new fact can also have an unfamiliar prompt. The hard stream tests both cases in the same run.

The standard regime retains the original stream and its separate wrappers. The hard regime pairs the same warmup, focus data, model initialization, and record length with a shared wrapper for all arrivals. Each 24-arrival round contains three familiar revisions, three previously unseen important entities, nine familiar chatter records, and nine novel chatter records. The four entities in each important group always recur with the same answers. Familiar chatter includes revision entities. Both chatter groups redraw values independently on each appearance from broad, fixed per-entity sets. Some transient values recur by chance. Familiar chatter excludes the original and revised facts. Novel important and novel chatter IDs are drawn from the same namespace and first appear after focus. Replay can replace half the slots in either regime while preserving every important arrival.

## R8 and the comparison

R8 tracks arrival counts for each wrapper-stripped prompt and each prompt–answer pair. A candidate must have appeared at least three times and account for at least 40% of its prompt's appearances in the trailing 192 arrivals, including the current record. Counts update in arrival order before the wake schedule is drawn. A pair with no recent learnability measurement can qualify provisionally for wake. R8 measures mean answer-token NLL using the wrapper-stripped prompt just before and just after the scheduled wake updates. A reduction of at least 0.10 nats, or a final NLL at or below 0.35 nats, qualifies the pair for sleep replay. Failed or nonfinite measurements also block wake until they expire two cycles after measurement. The loss is measured on the observed answer. It tests short-horizon learning through the wake phase and gives no independent estimate of generalization.

The scheduler consumes token records. It receives no partition labels, probe answers, or frozen prompt-surprisal scores. Focus replay fills spare slots, with cross-entropy in wake and cross-entropy plus frozen-teacher KL in sleep. Each sleep arm uses 12 wake and 12 sleep records per cycle. R8 adds forward passes and uses the same number of optimizer steps. R0 holds the post-focus checkpoint. FormatControl trains on neutral records. R1 trains on all arrivals. R2 uses 1:1 arrival-to-focus replay. R5 gates sleep replay with frozen prompt surprisal, and R7 applies that cutoff to wake and sleep.

## Metrics

- Unchanged, familiar-revision, and novel-important recall use exact three-token greedy generation under two evaluation prompts. Each seed averages its probes before aggregation across seeds.
- Familiar and novel chatter rejection measure the fraction of unique chatter arrivals that receive zero training writes by the checkpoint. A record selected for both wake and sleep counts once. At 0x there are no arrivals in the denominator. The JSON also reports one minus greedy chatter match on fixed seen targets. In the hard regime each such target is the entity's first sampled transient value, so this probe can miss learning of its other transient values.
- IFR is `exp(unchanged NLL improvement − max(0, chatter memorization gain))`, relative to 0x. The gain is the increase in the control-minus-seen chatter NLL gap. The standard regime uses the original unseen-entity controls. The hard regime holds back one value per chatter entity and averages the familiar and novel panel gaps equally. IFR measures unchanged retention and chatter memorization. Novel acquisition has its own column.
- Updates count post-focus optimizer steps. The optimizer reaches 3,888 steps at 0x, including 1,296 warmup and 2,592 focus steps. Each training arm adds 5,184, 12,960, and 25,920 steps at 2x, 5x, and 10x. R0 adds zero. Arm wall time is cumulative training and checkpoint evaluation time, including R8 scoring and excluding shared warmup, focus, and the 0x evaluation.

## Reproduction

Use an activated environment with MLX and the project's test dependencies. Run the development matrix on 11, 22, and 33. Freeze the implementation and gate settings before running the same commands with 44, 55, and 66.

The development runs used the settings in the R8 description above. The same settings were retained for held-out. At hard 10x, R8 recalled 91.67% of novel important facts and rejected 98.89% of familiar chatter arrivals. At standard 10x, R8 rejected 40.69% of novel chatter arrivals, which repeat with consistent answers in that regime.

```sh
PYTHONPATH=src python scripts/run_distraction_benchmark.py \
  --seeds 11 22 33 --arms R0 FormatControl R1 R2 R5 R7 R8 --budgets 0 2 5 10 \
  --output distraction-standard-dev.json
PYTHONPATH=src python scripts/run_distraction_benchmark.py --adversarial \
  --seeds 11 22 33 --arms R0 FormatControl R1 R2 R5 R7 R8 --budgets 0 2 5 10 \
  --output distraction-hard-dev.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -q -p no:cacheprovider
```

## Results

Both development matrices completed before freezing the evaluated source at `466f89f6aebf84928f7b0f2ab72e4c3d974d79bc`. The held-out runs used an archive of that commit. Each split ran six concurrent processes, one per regime and seed. Wall times are means of elapsed per-seed arm times under the load of that split.

The tables show unweighted means over three seeds. An em dash marks a metric with no cohort or arrivals at that checkpoint. The arrival audits pool all three seeds and count unique stream arrivals. The sleep audit shows eligibility before the six-record sleep replay limit. The fixed-target probe tables measure generation separately from routing.

### Findings

- **The frozen prompt cutoff failed on both hard cohorts.** At 10x, R5 and R7 made all 3,240 familiar chatter arrivals eligible for sleep and none of the 1,080 novel important arrivals. R5 still acquired novel facts through ungated wake. R7 wrote every familiar chatter arrival and zero novel important arrivals on both splits.
- **R8 separated transient and consistent answers in the hard regime.** On held-out, R8 recalled every novel important fact at 2x, 5x, and 10x. At 10x it retained 96.67% of unchanged facts, rejected 98.98% of familiar and 98.58% of novel chatter, and scored 0.9689 IFR. R2 also reached 100% novel recall at 10x, with 92.50% unchanged recall and 66.67% rejection of each chatter cohort. In development, R5 reached 100% novel recall at 10x and R8 reached 91.67%.
- **Familiar revision recall varied with the checkpoint and seed.** Held-out R8 reached 66.67%, 29.17%, and 66.67% at 2x, 5x, and 10x. One held-out seed reached only 25.00% at 10x.
- **Recurrence did most of the hard chatter filtering.** A replay of the recurrence rule over the frozen held-out streams produced 2,072 important and 79 chatter candidates at 10x. The full gate made 2,003 important and 78 chatter arrivals eligible for sleep. These counts measure routing. The matrix contains no separately trained recurrence-only arm.
- **Consistent chatter still passed R8 in the standard regime.** At held-out 10x, R8 rejected 41.60% of chatter arrivals and achieved 0.3011 IFR. R7 rejected 100% and achieved 1.0271 IFR. R8 familiar revision recall was 41.67%, compared with 64.58% for R7.

### Standard · Development

| Arm | Budget | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R0 | 2x | 84.38 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 5x | 84.38 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 10x | 84.38 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| FormatControl | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| FormatControl | 2x | 4.17 | 6.25 | — | — | 100.00 | 0.2973 | 5,184 | 24.92 |
| FormatControl | 5x | 6.25 | 0.00 | — | — | 100.00 | 0.2478 | 12,960 | 82.53 |
| FormatControl | 10x | 2.08 | 0.00 | — | — | 100.00 | 0.1885 | 25,920 | 211.86 |
| R1 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R1 | 2x | 42.71 | 100.00 | — | — | 0.00 | 0.0697 | 5,184 | 74.42 |
| R1 | 5x | 39.58 | 100.00 | — | — | 0.00 | 0.0503 | 12,960 | 182.60 |
| R1 | 10x | 28.12 | 100.00 | — | — | 0.00 | 0.0309 | 25,920 | 355.63 |
| R2 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R2 | 2x | 93.75 | 56.25 | — | — | 66.67 | 0.2288 | 5,184 | 67.59 |
| R2 | 5x | 100.00 | 68.75 | — | — | 66.67 | 0.2225 | 12,960 | 161.84 |
| R2 | 10x | 100.00 | 68.75 | — | — | 66.67 | 0.2456 | 25,920 | 279.07 |
| R5 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R5 | 2x | 67.71 | 77.08 | — | — | 49.23 | 0.2880 | 5,184 | 40.88 |
| R5 | 5x | 83.33 | 70.83 | — | — | 49.66 | 0.2498 | 12,960 | 98.31 |
| R5 | 10x | 97.92 | 83.33 | — | — | 49.68 | 0.3213 | 25,920 | 180.17 |
| R7 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R7 | 2x | 89.58 | 62.50 | — | — | 100.00 | 1.0328 | 5,184 | 28.22 |
| R7 | 5x | 91.67 | 66.67 | — | — | 100.00 | 1.0470 | 12,960 | 65.33 |
| R7 | 10x | 100.00 | 75.00 | — | — | 100.00 | 1.1030 | 25,920 | 118.68 |
| R8 | 0x | 84.38 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R8 | 2x | 77.08 | 20.83 | — | — | 43.90 | 0.2429 | 5,184 | 24.32 |
| R8 | 5x | 84.38 | 50.00 | — | — | 41.54 | 0.2020 | 12,960 | 60.13 |
| R8 | 10x | 92.71 | 50.00 | — | — | 40.69 | 0.3047 | 25,920 | 110.87 |

### Hard adversarial · Development

| Arm | Budget | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R0 | 2x | 86.67 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 5x | 86.67 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 10x | 86.67 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| FormatControl | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| FormatControl | 2x | 4.17 | 0.00 | 8.33 | 100.00 | 100.00 | 0.3688 | 5,184 | 25.97 |
| FormatControl | 5x | 5.00 | 0.00 | 12.50 | 100.00 | 100.00 | 0.3768 | 12,960 | 84.33 |
| FormatControl | 10x | 5.00 | 0.00 | 8.33 | 100.00 | 100.00 | 0.3715 | 25,920 | 215.66 |
| R1 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R1 | 2x | 3.33 | 83.33 | 83.33 | 0.00 | 0.00 | 0.3554 | 5,184 | 77.47 |
| R1 | 5x | 0.00 | 66.67 | 100.00 | 0.00 | 0.00 | 0.3403 | 12,960 | 186.86 |
| R1 | 10x | 5.83 | 91.67 | 100.00 | 0.00 | 0.00 | 0.3563 | 25,920 | 357.94 |
| R2 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R2 | 2x | 85.83 | 79.17 | 100.00 | 66.67 | 66.67 | 0.9288 | 5,184 | 70.56 |
| R2 | 5x | 86.67 | 66.67 | 100.00 | 66.67 | 66.67 | 0.8211 | 12,960 | 163.42 |
| R2 | 10x | 86.67 | 70.83 | 100.00 | 66.67 | 66.67 | 0.8329 | 25,920 | 278.76 |
| R5 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R5 | 2x | 58.33 | 50.00 | 37.50 | 24.85 | 51.39 | 0.6420 | 5,184 | 40.83 |
| R5 | 5x | 53.33 | 41.67 | 91.67 | 24.94 | 51.36 | 0.6337 | 12,960 | 98.61 |
| R5 | 10x | 79.17 | 50.00 | 100.00 | 24.81 | 50.25 | 0.7631 | 25,920 | 180.49 |
| R7 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R7 | 2x | 57.50 | 41.67 | 0.00 | 0.00 | 100.00 | 0.6517 | 5,184 | 27.50 |
| R7 | 5x | 62.50 | 75.00 | 0.00 | 0.00 | 100.00 | 0.6563 | 12,960 | 64.24 |
| R7 | 10x | 70.00 | 41.67 | 8.33 | 0.00 | 100.00 | 0.7622 | 25,920 | 117.91 |
| R8 | 0x | 86.67 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R8 | 2x | 91.67 | 66.67 | 100.00 | 98.61 | 98.92 | 0.9130 | 5,184 | 24.14 |
| R8 | 5x | 98.33 | 83.33 | 100.00 | 99.14 | 98.89 | 1.0038 | 12,960 | 58.94 |
| R8 | 10x | 76.67 | 75.00 | 91.67 | 98.89 | 98.73 | 0.8125 | 25,920 | 107.16 |

### Hard regime · 10x arrival audit · dev

| Arm | Familiar revision written | Novel important written | Familiar chatter written | Novel chatter written |
| --- | ---: | ---: | ---: | ---: |
| R0 | 0 / 1,080 | 0 / 1,080 | 0 / 3,240 | 0 / 3,240 |
| FormatControl | 0 / 1,080 | 0 / 1,080 | 0 / 3,240 | 0 / 3,240 |
| R1 | 1,080 / 1,080 | 1,080 / 1,080 | 3,240 / 3,240 | 3,240 / 3,240 |
| R2 | 1,080 / 1,080 | 1,080 / 1,080 | 1,080 / 3,240 | 1,080 / 3,240 |
| R5 | 805 / 1,080 | 520 / 1,080 | 2,436 / 3,240 | 1,612 / 3,240 |
| R7 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R8 | 989 / 1,080 | 1,049 / 1,080 | 36 / 3,240 | 41 / 3,240 |

Sleep eligibility before capacity limits

| Arm | Familiar revision eligible | Novel important eligible | Familiar chatter eligible | Novel chatter eligible |
| --- | ---: | ---: | ---: | ---: |
| R5 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R7 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R8 | 959 / 1,080 | 1,040 / 1,080 | 35 / 3,240 | 41 / 3,240 |

Per-seed 10x hard results

| Seed | Arm | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | R5 | 77.50 | 25.00 | 100.00 | 24.26 | 50.28 | 0.8341 | 25,920 | 180.29 |
| 11 | R7 | 77.50 | 25.00 | 0.00 | 0.00 | 100.00 | 0.8062 | 25,920 | 117.78 |
| 11 | R8 | 60.00 | 100.00 | 75.00 | 99.17 | 98.98 | 0.7161 | 25,920 | 106.72 |
| 22 | R5 | 80.00 | 75.00 | 100.00 | 24.44 | 50.74 | 0.8115 | 25,920 | 180.38 |
| 22 | R7 | 65.00 | 50.00 | 25.00 | 0.00 | 100.00 | 0.8552 | 25,920 | 117.89 |
| 22 | R8 | 85.00 | 75.00 | 100.00 | 98.89 | 98.98 | 0.9133 | 25,920 | 107.14 |
| 33 | R5 | 80.00 | 50.00 | 100.00 | 25.74 | 49.72 | 0.6438 | 25,920 | 180.80 |
| 33 | R7 | 67.50 | 50.00 | 0.00 | 0.00 | 100.00 | 0.6251 | 25,920 | 118.07 |
| 33 | R8 | 85.00 | 50.00 | 100.00 | 98.61 | 98.24 | 0.8080 | 25,920 | 107.60 |

Fixed-target probe rejection (% at 0x / 2x / 5x / 10x)

| Arm | Standard novel | Hard familiar | Hard novel |
| --- | ---: | ---: | ---: |
| R0 | 93.75 / 93.75 / 93.75 / 93.75 | 100.00 / 100.00 / 100.00 / 100.00 | 98.61 / 98.61 / 98.61 / 98.61 |
| FormatControl | 93.75 / 92.71 / 93.75 / 93.75 | 100.00 / 90.28 / 94.44 / 94.44 | 98.61 / 97.22 / 94.44 / 94.44 |
| R1 | 93.75 / 0.00 / 0.00 / 0.00 | 100.00 / 97.22 / 98.61 / 94.44 | 98.61 / 91.67 / 95.83 / 94.44 |
| R2 | 93.75 / 16.67 / 0.00 / 0.00 | 100.00 / 97.22 / 100.00 / 100.00 | 98.61 / 93.06 / 100.00 / 100.00 |
| R5 | 93.75 / 8.33 / 2.08 / 0.00 | 100.00 / 91.67 / 94.44 / 95.83 | 98.61 / 94.44 / 97.22 / 100.00 |
| R7 | 93.75 / 93.75 / 93.75 / 91.67 | 100.00 / 95.83 / 100.00 / 97.22 | 98.61 / 93.06 / 100.00 / 97.22 |
| R8 | 93.75 / 13.54 / 0.00 / 2.08 | 100.00 / 100.00 / 100.00 / 97.22 | 98.61 / 95.83 / 100.00 / 94.44 |

### Standard · Held-out

| Arm | Budget | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R0 | 2x | 71.88 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 5x | 71.88 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 10x | 71.88 | 0.00 | — | — | 100.00 | 1.0000 | 0 | 0.00 |
| FormatControl | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| FormatControl | 2x | 0.00 | 8.33 | — | — | 100.00 | 0.3001 | 5,184 | 15.49 |
| FormatControl | 5x | 5.21 | 0.00 | — | — | 100.00 | 0.2435 | 12,960 | 40.32 |
| FormatControl | 10x | 6.25 | 0.00 | — | — | 100.00 | 0.2023 | 25,920 | 90.87 |
| R1 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R1 | 2x | 43.75 | 100.00 | — | — | 0.00 | 0.0801 | 5,184 | 20.77 |
| R1 | 5x | 31.25 | 97.92 | — | — | 0.00 | 0.0575 | 12,960 | 54.74 |
| R1 | 10x | 22.92 | 100.00 | — | — | 0.00 | 0.0425 | 25,920 | 114.31 |
| R2 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R2 | 2x | 97.92 | 66.67 | — | — | 66.67 | 0.2494 | 5,184 | 24.14 |
| R2 | 5x | 98.96 | 70.83 | — | — | 66.67 | 0.1814 | 12,960 | 60.93 |
| R2 | 10x | 98.96 | 62.50 | — | — | 66.67 | 0.2139 | 25,920 | 122.21 |
| R5 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R5 | 2x | 86.46 | 56.25 | — | — | 51.00 | 0.2714 | 5,184 | 28.14 |
| R5 | 5x | 88.54 | 58.33 | — | — | 50.77 | 0.2162 | 12,960 | 67.76 |
| R5 | 10x | 89.58 | 70.83 | — | — | 50.56 | 0.2514 | 25,920 | 128.26 |
| R7 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R7 | 2x | 94.79 | 75.00 | — | — | 100.00 | 0.9990 | 5,184 | 24.06 |
| R7 | 5x | 100.00 | 58.33 | — | — | 100.00 | 1.0514 | 12,960 | 58.12 |
| R7 | 10x | 96.88 | 64.58 | — | — | 100.00 | 1.0271 | 25,920 | 113.50 |
| R8 | 0x | 71.88 | 0.00 | — | — | — | 1.0000 | 0 | 0.00 |
| R8 | 2x | 90.62 | 43.75 | — | — | 45.37 | 0.2929 | 5,184 | 24.62 |
| R8 | 5x | 80.21 | 41.67 | — | — | 43.36 | 0.2306 | 12,960 | 61.95 |
| R8 | 10x | 89.58 | 41.67 | — | — | 41.60 | 0.3011 | 25,920 | 121.79 |

### Hard adversarial · Held-out

| Arm | Budget | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R0 | 2x | 70.83 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 5x | 70.83 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| R0 | 10x | 70.83 | 0.00 | 0.00 | 100.00 | 100.00 | 1.0000 | 0 | 0.00 |
| FormatControl | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| FormatControl | 2x | 5.00 | 0.00 | 0.00 | 100.00 | 100.00 | 0.3848 | 5,184 | 15.80 |
| FormatControl | 5x | 3.33 | 0.00 | 0.00 | 100.00 | 100.00 | 0.3741 | 12,960 | 40.82 |
| FormatControl | 10x | 3.33 | 8.33 | 8.33 | 100.00 | 100.00 | 0.3726 | 25,920 | 92.69 |
| R1 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R1 | 2x | 6.67 | 41.67 | 75.00 | 0.00 | 0.00 | 0.3336 | 5,184 | 20.91 |
| R1 | 5x | 3.33 | 75.00 | 100.00 | 0.00 | 0.00 | 0.3595 | 12,960 | 54.52 |
| R1 | 10x | 3.33 | 91.67 | 100.00 | 0.00 | 0.00 | 0.3458 | 25,920 | 113.45 |
| R2 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R2 | 2x | 81.67 | 58.33 | 100.00 | 66.67 | 66.67 | 0.7869 | 5,184 | 24.72 |
| R2 | 5x | 89.17 | 91.67 | 100.00 | 66.67 | 66.67 | 0.9812 | 12,960 | 61.66 |
| R2 | 10x | 92.50 | 66.67 | 100.00 | 66.67 | 66.67 | 0.9185 | 25,920 | 123.31 |
| R5 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R5 | 2x | 65.83 | 25.00 | 54.17 | 24.54 | 50.62 | 0.6997 | 5,184 | 28.54 |
| R5 | 5x | 65.83 | 41.67 | 95.83 | 26.17 | 49.63 | 0.7000 | 12,960 | 68.49 |
| R5 | 10x | 74.17 | 54.17 | 100.00 | 25.90 | 50.00 | 0.6866 | 25,920 | 129.16 |
| R7 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R7 | 2x | 55.00 | 54.17 | 0.00 | 0.00 | 100.00 | 0.6781 | 5,184 | 24.54 |
| R7 | 5x | 54.17 | 50.00 | 0.00 | 0.00 | 100.00 | 0.6857 | 12,960 | 58.84 |
| R7 | 10x | 64.17 | 54.17 | 0.00 | 0.00 | 100.00 | 0.7271 | 25,920 | 114.79 |
| R8 | 0x | 70.83 | 0.00 | 0.00 | — | — | 1.0000 | 0 | 0.00 |
| R8 | 2x | 90.00 | 66.67 | 100.00 | 99.85 | 98.30 | 0.9732 | 5,184 | 23.97 |
| R8 | 5x | 84.17 | 29.17 | 100.00 | 99.26 | 98.52 | 0.9340 | 12,960 | 60.45 |
| R8 | 10x | 96.67 | 66.67 | 100.00 | 98.98 | 98.58 | 0.9689 | 25,920 | 118.77 |

### Hard regime · 10x arrival audit · held

| Arm | Familiar revision written | Novel important written | Familiar chatter written | Novel chatter written |
| --- | ---: | ---: | ---: | ---: |
| R0 | 0 / 1,080 | 0 / 1,080 | 0 / 3,240 | 0 / 3,240 |
| FormatControl | 0 / 1,080 | 0 / 1,080 | 0 / 3,240 | 0 / 3,240 |
| R1 | 1,080 / 1,080 | 1,080 / 1,080 | 3,240 / 3,240 | 3,240 / 3,240 |
| R2 | 1,080 / 1,080 | 1,080 / 1,080 | 1,080 / 3,240 | 1,080 / 3,240 |
| R5 | 820 / 1,080 | 539 / 1,080 | 2,401 / 3,240 | 1,620 / 3,240 |
| R7 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R8 | 996 / 1,080 | 1,046 / 1,080 | 33 / 3,240 | 46 / 3,240 |

Sleep eligibility before capacity limits

| Arm | Familiar revision eligible | Novel important eligible | Familiar chatter eligible | Novel chatter eligible |
| --- | ---: | ---: | ---: | ---: |
| R5 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R7 | 1,080 / 1,080 | 0 / 1,080 | 3,240 / 3,240 | 0 / 3,240 |
| R8 | 966 / 1,080 | 1,037 / 1,080 | 32 / 3,240 | 46 / 3,240 |

Per-seed 10x hard results

| Seed | Arm | Unchanged % | Familiar revision % | Novel important % | Familiar chatter rejected % | Novel chatter rejected % | IFR | Updates | Wall s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | R5 | 75.00 | 75.00 | 100.00 | 25.46 | 49.63 | 0.5315 | 25,920 | 129.58 |
| 44 | R7 | 50.00 | 75.00 | 0.00 | 0.00 | 100.00 | 0.5444 | 25,920 | 114.85 |
| 44 | R8 | 100.00 | 75.00 | 100.00 | 98.98 | 98.61 | 1.0760 | 25,920 | 118.65 |
| 55 | R5 | 72.50 | 37.50 | 100.00 | 25.28 | 51.39 | 0.7842 | 25,920 | 128.62 |
| 55 | R7 | 70.00 | 37.50 | 0.00 | 0.00 | 100.00 | 0.7886 | 25,920 | 114.78 |
| 55 | R8 | 100.00 | 100.00 | 100.00 | 98.98 | 98.70 | 0.5604 | 25,920 | 118.66 |
| 66 | R5 | 75.00 | 50.00 | 100.00 | 26.94 | 48.98 | 0.7441 | 25,920 | 129.27 |
| 66 | R7 | 72.50 | 50.00 | 0.00 | 0.00 | 100.00 | 0.8484 | 25,920 | 114.75 |
| 66 | R8 | 90.00 | 25.00 | 100.00 | 98.98 | 98.43 | 1.2701 | 25,920 | 119.01 |

Fixed-target probe rejection (% at 0x / 2x / 5x / 10x)

| Arm | Standard novel | Hard familiar | Hard novel |
| --- | ---: | ---: | ---: |
| R0 | 93.75 / 93.75 / 93.75 / 93.75 | 97.22 / 97.22 / 97.22 / 97.22 | 100.00 / 100.00 / 100.00 / 100.00 |
| FormatControl | 93.75 / 92.71 / 91.67 / 93.75 | 97.22 / 93.06 / 100.00 / 100.00 | 100.00 / 98.61 / 100.00 / 100.00 |
| R1 | 93.75 / 0.00 / 0.00 / 0.00 | 97.22 / 88.89 / 100.00 / 94.44 | 100.00 / 94.44 / 93.06 / 88.89 |
| R2 | 93.75 / 15.62 / 4.17 / 0.00 | 97.22 / 100.00 / 100.00 / 100.00 | 100.00 / 93.06 / 100.00 / 95.83 |
| R5 | 93.75 / 15.62 / 7.29 / 1.04 | 97.22 / 100.00 / 94.44 / 97.22 | 100.00 / 100.00 / 98.61 / 97.22 |
| R7 | 93.75 / 97.92 / 94.79 / 91.67 | 97.22 / 98.61 / 98.61 / 98.61 | 100.00 / 94.44 / 97.22 / 94.44 |
| R8 | 93.75 / 10.42 / 11.46 / 4.17 | 97.22 / 97.22 / 97.22 / 100.00 | 100.00 / 93.06 / 98.61 / 91.67 |

## Verification

The full suite passed, including causal and wrapper-invariant routing, actual optimizer-step parity, and strict JSON handling of NaN and infinities.

```text
........................................................................ [ 73%]
..........................                                               [100%]
98 passed in 426.56s (0:07:06)
```
