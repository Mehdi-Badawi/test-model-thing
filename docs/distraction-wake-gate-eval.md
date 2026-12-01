# Suppressing unseen-entity chatter with dual-gated wake and sleep

This experiment extends the sleep evaluation at commit `187e001`. Each seed uses six warmup passes, twelve focus passes, and one frozen post-focus teacher. The development seeds are 11, 22, and 33. The held-out seeds 44 and 55 generate fresh entity-value assignments over the same fixed entity IDs and value vocabulary. They measure seed variance within that population. Both syntax conditions use the same gate, schedule, and hyperparameters for all five seeds.

R7 uses the R5 prompt-surprisal cutoff for wake and sleep. When too few arrivals qualify, wake fills the remaining slots with focus cross-entropy replay. Sleep uses the R5 selections, including cross-entropy and frozen-teacher KL on focus replay. The gate uses frozen next-token probabilities on the wrapper-stripped prompt. Answers are used for the training loss on selected records. Partition labels are attached after routing for the audit, and exam probes are used for evaluation.

The matched-syntax condition replaces the chatter wrapper with the revision wrapper and adjusts the corresponding neutral controls. The tokenizer, answers, entity identities, stream order, warmup, focus, and probes are paired. A revision and a chatter prompt differ at exactly one model token, the entity ID. Focus familiarizes the model with revision entities, while chatter entities are novel at 0x.

## Findings at 10x

- **Separate wrappers, development seeds.** R5 → R7 changed seen-chatter recall from 100.00% to 8.33%, unchanged recall from 97.92% to 100.00%, revised acquisition from 83.33% to 75.00%, and IFR from 0.3213 to 1.1030.
- **Separate wrappers, held-out seeds.** R5 → R7 changed seen-chatter recall from 100.00% to 6.25%, unchanged recall from 96.88% to 95.31%, revised acquisition from 75.00% to 71.88%, and IFR from 0.1938 to 0.9200.
- **Matched syntax, development seeds.** R5 → R7 changed seen-chatter recall from 93.75% to 8.33%, unchanged recall from 90.62% to 100.00%, revised acquisition from 66.67% to 75.00%, and IFR from 0.2950 to 1.1030.
- **Matched syntax, held-out seeds.** R5 → R7 changed seen-chatter recall from 100.00% to 6.25%, unchanged recall from 93.75% to 95.31%, revised acquisition from 75.00% to 71.88%, and IFR from 0.2053 to 0.9200.

The cutoff admitted all 720 revision arrivals and zero of 2,160 chatter arrivals per seed in both conditions. R7 trained on zero chatter arrivals in either phase. Within the original run, R7 produced identical scores across the paired syntax conditions at every seed and budget.

**Entity familiarity limits the finding.** R7 suppresses chatter on `party` entities unseen at 0x, while revisions concern `board` entities learned during focus. Matched syntax removes only the wrapper cue and leaves entity membership untouched. The benchmark therefore confounds relevance with familiarity. Separating them requires an adversarial benchmark with familiar-entity chatter and novel-entity revisions.

**Rehearsal exposures at 10x, seed 11.** R2 trained on 720 revision records and 1,440 focus replay records. R5 trained on 1,001 revision records and 774 focus replay records. R7 trained on 1,386 revision records (720 wake and 666 recent replay) and 1,494 focus replay records (720 wake and 774 sleep). The R5-to-R7 comparison combines unseen-entity chatter suppression with additional revision and focus rehearsal.

**IFR above 1.** R7's 10x IFR averaged 1.1030 over development seeds 11, 22, and 33 in the original run and 1.0921 in the independent Linux CPU rerun. The rerun's seed-11 IFR was 1.0548. Additional stable-focus rehearsal lowered stable-answer NLL below the frozen R0 baseline, allowing IFR to exceed 1. In the original run, R5's 10x development IFR ranged from 0.24 to 0.44 across individual seeds. The syntax cohort means were 0.2950 and 0.3213. The increase from R5 to R7 also reflects the smaller seen-chatter memorization penalty. The matched-exposure control tests that penalty while holding revision and focus rehearsal fixed.

### Exposure-matched wake control

`R7_ungated_backfill` uses R7's exact primary wake records, including focus backfill, and its exact sleep records. The control also trains every arrival in R5's ungated wake draw. Each sampled arrival absent from R7's primary draw is paired in stream order with a primary wake record, starting with focus backfill. The two records run with independent recurrent state and traces. At each corresponding token position the control sums the two cross-entropy gradients into one AdamW step. R5 takes a separate AdamW step for each wake token, so two token exposures use two steps in R5. The control thus matches R5's wake chatter exposure count with different optimizer dynamics, while preserving every R7 rehearsal exposure and all 25,920 optimizer steps. Paired updates do more gradient computation than R7. The sleep gate is shared across the three arms.

The original tables use the MLX CPU backend under the first-generation Windows Subsystem for Linux. The first table reports the original 10x cohort means for R5, R7, and the control. Stable NLL gain is the decrease from frozen R0. Chatter NLL gap gain measures the increase in the unseen-minus-seen chatter gap relative to R0.

| Syntax | Seeds | Arm | Unchanged % | Revised % | Seen chatter % | IFR | Stable NLL gain | Chatter NLL gap gain |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate wrappers | 11, 22, 33 | R5 | 97.92 | 83.33 | 100.00 | 0.3213 | 0.0765 | 1.2462 |
| Separate wrappers | 11, 22, 33 | R7 | 100.00 | 75.00 | 8.33 | 1.1030 | 0.0979 | -0.1865 |
| Separate wrappers | 11, 22, 33 | `R7_ungated_backfill` | 100.00 | 79.17 | 100.00 | 0.2976 | 0.0916 | 1.3450 |
| Separate wrappers | 44, 55 | R5 | 96.88 | 75.00 | 100.00 | 0.1938 | 0.0762 | 1.7503 |
| Separate wrappers | 44, 55 | R7 | 95.31 | 71.88 | 6.25 | 0.9200 | 0.0339 | 0.1193 |
| Separate wrappers | 44, 55 | `R7_ungated_backfill` | 100.00 | 81.25 | 100.00 | 0.2266 | 0.1020 | 1.5974 |
| Matched syntax | 11, 22, 33 | R5 | 90.62 | 66.67 | 93.75 | 0.2950 | 0.0168 | 1.2706 |
| Matched syntax | 11, 22, 33 | R7 | 100.00 | 75.00 | 8.33 | 1.1030 | 0.0979 | -0.1865 |
| Matched syntax | 11, 22, 33 | `R7_ungated_backfill` | 88.54 | 79.17 | 96.88 | 0.2941 | 0.0231 | 1.2980 |
| Matched syntax | 44, 55 | R5 | 93.75 | 75.00 | 100.00 | 0.2053 | 0.0527 | 1.6626 |
| Matched syntax | 44, 55 | R7 | 95.31 | 71.88 | 6.25 | 0.9200 | 0.0339 | 0.1193 |
| Matched syntax | 44, 55 | `R7_ungated_backfill` | 100.00 | 81.25 | 100.00 | 0.1801 | 0.0964 | 1.8125 |

The independent Linux CPU re-audit of `b7a36ea` produced these 10x cohort means for `R7_ungated_backfill`.

| Syntax | Seeds | Unchanged % | Revised % | Seen chatter % | IFR |
| --- | --- | ---: | ---: | ---: | ---: |
| Separate wrappers | 11, 22, 33 | 97.92 | 79.17 | 100.00 | 0.3208 |
| Separate wrappers | 44, 55 | 100.00 | 81.25 | 100.00 | 0.2158 |
| Matched syntax | 11, 22, 33 | 95.83 | 79.17 | 100.00 | 0.2954 |
| Matched syntax | 44, 55 | 100.00 | 81.25 | 100.00 | 0.2240 |

Across platforms, unchanged recall differed by about 15 percentage points for an individual seed (R5, seed 44, separate wrappers, 93.75% originally and 78.12% on Linux) and about 7 points for a cohort mean (the matched-syntax development control, 88.54% originally and 95.83% on Linux). The largest control cohort IFR difference was 0.044. The control's cohort seen-chatter recall spanned 96.88–100.00% originally and was 100.00% in every Linux cohort. Its IFR ranged from 0.1801 to 0.2976 originally and from 0.2158 to 0.3208 on Linux.

Both platforms support the same qualitative conclusion. At matched revision and focus exposure, restoring wake chatter raises seen-chatter recall and lowers IFR relative to R7 in every cohort. The control still improves stable NLL relative to R0 in every cohort. The larger chatter NLL gap accounts for the lower IFR despite continued rehearsal.

## Reproduction

Run each seed in its own process. The reported run executed five seed processes concurrently, each running the separate-wrapper condition followed by the matched-syntax condition.

```sh
for seed in 11 22 33 44 55
do
    (
        PYTHONPATH=./src python -m tmt distraction-benchmark --seeds "$seed" --arms R0 FormatControl R1 R2 R5 R7 --output "wrapped-$seed.json" &&
        PYTHONPATH=./src python -m tmt distraction-benchmark --seeds "$seed" --arms R0 FormatControl R1 R2 R5 R7 --matched-syntax --output "matched-$seed.json"
    ) &
done
wait
PYTHONPATH=./src python -m pytest -q -p no:cacheprovider
```

For the exposure-matched comparison, use `--arms R5 R7 R7_ungated_backfill` in both benchmark invocations.

The gate cutoff reproduced at approximately 1.067 nats/token for seed 11. The 10x routing checks reproduced exactly across platforms. R7 and the control recorded 25,920 optimizer steps per seed, split into 12,960 wake and 12,960 sleep steps. The gate admitted 720 revisions and zero chatter records per seed. Both arms matched the original seed-11 rehearsal counts of 1,386 revision records and 1,494 focus replay records in both syntax conditions.

Unchanged, revised, and seen chatter are exact full-answer greedy accuracy on the held-out exam wrappers. IFR uses unchanged-fact likelihood and the seen-versus-unseen chatter NLL gap. Updates are exact post-focus optimizer steps per seed. Each optimizer counter starts at 3,888 after warmup and focus. Arm wall time is cumulative training plus evaluation after 0x, in seconds. The shared phases and initial branch restoration are outside that total. Elapsed time reflects concurrent CPU load. See the [command manual](../src/tmt/commands.md#distraction-benchmark) for metric definitions.

## Cohort means

### Separate wrappers · Development

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 9.38 | 2.08 | 7.29 | 0.3716 | 2592 | 9.441 |
| FormatControl | 2x | 4.17 | 6.25 | 7.29 | 0.2973 | 5184 | 18.776 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2478 | 12960 | 45.882 |
| FormatControl | 10x | 2.08 | 0.00 | 6.25 | 0.1885 | 25920 | 91.555 |
| R1 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 40.62 | 91.67 | 94.79 | 0.1129 | 2592 | 10.336 |
| R1 | 2x | 42.71 | 100.00 | 100.00 | 0.0697 | 5184 | 19.926 |
| R1 | 5x | 39.58 | 100.00 | 100.00 | 0.0503 | 12960 | 49.248 |
| R1 | 10x | 28.12 | 100.00 | 100.00 | 0.0309 | 25920 | 100.480 |
| R2 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 56.25 | 63.54 | 0.3673 | 2592 | 14.715 |
| R2 | 2x | 93.75 | 56.25 | 83.33 | 0.2288 | 5184 | 28.058 |
| R2 | 5x | 100.00 | 68.75 | 100.00 | 0.2225 | 12960 | 65.020 |
| R2 | 10x | 100.00 | 68.75 | 100.00 | 0.2456 | 25920 | 116.186 |
| R5 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 75.00 | 68.75 | 77.08 | 0.3449 | 2592 | 9.753 |
| R5 | 2x | 67.71 | 77.08 | 91.67 | 0.2880 | 5184 | 19.292 |
| R5 | 5x | 83.33 | 70.83 | 97.92 | 0.2498 | 12960 | 47.141 |
| R5 | 10x | 97.92 | 83.33 | 100.00 | 0.3213 | 25920 | 92.002 |
| R7 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 89.58 | 85.42 | 9.38 | 1.0081 | 2592 | 9.915 |
| R7 | 2x | 89.58 | 62.50 | 6.25 | 1.0328 | 5184 | 19.453 |
| R7 | 5x | 91.67 | 66.67 | 6.25 | 1.0470 | 12960 | 46.275 |
| R7 | 10x | 100.00 | 75.00 | 8.33 | 1.1030 | 25920 | 88.562 |

### Separate wrappers · Held-out

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 9.38 | 6.25 | 6.25 | 0.3656 | 2592 | 9.440 |
| FormatControl | 2x | 0.00 | 6.25 | 9.38 | 0.3078 | 5184 | 18.771 |
| FormatControl | 5x | 3.12 | 0.00 | 9.38 | 0.2519 | 12960 | 45.780 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.2217 | 25920 | 90.932 |
| R1 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 56.25 | 96.88 | 98.44 | 0.1278 | 2592 | 10.213 |
| R1 | 2x | 54.69 | 100.00 | 100.00 | 0.0876 | 5184 | 19.947 |
| R1 | 5x | 37.50 | 96.88 | 100.00 | 0.0671 | 12960 | 49.094 |
| R1 | 10x | 28.12 | 100.00 | 100.00 | 0.0448 | 25920 | 99.789 |
| R2 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 81.25 | 53.12 | 62.50 | 0.3289 | 2592 | 14.658 |
| R2 | 2x | 96.88 | 68.75 | 82.81 | 0.2089 | 5184 | 28.221 |
| R2 | 5x | 98.44 | 75.00 | 98.44 | 0.1615 | 12960 | 65.417 |
| R2 | 10x | 98.44 | 56.25 | 100.00 | 0.1709 | 25920 | 116.369 |
| R5 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 54.69 | 34.38 | 46.88 | 0.2785 | 2592 | 9.755 |
| R5 | 2x | 82.81 | 65.62 | 89.06 | 0.2187 | 5184 | 19.262 |
| R5 | 5x | 92.19 | 56.25 | 93.75 | 0.1900 | 12960 | 47.075 |
| R5 | 10x | 96.88 | 75.00 | 100.00 | 0.1938 | 25920 | 91.777 |
| R7 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 78.12 | 56.25 | 6.25 | 0.8555 | 2592 | 9.984 |
| R7 | 2x | 98.44 | 87.50 | 0.00 | 0.9144 | 5184 | 19.575 |
| R7 | 5x | 100.00 | 62.50 | 3.12 | 0.9388 | 12960 | 46.368 |
| R7 | 10x | 95.31 | 71.88 | 6.25 | 0.9200 | 25920 | 88.707 |

### Matched syntax · Development

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 11.46 | 0.00 | 6.25 | 0.3815 | 2592 | 8.970 |
| FormatControl | 2x | 4.17 | 8.33 | 7.29 | 0.3046 | 5184 | 17.704 |
| FormatControl | 5x | 4.17 | 0.00 | 6.25 | 0.2304 | 12960 | 42.767 |
| FormatControl | 10x | 2.08 | 8.33 | 6.25 | 0.1676 | 25920 | 84.759 |
| R1 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 41.67 | 100.00 | 100.00 | 0.1541 | 2592 | 8.445 |
| R1 | 2x | 41.67 | 100.00 | 100.00 | 0.1004 | 5184 | 16.860 |
| R1 | 5x | 36.46 | 100.00 | 100.00 | 0.0608 | 12960 | 39.550 |
| R1 | 10x | 26.04 | 100.00 | 100.00 | 0.0489 | 25920 | 77.217 |
| R2 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 88.54 | 54.17 | 63.54 | 0.3699 | 2592 | 7.883 |
| R2 | 2x | 85.42 | 50.00 | 68.75 | 0.2505 | 5184 | 15.427 |
| R2 | 5x | 81.25 | 58.33 | 85.42 | 0.1994 | 12960 | 37.744 |
| R2 | 10x | 100.00 | 66.67 | 97.92 | 0.2616 | 25920 | 72.967 |
| R5 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 73.96 | 56.25 | 75.00 | 0.3765 | 2592 | 7.998 |
| R5 | 2x | 80.21 | 75.00 | 93.75 | 0.3050 | 5184 | 16.059 |
| R5 | 5x | 87.50 | 66.67 | 96.88 | 0.2671 | 12960 | 38.032 |
| R5 | 10x | 90.62 | 66.67 | 93.75 | 0.2950 | 25920 | 78.337 |
| R7 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 89.58 | 85.42 | 9.38 | 1.0081 | 2592 | 8.609 |
| R7 | 2x | 89.58 | 62.50 | 6.25 | 1.0328 | 5184 | 16.704 |
| R7 | 5x | 91.67 | 66.67 | 6.25 | 1.0470 | 12960 | 39.425 |
| R7 | 10x | 100.00 | 75.00 | 8.33 | 1.1030 | 25920 | 79.363 |

### Matched syntax · Held-out

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 10.94 | 12.50 | 7.81 | 0.3760 | 2592 | 8.888 |
| FormatControl | 2x | 3.12 | 6.25 | 6.25 | 0.3096 | 5184 | 17.791 |
| FormatControl | 5x | 0.00 | 0.00 | 10.94 | 0.2501 | 12960 | 42.932 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.2180 | 25920 | 84.265 |
| R1 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 60.94 | 81.25 | 93.75 | 0.1210 | 2592 | 8.493 |
| R1 | 2x | 59.38 | 100.00 | 100.00 | 0.0812 | 5184 | 16.941 |
| R1 | 5x | 34.38 | 100.00 | 100.00 | 0.0558 | 12960 | 39.906 |
| R1 | 10x | 21.88 | 100.00 | 100.00 | 0.0324 | 25920 | 79.294 |
| R2 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 75.00 | 46.88 | 68.75 | 0.3147 | 2592 | 7.861 |
| R2 | 2x | 76.56 | 68.75 | 65.62 | 0.1512 | 5184 | 15.630 |
| R2 | 5x | 100.00 | 75.00 | 100.00 | 0.1847 | 12960 | 38.002 |
| R2 | 10x | 100.00 | 59.38 | 100.00 | 0.1551 | 25920 | 74.120 |
| R5 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 56.25 | 34.38 | 42.19 | 0.2554 | 2592 | 8.110 |
| R5 | 2x | 90.62 | 78.12 | 96.88 | 0.2469 | 5184 | 16.096 |
| R5 | 5x | 93.75 | 56.25 | 98.44 | 0.1829 | 12960 | 38.156 |
| R5 | 10x | 93.75 | 75.00 | 100.00 | 0.2053 | 25920 | 78.682 |
| R7 | 0x | 79.69 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 78.12 | 56.25 | 6.25 | 0.8555 | 2592 | 8.507 |
| R7 | 2x | 98.44 | 87.50 | 0.00 | 0.9144 | 5184 | 16.545 |
| R7 | 5x | 100.00 | 62.50 | 3.12 | 0.9388 | 12960 | 39.605 |
| R7 | 10x | 95.31 | 71.88 | 6.25 | 0.9200 | 25920 | 78.987 |

## Gate and routing audit at 10x

The counts below apply to both syntax conditions. Revision and chatter arrivals total 720 and 2,160 per seed, respectively. Each cycle uses 108 wake and 108 sleep optimizer steps. At 10x, each sleep arm has 120 cycles and 12,960 updates per phase. Sleep admission and recent replay counts are identical across R5, R7, and the control. The control matches R7's wake revisions and focus backfill and adds the R5 wake chatter shown below.

| Seed | Cutoff (nats/token) | Chatter admitted | Revisions admitted | Sleep chatter | Sleep revisions | R5 wake chatter | R5 wake revisions | R7 wake chatter | R7 wake revisions | R7 wake focus replay |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1.0670 | 0 | 720 | 0 | 666 | 1105 | 335 | 0 | 720 | 720 |
| 22 | 0.8884 | 0 | 720 | 0 | 679 | 1088 | 352 | 0 | 720 | 720 |
| 33 | 0.9185 | 0 | 720 | 0 | 675 | 1068 | 372 | 0 | 720 | 720 |
| 44 | 0.9152 | 0 | 720 | 0 | 672 | 1058 | 382 | 0 | 720 | 720 |
| 55 | 0.9452 | 0 | 720 | 0 | 676 | 1083 | 357 | 0 | 720 | 720 |

## Shared phases and total elapsed times

Every seed used 1,296 warmup updates and 2,592 focus updates.

| Syntax | Seed | Warmup (s) | Focus (s) | 0x evaluation (s) | Run wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate wrappers | 11 | 3.508 | 7.684 | 0.970 | 500.622 |
| Separate wrappers | 22 | 3.524 | 7.706 | 0.982 | 500.489 |
| Separate wrappers | 33 | 3.516 | 7.727 | 0.961 | 503.321 |
| Separate wrappers | 44 | 3.521 | 7.710 | 0.972 | 502.215 |
| Separate wrappers | 55 | 3.520 | 7.702 | 0.964 | 498.232 |
| Matched syntax | 11 | 3.614 | 7.476 | 0.924 | 408.933 |
| Matched syntax | 22 | 3.598 | 7.460 | 0.928 | 402.827 |
| Matched syntax | 33 | 3.556 | 7.622 | 0.933 | 404.129 |
| Matched syntax | 44 | 3.539 | 7.550 | 0.977 | 408.648 |
| Matched syntax | 55 | 3.604 | 7.410 | 0.968 | 407.423 |

## Per-seed curves

### Separate wrappers · Seed 11

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 12.50 | 0.00 | 9.38 | 0.3764 | 2592 | 9.433 |
| FormatControl | 2x | 0.00 | 12.50 | 3.12 | 0.3231 | 5184 | 18.778 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2489 | 12960 | 46.162 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.1463 | 25920 | 92.206 |
| R1 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 75.00 | 87.50 | 96.88 | 0.0979 | 2592 | 10.432 |
| R1 | 2x | 75.00 | 100.00 | 100.00 | 0.0788 | 5184 | 19.872 |
| R1 | 5x | 59.38 | 100.00 | 100.00 | 0.0555 | 12960 | 48.976 |
| R1 | 10x | 46.88 | 100.00 | 100.00 | 0.0323 | 25920 | 100.473 |
| R2 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 50.00 | 65.62 | 0.2486 | 2592 | 14.660 |
| R2 | 2x | 100.00 | 56.25 | 100.00 | 0.1332 | 5184 | 27.912 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.1954 | 12960 | 64.542 |
| R2 | 10x | 100.00 | 68.75 | 100.00 | 0.1889 | 25920 | 114.917 |
| R5 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 87.50 | 68.75 | 87.50 | 0.2294 | 2592 | 9.733 |
| R5 | 2x | 68.75 | 75.00 | 87.50 | 0.1857 | 5184 | 19.235 |
| R5 | 5x | 78.12 | 75.00 | 93.75 | 0.1760 | 12960 | 47.025 |
| R5 | 10x | 96.88 | 87.50 | 100.00 | 0.2409 | 25920 | 91.796 |
| R7 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 75.00 | 81.25 | 6.25 | 0.9038 | 2592 | 9.918 |
| R7 | 2x | 90.62 | 62.50 | 6.25 | 0.9891 | 5184 | 19.457 |
| R7 | 5x | 87.50 | 75.00 | 6.25 | 0.9874 | 12960 | 46.210 |
| R7 | 10x | 100.00 | 75.00 | 0.00 | 1.0789 | 25920 | 88.525 |

### Separate wrappers · Seed 22

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 6.25 | 6.25 | 6.25 | 0.3690 | 2592 | 9.442 |
| FormatControl | 2x | 6.25 | 0.00 | 12.50 | 0.3243 | 5184 | 18.780 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2864 | 12960 | 45.718 |
| FormatControl | 10x | 0.00 | 0.00 | 6.25 | 0.2718 | 25920 | 90.715 |
| R1 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 28.12 | 87.50 | 93.75 | 0.1358 | 2592 | 10.194 |
| R1 | 2x | 31.25 | 100.00 | 100.00 | 0.0661 | 5184 | 19.981 |
| R1 | 5x | 40.62 | 100.00 | 100.00 | 0.0566 | 12960 | 48.726 |
| R1 | 10x | 18.75 | 100.00 | 100.00 | 0.0383 | 25920 | 98.536 |
| R2 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 50.00 | 62.50 | 0.4756 | 2592 | 14.652 |
| R2 | 2x | 81.25 | 50.00 | 90.62 | 0.2735 | 5184 | 28.384 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.2830 | 12960 | 66.028 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.3340 | 25920 | 117.961 |
| R5 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 62.50 | 75.00 | 65.62 | 0.3620 | 2592 | 9.736 |
| R5 | 2x | 78.12 | 93.75 | 93.75 | 0.4228 | 5184 | 19.280 |
| R5 | 5x | 84.38 | 87.50 | 100.00 | 0.3618 | 12960 | 47.173 |
| R5 | 10x | 96.88 | 75.00 | 100.00 | 0.4417 | 25920 | 92.052 |
| R7 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 100.00 | 93.75 | 9.38 | 1.0667 | 2592 | 9.850 |
| R7 | 2x | 84.38 | 87.50 | 6.25 | 1.0414 | 5184 | 19.408 |
| R7 | 5x | 100.00 | 75.00 | 6.25 | 1.0977 | 12960 | 46.166 |
| R7 | 10x | 100.00 | 75.00 | 12.50 | 1.1216 | 25920 | 88.520 |

### Separate wrappers · Seed 33

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 9.38 | 0.00 | 6.25 | 0.3693 | 2592 | 9.448 |
| FormatControl | 2x | 6.25 | 6.25 | 6.25 | 0.2444 | 5184 | 18.771 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2080 | 12960 | 45.765 |
| FormatControl | 10x | 0.00 | 0.00 | 6.25 | 0.1474 | 25920 | 91.746 |
| R1 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 18.75 | 100.00 | 93.75 | 0.1050 | 2592 | 10.381 |
| R1 | 2x | 21.88 | 100.00 | 100.00 | 0.0643 | 5184 | 19.926 |
| R1 | 5x | 18.75 | 100.00 | 100.00 | 0.0388 | 12960 | 50.041 |
| R1 | 10x | 18.75 | 100.00 | 100.00 | 0.0221 | 25920 | 102.431 |
| R2 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 68.75 | 62.50 | 0.3778 | 2592 | 14.833 |
| R2 | 2x | 100.00 | 62.50 | 59.38 | 0.2798 | 5184 | 27.878 |
| R2 | 5x | 100.00 | 81.25 | 100.00 | 0.1891 | 12960 | 64.489 |
| R2 | 10x | 100.00 | 75.00 | 100.00 | 0.2137 | 25920 | 115.681 |
| R5 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 75.00 | 62.50 | 78.12 | 0.4433 | 2592 | 9.788 |
| R5 | 2x | 56.25 | 62.50 | 93.75 | 0.2556 | 5184 | 19.361 |
| R5 | 5x | 87.50 | 50.00 | 100.00 | 0.2118 | 12960 | 47.223 |
| R5 | 10x | 100.00 | 87.50 | 100.00 | 0.2812 | 25920 | 92.160 |
| R7 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 93.75 | 81.25 | 12.50 | 1.0538 | 2592 | 9.976 |
| R7 | 2x | 93.75 | 37.50 | 6.25 | 1.0679 | 5184 | 19.493 |
| R7 | 5x | 87.50 | 50.00 | 6.25 | 1.0557 | 12960 | 46.448 |
| R7 | 10x | 100.00 | 75.00 | 12.50 | 1.1085 | 25920 | 88.641 |

### Separate wrappers · Seed 44

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 0.00 | 0.00 | 6.25 | 0.3724 | 2592 | 9.438 |
| FormatControl | 2x | 0.00 | 0.00 | 6.25 | 0.3318 | 5184 | 18.769 |
| FormatControl | 5x | 0.00 | 0.00 | 12.50 | 0.2839 | 12960 | 45.830 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.2475 | 25920 | 91.159 |
| R1 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 40.62 | 93.75 | 96.88 | 0.1280 | 2592 | 10.279 |
| R1 | 2x | 43.75 | 100.00 | 100.00 | 0.0837 | 5184 | 19.966 |
| R1 | 5x | 31.25 | 93.75 | 100.00 | 0.0489 | 12960 | 49.842 |
| R1 | 10x | 31.25 | 100.00 | 100.00 | 0.0454 | 25920 | 102.075 |
| R2 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 68.75 | 68.75 | 59.38 | 0.3301 | 2592 | 14.689 |
| R2 | 2x | 93.75 | 75.00 | 71.88 | 0.2031 | 5184 | 27.961 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.1832 | 12960 | 65.441 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.2015 | 25920 | 116.113 |
| R5 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 31.25 | 43.75 | 31.25 | 0.2133 | 2592 | 9.739 |
| R5 | 2x | 68.75 | 62.50 | 81.25 | 0.2219 | 5184 | 19.241 |
| R5 | 5x | 96.88 | 62.50 | 93.75 | 0.2782 | 12960 | 47.093 |
| R5 | 10x | 93.75 | 75.00 | 100.00 | 0.2430 | 25920 | 91.912 |
| R7 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 59.38 | 50.00 | 6.25 | 0.7008 | 2592 | 9.903 |
| R7 | 2x | 96.88 | 87.50 | 0.00 | 0.8166 | 5184 | 19.417 |
| R7 | 5x | 100.00 | 75.00 | 3.12 | 0.9328 | 12960 | 46.217 |
| R7 | 10x | 100.00 | 87.50 | 6.25 | 0.9788 | 25920 | 88.300 |

### Separate wrappers · Seed 55

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 18.75 | 12.50 | 6.25 | 0.3589 | 2592 | 9.442 |
| FormatControl | 2x | 0.00 | 12.50 | 12.50 | 0.2838 | 5184 | 18.772 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2200 | 12960 | 45.731 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.1959 | 25920 | 90.705 |
| R1 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 71.88 | 100.00 | 100.00 | 0.1276 | 2592 | 10.147 |
| R1 | 2x | 65.62 | 100.00 | 100.00 | 0.0914 | 5184 | 19.928 |
| R1 | 5x | 43.75 | 100.00 | 100.00 | 0.0853 | 12960 | 48.347 |
| R1 | 10x | 25.00 | 100.00 | 100.00 | 0.0442 | 25920 | 97.502 |
| R2 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 37.50 | 65.62 | 0.3278 | 2592 | 14.626 |
| R2 | 2x | 100.00 | 62.50 | 93.75 | 0.2147 | 5184 | 28.482 |
| R2 | 5x | 96.88 | 87.50 | 96.88 | 0.1398 | 12960 | 65.392 |
| R2 | 10x | 96.88 | 50.00 | 100.00 | 0.1404 | 25920 | 116.624 |
| R5 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 78.12 | 25.00 | 62.50 | 0.3438 | 2592 | 9.771 |
| R5 | 2x | 96.88 | 68.75 | 96.88 | 0.2156 | 5184 | 19.283 |
| R5 | 5x | 87.50 | 50.00 | 93.75 | 0.1018 | 12960 | 47.057 |
| R5 | 10x | 100.00 | 75.00 | 100.00 | 0.1447 | 25920 | 91.643 |
| R7 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 96.88 | 62.50 | 6.25 | 1.0103 | 2592 | 10.065 |
| R7 | 2x | 100.00 | 87.50 | 0.00 | 1.0123 | 5184 | 19.734 |
| R7 | 5x | 100.00 | 50.00 | 3.12 | 0.9447 | 12960 | 46.519 |
| R7 | 10x | 90.62 | 56.25 | 6.25 | 0.8613 | 25920 | 89.114 |

### Matched syntax · Seed 11

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 12.50 | 0.00 | 6.25 | 0.3997 | 2592 | 9.063 |
| FormatControl | 2x | 0.00 | 12.50 | 6.25 | 0.3272 | 5184 | 17.805 |
| FormatControl | 5x | 0.00 | 0.00 | 6.25 | 0.2422 | 12960 | 43.146 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.1409 | 25920 | 85.305 |
| R1 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 65.62 | 100.00 | 100.00 | 0.1681 | 2592 | 8.421 |
| R1 | 2x | 65.62 | 100.00 | 100.00 | 0.1446 | 5184 | 16.811 |
| R1 | 5x | 46.88 | 100.00 | 100.00 | 0.0841 | 12960 | 39.811 |
| R1 | 10x | 37.50 | 100.00 | 100.00 | 0.0633 | 25920 | 78.183 |
| R2 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 50.00 | 75.00 | 0.2278 | 2592 | 7.875 |
| R2 | 2x | 100.00 | 62.50 | 96.88 | 0.1793 | 5184 | 15.373 |
| R2 | 5x | 43.75 | 25.00 | 56.25 | 0.1180 | 12960 | 38.288 |
| R2 | 10x | 100.00 | 75.00 | 93.75 | 0.2422 | 25920 | 75.365 |
| R5 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 96.88 | 50.00 | 90.62 | 0.2917 | 2592 | 8.120 |
| R5 | 2x | 100.00 | 62.50 | 100.00 | 0.2051 | 5184 | 16.145 |
| R5 | 5x | 87.50 | 75.00 | 96.88 | 0.1954 | 12960 | 38.138 |
| R5 | 10x | 87.50 | 62.50 | 81.25 | 0.2354 | 25920 | 78.725 |
| R7 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 75.00 | 81.25 | 6.25 | 0.9038 | 2592 | 8.512 |
| R7 | 2x | 90.62 | 62.50 | 6.25 | 0.9891 | 5184 | 16.663 |
| R7 | 5x | 87.50 | 75.00 | 6.25 | 0.9874 | 12960 | 39.611 |
| R7 | 10x | 100.00 | 75.00 | 0.00 | 1.0789 | 25920 | 78.842 |

### Matched syntax · Seed 22

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 6.25 | 0.00 | 6.25 | 0.3722 | 2592 | 9.025 |
| FormatControl | 2x | 0.00 | 12.50 | 6.25 | 0.3379 | 5184 | 17.675 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2581 | 12960 | 42.617 |
| FormatControl | 10x | 0.00 | 12.50 | 6.25 | 0.2252 | 25920 | 84.048 |
| R1 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 37.50 | 100.00 | 100.00 | 0.1689 | 2592 | 8.477 |
| R1 | 2x | 34.38 | 100.00 | 100.00 | 0.0869 | 5184 | 16.861 |
| R1 | 5x | 25.00 | 100.00 | 100.00 | 0.0360 | 12960 | 39.493 |
| R1 | 10x | 18.75 | 100.00 | 100.00 | 0.0453 | 25920 | 76.571 |
| R2 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 81.25 | 43.75 | 59.38 | 0.5067 | 2592 | 8.091 |
| R2 | 2x | 87.50 | 37.50 | 56.25 | 0.3578 | 5184 | 15.602 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.2772 | 12960 | 37.735 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.3323 | 25920 | 72.046 |
| R5 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 50.00 | 62.50 | 56.25 | 0.4362 | 2592 | 7.870 |
| R5 | 2x | 71.88 | 100.00 | 87.50 | 0.4011 | 5184 | 15.908 |
| R5 | 5x | 81.25 | 75.00 | 93.75 | 0.3972 | 12960 | 37.931 |
| R5 | 10x | 96.88 | 62.50 | 100.00 | 0.4066 | 25920 | 77.851 |
| R7 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 100.00 | 93.75 | 9.38 | 1.0667 | 2592 | 8.790 |
| R7 | 2x | 84.38 | 87.50 | 6.25 | 1.0414 | 5184 | 16.886 |
| R7 | 5x | 100.00 | 75.00 | 6.25 | 1.0977 | 12960 | 39.427 |
| R7 | 10x | 100.00 | 75.00 | 12.50 | 1.1216 | 25920 | 79.671 |

### Matched syntax · Seed 33

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 15.62 | 0.00 | 6.25 | 0.3724 | 2592 | 8.822 |
| FormatControl | 2x | 12.50 | 0.00 | 9.38 | 0.2486 | 5184 | 17.632 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.1908 | 12960 | 42.538 |
| FormatControl | 10x | 0.00 | 12.50 | 6.25 | 0.1368 | 25920 | 84.923 |
| R1 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 21.88 | 100.00 | 100.00 | 0.1251 | 2592 | 8.436 |
| R1 | 2x | 25.00 | 100.00 | 100.00 | 0.0697 | 5184 | 16.907 |
| R1 | 5x | 37.50 | 100.00 | 100.00 | 0.0623 | 12960 | 39.344 |
| R1 | 10x | 21.88 | 100.00 | 100.00 | 0.0380 | 25920 | 76.898 |
| R2 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 90.62 | 68.75 | 56.25 | 0.3752 | 2592 | 7.685 |
| R2 | 2x | 68.75 | 50.00 | 53.12 | 0.2143 | 5184 | 15.307 |
| R2 | 5x | 100.00 | 87.50 | 100.00 | 0.2029 | 12960 | 37.209 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.2102 | 25920 | 71.488 |
| R5 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 75.00 | 56.25 | 78.12 | 0.4017 | 2592 | 8.004 |
| R5 | 2x | 68.75 | 62.50 | 93.75 | 0.3089 | 5184 | 16.124 |
| R5 | 5x | 93.75 | 50.00 | 100.00 | 0.2086 | 12960 | 38.026 |
| R5 | 10x | 87.50 | 75.00 | 100.00 | 0.2429 | 25920 | 78.435 |
| R7 | 0x | 81.25 | 0.00 | 3.12 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 93.75 | 81.25 | 12.50 | 1.0538 | 2592 | 8.524 |
| R7 | 2x | 93.75 | 37.50 | 6.25 | 1.0679 | 5184 | 16.562 |
| R7 | 5x | 87.50 | 50.00 | 6.25 | 1.0557 | 12960 | 39.236 |
| R7 | 10x | 100.00 | 75.00 | 12.50 | 1.1085 | 25920 | 79.575 |

### Matched syntax · Seed 44

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 3.12 | 12.50 | 9.38 | 0.3873 | 2592 | 8.879 |
| FormatControl | 2x | 0.00 | 0.00 | 6.25 | 0.3357 | 5184 | 17.786 |
| FormatControl | 5x | 0.00 | 0.00 | 12.50 | 0.2813 | 12960 | 42.929 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.2244 | 25920 | 84.193 |
| R1 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 53.12 | 62.50 | 87.50 | 0.1318 | 2592 | 8.453 |
| R1 | 2x | 53.12 | 100.00 | 100.00 | 0.0867 | 5184 | 16.837 |
| R1 | 5x | 31.25 | 100.00 | 100.00 | 0.0688 | 12960 | 39.913 |
| R1 | 10x | 31.25 | 100.00 | 100.00 | 0.0517 | 25920 | 80.725 |
| R2 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 59.38 | 56.25 | 62.50 | 0.3299 | 2592 | 7.578 |
| R2 | 2x | 75.00 | 75.00 | 87.50 | 0.1923 | 5184 | 15.484 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.2376 | 12960 | 37.717 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.2047 | 25920 | 74.114 |
| R5 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 25.00 | 37.50 | 25.00 | 0.2231 | 2592 | 8.269 |
| R5 | 2x | 87.50 | 87.50 | 96.88 | 0.2948 | 5184 | 16.140 |
| R5 | 5x | 93.75 | 62.50 | 100.00 | 0.2036 | 12960 | 38.208 |
| R5 | 10x | 87.50 | 75.00 | 100.00 | 0.2519 | 25920 | 79.065 |
| R7 | 0x | 62.50 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 59.38 | 50.00 | 6.25 | 0.7008 | 2592 | 8.264 |
| R7 | 2x | 96.88 | 87.50 | 0.00 | 0.8166 | 5184 | 16.324 |
| R7 | 5x | 100.00 | 75.00 | 3.12 | 0.9328 | 12960 | 39.614 |
| R7 | 10x | 100.00 | 87.50 | 6.25 | 0.9788 | 25920 | 77.857 |

### Matched syntax · Seed 55

| Arm | Budget | Unchanged % | Revised % | Seen chatter % | IFR | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 18.75 | 12.50 | 6.25 | 0.3647 | 2592 | 8.898 |
| FormatControl | 2x | 6.25 | 12.50 | 6.25 | 0.2836 | 5184 | 17.797 |
| FormatControl | 5x | 0.00 | 0.00 | 9.38 | 0.2190 | 12960 | 42.936 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.2117 | 25920 | 84.337 |
| R1 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 68.75 | 100.00 | 100.00 | 0.1102 | 2592 | 8.534 |
| R1 | 2x | 65.62 | 100.00 | 100.00 | 0.0758 | 5184 | 17.045 |
| R1 | 5x | 37.50 | 100.00 | 100.00 | 0.0428 | 12960 | 39.899 |
| R1 | 10x | 12.50 | 100.00 | 100.00 | 0.0130 | 25920 | 77.863 |
| R2 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 90.62 | 37.50 | 75.00 | 0.2994 | 2592 | 8.145 |
| R2 | 2x | 78.12 | 62.50 | 43.75 | 0.1102 | 5184 | 15.775 |
| R2 | 5x | 100.00 | 87.50 | 100.00 | 0.1318 | 12960 | 38.287 |
| R2 | 10x | 100.00 | 56.25 | 100.00 | 0.1054 | 25920 | 74.126 |
| R5 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 87.50 | 31.25 | 59.38 | 0.2877 | 2592 | 7.951 |
| R5 | 2x | 93.75 | 68.75 | 96.88 | 0.1990 | 5184 | 16.052 |
| R5 | 5x | 93.75 | 50.00 | 96.88 | 0.1623 | 12960 | 38.104 |
| R5 | 10x | 100.00 | 75.00 | 100.00 | 0.1586 | 25920 | 78.298 |
| R7 | 0x | 96.88 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R7 | 1x | 96.88 | 62.50 | 6.25 | 1.0103 | 2592 | 8.750 |
| R7 | 2x | 100.00 | 87.50 | 0.00 | 1.0123 | 5184 | 16.767 |
| R7 | 5x | 100.00 | 50.00 | 3.12 | 0.9447 | 12960 | 39.595 |
| R7 | 10x | 90.62 | 56.25 | 6.25 | 0.8613 | 25920 | 80.117 |
