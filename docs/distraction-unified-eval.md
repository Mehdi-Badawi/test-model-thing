# R9 evaluation on synthetic wrapper and recurrence fixtures

## Summary

R9 improved revision recall over R7 and R8 on all three original held-out fixtures. The first-token rule with pair recurrence reproduced R9's scores and training-use counts on every held-out run. The 100% rejection in Standard and Mixed applies to the chatter cohort marked by a separate wrapper. When the same fixed-answer chatter used the focus wrapper, rejection fell to 40.22% at 5x and 38.77% at 10x. R9 reproduced every chatter answer on both probe wrappers at both checkpoints.

On Hard, R9 reached 100% revision recall at 10x while mean IFR fell to 0.7610. Stable-answer NLL improved on each seed, and larger chatter NLL gaps dominated the IFR calculation.

## Frozen evaluation protocol

Use the same initialization, 6 warmup epochs, 12 focus epochs, and paired seed streams for R7, R8 and R9. The R7 and R8 implementations are from the baseline at `14bfdaa`. Each arm starts from the same focus checkpoint and spends one optimizer step per stream target token. Report the 5x and 10x checkpoints after 1,440 and 2,880 arrivals per arm, respectively. At each checkpoint, compute the mean over the three paired seeds.

- **Standard** uses the existing wrapped stream. Each 32-arrival round contains eight revisions and 24 arrivals of fixed-answer chatter.
- **Hard Adversarial** uses the existing matched-syntax stream. Each 24-arrival round contains three revisions, three novel facts, and 18 competing chatter arrivals split between familiar and novel prompts. Chatter can share a prompt with a revision.
- **Mixed** combines six fixed-answer Standard chatter arrivals with six familiar and six novel Hard chatter arrivals per 24-arrival round. Two revisions and two novel facts appear every round. The other two in each cohort alternate, so a sparse fact at 10x has the same 60 exposures as a dense fact at 5x. All four revisions still face competing chatter. The combined novel-chatter probe panel includes the fixed-answer Standard prompts with unseen alternative answers as controls. The training audit reports the two kinds of novel-prompt chatter separately.

Explore and select the gate only on seeds `11 22 33`. Commit the implementation and protocol before running seeds `44 55 66`. Run each held-out cell once with its frozen implementation. The original criteria are Standard wrapper-distinguishable chatter rejection at R7's level, better Hard 5x revision recall with Hard 10x retention and filtering near R8's levels, and improved revision recall, novel-fact recall and chatter rejection against the baselines on Mixed. Report all metrics and regressions across checkpoints, including unchanged-fact retention.

Run each regime from a source checkout with the pre-provisioned WSL1 runtime. Supply `--adversarial` for Hard or `--mixed` for Mixed. Use `44 55 66` in place of the dev seeds only after committing the freeze. Each seed initializes its own model, stream and schedule, so seed runs can be sharded and paired by seed when reporting.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/run_distraction_benchmark.py \
  --seeds 11 22 33 --arms R7 R8 R9 --budgets 0 5 10 --focus-epochs 12 --warmup-epochs 6
```

### Remediation protocol

The Hard 5x dev sensitivity sweep changes one setting at a time around the original four-pair, 192-arrival R9 configuration. Use `--adversarial --arms R9 R9-min3 R9-min5 R9-window96 R9-window288 --budgets 0 5`. The minimum count and window affect both pair admission and replay-mask expiry. Keep pair share at 30% and the learned prefix and replay mask enabled. Use the sweep to measure sensitivity around the original selection.

On Standard, Hard Adversarial and Mixed, run `--arms R9 FirstToken R9-prefix-off R9-recurrence-off R9-replay-mask-off --budgets 0 5 10` once per held-out seed. Pair these runs with the archived R7 and R8 results from the original evaluation. All variants use the same draw policy and optimizer budget as R9.

| Arm | Change from R9 |
| --- | --- |
| FirstToken | Replace the learned prefix score with equality to an observed focus first token. Keep pair recurrence and the replay mask so the comparison isolates the admission rule. |
| R9-prefix-off | Admit any pair that passes recurrence regardless of the prompt prefix. |
| R9-recurrence-off | Use the learned prefix alone for admission. Still count pairs for replay-mask expiry so the ablation isolates recurrence in admission. |
| R9-replay-mask-off | Restore the original focus replay draws in both phases. |

The **consistent same-wrapper chatter** stress cell uses Standard with `--matched-syntax --seeds 44 55 66 --arms R9 FirstToken R9-prefix-off --budgets 0 5 10`. In the stream observed by these arms, only the wrapper on the fixed per-entity chatter records changes to the focus wrapper. Chatter answers, revisions, arrival order, focus and warmup, and probe panels are paired with Standard by seed.

Report checkpoint means for the ablations and stress cell alongside the paired R7, R8 and R9 results. Verify the R9 rerun against the original R9 results, then check 0x parity, arrival counts, optimizer budgets, wake and sleep update counts, and used arrivals by partition. Standard and its matched-syntax stress cell store chatter rejection under `chatter_rejection.novel`. Mixed uses `chatter_rejection.standard` for its wrapper-distinguishable cohort.

## Diagnosis from dev

R7 uses frozen prompt-body surprisal calibrated on focus records. In Standard it rejects unfamiliar chatter prompts, but in Hard this also rejects unfamiliar important facts while admitting familiar prompts carrying conflicting chatter.

R8 strips the leading token, counts identical prompt-answer pairs, and requires three observations and a 40% share of prompt arrivals in a 192-arrival window. In Standard every chatter prompt repeats a fixed answer, with an average of 1.5 arrivals per round versus one per revision. On the 5x dev prefixes, recurrence alone made 97.04% of Standard chatter arrivals and 95.56% of revisions eligible. R8's wake feedback comes from scoring the same answer again after training, on the wrapper-stripped body. Learning the arriving answer can clear the feedback test even when the pair is chatter. R8's feedback expires after two cycles.

Hard chatter spreads its arrivals over competing answers, so recurrence alone made only 0.86% of familiar chatter and 1.11% of novel chatter eligible at 5x on dev. Revised prompts also get conflicting chatter. Recurrence admitted 90.93% of familiar revisions versus 95.56% of novel facts. Focus backfill in wake uses the original records, and sleep replay adds a frozen-teacher KL term on those same records. Both continue to reinforce the old answer after a revision becomes eligible.

In a Hard 5x dev ablation, restoring the original replay draws to the final R9 gate reduced revised-fact recall from 100.00% to 83.33%. Novel-fact recall stayed at 100.00% and the chatter admission counts were identical. This isolates the effect of replacing replay of superseded answers.

### Hard 5x sensitivity on dev

| Arm | Pair minimum | Window (arrivals) | Unchanged % | Revised % | Novel % | Familiar reject % | Novel reject % | IFR mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R9 | 4 | 192 | 100.00 | 100.00 | 100.00 | 99.81 | 99.94 | 1.0251 ± 0.0146 |
| R9-min3 | 3 | 192 | 96.67 | 100.00 | 100.00 | 98.46 | 97.72 | 0.8149 ± 0.1991 |
| R9-min5 | 5 | 192 | 98.33 | 79.17 | 83.33 | 100.00 | 100.00 | 0.8928 ± 0.1366 |
| R9-window96 | 4 | 96 | 99.17 | 62.50 | 100.00 | 100.00 | 100.00 | 1.0476 ± 0.0846 |
| R9-window288 | 4 | 288 | 99.17 | 100.00 | 100.00 | 99.69 | 99.57 | 1.0601 ± 0.0596 |

Retain four observations in 192 arrivals for held-out evaluation. Three observations admit more chatter, while five or a shorter window reduce revision recall. The 288-arrival window raises mean IFR while slightly reducing unchanged recall and chatter rejection. The 192-arrival setting preserves the original balance and has the lowest IFR sample SD in this sweep. The sweep covers Hard 5x on three dev seeds and varies one parameter at a time.

## R9

1. Score the first three token transitions with the frozen focus teacher. Use the mean log odds of all other tokens against each observed token. Calibrate the cutoff to the maximum score on observed focus records. The score gives credit to familiar prefix syntax before the variable part of the prompt.
2. In the last 192 arrivals, require four identical prompt-answer pairs and a 30% share of arrivals with that prompt. On dev 5x prefixes this change moved Hard recurrence eligibility from 90.93% to 91.85% for revisions and from 0.86% to 0.19% for familiar chatter. Novel chatter eligibility fell from 1.11% to 0.06%. The replay plan draws only from eligible arrivals and uses focus replay for the remaining budget.
3. When a conflicting pair earns a wake slot, suppress the corresponding old focus prompt in both replay phases while the conflicting pair has four observations in the window. Fill those slots from the remaining focus records. This preserves the wake and sleep step budgets.

The gate sees record tokens and observed focus replay. It compares whole token sequences for equality without looking up or extracting entities. Partition names, the stream regime, evaluation answers and slot metadata stay inside the generator and reporting code. Prefix compatibility can exploit the learned difference between the observable wrappers. With a shared wrapper, a fixed novel chatter answer can satisfy the same admission conditions as a novel fact.

R9 reports the cutoff as `sleep.prefix_threshold_nats`. The historical R9 JSON recorded that cutoff under `sleep.gate_threshold_nats`, which the current audit uses for R7's separate prompt-surprisal threshold and leaves null for R9.

## Paired results

Unchanged, revised and novel-fact scores are greedy exact-match recall on two probe wrappers. Chatter rejection is the share of stream arrivals that received neither a wake update nor sleep replay, counted once per arrival. IFR is `exp(stable NLL at 0x − stable NLL at checkpoint − chatter penalty)`. The chatter penalty is the positive part of the increase in the mean unseen-minus-seen chatter NLL gap since 0x. A value of 1.0 is the 0x reference. The Standard stream has no novel important facts or Hard chatter. The Hard stream has no Standard chatter.

### Dev seeds 11, 22 and 33

| Regime | Budget | Arm | Unchanged % | Revised % | Novel fact % | Standard reject % | Familiar Hard reject % | Novel Hard reject % | IFR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 5x | R7 | 91.67 | 66.67 | — | 100.00 | — | — | 1.0470 |
| Standard | 5x | R8 | 84.38 | 50.00 | — | 41.54 | — | — | 0.2020 |
| Standard | 5x | R9 | 100.00 | 100.00 | — | 100.00 | — | — | 1.1037 |
| Standard | 10x | R7 | 100.00 | 75.00 | — | 100.00 | — | — | 1.1030 |
| Standard | 10x | R8 | 92.71 | 50.00 | — | 40.69 | — | — | 0.3047 |
| Standard | 10x | R9 | 100.00 | 97.92 | — | 100.00 | — | — | 1.0887 |
| Hard Adversarial | 5x | R7 | 62.50 | 75.00 | 0.00 | — | 0.00 | 100.00 | 0.6563 |
| Hard Adversarial | 5x | R8 | 98.33 | 83.33 | 100.00 | — | 99.14 | 98.89 | 1.0038 |
| Hard Adversarial | 5x | R9 | 100.00 | 100.00 | 100.00 | — | 99.81 | 99.94 | 1.0251 |
| Hard Adversarial | 10x | R7 | 70.00 | 41.67 | 8.33 | — | 0.00 | 100.00 | 0.7622 |
| Hard Adversarial | 10x | R8 | 76.67 | 75.00 | 91.67 | — | 98.89 | 98.73 | 0.8125 |
| Hard Adversarial | 10x | R9 | 98.33 | 100.00 | 100.00 | — | 99.81 | 99.94 | 0.9492 |
| Mixed | 5x | R7 | 84.17 | 50.00 | 0.00 | 100.00 | 0.00 | 100.00 | 0.8220 |
| Mixed | 5x | R8 | 96.67 | 58.33 | 100.00 | 26.02 | 99.63 | 99.54 | 0.3339 |
| Mixed | 5x | R9 | 97.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.9410 |
| Mixed | 10x | R7 | 85.00 | 83.33 | 0.00 | 100.00 | 0.00 | 100.00 | 0.8031 |
| Mixed | 10x | R8 | 89.17 | 58.33 | 83.33 | 21.81 | 99.58 | 99.49 | 0.2821 |
| Mixed | 10x | R9 | 90.00 | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 0.9358 |

Deltas are R9 minus the comparator, in seed order. Parentheses give the sample SD of the paired differences across the three seeds. Recall deltas are in percentage points.

| Regime | Budget | Comparator | Revision Δ (pp) | Unchanged Δ (pp) | IFR Δ |
| --- | --- | --- | --- | --- | --- |
| Standard | 5x | R7 | +25.00 / +25.00 / +50.00 (14.43) | +12.50 / 0.00 / +12.50 (7.22) | +0.0835 / +0.0412 / +0.0455 (0.0232) |
| Standard | 5x | R8 | +62.50 / +37.50 / +50.00 (12.50) | 0.00 / +21.88 / +25.00 (13.62) | +0.9204 / +0.8656 / +0.9191 (0.0313) |
| Standard | 10x | R7 | +25.00 / +25.00 / +18.75 (3.61) | 0.00 / 0.00 / 0.00 (0.00) | -0.0054 / +0.0122 / -0.0496 (0.0319) |
| Standard | 10x | R8 | +50.00 / +50.00 / +43.75 (3.61) | 0.00 / +15.62 / +6.25 (7.86) | +0.8474 / +0.7836 / +0.7210 (0.0632) |
| Hard Adversarial | 5x | R7 | +25.00 / +50.00 / 0.00 (25.00) | +22.50 / +50.00 / +40.00 (13.92) | +0.2962 / +0.3296 / +0.4806 (0.0983) |
| Hard Adversarial | 5x | R8 | 0.00 / +25.00 / +25.00 (14.43) | 0.00 / +5.00 / 0.00 (2.89) | -0.0223 / -0.0406 / +0.1267 (0.0917) |
| Hard Adversarial | 10x | R7 | +75.00 / +50.00 / +50.00 (14.43) | +22.50 / +30.00 / +32.50 (5.20) | +0.2607 / +0.0709 / +0.2296 (0.1018) |
| Hard Adversarial | 10x | R8 | 0.00 / +25.00 / +50.00 (25.00) | +40.00 / +10.00 / +15.00 (16.07) | +0.3508 / +0.0128 / +0.0467 (0.1861) |
| Mixed | 5x | R7 | +25.00 / +50.00 / +75.00 (25.00) | +7.50 / +20.00 / +12.50 (6.29) | -0.0850 / +0.1514 / +0.2907 (0.1899) |
| Mixed | 5x | R8 | +50.00 / +25.00 / +50.00 (14.43) | -2.50 / +10.00 / -5.00 (8.04) | +0.4405 / +0.7114 / +0.6695 (0.1458) |
| Mixed | 10x | R7 | 0.00 / +25.00 / -12.50 (19.09) | +20.00 / +15.00 / -20.00 (21.79) | +0.1016 / +0.1147 / +0.1817 (0.0429) |
| Mixed | 10x | R8 | +50.00 / +25.00 / +12.50 (19.09) | +27.50 / +5.00 / -30.00 (28.98) | +0.7370 / +0.5694 / +0.6545 (0.0838) |

### Held-out seeds 44, 55 and 66

The original evaluation used freeze commit `83958aeb9bd830e71f4113a9dac4415f12233d73`. The remediation used freeze commit `28608802350b44e98ed7b66fe301fe03047ad2d4`. Both splits used 12,960 optimizer updates per arm at 5x and 25,920 at 10x.

| Regime | Budget | Arm | Unchanged % | Revised % | Novel fact % | Standard reject % | Familiar Hard reject % | Novel Hard reject % | IFR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 5x | R7 | 100.00 | 58.33 | — | 100.00 | — | — | 1.0514 |
| Standard | 5x | R8 | 80.21 | 41.67 | — | 43.36 | — | — | 0.2306 |
| Standard | 5x | R9 | 97.92 | 100.00 | — | 100.00 | — | — | 1.0517 |
| Standard | 10x | R7 | 96.88 | 64.58 | — | 100.00 | — | — | 1.0271 |
| Standard | 10x | R8 | 89.58 | 41.67 | — | 41.60 | — | — | 0.3011 |
| Standard | 10x | R9 | 100.00 | 100.00 | — | 100.00 | — | — | 1.1330 |
| Hard Adversarial | 5x | R7 | 54.17 | 50.00 | 0.00 | — | 0.00 | 100.00 | 0.6857 |
| Hard Adversarial | 5x | R8 | 84.17 | 29.17 | 100.00 | — | 99.26 | 98.52 | 0.9340 |
| Hard Adversarial | 5x | R9 | 85.00 | 91.67 | 100.00 | — | 99.81 | 100.00 | 0.7938 |
| Hard Adversarial | 10x | R7 | 64.17 | 54.17 | 0.00 | — | 0.00 | 100.00 | 0.7271 |
| Hard Adversarial | 10x | R8 | 96.67 | 66.67 | 100.00 | — | 98.98 | 98.58 | 0.9689 |
| Hard Adversarial | 10x | R9 | 98.33 | 100.00 | 100.00 | — | 99.88 | 99.97 | 0.7610 |
| Mixed | 5x | R7 | 75.83 | 58.33 | 4.17 | 100.00 | 0.00 | 100.00 | 0.8147 |
| Mixed | 5x | R8 | 87.50 | 37.50 | 100.00 | 23.89 | 99.26 | 99.17 | 0.4233 |
| Mixed | 5x | R9 | 96.67 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.9868 |
| Mixed | 10x | R7 | 79.17 | 66.67 | 8.33 | 100.00 | 0.00 | 100.00 | 0.7696 |
| Mixed | 10x | R8 | 92.50 | 62.50 | 100.00 | 20.79 | 99.21 | 98.94 | 0.3600 |
| Mixed | 10x | R9 | 93.33 | 100.00 | 100.00 | 100.00 | 99.95 | 99.95 | 1.0277 |

Deltas are R9 minus the comparator, in seed order. Parentheses give the sample SD of the paired differences across the three seeds. Recall deltas are in percentage points.

| Regime | Budget | Comparator | Revision Δ (pp) | Unchanged Δ (pp) | IFR Δ |
| --- | --- | --- | --- | --- | --- |
| Standard | 5x | R7 | +25.00 / +50.00 / +50.00 (14.43) | 0.00 / -6.25 / 0.00 (3.61) | +0.0175 / -0.0158 / -0.0006 (0.0167) |
| Standard | 5x | R8 | +50.00 / +62.50 / +62.50 (7.22) | +37.50 / -6.25 / +21.88 (22.17) | +0.7893 / +0.7724 / +0.9018 (0.0703) |
| Standard | 10x | R7 | +12.50 / +43.75 / +50.00 (20.09) | 0.00 / +9.38 / 0.00 (5.41) | +0.0570 / +0.1981 / +0.0627 (0.0798) |
| Standard | 10x | R8 | +50.00 / +50.00 / +75.00 (14.43) | +12.50 / +6.25 / +12.50 (3.61) | +0.7809 / +0.8264 / +0.8886 (0.0540) |
| Hard Adversarial | 5x | R7 | +25.00 / +75.00 / +25.00 (28.87) | +45.00 / +42.50 / +5.00 (22.41) | +0.4811 / +0.0887 / -0.2455 (0.3637) |
| Hard Adversarial | 5x | R8 | +75.00 / +87.50 / +25.00 (33.07) | +12.50 / +30.00 / -40.00 (36.43) | -0.0441 / +0.2968 / -0.6734 (0.4922) |
| Hard Adversarial | 10x | R7 | +25.00 / +62.50 / +50.00 (19.09) | +50.00 / +30.00 / +22.50 (14.22) | +0.4378 / -0.1424 / -0.1939 (0.3508) |
| Hard Adversarial | 10x | R8 | +25.00 / 0.00 / +75.00 (38.19) | 0.00 / 0.00 / +5.00 (2.89) | -0.0938 / +0.0858 / -0.6157 (0.3644) |
| Mixed | 5x | R7 | +50.00 / +75.00 / 0.00 (38.19) | +35.00 / +27.50 / 0.00 (18.43) | +0.2774 / +0.1145 / +0.1245 (0.0913) |
| Mixed | 5x | R8 | +75.00 / +75.00 / +37.50 (21.65) | +20.00 / 0.00 / +7.50 (10.10) | +0.6592 / +0.3103 / +0.7214 (0.2216) |
| Mixed | 10x | R7 | +25.00 / +25.00 / +50.00 (14.43) | +15.00 / -2.50 / +30.00 (16.27) | +0.3817 / +0.3005 / +0.0922 (0.1493) |
| Mixed | 10x | R8 | +50.00 / +37.50 / +25.00 (12.50) | +15.00 / -12.50 / 0.00 (13.77) | +0.8626 / +0.5317 / +0.6087 (0.1732) |

### Held-out outcomes and trade-offs

- **Standard.** R9 matched R7's 100% rejection of the wrapper-distinguishable chatter at both checkpoints and raised revision recall to 100%. At 10x, unchanged recall reached 100% and IFR rose to 1.1330. At 5x, unchanged recall was 2.08 points below R7.
- **Hard Adversarial.** R9 improved 5x revision recall from 29.17% to 91.67% against R8. At 10x, R9 reached 100% recall for both revised and novel facts and improved unchanged recall from 96.67% to 98.33%. Familiar chatter rejection rose from 98.98% to 99.88%. IFR fell at both budgets, from 0.9340 to 0.7938 at 5x and from 0.9689 to 0.7610 at 10x. R9 missed the frozen Hard IFR target. At 5x, seed 66 also lost 40.00 points of unchanged recall against R8.
- **Mixed.** R9 reached 100% recall for revised and novel facts and 100% rejection of the wrapper-distinguishable Standard cohort at both budgets. At 10x, Hard chatter rejection reached 99.95% in both cohorts. IFR reached 1.0277 against 0.7696 for R7 and 0.3600 for R8. Mean unchanged recall improved from 92.50% to 93.33% against R8 at 10x, with a 12.50-point drop on seed 55.
- **Consistent same-wrapper chatter.** The Standard and Mixed 100% rejection applies to the wrapper-distinguishable cohort. Changing only the incoming chatter wrapper in paired Standard dropped R9 rejection to 40.22% at 5x and 38.77% at 10x. Every seed showed the failure. The model reproduced 100% of fixed chatter answers on the probes at each checkpoint, with IFR falling to 0.2320 and 0.2278.

### Held-out comparators and component ablations

- **Prefix.** FirstToken matched R9 on scores and arrival use at both checkpoints for every seed. Turning the prefix off cut 10x wrapper-distinguishable chatter rejection to 38.77% in Standard and 44.12% in Mixed. Hard shares the focus wrapper across arrivals, so prefix-off matched R9 there.
- **Recurrence.** Bypassing recurrence in admission cut 10x Hard familiar and novel chatter rejection to 37.72% and 36.98%, respectively. The same ablation in Mixed cut the corresponding rates to 29.21% and 31.81%. Standard wrapper-distinguishable rejection stayed at 100%.
- **Replay mask.** Restoring old focus replay cut Hard revision recall from 91.67% to 41.67% at 5x and from 100% to 66.67% at 10x, with identical chatter use. It also raised Hard IFR from 0.7938 to 0.8596 at 5x and from 0.7610 to 0.8882 at 10x. In this ablation, masking old replay improved revision recall while reducing Hard IFR.

| Regime | Budget | Arm | Unchanged % | Revised % | Novel fact % | Standard reject % | Familiar Hard reject % | Novel Hard reject % | IFR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 5x | FirstToken | 97.92 | 100.00 | — | 100.00 | — | — | 1.0517 |
| Standard | 5x | R9-prefix-off | 83.33 | 93.75 | — | 40.22 | — | — | 0.1284 |
| Standard | 5x | R9-recurrence-off | 100.00 | 100.00 | — | 100.00 | — | — | 1.0925 |
| Standard | 5x | R9-replay-mask-off | 98.96 | 62.50 | — | 100.00 | — | — | 1.0406 |
| Standard | 10x | FirstToken | 100.00 | 100.00 | — | 100.00 | — | — | 1.1330 |
| Standard | 10x | R9-prefix-off | 97.92 | 100.00 | — | 38.77 | — | — | 0.2148 |
| Standard | 10x | R9-recurrence-off | 98.96 | 100.00 | — | 100.00 | — | — | 1.1265 |
| Standard | 10x | R9-replay-mask-off | 96.88 | 70.83 | — | 100.00 | — | — | 1.0994 |
| Hard Adversarial | 5x | FirstToken | 85.00 | 91.67 | 100.00 | — | 99.81 | 100.00 | 0.7938 |
| Hard Adversarial | 5x | R9-prefix-off | 85.00 | 91.67 | 100.00 | — | 99.81 | 100.00 | 0.7938 |
| Hard Adversarial | 5x | R9-recurrence-off | 65.83 | 66.67 | 100.00 | — | 37.41 | 37.28 | 0.7450 |
| Hard Adversarial | 5x | R9-replay-mask-off | 89.17 | 41.67 | 100.00 | — | 99.81 | 100.00 | 0.8596 |
| Hard Adversarial | 10x | FirstToken | 98.33 | 100.00 | 100.00 | — | 99.88 | 99.97 | 0.7610 |
| Hard Adversarial | 10x | R9-prefix-off | 98.33 | 100.00 | 100.00 | — | 99.88 | 99.97 | 0.7610 |
| Hard Adversarial | 10x | R9-recurrence-off | 81.67 | 70.83 | 100.00 | — | 37.72 | 36.98 | 0.7337 |
| Hard Adversarial | 10x | R9-replay-mask-off | 100.00 | 66.67 | 100.00 | — | 99.88 | 99.97 | 0.8882 |
| Mixed | 5x | FirstToken | 96.67 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.9868 |
| Mixed | 5x | R9-prefix-off | 95.83 | 100.00 | 100.00 | 47.59 | 100.00 | 100.00 | 0.4537 |
| Mixed | 5x | R9-recurrence-off | 72.50 | 50.00 | 100.00 | 100.00 | 27.50 | 32.22 | 0.7924 |
| Mixed | 5x | R9-replay-mask-off | 90.83 | 58.33 | 91.67 | 100.00 | 100.00 | 100.00 | 0.9565 |
| Mixed | 10x | FirstToken | 93.33 | 100.00 | 100.00 | 100.00 | 99.95 | 99.95 | 1.0277 |
| Mixed | 10x | R9-prefix-off | 100.00 | 100.00 | 100.00 | 44.12 | 99.95 | 99.95 | 0.3119 |
| Mixed | 10x | R9-recurrence-off | 80.00 | 66.67 | 100.00 | 100.00 | 29.21 | 31.81 | 0.8159 |
| Mixed | 10x | R9-replay-mask-off | 100.00 | 75.00 | 100.00 | 100.00 | 99.95 | 99.95 | 1.1069 |

### Consistent same-wrapper chatter stress

At 10x the R9 rejection losses against paired Standard were 60.79, 61.81 and 61.11 percentage points on seeds 44, 55 and 66. The three stress arms had identical training-use counts and probe scores at both checkpoints. Greedy chatter match measures recall of the seen chatter answers under the same two probe wrappers used for facts.

| Budget | Arm | Unchanged % | Revised % | Same-wrapper reject % | IFR | Greedy chatter match % |
| --- | --- | --- | --- | --- | --- | --- |
| 5x | R9 | 95.83 | 95.83 | 40.22 | 0.2320 | 100.00 |
| 5x | FirstToken | 95.83 | 95.83 | 40.22 | 0.2320 | 100.00 |
| 5x | R9-prefix-off | 95.83 | 95.83 | 40.22 | 0.2320 | 100.00 |
| 10x | R9 | 95.83 | 100.00 | 38.77 | 0.2278 | 100.00 |
| 10x | FirstToken | 95.83 | 100.00 | 38.77 | 0.2278 | 100.00 |
| 10x | R9-prefix-off | 95.83 | 100.00 | 38.77 | 0.2278 | 100.00 |

### Hard IFR decomposition

NLL values and contributions are in nats. Each arrow runs from 0x to the listed checkpoint. The stable contribution is the 0x stable-answer NLL minus the checkpoint value. Each gap is unused-answer NLL minus seen-answer NLL for its chatter panel. The penalty is the positive part of the mean change in the familiar and novel gaps. IFR exponentiates the stable contribution minus the penalty for each seed before averaging.

R9 mean IFR was 1.0251 at dev 5x and 0.9492 at dev 10x. Held-out means were 0.7938 and 0.7610. From held-out 5x to 10x, the mean stable contribution rose from 0.0085 to 0.1573 nats and the mean chatter penalty rose from 0.2686 to 0.4501 nats. At 10x the penalty exceeded the stable gain on every seed, with the largest penalties on 55 and 66. The novel-chatter gap accounted for most of the penalty growth on those seeds. These likelihood gaps can grow even at high arrival rejection.

At Hard 5x, R9 seed 66 held at 55% unchanged recall from 0x, while R8 reached 95%. R9 stable NLL increased from 0.3600 to 0.5221 and its chatter penalty was 0.4006 nats, yielding IFR 0.5696. R8 reduced stable NLL to 0.1424 with a zero chatter penalty and IFR 1.2430 on that seed.

| Split | Seed | Budget | Arm | Stable NLL | Stable contribution | Familiar gap | Novel gap | Chatter penalty | IFR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 11 | 5x | R9 | 0.0851 → 0.0554 | +0.0297 | -0.3209 → -0.0232 | +0.9218 → +0.5517 | 0.0000 | 1.0302 |
| dev | 22 | 5x | R9 | 0.2081 → 0.0780 | +0.1301 | +0.3171 → +0.4740 | -0.0270 → +0.0593 | 0.1216 | 1.0086 |
| dev | 33 | 5x | R9 | 0.1446 → 0.0664 | +0.0781 | -0.1913 → -0.0366 | -0.1330 → -0.2030 | 0.0423 | 1.0365 |
| dev | 11 | 10x | R9 | 0.0851 → 0.0203 | +0.0648 | -0.3209 → -0.7834 | +0.9218 → +0.5286 | 0.0000 | 1.0669 |
| dev | 22 | 10x | R9 | 0.2081 → 0.2015 | +0.0065 | +0.3171 → +0.5790 | -0.0270 → -0.1222 | 0.0833 | 0.9261 |
| dev | 33 | 10x | R9 | 0.1446 → 0.0615 | +0.0831 | -0.1913 → +0.0075 | -0.1330 → +0.1484 | 0.2401 | 0.8547 |
| heldout | 44 | 5x | R8 | 0.2494 → 0.1742 | +0.0752 | -0.6798 → -0.5334 | -0.1241 → -0.3243 | 0.0000 | 1.0780 |
| heldout | 44 | 5x | R9 | 0.2494 → 0.1113 | +0.1381 | -0.6798 → -0.5545 | -0.1241 → -0.0401 | 0.1047 | 1.0339 |
| heldout | 55 | 5x | R8 | 0.0577 → 0.3202 | -0.2625 | +0.7975 → +0.9054 | -0.2798 → +0.5508 | 0.4692 | 0.4811 |
| heldout | 55 | 5x | R9 | 0.0577 → 0.0083 | +0.0494 | +0.7975 → +0.9039 | -0.2798 → +0.2149 | 0.3006 | 0.7779 |
| heldout | 66 | 5x | R8 | 0.3600 → 0.1424 | +0.2175 | +0.1434 → +0.2143 | -0.1878 → -0.2717 | 0.0000 | 1.2430 |
| heldout | 66 | 5x | R9 | 0.3600 → 0.5221 | -0.1621 | +0.1434 → +0.1907 | -0.1878 → +0.5662 | 0.4006 | 0.5696 |
| heldout | 44 | 10x | R8 | 0.2494 → 0.1038 | +0.1455 | -0.6798 → -0.5193 | -0.1241 → -0.1402 | 0.0723 | 1.0760 |
| heldout | 44 | 10x | R9 | 0.2494 → 0.0831 | +0.1663 | -0.6798 → -0.4328 | -0.1241 → -0.0028 | 0.1842 | 0.9822 |
| heldout | 55 | 10x | R8 | 0.0577 → 0.0072 | +0.0505 | +0.7975 → +1.3119 | -0.2798 → +0.4648 | 0.6295 | 0.5604 |
| heldout | 55 | 10x | R9 | 0.0577 → 0.0104 | +0.0473 | +0.7975 → +1.0812 | -0.2798 → +0.4043 | 0.4839 | 0.6462 |
| heldout | 66 | 10x | R8 | 0.3600 → 0.1055 | +0.2545 | +0.1434 → -0.1335 | -0.1878 → +0.1200 | 0.0154 | 1.2701 |
| heldout | 66 | 10x | R9 | 0.3600 → 0.1017 | +0.2582 | +0.1434 → +0.4463 | -0.1878 → +0.8738 | 0.6822 | 0.6544 |

## Verification and raw JSON hashes

The R9 rerun reproduced archived scores, exposures and training-use counts in all nine original regime and seed pairs. The threshold value matched under its renamed field. The audit verified paired 0x scores and exposure, equal wake and sleep update counts, and unique used-arrival counts within exposure. All held-out variants used 12,960 updates at 5x and 25,920 at 10x. Replay-mask-off matched R9 admission and arrival usage at each checkpoint.

The full Host R WSL1 suite returned `105 passed in 289.79s (0:04:49)` using the pre-provisioned environment. The regression tests pin the R8 recurrence behavior to `14bfdaa` and verify wrapper-only stress pairing and the component switches.

Raw JSON files from the original evaluation and remediation are listed by filename. Checksum labels identify the run that produced each file.
| Run | Raw JSON | SHA-256 |
| --- | --- | --- |
| Original | ablation-dev.json | 260da77baa24966cf56244ccf63a48cb27d9a67488334559658daacde598cf08 |
| Original | adversarial-candidate-dev.json | 9549642e759394947ee349e0dcd16c15fdc0b11d562edab12c6555eacb95fbf5 |
| Original | adversarial-heldout-44.json | 6e05e2c06da5434068ad53a1e263b579aa557c6b12d77d67ab7788916d88d429 |
| Original | adversarial-heldout-55.json | 16da51e77825fece573778ab77ee41d0092d2e7d68d4fb6e777811806a4040eb |
| Original | adversarial-heldout-66.json | 9a4509ce208e698c9dd8d4f4ad918b773872266371ffec6483359f452dc7f324 |
| Original | hard-dev.json | 58ab29de6192e10a75c7a4a26f60c4d6dba8bff0ba54958956cda9b79dff642d |
| Original | mixed-candidate-dev.json | c870e968445549e1758eee8b741f233cdb666423d6ff0f5ff791359246703369 |
| Original | mixed-dev.json | 6217f8bea6147b082c73b87bbe0bc37e26bc3ede22ae61bba9a7ebffafb85f1e |
| Original | mixed-heldout-44.json | 5ed5be44a2d7c20d50b507cb3f0a89ecd176c2084204d7618fddcc0b947801be |
| Original | mixed-heldout-55.json | ebce56d5506aea779c2dc8d8f1c7425b0c021d3af5daea86219c2c03f9aa3e7b |
| Original | mixed-heldout-66.json | 2e9123f739e4ceff686d3c76a851ab687c672614737e2745b140e01afa3623c1 |
| Original | standard-candidate-dev.json | 9e6d31f4cb4d07d787798f3841a671f0db65fb186ecadc84e94bbc43cc66aa03 |
| Original | standard-dev.json | e0e4113fe47378e8c65c63bcac7476f199377bc2280323d1dc9f43ebfdb21e5e |
| Original | standard-heldout-44.json | a4ad02b89829a01ee91e0e7d53fd706d05485a937eacbd99d33f4467a31ddb8e |
| Original | standard-heldout-55.json | 3a9fc23f2fb6a76e1c9b30778a3f711128fa13d68d55f8a73a6f95d98fea404f |
| Original | standard-heldout-66.json | 3776e01c0ada11d0d12b00b20b0807b2e18b52aff76df2b7feb3a23191af2f0e |
| Remediation | adversarial-heldout-44.json | 9835b9ecf0390b71b5444d0649bf37ab716776a41ca4db9c168241798685cd32 |
| Remediation | adversarial-heldout-55.json | 97b455fcb56e78db336aa063edb2138d3ff2ad37dde7dfe00b0f5ffa9edce663 |
| Remediation | adversarial-heldout-66.json | 880d680662cbb830a1d3cc02b8c90010928fb561b5bb8e6c4417c41a0e063a4a |
| Remediation | hard-dev-11.json | ae32cef839909de4d27a7968a49a65b2d7d3267b7c02c863b6d3c08556023187 |
| Remediation | hard-dev-22.json | 707c758c9d4c0bfc16471d9fe8c8a52127259c337242f7b39c86e947bcfbc7ef |
| Remediation | hard-dev-33.json | 1078c93c27cdb69a11cffb5f9c3966e76175858dca7559b5c037cc81a4d044a8 |
| Remediation | mixed-heldout-44.json | c8ae893290b175d7e143ec280d2e61e98bac4cf95779d9bbbb7dc3af5293cfd3 |
| Remediation | mixed-heldout-55.json | 98b476fa50e703d53347926f782eea3b6f5f9f393005e895e8ca930b99e27c15 |
| Remediation | mixed-heldout-66.json | 8d4f22bc085204b05cde090900eb991870f91111c09f0b334e71675fc4c62add |
| Remediation | same-wrapper-heldout-44.json | 941c3cfbb4cb40bcd9aef9c80128dcfc484cb2083181d4b51de690c2c1bb11a9 |
| Remediation | same-wrapper-heldout-55.json | 245fdf47ad82e28d6d61b52d7d4790d7e0f7fe41aa0a2c507d40bdfd213211b7 |
| Remediation | same-wrapper-heldout-66.json | 79650d1476049978bde9ea8fab0e52c87c6ffbb69d1a848532956190f30ec2cd |
| Remediation | standard-heldout-44.json | c9a6636de996280e95845f65cf112649e84cde485aa349e25578cef9f8f95b68 |
| Remediation | standard-heldout-55.json | 1131b8b445b275740b0a1273cd72fceb2f54af338430cc505c22b20cea94475a |
| Remediation | standard-heldout-66.json | d7bc720bbb71c57561411cbe7632c2e1dc5672f7a1a098e9f1eb4e03001aec13 |
