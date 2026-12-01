# R9 evaluation on synthetic wrapper and recurrence fixtures

## Frozen evaluation protocol

Use the same initialization, 6 warmup epochs, 12 focus epochs, and paired seed streams for R7, R8 and R9. The R7 and R8 implementations are from the baseline at `14bfdaa`. Each arm starts from the same focus checkpoint and spends one optimizer step per stream target token. Report the 5x and 10x checkpoints after 1,440 and 2,880 arrivals per arm, respectively. At each checkpoint, compute the mean over the three paired seeds.

- **Standard** uses the existing wrapped stream. Each 32-arrival round contains eight revisions and 24 arrivals of fixed-answer chatter.
- **Hard Adversarial** uses the existing matched-syntax stream. Each 24-arrival round contains three revisions, three novel facts, and 18 competing chatter arrivals split between familiar and novel prompts. Chatter can share a prompt with a revision.
- **Mixed** combines six fixed-answer Standard chatter arrivals with six familiar and six novel Hard chatter arrivals per 24-arrival round. Two revisions and two novel facts appear every round. The other two in each cohort alternate, so a sparse fact at 10x has the same 60 exposures as a dense fact at 5x. All four revisions still face competing chatter. The combined novel-chatter probe panel includes the fixed-answer Standard prompts with unseen alternative answers as controls. The training audit reports the two kinds of novel-prompt chatter separately.

Explore and select the gate only on seeds `11 22 33`. Commit the implementation and protocol before running seeds `44 55 66`. Run each held-out cell once with its frozen implementation. The original criteria are Standard wrapper-distinguishable chatter rejection at R7's level, better Hard 5x revision recall with Hard 10x retention and filtering near R8's levels, and improved revision recall, novel-fact recall and chatter rejection against the baselines on Mixed. Report regressions across checkpoints, including unchanged-fact retention.

Run each regime from a source checkout with the pre-provisioned WSL1 runtime. Supply `--adversarial` for Hard or `--mixed` for Mixed. Use `44 55 66` in place of the dev seeds only after committing the freeze. Each seed initializes its own model, stream and schedule, so seed runs can be sharded and paired by seed when reporting.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/run_distraction_benchmark.py \
  --seeds 11 22 33 --arms R7 R8 R9 --budgets 0 5 10 --focus-epochs 12 --warmup-epochs 6
```

### Remediation protocol

The Hard 5x dev sensitivity sweep changes one setting at a time around the original four-pair, 192-arrival R9 configuration. Use `--adversarial --arms R9 R9-min3 R9-min5 R9-window96 R9-window288 --budgets 0 5`. Keep pair share at 30% and the learned prefix and replay mask enabled. Use the sweep to measure sensitivity around the original selection.

On Standard, Hard Adversarial and Mixed, run `--arms R9 FirstToken R9-prefix-off R9-recurrence-off R9-replay-mask-off --budgets 0 5 10` once per held-out seed. Pair these runs with the archived R7 and R8 results from the original evaluation. All variants use the same draw policy and optimizer budget as R9.

| Arm | Change from R9 |
| --- | --- |
| FirstToken | Replace the learned prefix score with equality to an observed focus first token. Keep pair recurrence and the replay mask so the comparison isolates the admission rule. |
| R9-prefix-off | Admit any pair that passes recurrence regardless of the prompt prefix. |
| R9-recurrence-off | Use the learned prefix alone for admission. Still count pairs for replay-mask expiry so the ablation isolates recurrence in admission. |
| R9-replay-mask-off | Restore the original focus replay draws in both phases. |

The **consistent same-wrapper chatter** stress cell uses Standard with `--matched-syntax --arms R9 FirstToken R9-prefix-off --budgets 0 5 10`. In the stream observed by these arms, only the wrapper on the fixed per-entity chatter records changes to the focus wrapper. Chatter answers, revisions, arrival order, focus and warmup, and probe panels are paired with Standard by seed.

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

## Paired results

Unchanged, revised and novel-fact scores are greedy exact-match recall on two probe wrappers. Chatter rejection is the share of stream arrivals that received neither a wake update nor sleep replay, counted once per arrival. IFR is the exponentiated change in unchanged-fact NLL retention after subtracting any positive increase in chatter memorization relative to 0x. A value of 1.0 is the 0x reference. The Standard stream has no novel important facts or Hard chatter. The Hard stream has no Standard chatter.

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

The paired deltas below are ordered by seed. R9 matched the best Standard 10x unchanged recall and chatter rejection. Its Standard 10x IFR was 0.0143 below R7. On Mixed 10x, mean unchanged recall improved by 0.83 points over R8, while seed 33 lost 30.00 points.

| Regime | Budget | Paired revision delta (R9 − R8, points) | Paired unchanged delta (R9 − R8, points) |
| --- | ---: | --- | --- |
| Standard | 5x | +62.50 / +37.50 / +50.00 | +0.00 / +21.88 / +25.00 |
| Standard | 10x | +50.00 / +50.00 / +43.75 | +0.00 / +15.62 / +6.25 |
| Hard Adversarial | 5x | +0.00 / +25.00 / +25.00 | +0.00 / +5.00 / +0.00 |
| Hard Adversarial | 10x | +0.00 / +25.00 / +50.00 | +40.00 / +10.00 / +15.00 |
| Mixed | 5x | +50.00 / +25.00 / +50.00 | -2.50 / +10.00 / -5.00 |
| Mixed | 10x | +50.00 / +25.00 / +12.50 | +27.50 / +5.00 / -30.00 |

### Held-out seeds 44, 55 and 66

The evaluation used freeze commit `83958aeb9bd830e71f4113a9dac4415f12233d73`. Both splits used 12,960 optimizer updates per arm at 5x and 25,920 at 10x. The audit verified identical arrival counts and 0x scores across paired arms, equal wake and sleep update counts, and unique usage counts bounded by exposure.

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

The paired deltas below are ordered by seed.

| Regime | Budget | Paired revision delta (R9 − R8, points) | Paired unchanged delta (R9 − R8, points) |
| --- | ---: | --- | --- |
| Standard | 5x | +50.00 / +62.50 / +62.50 | +37.50 / -6.25 / +21.88 |
| Standard | 10x | +50.00 / +50.00 / +75.00 | +12.50 / +6.25 / +12.50 |
| Hard Adversarial | 5x | +75.00 / +87.50 / +25.00 | +12.50 / +30.00 / -40.00 |
| Hard Adversarial | 10x | +25.00 / +0.00 / +75.00 | +0.00 / +0.00 / +5.00 |
| Mixed | 5x | +75.00 / +75.00 / +37.50 | +20.00 / +0.00 / +7.50 |
| Mixed | 10x | +50.00 / +37.50 / +25.00 | +15.00 / -12.50 / +0.00 |

### Held-out outcomes and trade-offs

- **Standard.** R9 matched R7's 100% chatter rejection at both checkpoints and raised revision recall to 100%. At 10x, unchanged recall reached 100% and IFR rose to 1.1330. At 5x, unchanged recall was 2.08 points below R7.
- **Hard Adversarial.** R9 improved 5x revision recall from 29.17% to 91.67% against R8. At 10x, R9 reached 100% recall for both revised and novel facts and improved unchanged recall from 96.67% to 98.33%. Familiar chatter rejection rose from 98.98% to 99.88%. IFR fell at both budgets, from 0.9340 to 0.7938 at 5x and from 0.9689 to 0.7610 at 10x. R9 missed the frozen Hard IFR target. At 5x, seed 66 also lost 40.00 points of unchanged recall against R8.
- **Mixed.** R9 reached 100% recall for revised and novel facts and 100% Standard chatter rejection at both budgets. At 10x, Hard chatter rejection reached 99.95% in both cohorts. IFR reached 1.0277 against 0.7696 for R7 and 0.3600 for R8. Mean unchanged recall improved from 92.50% to 93.33% against R8 at 10x, with a 12.50-point drop on seed 55.

The full WSL1 pytest suite passed all 103 tests using the prescribed pre-provisioned environment. The baseline suite passed 98 tests. The new tests cover causal admission, the replay mask and its expiry, Mixed exposure and option validation, and optimizer accounting through the end-to-end Mixed benchmark.
