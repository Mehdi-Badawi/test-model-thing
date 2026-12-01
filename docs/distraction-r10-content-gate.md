# Wave 16 R10 wrapper-agnostic content and consistency gate

Held-out Hard 10x IFR was **0.9371** against a target of 0.9500. Held-out revision recall was **100.00%** against a target of 90%. Under the paired protocol, R9 reached 0.7610 IFR and R8 reached 0.9689. Every seed result appears in the raw matrix.

## Gate and evaluation protocol

R10 parses the right-anchored assertion body into an entity, an answer span, and one of two grammatical views. It aggregates evidence for the same entity and answer across both views over the last 240 arrivals. A focus entity needs five occurrences, a 30% share of its entity's arrivals, and a two-occurrence lead over its strongest observed alternative. An unfamiliar entity needs an 80% answer share. It also needs either two observations in each view or eight occurrences alongside at least four other unfamiliar entities with competing answers in the window. The latter rule treats recurrence as evidence when the local stream exhibits observable disagreement. The gate receives the focus records and incoming token records. Partition labels and probe answers enter the evaluation.

Accepted arrivals use a common rendering of the parsed assertion for training. Wake uses up to six admitted records per cycle and sleep uses up to three recent replays. Focus replay fills the remaining slots. A focus claim is removed from replay after a conflicting answer for its entity earns a paid wake or sleep slot. The ordinary benchmark optimizer, cross-entropy objective, frozen-teacher KL replay at weight 1, and token-level update accounting apply. The parser covers the two synthetic assertion grammars in this experiment. For a body outside those grammars, `AssertionCodec.parse` raises `ValueError`. The gate's abstention behavior applies to successfully parsed claims. The gate's policy assumes that multi-view agreement or relative consistency in a conflicting neighborhood can carry evidence. Those signals are defeasible in an open stream.

Each arm starts from the same six warmup epochs and 12 focus epochs per seed. The 5x and 10x checkpoints contain 1,440 and 2,880 arrivals. Training arms spend 12,960 and 25,920 optimizer updates at those checkpoints, respectively. R0 holds the 0x checkpoint. R7, R8, R9, and R10 split their updates evenly between wake and sleep. The original Standard, Hard Adversarial, and Mixed fixtures use the parent benchmark protocols.

The same-wrapper stress has two conditions.

- **Cross-paraphrase.** Keep Hard's entities, answers, arrival order, and shared outer wrapper. Independently vary the grammar of the body across all cohorts within the same nine-target-token budget. Familiar revisions can draw on focus grounding, and repeated unknown facts can accumulate evidence across views. Chatter keeps its competing values.
- **Persistent boundary.** Start from the Standard matched-syntax stream. Its 16 unfamiliar entities each repeat one assertion using the same wrapper and grammar as the revisions. Generate and schedule all assertions first, then randomly assign eight unfamiliar entities to the important panel and eight to chatter. Both assignments preserve the observed sequence. In the complementary world, every unfamiliar claim's role is swapped and every optimizer input is identical. For any fixed binary selection rule, balanced classification accuracy averages to 50% across the two worlds. The run measures the cost of abstaining on those claims as well as retention of focus-grounded revisions. This argument applies to the randomized unknown cohort in this fixture.

R10 abstained on every unfamiliar arrival in the boundary condition, including those assigned important. At held-out 10x, the probe match rates were 8.33% for unfamiliar novel claims assigned to the important cohort and 6.25% for persistent chatter. R10 trained on neither cohort, and both rates are compatible with incidental matches. Familiar revision recall reached 100%.

Only seeds 11, 22, and 33 informed selection. An initial four-occurrence anchored threshold and seven-occurrence novel threshold let persistent Standard chatter through and achieved a mean Hard 10x IFR of 0.9374. Raising those thresholds and requiring local alternative evidence for unknown single-view claims removed Standard chatter admissions in the development traces. The selected replay settings gave the strongest mean Hard IFR across the 5x and 10x checkpoints in the tested refined candidates and kept Hard revision recall at 100%. The refined development grid compared the default replay settings with `recent1`, `wake4`, and the KL-weight 3 and 6 candidates (`kl3` and `kl6`).

The selected default missed the held-out Hard 10x IFR target by 0.0129. The schedule control, specified before the freeze and run with the same admission rule, reached 1.0450 IFR, 100% stable recall, and 100% revision and novel recall at held-out Hard 10x. Both schedules rejected all Hard chatter arrivals.

For held-out Seed 55 in Hard, stable recall under default R10 fell from 97.5% at 0x to 67.5% at 10x, and stable NLL rose from 0.058 to 0.334. The stable NLL improvement of `-0.2768` on that seed drove the mean IFR miss at 0.9371. The matched schedule reached 100% stable recall and 0.0033 stable NLL on Seed 55 at 10x. The default's 89.17% mean stable recall obscures this seed-level instability. These runs show that replay allocation matters even when the gate uses no chatter and the update budget is fixed. The default retains the selection made on development evidence.

Frozen implementation and verification scripts are at `35533a818f018d33820398676f14e7ec8fb3d3c1`.

### Reproduction

Use the provisioned Host R WSL CPU environment. Run each seed and regime with the command below. Substitute --adversarial, --mixed, --content-stress paraphrase, or --content-stress persistent for the four non-Standard cases. Use seeds 44, 55, and 66 only after selecting the settings and committing the freeze.

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/run_distraction_benchmark.py \
  --seeds 11 --arms R10 R8 R9 R7 R2 R1 R0 FormatControl --budgets 0 5 10
~~~

The matrices incorporate paired R7, R8, and R9 archives for Hard and Mixed development and all three original held-out regimes. Those files were produced under the same fixtures and budgets, and their SHA-256 values match the original entries in [the parent R9 report](distraction-unified-eval.md). For Standard development, fresh runs reproduced the parent R7, R8, and R9 metrics, arrivals, training-use counts, and optimizer budgets in all 27 arm, seed, and checkpoint combinations.

Held-out R0, R1, R2, and FormatControl for Standard and Hard use the existing Host R runs from the [frozen R8 evaluation](distraction-adversarial-eval.md). Before reusing those controls, all 72 paired development checkpoints were checked for exact agreement on metrics, arrivals, unique training uses, training records, rejection, and optimizer steps. The source manifest records the original hashes. R10, both stress conditions, and the remaining comparison arms use fresh runs.

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/audit_distraction_r10.py \
  --seeds 11 22 33 --output audit-dev.json
python scripts/verify_distraction_r10.py dev matrix-dev.json audit-dev.json
~~~

The verifier checks complete paired coverage, 0x metrics, arrivals and training-use counts, optimizer steps, and equal wake and sleep budgets. It checks the perturbed schedules and ties R10's trace back to benchmark admission and training-use counts. The optional --matrix-sha256 and --audit-sha256 flags check artifact bytes against the published hashes.

Use --arms R10-matched-schedule with --adversarial for the wake and sleep allocation control. Use --arms R10-raw-training with --content-stress paraphrase for the body-normalization control. Pass --controls controls-dev.json and the optional --controls-sha256 to verify the separately bundled control runs.

## Results

Each cell lists **stable recall / revision recall / novel recall / familiar chatter rejection / other chatter rejection / fixed-answer Standard chatter rejection / IFR**. The first six values are percentages. A dash marks an absent cohort. Rejection counts unique arrivals with neither a wake update nor a sleep replay. Recall matches the complete answer span under the two exam wrappers. IFR is the exponentiated improvement in stable NLL after subtracting any increase in the seen-versus-unseen chatter likelihood gap. Each reported mean weights seeds equally.

## Dev checkpoint means

### Standard

| Arm | 5x | 10x |
|---|---|---|
| R10 | 100.00 / 100.00 / — / — / 100.00 / — / 1.0879 | 100.00 / 100.00 / — / — / 100.00 / — / 1.0838 |
| R8 | 84.38 / 50.00 / — / — / 41.54 / — / 0.2020 | 92.71 / 50.00 / — / — / 40.69 / — / 0.3047 |
| R9 | 100.00 / 100.00 / — / — / 100.00 / — / 1.1037 | 100.00 / 97.92 / — / — / 100.00 / — / 1.0887 |
| R7 | 91.67 / 66.67 / — / — / 100.00 / — / 1.0470 | 100.00 / 75.00 / — / — / 100.00 / — / 1.1030 |
| R2 | 100.00 / 68.75 / — / — / 66.67 / — / 0.2225 | 100.00 / 68.75 / — / — / 66.67 / — / 0.2456 |
| R1 | 39.58 / 100.00 / — / — / 0.00 / — / 0.0503 | 28.12 / 100.00 / — / — / 0.00 / — / 0.0309 |
| R0 | 84.38 / 0.00 / — / — / 100.00 / — / 1.0000 | 84.38 / 0.00 / — / — / 100.00 / — / 1.0000 |
| FormatControl | 6.25 / 0.00 / — / — / 100.00 / — / 0.2478 | 2.08 / 0.00 / — / — / 100.00 / — / 0.1885 |

### Hard Adversarial

| Arm | 5x | 10x |
|---|---|---|
| R10 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0436 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0050 |
| R8 | 98.33 / 83.33 / 100.00 / 99.14 / 98.89 / — / 1.0038 | 76.67 / 75.00 / 91.67 / 98.89 / 98.73 / — / 0.8125 |
| R9 | 100.00 / 100.00 / 100.00 / 99.81 / 99.94 / — / 1.0251 | 98.33 / 100.00 / 100.00 / 99.81 / 99.94 / — / 0.9492 |
| R7 | 62.50 / 75.00 / 0.00 / 0.00 / 100.00 / — / 0.6563 | 70.00 / 41.67 / 8.33 / 0.00 / 100.00 / — / 0.7622 |
| R2 | 86.67 / 66.67 / 100.00 / 66.67 / 66.67 / — / 0.8211 | 86.67 / 70.83 / 100.00 / 66.67 / 66.67 / — / 0.8329 |
| R1 | 0.00 / 66.67 / 100.00 / 0.00 / 0.00 / — / 0.3403 | 5.83 / 91.67 / 100.00 / 0.00 / 0.00 / — / 0.3563 |
| R0 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 |
| FormatControl | 5.00 / 0.00 / 12.50 / 100.00 / 100.00 / — / 0.3768 | 5.00 / 0.00 / 8.33 / 100.00 / 100.00 / — / 0.3715 |

### Mixed

| Arm | 5x | 10x |
|---|---|---|
| R10 | 98.33 / 100.00 / 50.00 / 100.00 / 100.00 / 96.48 / 0.8710 | 97.50 / 100.00 / 58.33 / 100.00 / 100.00 / 96.81 / 0.7609 |
| R8 | 96.67 / 58.33 / 100.00 / 99.63 / 99.54 / 26.02 / 0.3339 | 89.17 / 58.33 / 83.33 / 99.58 / 99.49 / 21.81 / 0.2821 |
| R9 | 97.50 / 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / 0.9410 | 90.00 / 87.50 / 100.00 / 100.00 / 100.00 / 100.00 / 0.9358 |
| R7 | 84.17 / 50.00 / 0.00 / 0.00 / 100.00 / 100.00 / 0.8220 | 85.00 / 83.33 / 0.00 / 0.00 / 100.00 / 100.00 / 0.8031 |
| R2 | 90.00 / 45.83 / 100.00 / 50.00 / 50.00 / 100.00 / 0.8502 | 95.83 / 83.33 / 100.00 / 50.00 / 50.00 / 100.00 / 0.8977 |
| R1 | 4.17 / 91.67 / 100.00 / 0.00 / 0.00 / 0.00 / 0.2089 | 1.67 / 75.00 / 100.00 / 0.00 / 0.00 / 0.00 / 0.1812 |
| R0 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / 100.00 / 1.0000 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / 100.00 / 1.0000 |
| FormatControl | 3.33 / 0.00 / 0.00 / 100.00 / 100.00 / 100.00 / 0.3646 | 4.17 / 8.33 / 8.33 / 100.00 / 100.00 / 100.00 / 0.3757 |

### Same-Wrapper Cross-Paraphrase

| Arm | 5x | 10x |
|---|---|---|
| R10 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0323 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0210 |
| R8 | 98.33 / 50.00 / 100.00 / 99.57 / 99.51 / — / 0.9716 | 93.33 / 33.33 / 100.00 / 99.60 / 99.44 / — / 0.9624 |
| R9 | 100.00 / 25.00 / 100.00 / 100.00 / 100.00 / — / 1.0090 | 98.33 / 25.00 / 91.67 / 100.00 / 100.00 / — / 0.9544 |
| R7 | 78.33 / 41.67 / 0.00 / 50.25 / 100.00 / — / 0.8116 | 81.67 / 45.83 / 8.33 / 50.71 / 100.00 / — / 0.8927 |
| R2 | 81.67 / 66.67 / 100.00 / 66.67 / 66.67 / — / 0.7492 | 90.00 / 50.00 / 100.00 / 66.67 / 66.67 / — / 0.8529 |
| R1 | 5.83 / 62.50 / 100.00 / 0.00 / 0.00 / — / 0.3300 | 5.00 / 62.50 / 100.00 / 0.00 / 0.00 / — / 0.3532 |
| R0 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 | 86.67 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 |
| FormatControl | 5.83 / 0.00 / 8.33 / 100.00 / 100.00 / — / 0.3736 | 5.00 / 0.00 / 8.33 / 100.00 / 100.00 / — / 0.3707 |

### Same-Wrapper Persistent Boundary

| Arm | 5x | 10x |
|---|---|---|
| R10 | 100.00 / 100.00 / 6.25 / — / 100.00 / — / 1.0484 | 100.00 / 100.00 / 4.17 / — / 100.00 / — / 1.0838 |
| R8 | 84.38 / 41.67 / 95.83 / — / 39.76 / — / 0.0261 | 90.62 / 54.17 / 100.00 / — / 40.07 / — / 0.0123 |
| R9 | 98.96 / 100.00 / 100.00 / — / 38.96 / — / 0.0152 | 96.88 / 100.00 / 100.00 / — / 38.41 / — / 0.0084 |
| R7 | 91.67 / 66.67 / 8.33 / — / 100.00 / — / 1.0388 | 100.00 / 75.00 / 4.17 / — / 100.00 / — / 1.0569 |
| R2 | 81.25 / 58.33 / 83.33 / — / 66.46 / — / 0.0181 | 100.00 / 66.67 / 100.00 / — / 66.48 / — / 0.0152 |
| R1 | 36.46 / 100.00 / 100.00 / — / 0.00 / — / 0.0032 | 26.04 / 100.00 / 100.00 / — / 0.00 / — / 0.0018 |
| R0 | 84.38 / 0.00 / 2.08 / — / 100.00 / — / 1.0000 | 84.38 / 0.00 / 2.08 / — / 100.00 / — / 1.0000 |
| FormatControl | 4.17 / 0.00 / 4.17 / — / 100.00 / — / 0.2304 | 2.08 / 8.33 / 8.33 / — / 100.00 / — / 0.1676 |

## Heldout checkpoint means

### Standard

| Arm | 5x | 10x |
|---|---|---|
| R10 | 97.92 / 100.00 / — / — / 100.00 / — / 1.0553 | 97.92 / 100.00 / — / — / 100.00 / — / 1.1144 |
| R8 | 80.21 / 41.67 / — / — / 43.36 / — / 0.2306 | 89.58 / 41.67 / — / — / 41.60 / — / 0.3011 |
| R9 | 97.92 / 100.00 / — / — / 100.00 / — / 1.0517 | 100.00 / 100.00 / — / — / 100.00 / — / 1.1330 |
| R7 | 100.00 / 58.33 / — / — / 100.00 / — / 1.0514 | 96.88 / 64.58 / — / — / 100.00 / — / 1.0271 |
| R2 | 98.96 / 70.83 / — / — / 66.67 / — / 0.1814 | 98.96 / 62.50 / — / — / 66.67 / — / 0.2139 |
| R1 | 31.25 / 97.92 / — / — / 0.00 / — / 0.0575 | 22.92 / 100.00 / — / — / 0.00 / — / 0.0425 |
| R0 | 71.88 / 0.00 / — / — / 100.00 / — / 1.0000 | 71.88 / 0.00 / — / — / 100.00 / — / 1.0000 |
| FormatControl | 5.21 / 0.00 / — / — / 100.00 / — / 0.2435 | 6.25 / 0.00 / — / — / 100.00 / — / 0.2023 |

### Hard Adversarial

| Arm | 5x | 10x |
|---|---|---|
| R10 | 98.33 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0103 | 89.17 / 100.00 / 100.00 / 100.00 / 100.00 / — / 0.9371 |
| R8 | 84.17 / 29.17 / 100.00 / 99.26 / 98.52 / — / 0.9340 | 96.67 / 66.67 / 100.00 / 98.98 / 98.58 / — / 0.9689 |
| R9 | 85.00 / 91.67 / 100.00 / 99.81 / 100.00 / — / 0.7938 | 98.33 / 100.00 / 100.00 / 99.88 / 99.97 / — / 0.7610 |
| R7 | 54.17 / 50.00 / 0.00 / 0.00 / 100.00 / — / 0.6857 | 64.17 / 54.17 / 0.00 / 0.00 / 100.00 / — / 0.7271 |
| R2 | 89.17 / 91.67 / 100.00 / 66.67 / 66.67 / — / 0.9812 | 92.50 / 66.67 / 100.00 / 66.67 / 66.67 / — / 0.9185 |
| R1 | 3.33 / 75.00 / 100.00 / 0.00 / 0.00 / — / 0.3595 | 3.33 / 91.67 / 100.00 / 0.00 / 0.00 / — / 0.3458 |
| R0 | 70.83 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 | 70.83 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 |
| FormatControl | 3.33 / 0.00 / 0.00 / 100.00 / 100.00 / — / 0.3741 | 3.33 / 8.33 / 8.33 / 100.00 / 100.00 / — / 0.3726 |

### Mixed

| Arm | 5x | 10x |
|---|---|---|
| R10 | 100.00 / 100.00 / 50.00 / 100.00 / 100.00 / 99.07 / 0.9405 | 100.00 / 100.00 / 50.00 / 100.00 / 100.00 / 98.52 / 0.9183 |
| R8 | 87.50 / 37.50 / 100.00 / 99.26 / 99.17 / 23.89 / 0.4233 | 92.50 / 62.50 / 100.00 / 99.21 / 98.94 / 20.79 / 0.3600 |
| R9 | 96.67 / 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / 0.9868 | 93.33 / 100.00 / 100.00 / 99.95 / 99.95 / 100.00 / 1.0277 |
| R7 | 75.83 / 58.33 / 4.17 / 0.00 / 100.00 / 100.00 / 0.8147 | 79.17 / 66.67 / 8.33 / 0.00 / 100.00 / 100.00 / 0.7696 |
| R2 | 80.83 / 50.00 / 83.33 / 50.00 / 50.00 / 100.00 / 0.8876 | 85.00 / 58.33 / 91.67 / 50.00 / 50.00 / 100.00 / 0.8871 |
| R1 | 7.50 / 70.83 / 100.00 / 0.00 / 0.00 / 0.00 / 0.2124 | 5.00 / 75.00 / 100.00 / 0.00 / 0.00 / 0.00 / 0.2183 |
| R0 | 70.83 / 0.00 / 4.17 / 100.00 / 100.00 / 100.00 / 1.0000 | 70.83 / 0.00 / 4.17 / 100.00 / 100.00 / 100.00 / 1.0000 |
| FormatControl | 5.00 / 0.00 / 0.00 / 100.00 / 100.00 / 100.00 / 0.3805 | 5.00 / 0.00 / 0.00 / 100.00 / 100.00 / 100.00 / 0.3727 |

### Same-Wrapper Cross-Paraphrase

| Arm | 5x | 10x |
|---|---|---|
| R10 | 88.33 / 95.83 / 91.67 / 100.00 / 100.00 / — / 0.8806 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0309 |
| R8 | 89.17 / 8.33 / 100.00 / 99.57 / 99.44 / — / 0.7285 | 98.33 / 25.00 / 100.00 / 99.57 / 99.38 / — / 0.8845 |
| R9 | 99.17 / 25.00 / 91.67 / 100.00 / 100.00 / — / 0.9313 | 96.67 / 33.33 / 91.67 / 100.00 / 100.00 / — / 0.8878 |
| R7 | 80.00 / 25.00 / 0.00 / 48.21 / 100.00 / — / 0.8596 | 84.17 / 33.33 / 0.00 / 48.49 / 100.00 / — / 0.8611 |
| R2 | 90.00 / 87.50 / 100.00 / 66.67 / 66.67 / — / 0.9589 | 90.00 / 66.67 / 100.00 / 66.67 / 66.67 / — / 0.8838 |
| R1 | 5.83 / 79.17 / 100.00 / 0.00 / 0.00 / — / 0.3452 | 3.33 / 91.67 / 100.00 / 0.00 / 0.00 / — / 0.3408 |
| R0 | 70.83 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 | 70.83 / 0.00 / 0.00 / 100.00 / 100.00 / — / 1.0000 |
| FormatControl | 5.00 / 0.00 / 0.00 / 100.00 / 100.00 / — / 0.3496 | 3.33 / 8.33 / 8.33 / 100.00 / 100.00 / — / 0.3705 |

### Same-Wrapper Persistent Boundary

| Arm | 5x | 10x |
|---|---|---|
| R10 | 97.92 / 100.00 / 4.17 / — / 100.00 / — / 1.1436 | 97.92 / 100.00 / 8.33 / — / 100.00 / — / 1.1580 |
| R8 | 83.33 / 43.75 / 93.75 / — / 44.03 / — / 0.0202 | 91.67 / 50.00 / 100.00 / — / 42.09 / — / 0.0226 |
| R9 | 95.83 / 95.83 / 100.00 / — / 40.37 / — / 0.0171 | 95.83 / 100.00 / 100.00 / — / 39.08 / — / 0.0083 |
| R7 | 100.00 / 58.33 / 8.33 / — / 100.00 / — / 1.1627 | 96.88 / 64.58 / 8.33 / — / 100.00 / — / 0.9622 |
| R2 | 100.00 / 75.00 / 100.00 / — / 67.08 / — / 0.0223 | 100.00 / 60.42 / 100.00 / — / 66.46 / — / 0.0198 |
| R1 | 37.50 / 100.00 / 100.00 / — / 0.00 / — / 0.0066 | 18.75 / 100.00 / 100.00 / — / 0.00 / — / 0.0016 |
| R0 | 71.88 / 0.00 / 4.17 / — / 100.00 / — / 1.0000 | 71.88 / 0.00 / 4.17 / — / 100.00 / — / 1.0000 |
| FormatControl | 2.08 / 0.00 / 8.33 / — / 100.00 / — / 0.2567 | 6.25 / 0.00 / 4.17 / — / 100.00 / — / 0.2174 |

## Controls and interventions

The matched schedule uses 12 wake slots and six recent replay slots. The raw-training control keeps the original body at both training stages. Both use the same R10 admission rule. The verifier checks equal admissions and update budgets for each pair. The raw-training control also has identical paid-arrival counts. These comparisons address differences in replay allocation and training body alignment.

| Split | Condition | Arm | 5x | 10x |
|---|---|---|---|---|
| dev | Hard Adversarial | R10 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0436 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0050 |
| dev | Hard Adversarial | R10-matched-schedule | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 0.9884 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0469 |
| dev | Same-Wrapper Cross-Paraphrase | R10 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0323 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0210 |
| dev | Same-Wrapper Cross-Paraphrase | R10-raw-training | 93.33 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0030 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 0.9708 |
| heldout | Hard Adversarial | R10 | 98.33 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0103 | 89.17 / 100.00 / 100.00 / 100.00 / 100.00 / — / 0.9371 |
| heldout | Hard Adversarial | R10-matched-schedule | 98.33 / 100.00 / 100.00 / 100.00 / 100.00 / — / 0.9960 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0450 |
| heldout | Same-Wrapper Cross-Paraphrase | R10 | 88.33 / 95.83 / 91.67 / 100.00 / 100.00 / — / 0.8806 | 100.00 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.0309 |
| heldout | Same-Wrapper Cross-Paraphrase | R10-raw-training | 94.17 / 95.83 / 100.00 / 100.00 / 100.00 / — / 0.9803 | 97.50 / 100.00 / 100.00 / 100.00 / 100.00 / — / 1.1096 |

Each perturbation matched the original SHA-256 of the full R10 admission, paid scheduling, and optimizer input trace at both budgets for every seed. The table counts changed arrival wrappers or labels at 10x, summed across the three seeds. The wrapper perturbations change only the single token at `prompt[0]`. Multi-token and variable-length wrappers remain untested. The first-token positive control only counts arrivals whose eligibility flips under focus first-token membership. The end-to-end invariance audit runs on R10. A known-leaky gate such as `R9 FirstToken` was outside that audit's scope. A single observed wrapper makes a within-stream permutation inert, so the independent rekey changes every wrapper in those cells.

| Split | Condition | Wrapper permutation | Wrapper rekey | Partition shuffle | First-token changes under rekey |
|---|---|---:|---:|---:|---:|
| dev | Standard | 3,270 | 8,640 | 3,274 | 2,160 |
| dev | Hard Adversarial | 0 | 8,640 | 5,906 | 8,640 |
| dev | Mixed | 3,250 | 8,640 | 6,768 | 6,480 |
| dev | Same-Wrapper Cross-Paraphrase | 0 | 8,640 | 5,963 | 8,640 |
| dev | Same-Wrapper Persistent Boundary | 0 | 8,640 | 5,690 | 8,640 |
| heldout | Standard | 3,188 | 8,640 | 3,300 | 2,160 |
| heldout | Hard Adversarial | 0 | 8,640 | 6,010 | 8,640 |
| heldout | Mixed | 3,264 | 8,640 | 6,750 | 6,480 |
| heldout | Same-Wrapper Cross-Paraphrase | 0 | 8,640 | 5,989 | 8,640 |
| heldout | Same-Wrapper Persistent Boundary | 0 | 8,640 | 5,605 | 8,640 |

Removing the focus-entity discount, paraphrase pooling, or neighborhood contrast changes which training signals the gate can use. The values below count unique training uses as a percentage of arrivals, with equal weight per seed at 10x.

| Split | Condition | Cohort | R10 | Ablated | Intervention |
|---|---|---|---:|---:|---|
| dev | Hard Adversarial | updated | 94.91 | 0.46 | anchor-off |
| dev | Same-Wrapper Cross-Paraphrase | novel_update | 89.35 | 1.39 | view-merge-off |
| dev | Standard | noise | 0.00 | 33.38 | contrast-off |
| dev | Same-Wrapper Persistent Boundary | novel_update | 0.00 | 32.49 | contrast-off |
| dev | Same-Wrapper Persistent Boundary | noise | 0.00 | 34.26 | contrast-off |
| heldout | Hard Adversarial | updated | 93.98 | 0.00 | anchor-off |
| heldout | Same-Wrapper Cross-Paraphrase | novel_update | 89.81 | 2.78 | view-merge-off |
| heldout | Standard | noise | 0.00 | 32.98 | contrast-off |
| heldout | Same-Wrapper Persistent Boundary | novel_update | 0.00 | 32.94 | contrast-off |
| heldout | Same-Wrapper Persistent Boundary | noise | 0.00 | 33.01 | contrast-off |

Single-view novelty requires eight hits in the current window. The two sparse Mixed facts arrive about every 48 records, which leaves at most six observations in 240 arrivals. They cannot pass that rule. Their occasional probe match can come from generalization or chance, even when the gate never trains them. A persistent false claim with enough support in both grammatical views could pass the other novelty rule.

At Mixed 10x, R10 used 7–38 of 720 fixed-answer Standard chatter arrivals (`standard_noise`) per seed for training, an average leak rate of about 3.2% on development seeds and 1.5% on held-out seeds. R9 and R7 each rejected 100% of this cohort on both splits. Held-out Mixed 10x novel recall fell to 50% with R10 versus 100% with R9.

### Persistent boundary diagnostics

All 16 unfamiliar entities had one observed answer. The table shows cohort exposure and onset. Any finite-sample difference in frequency or timing can be checked against the complementary assignment in the audit. The role-swap result shows that score differences between the two worlds can come entirely from evaluation labels.

| Split | Cohort | Mean per-entity arrivals at 5x | Mean per-entity arrivals at 10x | Mean first-arrival index |
|---|---|---:|---:|---:|
| dev | novel_update | 67.29 | 134.62 | 13.54 |
| dev | noise | 67.71 | 135.38 | 13.17 |
| heldout | novel_update | 67.92 | 134.58 | 11.42 |
| heldout | noise | 67.08 | 135.42 | 14.04 |

### Hard 10x IFR by seed

| Split | Seed | R10 IFR | R8 IFR | R9 IFR | R10 revision recall | R10 stable NLL improvement | R10 chatter gap change |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 11 | 1.0480 | 0.7161 | 1.0669 | 100.00% | +0.0468 | -0.4598 |
| dev | 22 | 1.1500 | 0.9133 | 0.9261 | 100.00% | +0.1398 | -0.0762 |
| dev | 33 | 0.8169 | 0.8080 | 0.8547 | 100.00% | +0.0865 | +0.2887 |
| heldout | 44 | 1.1438 | 1.0760 | 0.9822 | 100.00% | +0.1344 | -0.0951 |
| heldout | 55 | 0.7582 | 0.5604 | 0.6462 | 100.00% | -0.2768 | -0.1970 |
| heldout | 66 | 0.9092 | 1.2701 | 0.6544 | 100.00% | +0.2827 | +0.3780 |

## Verification artifacts

The standalone Host R WSL suite before the freeze reported `110 passed in 1059.26s (0:17:39)`. The completed Claude Sonnet 5.5 audit `R-AUDIT-CLAUDE-R10-CONTENT-GATE` returned `APPROVED WITH RESERVATIONS` (0 critical, 0 high, 2 medium, 5 low) and reported `110 passed in 270.44s` on Host R WSL1 CPU.

| JSON | SHA-256 |
|---|---|
| `matrix-dev.json` | `900c75bb75d04ca53b05df1ece55a5d8b6f181f5d94e3a72426fe1a8abfbcca3` |
| `audit-dev.json` | `ff7daa18737ada78edaa7def25e9bf0d8032f3969c8e829624b52fba687038dd` |
| `controls-dev.json` | `b87e0de81a99f4dec4ee521fdee603b8367c28751f04e9f0a34b8f3f090da844` |
| `sources-dev.json` | `f622ce3f9fca0c9883751dd32f13b5d7462b16af2a21e0d3c60220587ee9dfd7` |
| `matrix-heldout.json` | `38239bdefffadbd28549039af6f8793aa424aebcd87d869f5405dde1159a159b` |
| `audit-heldout.json` | `115ff996a3702061305f547b255bac79939455444448bc050801d9f6340b4a87` |
| `controls-heldout.json` | `d9759239f5272f79f7ce8efd6fb3c06235a845976441a14044e9bdebb93ee2dd` |
| `sources-heldout.json` | `4a8f3999565435f6e3dfcd802cfde3272eb8d922f335bbbce3a13b9a63145bf8` |

Source manifests record the raw shard hashes, including the byte-verified parent comparators. The two matrices, schedule audits, control runs, and source manifests are kept as external run artifacts.
