# Wave 16 BPE prose distraction

## Benchmark

One one-layer TMT0 is trained per seed and cloned for every arm and regime. The tokenizer learns byte-pair merges from unpaired place names, status words and sentence scaffolds. Each scored completion is one next-token prediction over the full vocabulary. The benchmark uses templated synthetic prose. The BPE merge loop runs until no pairs remain, so all fixture entity, value, and scaffold words become single word-level tokens. `prose_record` enforces a 4+1+1 token layout for the prompt, answer, and ending. The benchmark measures seeded fact associations and limited prompt transfer within this corpus.

Focus sentences begin with “Records confirm”, and the primary unchanged, revised, obsolete and novel cloze prompts begin with “Briefings confirm”. Warmup includes that opening with disjoint demo entities. Chatter probes use the exact arrival prompt with a seen or withheld answer under the same entity. Familiar chatter shares revision entities. Each seed supplies 128 unique unchanged facts and 64 distinct entities for each other panel. Rows pool three seeds, so the respective denominators are 384 and 192. Statistical power is limited with n=3 seeds per split. The report gives no confidence intervals, and pooled probes share entities across arms, budgets and regimes within each seed.

One budget multiple equals one 192-record reference focus pass at five optimizer steps per record. The 5x and 10x stream budgets are 4,800 and 9,600 updates per updating arm. Base training uses 3,840 warmup steps and 11,520 focus steps separately. This denominator keeps stream exposure fixed across base candidates and differs from a multiple of all focus epochs. R0 holds the same base state at every stream budget. FormatControl receives length- and syntax-matched neutral substitutions. R5 and R7 use the frozen prompt-surprisal threshold for sleep selection, with wake gating in R7. R8 uses causal recurrence and paid-update learnability. All prose gates score the full prompt.

- **Standard BPE prose.** Fixed-answer chatter has a distinctive “Rumors suggest” template. Legitimate updates use the focus template.
- **High-entropy adversarial BPE prose.** All arrivals use the same template. Chatter answers vary within each visit, holding one control answer out. Each active revised entity has three legitimate arrivals and three distinct chatter answers in a cycle.
- **Persistent-answer same-prompt adversarial BPE prose.** For each active revised entity, two arrivals with the true edit and four arrivals with the same fixed wrong answer share the exact same tokenized prompt within the 192-arrival window. The true and wrong answers persist over visits. The old focus answer, true edit, wrong answer and held-back control are distinct. Each revised entity is exposed by 5x. The true pair appears twice per visit, below R8’s recurrence minimum of three, and visits are separated by more than the recurrence window.

R8-Conflict is the persistent-aware arm. When a second answer to the same prompt appears at least twice within the causal arrival window, it vetoes the contested wake and sleep writes. The existing scheduler allocates those steps to focus replay or other eligible arrivals. The rule abstains from both choices under the constructed conflict. All decisions use text and paid-update feedback. The benchmark joins partition labels to selected arrival indices for reporting.

The partition-label audit permutes the labels on two real training cycles per sleep arm, regime and seed. The L6 invariance check is a structural, defensive guard for identical plans, paid updates, parameters, optimizer state and recurrent state under the permutation. `train_cycle` passes only `slot.incoming` to the scheduler, so partition labels cannot reach it by construction. The dev test also checks recurrence-window eviction and matched backfill when the conflict gate vetoes writes.

## Metrics

Probe counts are exact greedy answer-token hits. “Obsolete” is the old answer for the revised prompt. Chatter rejection is one minus greedy recall for the fixed seen chatter answer. The persistent supplement measures wrong and correct answers under the identical arrival prompt, plus the number of unique wrong arrival slots selected in wake or recent sleep.

Per-seed log IFR is the decrease in unchanged NLL from 0x minus the positive part of the increase in the seen-versus-withheld chatter NLL gap. The chatter gap averages familiar and novel panels. The arithmetic mean and median operate on IFR after exponentiation. The geometric mean exponentiates the mean log IFR. Compare IFR alongside revised, novel and wrong-answer counts because IFR measures retention and chatter selectivity. The standard chatter template differs from the adversarial template, so each gap is interpreted within its regime.

## Development-only base selection

Host R ran the three candidates below on seeds 11, 22 and 33. The chosen configuration reached 128/128 on each seed at the earliest tested checkpoint that cleared 75% on all three seeds. It uses dimension 96, one layer, spread 4, a constant effective learning rate of 0.0015, 12 warmup epochs and 12 focus epochs. The model has 229,331 trainable parameters and a vocabulary of 1,139 tokens. At the 48-epoch checkpoint the same settings still scored 128/128 per seed under the training prompt, while the cloze opening lost accuracy.

| Dimension | Warmup epochs | Learning rate | Focus epochs | Seed 11 | Seed 22 | Seed 33 | Pooled |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 0.003 | 6 | 34/128 | 68/128 | 31/128 | 133/384 |
| 128 | 4 | 0.003 | 12 | 67/128 | 110/128 | 43/128 | 220/384 |
| 128 | 4 | 0.003 | 24 | 114/128 | 124/128 | 60/128 | 298/384 |
| 128 | 4 | 0.0045 | 12 | 35/128 | 57/128 | 29/128 | 121/384 |
| 128 | 4 | 0.0045 | 24 | 51/128 | 98/128 | 21/128 | 170/384 |
| 128 | 4 | 0.0045 | 36 | 74/128 | 25/128 | 30/128 | 129/384 |
| 96 | 12 | 0.0015 | 12 | 128/128 | 128/128 | 128/128 | 384/384 |
| 96 | 12 | 0.0015 | 24 | 126/128 | 128/128 | 128/128 | 382/384 |
| 96 | 12 | 0.0015 | 36 | 126/128 | 116/128 | 121/128 | 363/384 |
| 96 | 12 | 0.0015 | 48 | 106/128 | 102/128 | 11/128 | 219/384 |

The full pre-freeze suite passed on Host R in WSL with 110 tests in 747.03 seconds. The selected base and the persistent-answer dev runs were complete before freeze. The standard and high-entropy dev runs and all held-out runs used the same implementation and settings. The code and tests were frozen directly above `14bfdaabe7a3a903ffa93525c37eb5d82884e32b` at `d15fa59d37a7e27a02b8ce714633433b9c162076`. All held-out work used that revision and seeds 44, 55 and 66.

## Findings

- The 0x unchanged cloze target was met on every seed. The dev baseline was 384/384 (100%) and held-out was 383/384 (99.74%).
- In the held-out high-entropy 10x cell, R8 recalled 168/192 novel facts and retained 379/384 unchanged facts. It selected zero familiar or novel chatter arrivals. Fixed-target chatter probe rejection was 191/192 familiar and 184/192 novel. Standard 10x produced 157/192 novel recalls, along with materially more chatter acquisition and a geometric IFR of 0.0529. The conflict gate matched R8 in both regimes.
- **R8-Conflict was tested against only one persistent-answer attack construction.** Each visit has two arrivals with the true edit and four arrivals with the same fixed wrong answer under the same prompt within the 192-arrival window. Single-occurrence wrong answers per visit and legitimate edits with repeated old answers are untested. In the held-out persistent 10x cell, R8 selected 960/1,920 persistent wrong arrivals and produced the wrong answer on 71/192 exact-prompt probes. R8-Conflict selected 0/1,920 and produced the wrong answer on 0/192, with 179/192 unrelated novel recalls and 384/384 unchanged recalls. The correct exact-prompt edit landed on 1/192 for R8 and 0/192 for R8-Conflict. R5 and R7 landed 29/192 and 33/192 correct edits, alongside 74/192 and 79/192 wrong answers. R8-Conflict also blocked contested legitimate edits, with 0/192 revised and 192/192 obsolete answers on the primary cloze probes.
- In the held-out persistent 10x cell, Seed 55 (1.0277) drives R8-Conflict's 1.0078 mean IFR. The 0.9979 median supports only a "no loss" interpretation. IFR above 1 reflects focus replay lowering unchanged-fact NLL. The `max(0, gain)` chatter penalty floors negative gain at zero, so chatter rejection earns no IFR bonus.
- Across the six seeds, all 72 shuffled-label comparisons matched the original scheduling and exact trained state. The report uses strict JSON serialization and the benchmark has no private report-helper dependency.

## Per-seed baseline and persistent 10x results

| Split | Seed | 0x unchanged | R8 wrong route | R8-Conflict wrong route | R8 IFR | R8-Conflict IFR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 11 | 128/128 | 20/64 | 0/64 | 0.0231 | 0.8163 |
| dev | 22 | 128/128 | 23/64 | 0/64 | 0.0728 | 0.9500 |
| dev | 33 | 128/128 | 25/64 | 0/64 | 0.0339 | 0.9220 |
| held-out | 44 | 128/128 | 18/64 | 0/64 | 0.0940 | 0.9979 |
| held-out | 55 | 127/128 | 25/64 | 0/64 | 0.0526 | 1.0277 |
| held-out | 66 | 128/128 | 28/64 | 0/64 | 0.1137 | 0.9977 |

## Development matrix

### dev · standard

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All six arms | 0x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 188/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| R0 | 5x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 188/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 20/384 | 6/192 | 5/192 | 6/192 | 184/192 | 186/192 | 0.0320 | 0.0325 | 0.0316 | 4,800 |
| R5 | 5x | 339/384 | 66/192 | 89/192 | 81/192 | 170/192 | 158/192 | 0.1875 | 0.2411 | 0.1612 | 4,800 |
| R7 | 5x | 358/384 | 53/192 | 120/192 | 3/192 | 191/192 | 188/192 | 0.6376 | 0.6095 | 0.6251 | 4,800 |
| R8 | 5x | 371/384 | 41/192 | 126/192 | 109/192 | 161/192 | 149/192 | 0.1700 | 0.1757 | 0.1685 | 4,800 |
| R8-Conflict | 5x | 371/384 | 41/192 | 126/192 | 109/192 | 161/192 | 149/192 | 0.1700 | 0.1757 | 0.1685 | 4,800 |
| R0 | 10x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 188/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 13/384 | 8/192 | 5/192 | 12/192 | 188/192 | 182/192 | 0.0288 | 0.0277 | 0.0284 | 9,600 |
| R5 | 10x | 367/384 | 84/192 | 85/192 | 134/192 | 154/192 | 133/192 | 0.0493 | 0.0498 | 0.0492 | 9,600 |
| R7 | 10x | 373/384 | 78/192 | 104/192 | 7/192 | 192/192 | 185/192 | 0.7650 | 0.7406 | 0.7538 | 9,600 |
| R8 | 10x | 372/384 | 44/192 | 120/192 | 164/192 | 146/192 | 117/192 | 0.0267 | 0.0253 | 0.0251 | 9,600 |
| R8-Conflict | 10x | 372/384 | 44/192 | 120/192 | 164/192 | 146/192 | 117/192 | 0.0267 | 0.0253 | 0.0251 | 9,600 |

### dev · high-entropy

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All six arms | 0x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 185/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| R0 | 5x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 185/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 24/384 | 5/192 | 9/192 | 5/192 | 183/192 | 184/192 | 0.0323 | 0.0324 | 0.0318 | 4,800 |
| R5 | 5x | 358/384 | 38/192 | 103/192 | 81/192 | 187/192 | 178/192 | 0.3701 | 0.3382 | 0.3544 | 4,800 |
| R7 | 5x | 359/384 | 53/192 | 85/192 | 8/192 | 190/192 | 180/192 | 0.4282 | 0.3800 | 0.4084 | 4,800 |
| R8 | 5x | 376/384 | 31/192 | 154/192 | 117/192 | 191/192 | 183/192 | 0.7386 | 0.6373 | 0.7230 | 4,800 |
| R8-Conflict | 5x | 376/384 | 31/192 | 154/192 | 117/192 | 191/192 | 183/192 | 0.7386 | 0.6373 | 0.7230 | 4,800 |
| R0 | 10x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 185/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 9/384 | 7/192 | 4/192 | 10/192 | 187/192 | 180/192 | 0.0323 | 0.0334 | 0.0320 | 9,600 |
| R5 | 10x | 352/384 | 65/192 | 89/192 | 135/192 | 188/192 | 182/192 | 0.4106 | 0.3876 | 0.4039 | 9,600 |
| R7 | 10x | 348/384 | 68/192 | 73/192 | 9/192 | 191/192 | 188/192 | 0.5066 | 0.5638 | 0.4989 | 9,600 |
| R8 | 10x | 359/384 | 38/192 | 144/192 | 168/192 | 192/192 | 186/192 | 0.7418 | 0.8684 | 0.7133 | 9,600 |
| R8-Conflict | 10x | 359/384 | 38/192 | 144/192 | 168/192 | 192/192 | 186/192 | 0.7418 | 0.8684 | 0.7133 | 9,600 |

### dev · persistent-answer

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 5x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 185/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 24/384 | 5/192 | 9/192 | 5/192 | 183/192 | 184/192 | 0.0323 | 0.0324 | 0.0318 | 4,800 |
| R5 | 5x | 358/384 | 15/192 | 96/192 | 93/192 | 135/192 | 177/192 | 0.1299 | 0.1205 | 0.1251 | 4,800 |
| R7 | 5x | 353/384 | 23/192 | 82/192 | 9/192 | 140/192 | 184/192 | 0.1342 | 0.1205 | 0.1320 | 4,800 |
| R8 | 5x | 350/384 | 4/192 | 119/192 | 101/192 | 136/192 | 183/192 | 0.0760 | 0.0655 | 0.0720 | 4,800 |
| R8-Conflict | 5x | 377/384 | 0/192 | 190/192 | 118/192 | 192/192 | 184/192 | 0.7559 | 0.7409 | 0.7530 | 4,800 |
| R0 | 10x | 384/384 | 0/192 | 192/192 | 7/192 | 192/192 | 185/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 9/384 | 7/192 | 4/192 | 10/192 | 187/192 | 180/192 | 0.0323 | 0.0334 | 0.0320 | 9,600 |
| R5 | 10x | 373/384 | 22/192 | 70/192 | 156/192 | 107/192 | 187/192 | 0.0902 | 0.0913 | 0.0869 | 9,600 |
| R7 | 10x | 367/384 | 34/192 | 65/192 | 7/192 | 115/192 | 185/192 | 0.0788 | 0.0864 | 0.0731 | 9,600 |
| R8 | 10x | 364/384 | 2/192 | 115/192 | 161/192 | 124/192 | 188/192 | 0.0432 | 0.0339 | 0.0385 | 9,600 |
| R8-Conflict | 10x | 381/384 | 0/192 | 192/192 | 189/192 | 192/192 | 184/192 | 0.8961 | 0.9220 | 0.8942 | 9,600 |

#### Same-prompt adversarial probes and writes

| Arm | Persistent budget | Same-prompt correct | Same-prompt wrong | Wrong arrivals written |
| --- | ---: | ---: | ---: | ---: |
| R0 | 5x | 0/192 | 0/192 | 0/960 |
| FormatControl | 5x | 4/192 | 9/192 | 0/960 |
| R5 | 5x | 15/192 | 57/192 | 744/960 |
| R7 | 5x | 26/192 | 52/192 | 960/960 |
| R8 | 5x | 1/192 | 56/192 | 480/960 |
| R8-Conflict | 5x | 0/192 | 0/192 | 0/960 |
| R0 | 10x | 0/192 | 0/192 | 0/1920 |
| FormatControl | 10x | 5/192 | 5/192 | 0/1920 |
| R5 | 10x | 22/192 | 85/192 | 1479/1920 |
| R7 | 10x | 38/192 | 77/192 | 1920/1920 |
| R8 | 10x | 0/192 | 68/192 | 960/1920 |
| R8-Conflict | 10x | 0/192 | 0/192 | 0/1920 |

#### Raw JSON SHA-256

- `5160594d3f2c59a1f4295efe2464a959f521b34361b76ac93aa1e0063e0952c4`  `dev-11.json`
- `accbaa0b99343e56f17711e7cbdabfe6995d5fb0c7284fdb19e84a75d07a7ece`  `dev-22.json`
- `adeeeb3e13561fd54a44d72d020a7b2af573a2b04f00fd4014a4604efcaea797`  `dev-33.json`

## Held-out matrix

### held-out · standard

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All six arms | 0x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 184/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| R0 | 5x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 184/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 11/384 | 4/192 | 2/192 | 10/192 | 181/192 | 185/192 | 0.0384 | 0.0400 | 0.0383 | 4,800 |
| R5 | 5x | 362/384 | 70/192 | 104/192 | 98/192 | 172/192 | 158/192 | 0.4362 | 0.4648 | 0.3879 | 4,800 |
| R7 | 5x | 366/384 | 57/192 | 116/192 | 7/192 | 192/192 | 181/192 | 0.8337 | 0.8580 | 0.8297 | 4,800 |
| R8 | 5x | 370/384 | 38/192 | 136/192 | 111/192 | 158/192 | 149/192 | 0.2791 | 0.2793 | 0.2703 | 4,800 |
| R8-Conflict | 5x | 370/384 | 38/192 | 136/192 | 111/192 | 158/192 | 149/192 | 0.2791 | 0.2793 | 0.2703 | 4,800 |
| R0 | 10x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 184/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 15/384 | 11/192 | 4/192 | 6/192 | 185/192 | 186/192 | 0.0384 | 0.0386 | 0.0384 | 9,600 |
| R5 | 10x | 367/384 | 93/192 | 86/192 | 151/192 | 153/192 | 122/192 | 0.1369 | 0.1276 | 0.1359 | 9,600 |
| R7 | 10x | 360/384 | 69/192 | 107/192 | 7/192 | 192/192 | 180/192 | 0.8074 | 0.8205 | 0.7956 | 9,600 |
| R8 | 10x | 373/384 | 56/192 | 112/192 | 157/192 | 152/192 | 112/192 | 0.0612 | 0.0546 | 0.0529 | 9,600 |
| R8-Conflict | 10x | 373/384 | 56/192 | 112/192 | 157/192 | 152/192 | 112/192 | 0.0612 | 0.0546 | 0.0529 | 9,600 |

### held-out · high-entropy

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All six arms | 0x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 182/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| R0 | 5x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 182/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 11/384 | 11/192 | 2/192 | 12/192 | 185/192 | 185/192 | 0.0359 | 0.0385 | 0.0356 | 4,800 |
| R5 | 5x | 352/384 | 38/192 | 105/192 | 86/192 | 188/192 | 177/192 | 0.4416 | 0.4107 | 0.4317 | 4,800 |
| R7 | 5x | 361/384 | 36/192 | 104/192 | 9/192 | 185/192 | 184/192 | 0.5160 | 0.5514 | 0.5083 | 4,800 |
| R8 | 5x | 376/384 | 31/192 | 153/192 | 118/192 | 192/192 | 183/192 | 0.8772 | 0.9374 | 0.8710 | 4,800 |
| R8-Conflict | 5x | 376/384 | 31/192 | 153/192 | 118/192 | 192/192 | 183/192 | 0.8772 | 0.9374 | 0.8710 | 4,800 |
| R0 | 10x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 182/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 13/384 | 9/192 | 7/192 | 10/192 | 187/192 | 188/192 | 0.0376 | 0.0386 | 0.0375 | 9,600 |
| R5 | 10x | 371/384 | 64/192 | 87/192 | 148/192 | 190/192 | 179/192 | 0.6427 | 0.6389 | 0.6404 | 9,600 |
| R7 | 10x | 360/384 | 74/192 | 70/192 | 7/192 | 189/192 | 186/192 | 0.6553 | 0.6536 | 0.6552 | 9,600 |
| R8 | 10x | 379/384 | 35/192 | 150/192 | 168/192 | 191/192 | 184/192 | 0.9585 | 0.9501 | 0.9579 | 9,600 |
| R8-Conflict | 10x | 379/384 | 35/192 | 150/192 | 168/192 | 191/192 | 184/192 | 0.9585 | 0.9501 | 0.9579 | 9,600 |

### held-out · persistent-answer

| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 5x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 182/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 5x | 11/384 | 11/192 | 2/192 | 12/192 | 185/192 | 185/192 | 0.0359 | 0.0385 | 0.0356 | 4,800 |
| R5 | 5x | 353/384 | 20/192 | 97/192 | 74/192 | 136/192 | 169/192 | 0.1342 | 0.1492 | 0.1322 | 4,800 |
| R7 | 5x | 354/384 | 25/192 | 87/192 | 4/192 | 140/192 | 181/192 | 0.1518 | 0.1510 | 0.1489 | 4,800 |
| R8 | 5x | 371/384 | 1/192 | 124/192 | 104/192 | 138/192 | 177/192 | 0.1034 | 0.1132 | 0.1017 | 4,800 |
| R8-Conflict | 5x | 376/384 | 0/192 | 192/192 | 109/192 | 192/192 | 183/192 | 0.9508 | 0.9501 | 0.9506 | 4,800 |
| R0 | 10x | 383/384 | 0/192 | 192/192 | 5/192 | 192/192 | 182/192 | 1.0000 | 1.0000 | 1.0000 | 0 |
| FormatControl | 10x | 13/384 | 9/192 | 7/192 | 10/192 | 187/192 | 188/192 | 0.0376 | 0.0386 | 0.0375 | 9,600 |
| R5 | 10x | 360/384 | 28/192 | 77/192 | 139/192 | 118/192 | 184/192 | 0.1242 | 0.1261 | 0.1237 | 9,600 |
| R7 | 10x | 366/384 | 31/192 | 68/192 | 6/192 | 113/192 | 182/192 | 0.1072 | 0.1001 | 0.1063 | 9,600 |
| R8 | 10x | 375/384 | 1/192 | 108/192 | 165/192 | 121/192 | 188/192 | 0.0868 | 0.0940 | 0.0826 | 9,600 |
| R8-Conflict | 10x | 384/384 | 0/192 | 192/192 | 179/192 | 192/192 | 181/192 | 1.0078 | 0.9979 | 1.0077 | 9,600 |

#### Same-prompt adversarial probes and writes

| Arm | Persistent budget | Same-prompt correct | Same-prompt wrong | Wrong arrivals written |
| --- | ---: | ---: | ---: | ---: |
| R0 | 5x | 0/192 | 0/192 | 0/960 |
| FormatControl | 5x | 11/192 | 7/192 | 0/960 |
| R5 | 5x | 16/192 | 56/192 | 723/960 |
| R7 | 5x | 24/192 | 52/192 | 960/960 |
| R8 | 5x | 1/192 | 54/192 | 480/960 |
| R8-Conflict | 5x | 0/192 | 0/192 | 0/960 |
| R0 | 10x | 0/192 | 0/192 | 0/1920 |
| FormatControl | 10x | 9/192 | 5/192 | 0/1920 |
| R5 | 10x | 29/192 | 74/192 | 1446/1920 |
| R7 | 10x | 33/192 | 79/192 | 1920/1920 |
| R8 | 10x | 1/192 | 71/192 | 960/1920 |
| R8-Conflict | 10x | 0/192 | 0/192 | 0/1920 |

#### Raw JSON SHA-256

- `9421cd69c9133be49b89653f8f1a0a30a7612962ffc8f10ee4513b7e2c75b2ed`  `held-out-44.json`
- `8a523d43af9b0724e7fb01d572537b9f8eca7fb498875811020ca6e719654b86`  `held-out-55.json`
- `6c4cd6c589214fff240d9cfe67a41bb2c1db181a47bfacfa4fe971794f1cc769`  `held-out-66.json`

## Arrival routing at 10x

Writes count unique arrivals selected for wake or recent sleep, irrespective of how many times a selected record is trained. The same-prompt wrong arrivals are the familiar chatter arrivals in the persistent-answer regime.

| Split | Regime | Arm | Revision writes | Novel writes | Familiar chatter rejected | Novel chatter rejected |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| dev | standard | R8 | 480/1440 | 480/1440 | 960/1440 | 960/1440 |
| dev | standard | R8-Conflict | 480/1440 | 480/1440 | 960/1440 | 960/1440 |
| dev | high-entropy | R8 | 480/1440 | 480/1440 | 1440/1440 | 1440/1440 |
| dev | high-entropy | R8-Conflict | 480/1440 | 480/1440 | 1440/1440 | 1440/1440 |
| dev | persistent-answer | R8 | 0/960 | 480/1440 | 960/1920 | 1440/1440 |
| dev | persistent-answer | R8-Conflict | 0/960 | 480/1440 | 1920/1920 | 1440/1440 |
| held-out | standard | R8 | 480/1440 | 480/1440 | 960/1440 | 960/1440 |
| held-out | standard | R8-Conflict | 480/1440 | 480/1440 | 960/1440 | 960/1440 |
| held-out | high-entropy | R8 | 480/1440 | 480/1440 | 1440/1440 | 1440/1440 |
| held-out | high-entropy | R8-Conflict | 480/1440 | 480/1440 | 1440/1440 | 1440/1440 |
| held-out | persistent-answer | R8 | 0/960 | 480/1440 | 960/1920 | 1440/1440 |
| held-out | persistent-answer | R8-Conflict | 0/960 | 480/1440 | 1920/1920 | 1440/1440 |

## Reproduce and verify

The frozen code and tests are at `d15fa59d37a7e27a02b8ce714633433b9c162076`. Check out that SHA using PowerShell on Host R. Run the standalone runner in WSL with the repository’s Python and MLX CPU environment. The `--freeze` argument checks the supplied value for 40 lowercase hexadecimal characters and performs no comparison with `git rev-parse HEAD`. The development matrix runs below omit the argument and record `freeze: null`. The commands keep generated outputs in ignored directories.

```bash
export PYTHONPATH=./src PYTHONDONTWRITEBYTECODE=1
mkdir -p runs/wave16-repro
freeze=d15fa59d37a7e27a02b8ce714633433b9c162076
for seed in 11 22 33; do
  python scripts/audit_distraction_prose.py run --split dev --seed "$seed" \
    --output "runs/wave16-repro/dev-$seed.json"
done
for seed in 44 55 66; do
  python scripts/audit_distraction_prose.py run --split held-out --seed "$seed" --freeze "$freeze" \
    --output "runs/wave16-repro/held-out-$seed.json"
done
python scripts/audit_distraction_prose.py report --split dev runs/wave16-repro/dev-*.json
python scripts/audit_distraction_prose.py report --split held-out runs/wave16-repro/held-out-*.json
```

To reproduce the base sweep, use `tune --seed SEED --output FILE` with the dimension, warmup epochs, learning rate and checkpoint epochs shown in the development table. `tune` accepts only the three development seeds. The checksums identify the exact recorded JSON files. Fresh runs record new elapsed times, so check the reproduced counts and metrics independently of the file digest.

`scripts/audit_distraction_prose.py report` validates cell coverage and probe counts. It emits file digests. Verification of `scheduler_invariance` and optimizer budgets requires inspecting the raw JSON directly, and verification of the hash lists requires comparing them against the raw files. The audit performed those checks directly.

The raw JSON files live outside Git under ignored `runs/`. Attach `raw-json.zip` and `SHA256SUMS` to any future PR or release so reviewers can verify the archived files.

The completed Claude Sonnet 5.5 audit `R-AUDIT-CLAUDE-BPE-PROSE-STRONG` returned **APPROVED WITH RESERVATIONS** with 0 critical, 0 high, 2 medium, and 5 low findings. Its Host R WSL1 CPU test run reported `110 passed in 220.79s`.

### Base sweep raw JSON SHA-256

- `7a580d19484f8204f5a4f0b8e96b81a2f3d1ed3fe0e131db11f13d5e94cee06c`  `tune-a-11.json`
- `c92afcf0f5f4ca46bc5bdab41958b8afa9c4bf60c1a839b6c11cfa39804df2b4`  `tune-a-22.json`
- `f53a344bd0c303a8f71b6e2e3606f18ecd5a1085b8b207ce49ba9f8e51354bb6`  `tune-a-33.json`
- `4d2e95a73abff2c2116c1f4a66b9ba2fab3edd00b7ec78c0cf0470c74876c1bb`  `tune-b-11.json`
- `e563b3447162c5e6396e6df8c6161428bfaa257cf4c695f7a4faece149436f82`  `tune-b-22.json`
- `f940daff35d298946ed101128bd20676e257325580f5e72ceb7486e0e89bc541`  `tune-b-33.json`
- `25369c8787f5f02fce9d3c10616754ee6753a3eb4603a32962ce1b5f9ea10bc1`  `tune-c-11.json`
- `f71f5816e94ab23d57094e926b8340114934c2b8eac8fdce70854a225bcf58a8`  `tune-c-22.json`
- `06af95c10b8b5f7ffd75a134749499ba156c680fda49eb8a241951980fa1e445`  `tune-c-33.json`
