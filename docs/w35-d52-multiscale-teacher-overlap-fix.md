# Wave 35 D#52 newest-match teacher and overlap-resistant admission

The witness-gated writer still fills the 16-slot bank with the recurring value bytes. At load 0.40, multi-scale K16 retention is 100.00% adjacent, 100.00% multi-byte, and 99.74% under lexical overlap. Code writes at that load are 0.00% adjacent, 0.00% multi-byte, and 0.70% lexical overlap (0.006998, 1672/238909). Conditional accuracy given a hit on the broken layouts is 100.00% and 100.00% multi-byte (context 99.35% and 97.71%) and 99.80% and 99.48% under lexical overlap (context 98.41% and 99.34%). The paired conditional tests against the carried arm stay unavailable on the broken layouts when that arm retains no probes. The frozen teachers select the newest match. [Preregistration](w35-d52-multiscale-teacher-overlap-fix-prereg.md)

## Design

Eight held-out seeds, three regimes, and three code loads produced 55,296 probes per arm. Each cell has 1,536 probes. The fits took 846.1 seconds on four workers on Host R WSL1 Ubuntu. All three banks hold 16 slots outside a 24-byte window. The base model has 42,646 parameters. Each reader has 32,898 parameters, so the multi-scale reader matches the carried reader and the context reader with no extra tensors. The writer adds none. Context surprise cutoffs were 2.965 to 2.972. The multi-scale admission cutoffs were 0.270 to 0.271, and the profile gaps were 0.148 to 0.151. Every seed admitted 4 byte types and kept 26 witness bytes. An offer scores 1 only when the byte is in that cluster and one of the four preceding bytes is a witness. Overlap used for the newest-match rule zeros rarity outside the witness set. Slot indexes are cast to signed integers before subtraction. Among matching slots, attention ranks by position with a margin larger than the clipped cosine scale.

Holm uses paired within-seed rates of `w35_multiscale_kv` minus each baseline, with seven degrees of freedom. Recall, unrestricted recall, recall given a hit, and retention are families of 72. The code-write family has 12 tests. An unavailable conditional contrast stays in its family with a placeholder raw p-value of 1.0 and therefore ranks last; the published row has no p-value. Pooled count ratios match the seed means for recall and retention because every seed has 192 probes in a cell. The tables below use the pooled ratios. Conditional recall pools correct hits over hits.

The runner fsynced all eight rows to `/var/tmp/tmt-w35-d52-multiscale-fix/held_out.rows.jsonl`, sorted the reloaded journal by seed, and published `/var/tmp/tmt-w35-d52-multiscale-fix/held_out.json` only after the frozen contrast functions agreed. No seed was refit.

## Adjacent control

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 23.44% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 25.13% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 97.98% (1505/1536) | 97.98% | 97.98% | 100.00% (1505 hits) |
| revised | context | 2.47% (38/1536) | 29.17% | 2.60% | 100.00% (38 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 25.26% | 0.39% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 24.74% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 24.93% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 97.92% (1504/1536) | 97.92% | 97.92% | 100.00% (1504 hits) |
| revised | context | 3.19% (49/1536) | 28.65% | 3.12% | 100.00% (49 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 25.39% | 0.46% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0/98386 (0.00%); context 3724/98386 (3.79%); multi 0/98386 (0.00%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 24.02% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 25.26% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 97.79% (1502/1536) | 97.79% | 97.79% | 100.00% (1502 hits) |
| revised | context | 1.56% (24/1536) | 28.06% | 1.82% | 100.00% (24 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 25.33% | 0.26% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0/193334 (0.00%); context 7975/193334 (4.12%); multi 0/193334 (0.00%).

## Broken adjacency, multi-byte separators

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 25.20% | 0.00% | — |
| K8 | context | 47.85% (735/1536) | 60.16% | 20.70% | 96.87% (735 hits) |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 25.59% | 0.00% | — |
| K16 | context | 29.88% (459/1536) | 47.27% | 23.05% | 99.35% (459 hits) |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 27.21% | 0.00% | — |
| revised | context | 37.17% (571/1536) | 49.61% | 16.60% | 97.72% (571 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 24.87% | 0.00% | — |
| unrevised | context | 32.03% (492/1536) | 48.89% | 17.45% | 99.59% (492 hits) |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 25.52% | 0.00% | — |
| K8 | context | 47.85% (735/1536) | 60.22% | 20.83% | 96.87% (735 hits) |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 25.59% | 0.00% | — |
| K16 | context | 29.82% (458/1536) | 47.20% | 22.98% | 99.34% (458 hits) |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 25.33% | 0.00% | — |
| revised | context | 37.11% (570/1536) | 49.54% | 16.67% | 97.37% (570 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 24.09% | 0.00% | — |
| unrevised | context | 31.97% (491/1536) | 48.24% | 17.77% | 99.80% (491 hits) |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 393/141424 (0.28%); context 2531/141424 (1.79%); multi 0/141424 (0.00%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 23.89% | 0.00% | — |
| K8 | context | 47.85% (735/1536) | 60.16% | 20.70% | 96.87% (735 hits) |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 25.59% | 0.00% | — |
| K16 | context | 29.88% (459/1536) | 47.20% | 23.11% | 99.35% (459 hits) |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 25.78% | 0.00% | — |
| revised | context | 36.91% (567/1536) | 49.22% | 16.15% | 97.71% (567 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.00% | 0.00% | — |
| unrevised | context | 31.71% (487/1536) | 48.44% | 17.64% | 99.59% (487 hits) |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 1076/273093 (0.39%); context 4710/273093 (1.72%); multi 0/273093 (0.00%).

## Broken adjacency, lexical overlap

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 26.50% | 0.00% | — |
| K8 | context | 48.50% (745/1536) | 59.77% | 20.77% | 97.45% (745 hits) |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 24.22% | 0.00% | — |
| K16 | context | 28.91% (444/1536) | 46.74% | 21.61% | 100.00% (444 hits) |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 25.00% | 0.00% | — |
| revised | context | 36.72% (564/1536) | 49.48% | 16.67% | 98.58% (564 hits) |
| revised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 24.67% | 0.00% | — |
| unrevised | context | 33.92% (521/1536) | 50.59% | 17.12% | 99.42% (521 hits) |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 24.87% | 0.00% | — |
| K8 | context | 37.50% (576/1536) | 52.60% | 18.82% | 97.92% (576 hits) |
| K8 | multi | 99.61% (1530/1536) | 99.67% | 99.67% | 99.87% (1530 hits) |
| K16 | carried | 0.00% (0/1536) | 25.07% | 0.00% | — |
| K16 | context | 26.89% (413/1536) | 44.47% | 23.96% | 100.00% (413 hits) |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 25.59% | 0.00% | — |
| revised | context | 31.71% (487/1536) | 47.07% | 18.82% | 99.38% (487 hits) |
| revised | multi | 99.87% (1534/1536) | 99.87% | 99.87% | 100.00% (1534 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.20% | 0.00% | — |
| unrevised | context | 30.01% (461/1536) | 46.03% | 20.25% | 99.78% (461 hits) |
| unrevised | multi | 99.61% (1530/1536) | 99.48% | 99.48% | 99.80% (1530 hits) |

Code writes: carried 4019/111500 (3.60%); context 47262/111500 (42.39%); multi 758/111500 (0.68%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 26.17% | 0.00% | — |
| K8 | context | 31.25% (480/1536) | 48.76% | 20.12% | 97.50% (480 hits) |
| K8 | multi | 99.61% (1530/1536) | 99.09% | 99.09% | 99.28% (1530 hits) |
| K16 | carried | 0.00% (0/1536) | 24.09% | 0.00% | — |
| K16 | context | 24.54% (377/1536) | 42.84% | 23.76% | 98.41% (377 hits) |
| K16 | multi | 99.74% (1532/1536) | 99.54% | 99.54% | 99.80% (1532 hits) |
| revised | carried | 0.00% (0/1536) | 24.67% | 0.00% | — |
| revised | context | 29.62% (455/1536) | 44.86% | 20.70% | 99.34% (455 hits) |
| revised | multi | 99.67% (1531/1536) | 99.28% | 99.28% | 99.48% (1531 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.78% | 0.00% | — |
| unrevised | context | 27.80% (427/1536) | 46.22% | 20.57% | 99.77% (427 hits) |
| unrevised | multi | 99.54% (1529/1536) | 99.09% | 99.09% | 99.48% (1529 hits) |

Code writes: carried 8736/238909 (3.66%); context 95480/238909 (39.97%); multi 1672/238909 (0.70%).

## Paired contrasts

Differences are `w35_multiscale_kv` minus the named baseline. `n` is the number of seeds with both rates defined. Unavailable rows stayed in the Holm family through a placeholder raw p-value of 1.

### `bank_hit`

| Regime | Load | Cell | Baseline | n | Diff | 95% CI low | 95% CI high | p raw | Holm rank | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.00 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 64 | 1 |
| adjacent | 0.00 | K8 | context | 8 | 1 | 1 | 1 | 0 | 1 | 0 |
| adjacent | 0.00 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 65 | 1 |
| adjacent | 0.00 | K16 | context | 8 | 1 | 1 | 1 | 0 | 2 | 0 |
| adjacent | 0.00 | revised | carried | 8 | 0.02018229166666664 | 0.008676664883029515 | 0.03168791845030378 | 0.004306694383594635 | 63 | 0.04306694383594635 |
| adjacent | 0.00 | revised | context | 8 | 0.9752604166666667 | 0.9701878390635473 | 0.9803329942697862 | 6.578868126940193e-17 | 34 | 2.587110625844016e-15 |
| adjacent | 0.00 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 66 | 1 |
| adjacent | 0.00 | unrevised | context | 8 | 1 | 1 | 1 | 0 | 3 | 0 |
| adjacent | 0.15 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 67 | 1 |
| adjacent | 0.15 | K8 | context | 8 | 1 | 1 | 1 | 0 | 4 | 0 |
| adjacent | 0.15 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 68 | 1 |
| adjacent | 0.15 | K16 | context | 8 | 1 | 1 | 1 | 0 | 5 | 0 |
| adjacent | 0.15 | revised | carried | 8 | 0.02083333333333334 | 0.01277078153046719 | 0.02889588513619949 | 0.0004862204375522644 | 62 | 0.005348424813074909 |
| adjacent | 0.15 | revised | context | 8 | 0.9680989583333334 | 0.9626716870552717 | 0.973526229611395 | 1.111781659233909e-16 | 35 | 4.224770305088854e-15 |
| adjacent | 0.15 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 69 | 1 |
| adjacent | 0.15 | unrevised | context | 8 | 1 | 1 | 1 | 0 | 6 | 0 |
| adjacent | 0.40 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 70 | 1 |
| adjacent | 0.40 | K8 | context | 8 | 1 | 1 | 1 | 0 | 7 | 0 |
| adjacent | 0.40 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 71 | 1 |
| adjacent | 0.40 | K16 | context | 8 | 1 | 1 | 1 | 0 | 8 | 0 |
| adjacent | 0.40 | revised | carried | 8 | 0.02213541666666666 | 0.01655436789985824 | 0.02771646543347507 | 3.26055066504065e-05 | 58 | 0.0004890825997560975 |
| adjacent | 0.40 | revised | context | 8 | 0.984375 | 0.9786739149465256 | 0.9900760850534744 | 1.396246517068479e-16 | 36 | 5.166112113153372e-15 |
| adjacent | 0.40 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 72 | 1 |
| adjacent | 0.40 | unrevised | context | 8 | 1 | 1 | 1 | 0 | 9 | 0 |
| nonadjacent_multibyte | 0.00 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 10 | 0 |
| nonadjacent_multibyte | 0.00 | K8 | context | 8 | 0.521484375 | 0.383879865815399 | 0.659088884184601 | 4.386931649570864e-05 | 59 | 0.0006141704309399209 |
| nonadjacent_multibyte | 0.00 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 11 | 0 |
| nonadjacent_multibyte | 0.00 | K16 | context | 8 | 0.701171875 | 0.6734431135972834 | 0.7289006364027166 | 9.605926897447323e-11 | 40 | 3.169955876157617e-09 |
| nonadjacent_multibyte | 0.00 | revised | carried | 8 | 1 | 1 | 1 | 0 | 12 | 0 |
| nonadjacent_multibyte | 0.00 | revised | context | 8 | 0.6282552083333333 | 0.5342323053379033 | 0.7222781113287632 | 9.857095386707813e-07 | 56 | 1.675706215740328e-05 |
| nonadjacent_multibyte | 0.00 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 13 | 0 |
| nonadjacent_multibyte | 0.00 | unrevised | context | 8 | 0.6796875 | 0.6015528172646821 | 0.7578221827353179 | 1.610675575249821e-07 | 53 | 3.347766947717108e-06 |
| nonadjacent_multibyte | 0.15 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 14 | 0 |
| nonadjacent_multibyte | 0.15 | K8 | context | 8 | 0.521484375 | 0.383879865815399 | 0.659088884184601 | 4.386931649570864e-05 | 60 | 0.0006141704309399209 |
| nonadjacent_multibyte | 0.15 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 15 | 0 |
| nonadjacent_multibyte | 0.15 | K16 | context | 8 | 0.7018229166666667 | 0.6737242199525308 | 0.7299216133808026 | 1.046988534364359e-10 | 43 | 3.169955876157617e-09 |
| nonadjacent_multibyte | 0.15 | revised | carried | 8 | 1 | 1 | 1 | 0 | 16 | 0 |
| nonadjacent_multibyte | 0.15 | revised | context | 8 | 0.62890625 | 0.541363185291978 | 0.716449314708022 | 6.004809443447901e-07 | 55 | 1.080865699820622e-05 |
| nonadjacent_multibyte | 0.15 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 17 | 0 |
| nonadjacent_multibyte | 0.15 | unrevised | context | 8 | 0.6803385416666666 | 0.6033584985356175 | 0.7573185847977157 | 1.443856197625034e-07 | 51 | 3.176483634775074e-06 |
| nonadjacent_multibyte | 0.40 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 18 | 0 |
| nonadjacent_multibyte | 0.40 | K8 | context | 8 | 0.521484375 | 0.383879865815399 | 0.659088884184601 | 4.386931649570864e-05 | 61 | 0.0006141704309399209 |
| nonadjacent_multibyte | 0.40 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 19 | 0 |
| nonadjacent_multibyte | 0.40 | K16 | context | 8 | 0.701171875 | 0.6734431135972834 | 0.7289006364027166 | 9.605926897447323e-11 | 41 | 3.169955876157617e-09 |
| nonadjacent_multibyte | 0.40 | revised | carried | 8 | 1 | 1 | 1 | 0 | 20 | 0 |
| nonadjacent_multibyte | 0.40 | revised | context | 8 | 0.630859375 | 0.5446982200195983 | 0.7170205299804017 | 5.271036590780601e-07 | 54 | 1.001496952248314e-05 |
| nonadjacent_multibyte | 0.40 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 21 | 0 |
| nonadjacent_multibyte | 0.40 | unrevised | context | 8 | 0.6829427083333334 | 0.6075446460873116 | 0.7583407705793551 | 1.218448542111736e-07 | 50 | 2.802431646856992e-06 |
| nonadjacent_lexical_overlap | 0.00 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 22 | 0 |
| nonadjacent_lexical_overlap | 0.00 | K8 | context | 8 | 0.5149739583333334 | 0.4045376596293265 | 0.6254102570373402 | 1.119565918213495e-05 | 57 | 0.0001791305469141591 |
| nonadjacent_lexical_overlap | 0.00 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 23 | 0 |
| nonadjacent_lexical_overlap | 0.00 | K16 | context | 8 | 0.7109375 | 0.6833004648208545 | 0.7385745351791455 | 8.521314600322257e-11 | 39 | 2.897246964109567e-09 |
| nonadjacent_lexical_overlap | 0.00 | revised | carried | 8 | 1 | 1 | 1 | 0 | 24 | 0 |
| nonadjacent_lexical_overlap | 0.00 | revised | context | 8 | 0.6328125 | 0.5601749188791949 | 0.7054500811208051 | 1.594174737008147e-07 | 52 | 3.347766947717108e-06 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 25 | 0 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | context | 8 | 0.6608072916666667 | 0.6152914969212633 | 0.7063230864120702 | 4.613702136829812e-09 | 48 | 1.153425534207453e-07 |
| nonadjacent_lexical_overlap | 0.15 | K8 | carried | 8 | 0.99609375 | 0.9940781120492834 | 0.9981093879507166 | 8.876044695940256e-20 | 28 | 4.009034989788879e-18 |
| nonadjacent_lexical_overlap | 0.15 | K8 | context | 8 | 0.62109375 | 0.5540504279854601 | 0.6881370720145399 | 1.042939299903506e-07 | 49 | 2.503054319768414e-06 |
| nonadjacent_lexical_overlap | 0.15 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 26 | 0 |
| nonadjacent_lexical_overlap | 0.15 | K16 | context | 8 | 0.7311197916666666 | 0.7107047189979211 | 0.7515348643354122 | 8.430604654779437e-12 | 37 | 3.035017675720597e-10 |
| nonadjacent_lexical_overlap | 0.15 | revised | carried | 8 | 0.9986979166666666 | 0.9966822787159501 | 1.000713554617383 | 8.71529345606278e-20 | 27 | 4.009034989788879e-18 |
| nonadjacent_lexical_overlap | 0.15 | revised | context | 8 | 0.681640625 | 0.6351824657589055 | 0.7280987842410945 | 4.286972629448074e-09 | 47 | 1.114612883656499e-07 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | carried | 8 | 0.99609375 | 0.9922340971731232 | 0.9999534028268768 | 8.378205668532715e-18 | 31 | 3.51884638078374e-16 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | context | 8 | 0.6959635416666666 | 0.6643977246419572 | 0.727529358691376 | 2.502527057758194e-10 | 44 | 7.257328467498762e-09 |
| nonadjacent_lexical_overlap | 0.40 | K8 | carried | 8 | 0.99609375 | 0.9915866465241695 | 1.000600853475831 | 2.480771655084043e-17 | 32 | 1.017116378584458e-15 |
| nonadjacent_lexical_overlap | 0.40 | K8 | context | 8 | 0.68359375 | 0.6410738208487879 | 0.7261136791512121 | 2.267109814452554e-09 | 46 | 6.121196499021896e-08 |
| nonadjacent_lexical_overlap | 0.40 | K16 | carried | 8 | 0.9973958333333334 | 0.9941043103430369 | 1.00068735632363 | 2.723498915250317e-18 | 29 | 1.198339522710139e-16 |
| nonadjacent_lexical_overlap | 0.40 | K16 | context | 8 | 0.751953125 | 0.7300036390460178 | 0.7739026109539822 | 1.149833135418113e-11 | 38 | 4.024415973963394e-10 |
| nonadjacent_lexical_overlap | 0.40 | revised | carried | 8 | 0.9967447916666666 | 0.9915730663620163 | 1.001916516971317 | 6.46777656461004e-17 | 33 | 2.587110625844016e-15 |
| nonadjacent_lexical_overlap | 0.40 | revised | context | 8 | 0.7005208333333334 | 0.6661563244335128 | 0.7348853422331539 | 4.327123465686018e-10 | 45 | 1.211594570392085e-08 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | carried | 8 | 0.9954427083333334 | 0.9918089653412936 | 0.9990764513253731 | 5.518019722448609e-18 | 30 | 2.372748480652902e-16 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | context | 8 | 0.7174479166666666 | 0.6889662558263242 | 0.7459295775070091 | 9.867373016531875e-11 | 42 | 3.169955876157617e-09 |

### `recall`

| Regime | Load | Cell | Baseline | n | Diff | 95% CI low | 95% CI high | p raw | Holm rank | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.00 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 64 | 1 |
| adjacent | 0.00 | K8 | context | 8 | 0.765625 | 0.7352786574587604 | 0.7959713425412396 | 9.759265827624095e-11 | 34 | 3.806113672773397e-09 |
| adjacent | 0.00 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 65 | 1 |
| adjacent | 0.00 | K16 | context | 8 | 0.7486979166666667 | 0.7347817404938726 | 0.7626140928394609 | 4.890452182560917e-13 | 9 | 3.137526972112986e-11 |
| adjacent | 0.00 | revised | carried | 8 | 0.02018229166666664 | 0.008676664883029515 | 0.03168791845030378 | 0.004306694383594635 | 63 | 0.04306694383594635 |
| adjacent | 0.00 | revised | context | 8 | 0.7083333333333334 | 0.6734991282654292 | 0.7431675384012375 | 4.402841343134694e-10 | 37 | 1.58502288352849e-08 |
| adjacent | 0.00 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 66 | 1 |
| adjacent | 0.00 | unrevised | context | 8 | 0.7473958333333334 | 0.7251932969106164 | 0.7695983697560503 | 1.299905399574542e-11 | 25 | 6.239545917957802e-10 |
| adjacent | 0.15 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 67 | 1 |
| adjacent | 0.15 | K8 | context | 8 | 0.7526041666666666 | 0.7287548168061018 | 0.7764535165272315 | 2.042265236812872e-11 | 26 | 9.598646613020496e-10 |
| adjacent | 0.15 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 68 | 1 |
| adjacent | 0.15 | K16 | context | 8 | 0.7506510416666667 | 0.7252148407223881 | 0.7760872426109454 | 3.262860044591717e-11 | 29 | 1.435658419620355e-09 |
| adjacent | 0.15 | revised | carried | 8 | 0.02083333333333334 | 0.01277078153046719 | 0.02889588513619949 | 0.0004862204375522644 | 62 | 0.005348424813074909 |
| adjacent | 0.15 | revised | context | 8 | 0.7135416666666666 | 0.682928733272042 | 0.7441546000612913 | 1.697186314051804e-10 | 35 | 6.449307993396855e-09 |
| adjacent | 0.15 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 69 | 1 |
| adjacent | 0.15 | unrevised | context | 8 | 0.74609375 | 0.7198904566406851 | 0.7722970433593149 | 4.190759490773008e-11 | 32 | 1.718211391216933e-09 |
| adjacent | 0.40 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 70 | 1 |
| adjacent | 0.40 | K8 | context | 8 | 0.759765625 | 0.7350860608650127 | 0.7844451891349873 | 2.428071636550009e-11 | 28 | 1.092632236447504e-09 |
| adjacent | 0.40 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 71 | 1 |
| adjacent | 0.40 | K16 | context | 8 | 0.7473958333333334 | 0.7326756950217209 | 0.7621159716449458 | 7.333524894143494e-13 | 11 | 4.589382406610793e-11 |
| adjacent | 0.40 | revised | carried | 8 | 0.02213541666666666 | 0.01655436789985824 | 0.02771646543347507 | 3.26055066504065e-05 | 61 | 0.000391266079804878 |
| adjacent | 0.40 | revised | context | 8 | 0.7194010416666667 | 0.6943944011228748 | 0.7444076822104587 | 3.899311624557808e-11 | 31 | 1.655020696431001e-09 |
| adjacent | 0.40 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 72 | 1 |
| adjacent | 0.40 | unrevised | context | 8 | 0.7467447916666667 | 0.7270042272603222 | 0.7664853560730113 | 5.748707224694428e-12 | 22 | 2.931840684594158e-10 |
| nonadjacent_multibyte | 0.00 | K8 | carried | 8 | 0.748046875 | 0.732101238037639 | 0.763992511962361 | 1.275449462952308e-12 | 14 | 7.525151831418619e-11 |
| nonadjacent_multibyte | 0.00 | K8 | context | 8 | 0.3984375 | 0.3016588874430955 | 0.4952161125569045 | 2.552833543787911e-05 | 58 | 0.0003829250315681866 |
| nonadjacent_multibyte | 0.00 | K16 | carried | 8 | 0.744140625 | 0.7336186859917635 | 0.7546625640082365 | 7.214187716462283e-14 | 1 | 5.194215155852844e-12 |
| nonadjacent_multibyte | 0.00 | K16 | context | 8 | 0.52734375 | 0.493635758186577 | 0.561051741813423 | 2.741699475917245e-09 | 41 | 8.773438322935184e-08 |
| nonadjacent_multibyte | 0.00 | revised | carried | 8 | 0.7278645833333333 | 0.7114481639782548 | 0.7442810026884117 | 1.893106229558443e-12 | 17 | 1.060139488552728e-10 |
| nonadjacent_multibyte | 0.00 | revised | context | 8 | 0.50390625 | 0.4482050637944597 | 0.5596074362055402 | 1.228933089895753e-07 | 55 | 2.212079561812356e-06 |
| nonadjacent_multibyte | 0.00 | unrevised | carried | 8 | 0.7513020833333334 | 0.7294996253810945 | 0.7731045412855723 | 1.103703793924433e-11 | 23 | 5.518518969622164e-10 |
| nonadjacent_multibyte | 0.00 | unrevised | context | 8 | 0.5110677083333334 | 0.4576659811122734 | 0.5644694355543933 | 8.329760433468686e-08 | 53 | 1.717420895167685e-06 |
| nonadjacent_multibyte | 0.15 | K8 | carried | 8 | 0.7447916666666666 | 0.7320436529415897 | 0.7575396803917436 | 2.746621138541672e-13 | 5 | 1.867702374208337e-11 |
| nonadjacent_multibyte | 0.15 | K8 | context | 8 | 0.3977864583333334 | 0.3011496331935972 | 0.4944232834730695 | 2.555673197553042e-05 | 59 | 0.0003829250315681866 |
| nonadjacent_multibyte | 0.15 | K16 | carried | 8 | 0.744140625 | 0.7257496544981016 | 0.7625315955018984 | 3.589672860393981e-12 | 19 | 1.93842334461275e-10 |
| nonadjacent_multibyte | 0.15 | K16 | context | 8 | 0.5279947916666666 | 0.493165446620421 | 0.5628241367129123 | 3.414357749370825e-09 | 42 | 1.058450902304956e-07 |
| nonadjacent_multibyte | 0.15 | revised | carried | 8 | 0.7467447916666666 | 0.7342245590100999 | 0.7592650243232334 | 2.377093052276885e-13 | 4 | 1.640194206071051e-11 |
| nonadjacent_multibyte | 0.15 | revised | context | 8 | 0.5045572916666666 | 0.4505503549662168 | 0.5585642283671165 | 9.839400129137541e-08 | 54 | 1.869486024536133e-06 |
| nonadjacent_multibyte | 0.15 | unrevised | carried | 8 | 0.7591145833333334 | 0.7453944194321834 | 0.7728347472344833 | 4.020235849444778e-13 | 7 | 2.653355660633554e-11 |
| nonadjacent_multibyte | 0.15 | unrevised | context | 8 | 0.517578125 | 0.4649684299588176 | 0.5701878200411824 | 6.881809934470111e-08 | 51 | 1.513998185583424e-06 |
| nonadjacent_multibyte | 0.40 | K8 | carried | 8 | 0.7610677083333334 | 0.7497999496437571 | 0.7723354670229097 | 9.953348310435627e-14 | 2 | 7.066877300409295e-12 |
| nonadjacent_multibyte | 0.40 | K8 | context | 8 | 0.3984375 | 0.3014073325023611 | 0.4954676674976389 | 2.596748355856958e-05 | 60 | 0.0003829250315681866 |
| nonadjacent_multibyte | 0.40 | K16 | carried | 8 | 0.744140625 | 0.7225018339258781 | 0.7657794160741219 | 1.119583558811204e-11 | 24 | 5.518518969622164e-10 |
| nonadjacent_multibyte | 0.40 | K16 | context | 8 | 0.5279947916666666 | 0.493165446620421 | 0.5628241367129123 | 3.414357749370825e-09 | 43 | 1.058450902304956e-07 |
| nonadjacent_multibyte | 0.40 | revised | carried | 8 | 0.7421875 | 0.7284180714380053 | 0.7559569285619947 | 4.826964572481518e-13 | 8 | 3.137526972112986e-11 |
| nonadjacent_multibyte | 0.40 | revised | context | 8 | 0.5078125 | 0.4548916066829412 | 0.5607333933170588 | 8.178194738893739e-08 | 52 | 1.717420895167685e-06 |
| nonadjacent_multibyte | 0.40 | unrevised | carried | 8 | 0.75 | 0.7338748963942677 | 0.7661251036057323 | 1.354401077410382e-12 | 15 | 7.855526248980217e-11 |
| nonadjacent_multibyte | 0.40 | unrevised | context | 8 | 0.515625 | 0.4700163195722042 | 0.5612336804277958 | 2.625813157305474e-08 | 48 | 6.780065253997735e-07 |
| nonadjacent_lexical_overlap | 0.00 | K8 | carried | 8 | 0.7350260416666666 | 0.7169320185538802 | 0.753120064779453 | 3.491744626721583e-12 | 18 | 1.920459544696871e-10 |
| nonadjacent_lexical_overlap | 0.00 | K8 | context | 8 | 0.40234375 | 0.3235617815372991 | 0.4811257184627009 | 6.093573359279952e-06 | 57 | 9.749717374847923e-05 |
| nonadjacent_lexical_overlap | 0.00 | K16 | carried | 8 | 0.7578125 | 0.746410329893051 | 0.769214670106949 | 1.114391016665471e-13 | 3 | 7.800737116658297e-12 |
| nonadjacent_lexical_overlap | 0.00 | K16 | context | 8 | 0.5325520833333334 | 0.4965892760982089 | 0.5685148905684578 | 4.019653402950835e-09 | 45 | 1.125502952826234e-07 |
| nonadjacent_lexical_overlap | 0.00 | revised | carried | 8 | 0.75 | 0.7239782259496373 | 0.7760217740503627 | 3.848885340537212e-11 | 30 | 1.655020696431001e-09 |
| nonadjacent_lexical_overlap | 0.00 | revised | context | 8 | 0.5052083333333334 | 0.4462817976095542 | 0.5641348690571125 | 1.780331689421425e-07 | 56 | 3.026563872016422e-06 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | carried | 8 | 0.7532552083333334 | 0.7380041398152225 | 0.7685062768514442 | 8.897211059032416e-13 | 13 | 5.33832663541945e-11 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | context | 8 | 0.494140625 | 0.4547496407686496 | 0.5335316092313505 | 1.275137011286404e-08 | 46 | 3.442869930473291e-07 |
| nonadjacent_lexical_overlap | 0.15 | K8 | carried | 8 | 0.748046875 | 0.7329744488798863 | 0.7631193011201137 | 8.600706505853631e-13 | 12 | 5.246430968570715e-11 |
| nonadjacent_lexical_overlap | 0.15 | K8 | context | 8 | 0.470703125 | 0.4251575862261024 | 0.5162486637738977 | 4.893108729808806e-08 | 50 | 1.125415007856025e-06 |
| nonadjacent_lexical_overlap | 0.15 | K16 | carried | 8 | 0.7493489583333334 | 0.7308112978067318 | 0.7678866188599349 | 3.61410822656774e-12 | 20 | 1.93842334461275e-10 |
| nonadjacent_lexical_overlap | 0.15 | K16 | context | 8 | 0.5553385416666667 | 0.5268390556482947 | 0.5838380276850388 | 5.928530410494297e-10 | 39 | 2.015700339568061e-08 |
| nonadjacent_lexical_overlap | 0.15 | revised | carried | 8 | 0.7428385416666666 | 0.7237963628498424 | 0.7618807204834909 | 4.635372331113987e-12 | 21 | 2.410393612179273e-10 |
| nonadjacent_lexical_overlap | 0.15 | revised | context | 8 | 0.5279947916666667 | 0.4775400547372625 | 0.578449528596071 | 4.487310871558338e-08 | 49 | 1.076954609174001e-06 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | carried | 8 | 0.7428385416666666 | 0.7262273531081465 | 0.7594497302251868 | 1.782947701031886e-12 | 16 | 1.016280189588175e-10 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | context | 8 | 0.5345052083333333 | 0.5101015563238822 | 0.5589088603427843 | 2.620830435423915e-10 | 36 | 9.697072611068485e-09 |
| nonadjacent_lexical_overlap | 0.40 | K8 | carried | 8 | 0.7291666666666666 | 0.7148192505816237 | 0.7435140827517096 | 7.284733978747291e-13 | 10 | 4.589382406610793e-11 |
| nonadjacent_lexical_overlap | 0.40 | K8 | context | 8 | 0.5032552083333334 | 0.469773971411926 | 0.5367364452547407 | 3.622981536028477e-09 | 44 | 1.058450902304956e-07 |
| nonadjacent_lexical_overlap | 0.40 | K16 | carried | 8 | 0.7545572916666666 | 0.7305452422933625 | 0.7785693410399708 | 2.103232959285802e-11 | 27 | 9.674871612714691e-10 |
| nonadjacent_lexical_overlap | 0.40 | K16 | context | 8 | 0.5670572916666667 | 0.5384156035877821 | 0.5956989797455514 | 5.305585340035021e-10 | 38 | 1.856954869012257e-08 |
| nonadjacent_lexical_overlap | 0.40 | revised | carried | 8 | 0.74609375 | 0.7331873697838774 | 0.7590001302161226 | 2.95809093957037e-13 | 6 | 1.981920929512148e-11 |
| nonadjacent_lexical_overlap | 0.40 | revised | context | 8 | 0.5442708333333333 | 0.4961762869931163 | 0.5923653796735502 | 2.607717405383744e-08 | 47 | 6.780065253997735e-07 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | carried | 8 | 0.7330729166666666 | 0.7065613386625607 | 0.7595844946707726 | 5.14337855754143e-11 | 33 | 2.057351423016572e-09 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | context | 8 | 0.5286458333333334 | 0.4969035351431353 | 0.5603881315235314 | 1.772842188335842e-09 | 40 | 5.850379221508279e-08 |

### `unrestricted_recall`

| Regime | Load | Cell | Baseline | n | Diff | 95% CI low | 95% CI high | p raw | Holm rank | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.00 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 64 | 1 |
| adjacent | 0.00 | K8 | context | 8 | 1 | 1 | 1 | 0 | 1 | 0 |
| adjacent | 0.00 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 65 | 1 |
| adjacent | 0.00 | K16 | context | 8 | 1 | 1 | 1 | 0 | 2 | 0 |
| adjacent | 0.00 | revised | carried | 8 | 0.02018229166666664 | 0.008676664883029515 | 0.03168791845030378 | 0.004306694383594635 | 63 | 0.04306694383594635 |
| adjacent | 0.00 | revised | context | 8 | 0.9739583333333334 | 0.9687539785232608 | 0.9791626881434059 | 7.946530674812565e-17 | 34 | 3.0991469631769e-15 |
| adjacent | 0.00 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 66 | 1 |
| adjacent | 0.00 | unrevised | context | 8 | 0.99609375 | 0.9922340971731232 | 0.9999534028268768 | 8.378205668532715e-18 | 28 | 3.770192550839722e-16 |
| adjacent | 0.15 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 67 | 1 |
| adjacent | 0.15 | K8 | context | 8 | 1 | 1 | 1 | 0 | 3 | 0 |
| adjacent | 0.15 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 68 | 1 |
| adjacent | 0.15 | K16 | context | 8 | 1 | 1 | 1 | 0 | 4 | 0 |
| adjacent | 0.15 | revised | carried | 8 | 0.02083333333333334 | 0.01277078153046719 | 0.02889588513619949 | 0.0004862204375522644 | 62 | 0.005348424813074909 |
| adjacent | 0.15 | revised | context | 8 | 0.96875 | 0.9640950835462599 | 0.9734049164537401 | 3.778351845122738e-17 | 30 | 1.624691293402777e-15 |
| adjacent | 0.15 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 69 | 1 |
| adjacent | 0.15 | unrevised | context | 8 | 0.9954427083333333 | 0.992652183949929 | 0.9982332327167375 | 8.691881501141272e-19 | 26 | 4.085184305536398e-17 |
| adjacent | 0.40 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 70 | 1 |
| adjacent | 0.40 | K8 | context | 8 | 1 | 1 | 1 | 0 | 5 | 0 |
| adjacent | 0.40 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 71 | 1 |
| adjacent | 0.40 | K16 | context | 8 | 1 | 1 | 1 | 0 | 6 | 0 |
| adjacent | 0.40 | revised | carried | 8 | 0.02213541666666666 | 0.01655436789985824 | 0.02771646543347507 | 3.26055066504065e-05 | 61 | 0.000391266079804878 |
| adjacent | 0.40 | revised | context | 8 | 0.9817708333333334 | 0.9760697482798589 | 0.9874719183868078 | 1.42237774584371e-16 | 35 | 5.405035434206097e-15 |
| adjacent | 0.40 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 72 | 1 |
| adjacent | 0.40 | unrevised | context | 8 | 0.9973958333333334 | 0.9941043103430369 | 1.00068735632363 | 2.723498915250317e-18 | 27 | 1.252809501015146e-16 |
| nonadjacent_multibyte | 0.00 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 7 | 0 |
| nonadjacent_multibyte | 0.00 | K8 | context | 8 | 0.79296875 | 0.6596773082964287 | 0.9262601917035713 | 2.174100946546579e-06 | 60 | 3.034310325012231e-05 |
| nonadjacent_multibyte | 0.00 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 8 | 0 |
| nonadjacent_multibyte | 0.00 | K16 | context | 8 | 0.76953125 | 0.6930166138968376 | 0.8460458861031624 | 5.908071616576379e-08 | 47 | 1.569012790772046e-06 |
| nonadjacent_multibyte | 0.00 | revised | carried | 8 | 1 | 1 | 1 | 0 | 9 | 0 |
| nonadjacent_multibyte | 0.00 | revised | context | 8 | 0.833984375 | 0.7484859169448838 | 0.9194828330551162 | 7.300939656211429e-08 | 50 | 1.679216120928629e-06 |
| nonadjacent_multibyte | 0.00 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 10 | 0 |
| nonadjacent_multibyte | 0.00 | unrevised | context | 8 | 0.8255208333333333 | 0.7336820331494593 | 0.9173596335172072 | 1.28454645169886e-07 | 54 | 2.484852912170866e-06 |
| nonadjacent_multibyte | 0.15 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 11 | 0 |
| nonadjacent_multibyte | 0.15 | K8 | context | 8 | 0.7916666666666666 | 0.6586549234569168 | 0.9246784098764165 | 2.16736451786588e-06 | 59 | 3.034310325012231e-05 |
| nonadjacent_multibyte | 0.15 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 12 | 0 |
| nonadjacent_multibyte | 0.15 | K16 | context | 8 | 0.7701822916666666 | 0.6943901055903233 | 0.8459744777430099 | 5.500121274948037e-08 | 46 | 1.569012790772046e-06 |
| nonadjacent_multibyte | 0.15 | revised | carried | 8 | 1 | 1 | 1 | 0 | 13 | 0 |
| nonadjacent_multibyte | 0.15 | revised | context | 8 | 0.8333333333333334 | 0.7514411938710666 | 0.9152254727956002 | 5.447100642110305e-08 | 45 | 1.569012790772046e-06 |
| nonadjacent_multibyte | 0.15 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 14 | 0 |
| nonadjacent_multibyte | 0.15 | unrevised | context | 8 | 0.822265625 | 0.7318703864326028 | 0.9126608635673972 | 1.183263291509936e-07 | 52 | 2.484852912170866e-06 |
| nonadjacent_multibyte | 0.40 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 15 | 0 |
| nonadjacent_multibyte | 0.40 | K8 | context | 8 | 0.79296875 | 0.6611279481070694 | 0.9248095518929306 | 2.018426993708535e-06 | 58 | 3.027640490562802e-05 |
| nonadjacent_multibyte | 0.40 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 16 | 0 |
| nonadjacent_multibyte | 0.40 | K16 | context | 8 | 0.7688802083333334 | 0.6911299517420504 | 0.8466304649246164 | 6.639773527754635e-08 | 49 | 1.593545646661112e-06 |
| nonadjacent_multibyte | 0.40 | revised | carried | 8 | 1 | 1 | 1 | 0 | 17 | 0 |
| nonadjacent_multibyte | 0.40 | revised | context | 8 | 0.8385416666666667 | 0.7551419823242946 | 0.9219413510090388 | 5.919527282094024e-08 | 48 | 1.569012790772046e-06 |
| nonadjacent_multibyte | 0.40 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 18 | 0 |
| nonadjacent_multibyte | 0.40 | unrevised | context | 8 | 0.8235677083333334 | 0.7326049504056226 | 0.9145304662610442 | 1.222104502428929e-07 | 53 | 2.484852912170866e-06 |
| nonadjacent_lexical_overlap | 0.00 | K8 | carried | 8 | 1 | 1 | 1 | 0 | 19 | 0 |
| nonadjacent_lexical_overlap | 0.00 | K8 | context | 8 | 0.7923177083333334 | 0.6648070326241624 | 0.9198283840425043 | 1.617492829011635e-06 | 57 | 2.587988526418617e-05 |
| nonadjacent_lexical_overlap | 0.00 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 20 | 0 |
| nonadjacent_lexical_overlap | 0.00 | K16 | context | 8 | 0.7838541666666667 | 0.7153620100579247 | 0.8523463232754088 | 2.412262675399151e-08 | 41 | 7.719240561277283e-07 |
| nonadjacent_lexical_overlap | 0.00 | revised | carried | 8 | 1 | 1 | 1 | 0 | 21 | 0 |
| nonadjacent_lexical_overlap | 0.00 | revised | context | 8 | 0.8333333333333334 | 0.7467156065680365 | 0.9199510600986303 | 8.031594278924926e-08 | 51 | 1.766950741363484e-06 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | carried | 8 | 1 | 1 | 1 | 0 | 22 | 0 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | context | 8 | 0.8287760416666666 | 0.7543906260254546 | 0.9031614573078787 | 2.905595422023191e-08 | 42 | 9.007345808271893e-07 |
| nonadjacent_lexical_overlap | 0.15 | K8 | carried | 8 | 0.9967447916666666 | 0.9944912399287513 | 0.9989983434045819 | 1.929374288198068e-19 | 25 | 9.260996583350726e-18 |
| nonadjacent_lexical_overlap | 0.15 | K8 | context | 8 | 0.80859375 | 0.6999298624668869 | 0.9172576375331131 | 4.717474607674888e-07 | 56 | 8.019706833047309e-06 |
| nonadjacent_lexical_overlap | 0.15 | K16 | carried | 8 | 1 | 1 | 1 | 0 | 23 | 0 |
| nonadjacent_lexical_overlap | 0.15 | K16 | context | 8 | 0.7604166666666666 | 0.6964221456577888 | 0.8244111876755444 | 1.858446846736907e-08 | 40 | 6.132874594231794e-07 |
| nonadjacent_lexical_overlap | 0.15 | revised | carried | 8 | 0.9986979166666666 | 0.9966822787159501 | 1.000713554617383 | 8.71529345606278e-20 | 24 | 4.270493793470762e-18 |
| nonadjacent_lexical_overlap | 0.15 | revised | context | 8 | 0.810546875 | 0.7309717113162534 | 0.8901220386837466 | 5.410388933696709e-08 | 44 | 1.569012790772046e-06 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | carried | 8 | 0.9947916666666666 | 0.9901367502129266 | 0.9994465831204067 | 3.138061525970498e-17 | 29 | 1.380747071427019e-15 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | context | 8 | 0.7923177083333334 | 0.7322333249888403 | 0.8524020916778264 | 9.011200699682998e-09 | 37 | 3.244032251885879e-07 |
| nonadjacent_lexical_overlap | 0.40 | K8 | carried | 8 | 0.9908854166666666 | 0.984838502814517 | 0.9969323305188162 | 2.013490786133113e-16 | 36 | 7.449915908692517e-15 |
| nonadjacent_lexical_overlap | 0.40 | K8 | context | 8 | 0.7897135416666666 | 0.6965879416849459 | 0.8828391416483874 | 1.92005263110713e-07 | 55 | 3.456094735992835e-06 |
| nonadjacent_lexical_overlap | 0.40 | K16 | carried | 8 | 0.9954427083333334 | 0.9905398304307288 | 1.000345586235938 | 4.492032094976516e-17 | 31 | 1.886653479890137e-15 |
| nonadjacent_lexical_overlap | 0.40 | K16 | context | 8 | 0.7578125 | 0.6960580547699697 | 0.8195669452300303 | 1.485929425824373e-08 | 39 | 5.052160047802868e-07 |
| nonadjacent_lexical_overlap | 0.40 | revised | carried | 8 | 0.9928385416666666 | 0.9876668163620163 | 0.998010266971317 | 6.6480163437712e-17 | 33 | 2.65920653750848e-15 |
| nonadjacent_lexical_overlap | 0.40 | revised | context | 8 | 0.7858072916666666 | 0.7137899458043324 | 0.8578246375290008 | 3.358558160963772e-08 | 43 | 1.007567448289131e-06 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | carried | 8 | 0.9908854166666666 | 0.9858128390635472 | 0.995957994269786 | 5.886169165137356e-17 | 32 | 2.413329357706316e-15 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | context | 8 | 0.78515625 | 0.7228885859857361 | 0.8474239140142639 | 1.230234121325875e-08 | 38 | 4.305819424640561e-07 |

### `acc_given_hit`

| Regime | Load | Cell | Baseline | n | Diff | 95% CI low | 95% CI high | p raw | Holm rank | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.00 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 23 | 1 |
| adjacent | 0.00 | K8 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.00 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 25 | 1 |
| adjacent | 0.00 | K16 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.00 | revised | carried | 8 | 0 | 0 | 0 | 1 | 27 | 1 |
| adjacent | 0.00 | revised | context | 8 | 0 | 0 | 0 | 1 | 28 | 1 |
| adjacent | 0.00 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 29 | 1 |
| adjacent | 0.00 | unrevised | context | 0 | — | — | — | — | — | — |
| adjacent | 0.15 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 31 | 1 |
| adjacent | 0.15 | K8 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.15 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 33 | 1 |
| adjacent | 0.15 | K16 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.15 | revised | carried | 8 | 0 | 0 | 0 | 1 | 35 | 1 |
| adjacent | 0.15 | revised | context | 8 | 0 | 0 | 0 | 1 | 36 | 1 |
| adjacent | 0.15 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 37 | 1 |
| adjacent | 0.15 | unrevised | context | 0 | — | — | — | — | — | — |
| adjacent | 0.40 | K8 | carried | 8 | 0 | 0 | 0 | 1 | 39 | 1 |
| adjacent | 0.40 | K8 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.40 | K16 | carried | 8 | 0 | 0 | 0 | 1 | 41 | 1 |
| adjacent | 0.40 | K16 | context | 0 | — | — | — | — | — | — |
| adjacent | 0.40 | revised | carried | 8 | 0 | 0 | 0 | 1 | 43 | 1 |
| adjacent | 0.40 | revised | context | 8 | 0 | 0 | 0 | 1 | 44 | 1 |
| adjacent | 0.40 | unrevised | carried | 8 | 0 | 0 | 0 | 1 | 45 | 1 |
| adjacent | 0.40 | unrevised | context | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.00 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.00 | K8 | context | 8 | 0.03195965475136665 | 0.01188948752942549 | 0.05202982197330782 | 0.007024899105228009 | 6 | 0.4706682400502766 |
| nonadjacent_multibyte | 0.00 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.00 | K16 | context | 8 | 0.006495301271420673 | -0.001056215820852379 | 0.01404681836369372 | 0.08144406109190901 | 11 | 1 |
| nonadjacent_multibyte | 0.00 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.00 | revised | context | 8 | 0.02125031618139565 | 0.009161862850813027 | 0.03333876951197828 | 0.004258865274868706 | 3 | 0.2981205692408094 |
| nonadjacent_multibyte | 0.00 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.00 | unrevised | context | 8 | 0.002961601307189532 | -0.001712959999227444 | 0.007636162613606508 | 0.177772705779041 | 14 | 1 |
| nonadjacent_multibyte | 0.15 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.15 | K8 | context | 8 | 0.03195965475136665 | 0.01188948752942549 | 0.05202982197330782 | 0.007024899105228009 | 7 | 0.4706682400502766 |
| nonadjacent_multibyte | 0.15 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.15 | K16 | context | 8 | 0.006538977022643597 | -0.001068584362561849 | 0.01414653840784904 | 0.08161344919355254 | 13 | 1 |
| nonadjacent_multibyte | 0.15 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.15 | revised | context | 8 | 0.02372824306659022 | 0.00992785059050748 | 0.03752863554267295 | 0.004775028659775538 | 4 | 0.3294769775245121 |
| nonadjacent_multibyte | 0.15 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.15 | unrevised | context | 8 | 0.001736111111111105 | -0.002369139325681852 | 0.005841361547904062 | 0.3506166628202019 | 20 | 1 |
| nonadjacent_multibyte | 0.40 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.40 | K8 | context | 8 | 0.03195965475136665 | 0.01188948752942549 | 0.05202982197330782 | 0.007024899105228009 | 8 | 0.4706682400502766 |
| nonadjacent_multibyte | 0.40 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.40 | K16 | context | 8 | 0.006495301271420673 | -0.001056215820852379 | 0.01404681836369372 | 0.08144406109190901 | 12 | 1 |
| nonadjacent_multibyte | 0.40 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.40 | revised | context | 8 | 0.0210879325847431 | 0.008101371087552786 | 0.03407449408193342 | 0.006376678369109922 | 5 | 0.4336141290994747 |
| nonadjacent_multibyte | 0.40 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_multibyte | 0.40 | unrevised | context | 8 | 0.003813646670789525 | -0.002523214856876066 | 0.01015050819845512 | 0.197716474236204 | 17 | 1 |
| nonadjacent_lexical_overlap | 0.00 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.00 | K8 | context | 8 | 0.02488424387300789 | 0.01230749482424193 | 0.03746099292177385 | 0.002264474804986135 | 1 | 0.1630421859590017 |
| nonadjacent_lexical_overlap | 0.00 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.00 | K16 | context | 8 | 0 | 0 | 0 | 1 | 61 | 1 |
| nonadjacent_lexical_overlap | 0.00 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.00 | revised | context | 8 | 0.0122558582931185 | 0.0009278294582901365 | 0.02358388712794686 | 0.03764484372885827 | 9 | 1 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.00 | unrevised | context | 8 | 0.004794034090909088 | -0.002794948482553994 | 0.01238301666437217 | 0.1788816247163082 | 15 | 1 |
| nonadjacent_lexical_overlap | 0.15 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.15 | K8 | context | 8 | 0.01940396917575118 | 0.008841306165985063 | 0.02996663218551731 | 0.003379952646591095 | 2 | 0.2399766379079677 |
| nonadjacent_lexical_overlap | 0.15 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.15 | K16 | context | 8 | 0 | 0 | 0 | 1 | 66 | 1 |
| nonadjacent_lexical_overlap | 0.15 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.15 | revised | context | 8 | 0.00603496115427303 | -0.003599688005996539 | 0.0156696103145426 | 0.1821156811274575 | 16 | 1 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.15 | unrevised | context | 8 | 0.0001586659976211546 | -0.004225157273893096 | 0.004542489269135405 | 0.9341935196053209 | 22 | 1 |
| nonadjacent_lexical_overlap | 0.40 | K8 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.40 | K8 | context | 8 | 0.01738132100724515 | -0.0007230384245434443 | 0.03548568043903375 | 0.05746159035907054 | 10 | 1 |
| nonadjacent_lexical_overlap | 0.40 | K16 | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.40 | K16 | context | 8 | 0.01296521683659456 | -0.01010528389717646 | 0.03603571757036558 | 0.2255668295056446 | 18 | 1 |
| nonadjacent_lexical_overlap | 0.40 | revised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.40 | revised | context | 8 | 0.0005402294464794261 | -0.0116786638554486 | 0.01275912274840746 | 0.9196683619944073 | 21 | 1 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | carried | 0 | — | — | — | — | — | — |
| nonadjacent_lexical_overlap | 0.40 | unrevised | context | 8 | -0.00283186358024036 | -0.009417028689682985 | 0.003753301529202267 | 0.3430640677469535 | 19 | 1 |

### `code_write_rate`

| Regime | Load | Cell | Baseline | n | Diff | 95% CI low | 95% CI high | p raw | Holm rank | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.15 | pooled | carried | 8 | 0 | 0 | 0 | 1 | 11 | 1 |
| adjacent | 0.15 | pooled | context | 8 | -0.03786084087838715 | -0.03906765824775109 | -0.03665402350902321 | 2.12755976484938e-11 | 2 | 2.340315741334318e-10 |
| adjacent | 0.40 | pooled | carried | 8 | 0 | 0 | 0 | 1 | 12 | 1 |
| adjacent | 0.40 | pooled | context | 8 | -0.04125227909056509 | -0.04233179252967882 | -0.04017276565145136 | 5.354798340055644e-12 | 1 | 6.425758008066773e-11 |
| nonadjacent_multibyte | 0.15 | pooled | carried | 8 | -0.002785461751294676 | -0.003329853903738803 | -0.002241069598850549 | 6.01727281134093e-06 | 9 | 2.406909124536372e-05 |
| nonadjacent_multibyte | 0.15 | pooled | context | 8 | -0.01788837148840819 | -0.01940788297128542 | -0.01636886000553096 | 1.982536184881957e-08 | 7 | 1.189521710929175e-07 |
| nonadjacent_multibyte | 0.40 | pooled | carried | 8 | -0.003938284231673256 | -0.004875196918686967 | -0.003001371544659546 | 2.226524417080326e-05 | 10 | 6.679573251240978e-05 |
| nonadjacent_multibyte | 0.40 | pooled | context | 8 | -0.01724849732531226 | -0.0188762706437844 | -0.01562072400684012 | 4.114867755690215e-08 | 8 | 2.057433877845107e-07 |
| nonadjacent_lexical_overlap | 0.15 | pooled | carried | 8 | -0.02926738041052682 | -0.0310327486973992 | -0.02750201212365443 | 1.830037228150305e-09 | 5 | 1.464029782520244e-08 |
| nonadjacent_lexical_overlap | 0.15 | pooled | context | 8 | -0.4166380465362769 | -0.4374485053828541 | -0.3958275876896997 | 4.907787082200669e-10 | 4 | 4.417008373980602e-09 |
| nonadjacent_lexical_overlap | 0.40 | pooled | carried | 8 | -0.02957661695409894 | -0.03094406719304089 | -0.02820916671515699 | 2.861346411804064e-10 | 3 | 2.861346411804064e-09 |
| nonadjacent_lexical_overlap | 0.40 | pooled | context | 8 | -0.3926131215703929 | -0.4176963050831661 | -0.3675299380576196 | 2.731984514495133e-09 | 6 | 1.912389160146593e-08 |

## Decision

The adjacent carried targets are met: K16 retention 100.00% and code writes 0.00%. The multi-scale arm is described against the same targets on every regime.

- `adjacent` load 0.40: K16 retention 100.00% (met the 80% bar), code writes 0.00% (met the 1% bar).
- `nonadjacent_multibyte` load 0.40: K16 retention 100.00% (met the 80% bar), code writes 0.00% (met the 1% bar).
- `nonadjacent_lexical_overlap` load 0.40: K16 retention 99.74% (met the 80% bar), code writes 0.70% (met the 1% bar).

Primary contrasts at load 0.40, Holm-adjusted within the full family:

| Baseline | Regime | Cell | Metric | Diff | p Holm | Improved |
| --- | --- | --- | --- | --- | --- | --- |
| w32b_carried | adjacent | K16 | bank_hit | 0 | 1 | False |
| w32b_carried | adjacent | K16 | recall | 0 | 1 | False |
| w32b_carried | adjacent | K16 | acc_given_hit | 0 | 1 | False |
| w32b_carried | adjacent | revised | bank_hit | 0.02213541666666666 | 0.0004890825997560975 | True |
| w32b_carried | adjacent | revised | recall | 0.02213541666666666 | 0.000391266079804878 | True |
| w32b_carried | adjacent | revised | acc_given_hit | 0 | 1 | False |
| w32b_carried | nonadjacent_multibyte | K16 | bank_hit | 1 | 0 | True |
| w32b_carried | nonadjacent_multibyte | K16 | recall | 0.744140625 | 5.518518969622164e-10 | True |
| w32b_carried | nonadjacent_multibyte | K16 | acc_given_hit | — | — | False |
| w32b_carried | nonadjacent_multibyte | revised | bank_hit | 1 | 0 | True |
| w32b_carried | nonadjacent_multibyte | revised | recall | 0.7421875 | 3.137526972112986e-11 | True |
| w32b_carried | nonadjacent_multibyte | revised | acc_given_hit | — | — | False |
| w32b_carried | nonadjacent_lexical_overlap | K16 | bank_hit | 0.9973958333333334 | 1.198339522710139e-16 | True |
| w32b_carried | nonadjacent_lexical_overlap | K16 | recall | 0.7545572916666666 | 9.674871612714691e-10 | True |
| w32b_carried | nonadjacent_lexical_overlap | K16 | acc_given_hit | — | — | False |
| w32b_carried | nonadjacent_lexical_overlap | revised | bank_hit | 0.9967447916666666 | 2.587110625844016e-15 | True |
| w32b_carried | nonadjacent_lexical_overlap | revised | recall | 0.74609375 | 1.981920929512148e-11 | True |
| w32b_carried | nonadjacent_lexical_overlap | revised | acc_given_hit | — | — | False |
| w33_context_kv | adjacent | K16 | bank_hit | 1 | 0 | True |
| w33_context_kv | adjacent | K16 | recall | 0.7473958333333334 | 4.589382406610793e-11 | True |
| w33_context_kv | adjacent | K16 | acc_given_hit | — | — | False |
| w33_context_kv | adjacent | revised | bank_hit | 0.984375 | 5.166112113153372e-15 | True |
| w33_context_kv | adjacent | revised | recall | 0.7194010416666667 | 1.655020696431001e-09 | True |
| w33_context_kv | adjacent | revised | acc_given_hit | 0 | 1 | False |
| w33_context_kv | nonadjacent_multibyte | K16 | bank_hit | 0.701171875 | 3.169955876157617e-09 | True |
| w33_context_kv | nonadjacent_multibyte | K16 | recall | 0.5279947916666666 | 1.058450902304956e-07 | True |
| w33_context_kv | nonadjacent_multibyte | K16 | acc_given_hit | 0.006495301271420673 | 1 | False |
| w33_context_kv | nonadjacent_multibyte | revised | bank_hit | 0.630859375 | 1.001496952248314e-05 | True |
| w33_context_kv | nonadjacent_multibyte | revised | recall | 0.5078125 | 1.717420895167685e-06 | True |
| w33_context_kv | nonadjacent_multibyte | revised | acc_given_hit | 0.0210879325847431 | 0.4336141290994747 | False |
| w33_context_kv | nonadjacent_lexical_overlap | K16 | bank_hit | 0.751953125 | 4.024415973963394e-10 | True |
| w33_context_kv | nonadjacent_lexical_overlap | K16 | recall | 0.5670572916666667 | 1.856954869012257e-08 | True |
| w33_context_kv | nonadjacent_lexical_overlap | K16 | acc_given_hit | 0.01296521683659456 | 1 | False |
| w33_context_kv | nonadjacent_lexical_overlap | revised | bank_hit | 0.7005208333333334 | 1.211594570392085e-08 | True |
| w33_context_kv | nonadjacent_lexical_overlap | revised | recall | 0.5442708333333333 | 6.780065253997735e-07 | True |
| w33_context_kv | nonadjacent_lexical_overlap | revised | acc_given_hit | 0.0005402294464794261 | 1 | False |

## Development teacher diagnostic

The diagnostic used seeds 11, 22, and 33 only, with the frozen training streams, the witness-gated writer, and the multi-scale representation fit. It did not run a held-out seed and did not use the base-model updates. The reference for the bag teacher is the newest live slot with positive witness-gated overlap. The reference for the identity teacher is the newest live slot with a matching predecessor, otherwise that bag reference. Each seed contributes 768 probes per regime and load (four cells, three spans, 64 probes). Pooled across the three seeds, every cell below is 2,304 probes. Both teachers matched the newest reference on every probe. The older-choice count is 0 in every row.

| Regime | Load | Probes | Bag chose older | Identity chose older |
| --- | --- | --- | --- | --- |
| adjacent | 0.00 | 2304 | 0 (0.00%) | 0 (0.00%) |
| adjacent | 0.15 | 2304 | 0 (0.00%) | 0 (0.00%) |
| adjacent | 0.40 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_multibyte | 0.00 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_multibyte | 0.15 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_multibyte | 0.40 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_lexical_overlap | 0.00 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_lexical_overlap | 0.15 | 2304 | 0 (0.00%) | 0 (0.00%) |
| nonadjacent_lexical_overlap | 0.40 | 2304 | 0 (0.00%) | 0 (0.00%) |

## Limitations

Conditional accuracy against the carried arm is undefined on a broken layout when that arm retains no probes. Those rows remain in the Holm family and are published as unavailable. The witness rule still scores a value byte when a training witness sits in the four bytes before it, including a distractor that reuses a key byte in that window. That is the residual lexical-overlap code-write mass. The dev-seed score-1 fractions were below 1% before the lock, and the held-out pooled rate is the figure above, not a second calibration. Newest-match attention can follow a later witness-overlapping slot when one is admitted after the queried value. The reader has no parameters beyond the matched query, key, value, and decoder tables. Nothing in the frozen sources was edited after the held-out lock.

## Artifacts

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `held_out_w35_d52_multiscale_fix.lock` | `190b8f2b0d79e9efe23afdfac3d22eed8878639eeb655eac3677acf54494ee68` | 1002 |
| `held_out.rows.jsonl` | `30cc4b96c7ce1bd42959151712a7c83ba86cdf7e3495c713575544001cb902ce` | 1001065 |
| `held_out.json` | `ab6d953adfb96eb65738e4865edb186cd1b708ee072613ae3a8c85d5cd9cfcd4` | 2557853 |

Frozen commit `2129449ef39b0b1e1f6b56904abe36b37723ab4c`, parent `87e984bcb43b5740117ff0507807babd89656ea6`. LF SHA-256 of the five frozen files:

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` | `efdea17ddbe0aa0a50abb18b6695bb529e4a4cb7054171a6a3e64768503e3db2` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `cc5dd6d7fd3a2bbe7e960c172fa3aedb94ba5e0558f4bb1d5e79c0b031361381` |
| `scripts/run_w35_d52_multiscale_fix.py` | `6638b20df1071ba97e18a9f6add7456638253dc106311ed837a81d26ba2f7553` |
| `test/runtime/test_w35_multiscale_layout.py` | `da91f6b5c4fda81a00fdfc6856c635641a76397745da0e04b7d9c6b844a755e2` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |

## Post-Audit Remediation Note 1

This note answers `VPS-AUDIT-CODEX-W35-D52-MULTISCALE-TEACHER-FIX` (4 Medium, 4 Low). It appends to the report and changes none of the tables above. No held-out seed (`521001..521078`) was rerun, `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` has 0 bytes of diff against `2129449e` and `2632cf89`, and `upstream` was not touched. The frozen held-out run (`2129449e`) predates every code change below; its published numbers stand as the registered result. Where a fix could have changed what that run measured, the effect is stated and not estimated by a rerun.

### M1. Equal-span mean recall given a hit

The preregistration says Holm uses the within-seed mean of equal-sized span cells. The published `acc_given_hit` contrasts above used a hit-weighted pool inside each seed (`sum(hit_correct) / sum(hits)` over the three spans). Both are now computed and named:

- `acc_given_hit` is the seed-level unweighted mean over spans with at least one hit of `hit_correct / hits`. A seed is undefined only when no span has a hit.
- `acc_given_hit_pooled` is the previous hit-weighted ratio, kept for audit. `disclosure` carries `seed_mean_acc_given_hit` and `seed_mean_acc_given_hit_pooled`, and `conditional_reconciliation(rows)` returns both 72-test Holm families and every decision that differs.

The computation read only the Host R journal `/var/tmp/tmt-w35-d52-multiscale-fix/held_out.rows.jsonl` (opened read-only; SHA-256 `30cc4b96c7ce1bd42959151712a7c83ba86cdf7e3495c713575544001cb902ce` verified before reading; no training or evaluation ran). The hit-weighted family reproduces the published `acc_given_hit` contrasts exactly (every `mean_diff`, `p_raw` and `p_holm`). The recall, unrestricted recall, retention and code-write families are byte-for-byte equal to the published ones, so only this family has a changed statistic.

**Result: no Holm decision changes.** Under both aggregations 0 of 72 conditional tests reject at Holm 0.05, 33 tests are unavailable (the carried arm retains no probe on the broken layouts, and the context arm has none at adjacent K8 and K16) and sit last at placeholder raw p 1.0, and the 12 load-0.40 K16 and revised decision rows stay `improved = false`. The 39 available tests move a little: the largest change in a mean difference is 0.0022, in a raw p 0.149, and in a Holm p 0.095. In the decision table four conditional rows move numerically, all against the context baseline: multi-byte K16 0.0065 to 0.0062 (Holm p 1.0 to 1.0), multi-byte revised 0.0211 to 0.0210 (0.434 to 0.485), lexical-overlap K16 0.0130 to 0.0129 (1.0 to 1.0) and lexical-overlap revised 0.0005 to 0.0001 (1.0 to 1.0). The smallest equal-span Holm p is 0.178 (lexical-overlap K8 at load 0.00 against context; raw p 0.0025).

The complete equal-span Holm family follows, with the hit-weighted values beside it.

| Regime | Load | Cell | Baseline | Usable seeds | Equal-span mean diff | 95% CI | Raw p | Holm p | Holm reject | Hit-weighted mean diff | Hit-weighted Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adjacent | 0.00 | K8 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.00 | K8 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.00 | K16 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.00 | K16 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.00 | revised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.00 | revised | context | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.00 | unrevised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.00 | unrevised | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.15 | K8 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.15 | K8 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.15 | K16 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.15 | K16 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.15 | revised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.15 | revised | context | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.15 | unrevised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.15 | unrevised | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.40 | K8 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.40 | K8 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.40 | K16 | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.40 | K16 | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| adjacent | 0.40 | revised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.40 | revised | context | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.40 | unrevised | carried | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| adjacent | 0.40 | unrevised | context | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.00 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.00 | K8 | context | 8/8 | 0.0341 | [0.0137, 0.0546] | 0.00554 | 0.382 | no | 0.0320 | 0.471 |
| nonadjacent_multibyte | 0.00 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.00 | K16 | context | 8/8 | 0.0062 | [-0.0011, 0.0135] | 0.0827 | 1 | no | 0.0065 | 1 |
| nonadjacent_multibyte | 0.00 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.00 | revised | context | 8/8 | 0.0204 | [0.0086, 0.0323] | 0.00475 | 0.335 | no | 0.0213 | 0.298 |
| nonadjacent_multibyte | 0.00 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.00 | unrevised | context | 8/8 | 0.0031 | [-0.0017, 0.0079] | 0.174 | 1 | no | 0.0030 | 1 |
| nonadjacent_multibyte | 0.15 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.15 | K8 | context | 8/8 | 0.0341 | [0.0137, 0.0546] | 0.00554 | 0.382 | no | 0.0320 | 0.471 |
| nonadjacent_multibyte | 0.15 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.15 | K16 | context | 8/8 | 0.0062 | [-0.0011, 0.0135] | 0.0827 | 1 | no | 0.0065 | 1 |
| nonadjacent_multibyte | 0.15 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.15 | revised | context | 8/8 | 0.0232 | [0.0093, 0.0371] | 0.00553 | 0.382 | no | 0.0237 | 0.329 |
| nonadjacent_multibyte | 0.15 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.15 | unrevised | context | 8/8 | 0.0018 | [-0.0025, 0.0061] | 0.351 | 1 | no | 0.0017 | 1 |
| nonadjacent_multibyte | 0.40 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.40 | K8 | context | 8/8 | 0.0341 | [0.0137, 0.0546] | 0.00554 | 0.382 | no | 0.0320 | 0.471 |
| nonadjacent_multibyte | 0.40 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.40 | K16 | context | 8/8 | 0.0062 | [-0.0011, 0.0135] | 0.0827 | 1 | no | 0.0065 | 1 |
| nonadjacent_multibyte | 0.40 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.40 | revised | context | 8/8 | 0.0210 | [0.0077, 0.0344] | 0.00746 | 0.485 | no | 0.0211 | 0.434 |
| nonadjacent_multibyte | 0.40 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_multibyte | 0.40 | unrevised | context | 8/8 | 0.0035 | [-0.0021, 0.0092] | 0.184 | 1 | no | 0.0038 | 1 |
| nonadjacent_lexical_overlap | 0.00 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.00 | K8 | context | 8/8 | 0.0252 | [0.0123, 0.0382] | 0.00248 | 0.178 | no | 0.0249 | 0.163 |
| nonadjacent_lexical_overlap | 0.00 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.00 | K16 | context | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| nonadjacent_lexical_overlap | 0.00 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.00 | revised | context | 8/8 | 0.0114 | [0.0007, 0.0220] | 0.0398 | 1 | no | 0.0123 | 1 |
| nonadjacent_lexical_overlap | 0.00 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.00 | unrevised | context | 8/8 | 0.0049 | [-0.0028, 0.0126] | 0.179 | 1 | no | 0.0048 | 1 |
| nonadjacent_lexical_overlap | 0.15 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.15 | K8 | context | 8/8 | 0.0189 | [0.0079, 0.0299] | 0.00471 | 0.335 | no | 0.0194 | 0.24 |
| nonadjacent_lexical_overlap | 0.15 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.15 | K16 | context | 8/8 | 0.0000 | [0.0000, 0.0000] | 1 | 1 | no | 0.0000 | 1 |
| nonadjacent_lexical_overlap | 0.15 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.15 | revised | context | 8/8 | 0.0051 | [-0.0031, 0.0133] | 0.187 | 1 | no | 0.0060 | 1 |
| nonadjacent_lexical_overlap | 0.15 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.15 | unrevised | context | 8/8 | 0.0007 | [-0.0048, 0.0061] | 0.785 | 1 | no | 0.0002 | 1 |
| nonadjacent_lexical_overlap | 0.40 | K8 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.40 | K8 | context | 8/8 | 0.0169 | [-0.0010, 0.0348] | 0.061 | 1 | no | 0.0174 | 1 |
| nonadjacent_lexical_overlap | 0.40 | K16 | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.40 | K16 | context | 8/8 | 0.0129 | [-0.0098, 0.0355] | 0.221 | 1 | no | 0.0130 | 1 |
| nonadjacent_lexical_overlap | 0.40 | revised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.40 | revised | context | 8/8 | 0.0001 | [-0.0112, 0.0114] | 0.978 | 1 | no | 0.0005 | 1 |
| nonadjacent_lexical_overlap | 0.40 | unrevised | carried | 0/8 | unavailable | — | — | — | no | unavailable | — |
| nonadjacent_lexical_overlap | 0.40 | unrevised | context | 8/8 | -0.0028 | [-0.0095, 0.0039] | 0.356 | 1 | no | -0.0028 | 1 |

### M2. Invalid slots are masked before the exact-predecessor test

`MultiScaleReader.attention_logits` computed `exact = predecessor == query_byte` on every slot, and an invalid or null slot reads the placeholder predecessor at position 0. When that byte equalled the query byte, `any(exact)` suppressed every valid positive-overlap match and the reader fell to the null slot while the identity teacher chose the valid match. The exact test now uses `valid & (slot > 0)` first. `teacher_index` already did. A regression test builds the case (invalid slot 0 with a placeholder predecessor equal to the query byte, a valid overlap slot) and requires the attention argmax to equal the teacher for the identity and the bag variants. The same case run on the audited reader (`2632cf89`) chooses the null slot for the identity variant.

Development-seed audit over the 48 distillation batches per seed (`DEV_SEEDS = (11, 22, 33)`, the tied bank, every real next-byte position; teacher versus argmax of the attention logits):

| Seed | Positions | Positions with a teacher slot | Identity mismatches, audited reader | Identity mismatches, fixed reader | Bag mismatches (both) |
| --- | --- | --- | --- | --- | --- |
| 11 | 35806 | 5292 | 458 | 0 | 0 |
| 22 | 35195 | 5133 | 421 | 0 | 0 |
| 33 | 34884 | 4955 | 395 | 0 | 0 |

In the first distillation batch of seed 11 the audited reader mismatches 11 times: 11 of 815 real positions, or 11 of the 116 that have a teacher slot. The audit quoted 11/820, and this count of the same 11 mismatches uses 815 positions. The fixed reader has 0. Scope: these are training-batch positions, where every position is a query. At the frozen final-query layout (the 6912 probes per dev seed, with the reader's window masking, identity attention) the audited and the fixed readers both show 0 teacher-attention mismatches on all three dev seeds. The held-out run trained the multi-scale reader with the audited attention, so its distillation saw those mismatches. The size of any effect on the held-out numbers is not measured, because held-out seeds were not rerun.

### M3. Journal schema and consistency validation

`--publish-from-journal` now rejects, with `ValidationError` mapped to exit code 2 and no traceback: non-object rows, missing or extra row, grid and metric keys (only `old_hit` and `obsolete` are optional), bools or non-integers on count fields, `hits < 0`, `hits > n`, `correct < 0`, `hit_correct > hits`, `miss_correct > misses`, `correct != hit_correct + miss_correct`, writes above offers, non-finite constants, malformed JSON, and any cached rate (`bank_hit`, `recall`, `acc_given_hit`, `acc_given_miss`) that differs from its count ratio by more than 1e-9 (an undefined ratio must be `null`). `KeyError`, `TypeError`, `ValueError`, `AttributeError`, `IndexError` and arithmetic errors raised while rebuilding are converted to `ValidationError`. The real held-out journal passes the new validation unchanged. A parametrized test covers 15 corruptions and the 1e-12 tolerance case.

### M4. Non-overwriting publication

`os.replace` is gone. The publisher writes a complete file to a fixed-length sibling (`.w35-<16 hex>.tmp`), `os.link`s it to the destination, and unlinks the staging file in `finally`. An existing destination, including a dangling symlink, raises `ValidationError` (exit 2) and is never overwritten. The held-out lock uses the same `write_json_excl`, so it is complete when it appears. Tests call this publisher directly: sequential collision, a dangling symlink, eight concurrent writers to a 235-character name (exactly one wins and its bytes survive), staging cleanup when the link fails, and a guard that `os.replace` is never called.

### L1. Lock and output preflight

`preflight_new_path` and the lock check `os.lstat` every raw prefix component through the leaf without stopping at the first missing one. They reject `..`, symlinks (including dangling and cyclic), an existing leaf, a non-directory parent, `ELOOP`, `ENOTDIR` and `ENAMETOOLONG`, convert the path once to a `Path`, and accept only exact `tuple` or `list` containers with `type(x) is`. `run_benchmark` runs the same preflight on `out` and the journal, and the CLI maps `ValidationError`, `ValueError` and pre-run `OSError` to exit 2.

### L2. Dev teacher diagnostic

The diagnostic now counts `selected != reference` (`*_mismatch`) in addition to the older-choice count, so a null selection where a match exists, or any selection where none does, is counted. On seeds 11, 22 and 33 every one of the nine regime-and-load rows has 2304 probes, 2304 reference matches, 0 older choices and 0 mismatches for both the bag and the identity teacher.

### L3. Conditional accuracy range

The `99.48–100.00%` headline covers the primary broken-layout cells (K16 and revised at load 0.40). Across every broken-layout cell, including K8, all loads and all four cells, the multi-scale range is `99.28–100.00%`; the minimum is lexical-overlap K8 at load 0.40 (99.28%, 1519/1530).

### L4. Auxiliary reconstruction

The representation objective's reconstruction term embeds the successor byte through its own value row and asks the decoder to recover it. The successor is a training target there, so the statement that no loss reads a future token applies to predictive inputs and to memory reads: the query, the slot predecessors, the windows, and the stored values all come from positions at or before the query. The preregistration is unchanged.

### Verification and digests

Targeted W35 tests: 62 passed. Full Host R WSL1 suite (`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`, the gated venv Python): 495 passed, 0 failed, 0 skipped. LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `d05cd7926db64074490c98efc879542f18db98d581423db4682e850c0c2abd11` |
| `scripts/run_w35_d52_multiscale_fix.py` | `10bebc6431c704fdbc3e01a81154484f08c5f8f1a533f869dd2982665d9b9726` |
| `test/runtime/test_w35_multiscale_layout.py` | `84c56188e66f485fa4d76f3f90ea71f4d43701dbbc913ed0c1fd313ff7102868` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| `docs/w35-d52-multiscale-teacher-overlap-fix.md` at parent `2632cf89` | `33eff909e1dd58c27162ab1366b65d0d91b92ced407673238dbcd5c51958f273` |
| this report before this note (byte-identical prefix, 60003 bytes) | `33eff909e1dd58c27162ab1366b65d0d91b92ced407673238dbcd5c51958f273` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.

## Post-Audit Remediation Note 2

This note was appended after the `VPS-REAUDIT-CODEX-W35` re-audit of `cdd4066a`. Lines 1–750 above are byte-identical to `cdd4066a` (LF SHA-256 of that prefix: `88b7a9ccbb214ae744dd8cec91af257c25295403c6b9015a5f3a2c20794203dc`). The preregistration, the Wave 34 and earlier files, the model code, the runner script and the held-out benchmark are untouched, and the benchmark was not rerun.

### M3. Per-seed metrics read integer counts, not cached rates

`_check_scores` still requires every cached `bank_hit`, `recall`, `acc_given_hit` and `acc_given_miss` to match its counts within `RATE_TOLERANCE = 1e-9`, so a corrupted journal still fails loudly. A rate that passes that check could still shift a per-seed value by up to `1e-9`, and a degenerate contrast (identical counts in both arms) could then show a spurious non-zero `mean_diff` and a tiny `p_raw`. `seed_metric` now computes `bank_hit` as `hits / n` and `recall` as `correct / n` from the validated integer counts, as `acc_given_hit`, `acc_given_hit_pooled` and `code_write_rate` already did. No cached float rate reaches any per-seed metric, contrast, p-value, Holm decision or disclosure row (`pooled_disclosure` and `_build_payload` read them only through `seed_metric` or from counts). `unrestricted_recall` is not validated against counts and is unchanged.

Reconciliation against the immutable Host R journal `/var/tmp/tmt-w35-d52-multiscale-fix/held_out.rows.jsonl` (opened read-only; SHA-256 `30cc4b96c7ce1bd42959151712a7c83ba86cdf7e3495c713575544001cb902ce` verified first; 1001065 bytes). The payload rebuilt by `rebuild_from_journal` under `cdd4066a` and under this change is byte-identical as sorted JSON (SHA-256 `b598414207bba1b623f99d39ca37aee502b6c69932666f99c32dc6b870c28da2` for both). That gives 0 changes in the 72 conditional (`acc_given_hit`) contrasts and 0 changes in all 300 contrasts (72 each for `recall`, `unrestricted_recall`, `acc_given_hit` and `bank_hit`, plus 12 `code_write_rate`), so every `mean_diff`, interval, `p_raw` and `p_holm`, and every table number in this report, is unchanged. The `bank_hit`, `recall`, `unrestricted_recall` and `code_write_rate` families also equal the originally published `held_out.json` entry for entry (0 differences). The real journal's cached rates equal their counts to floating-point precision, so nothing was expected to move.

The new regression `test_cached_rates_within_tolerance_cannot_move_any_contrast` reproduces the audit's counterexample: an eight-seed journal in which both arms have identical counts and 100% recall, and one arm's cached `recall` and `bank_hit` are `1.0 - 1e-12` (accepted by `load_journal`). The rebuilt payload equals the unperturbed one, and every `bank_hit` and `recall` contrast has `mean_diff == 0.0`, `p_raw == 1.0`, `p_holm == 1.0` and `improved is False`.

### L1. Note 1 unavailable-row breakdown

Note 1's table has 33 unavailable conditional rows. They are 24 carried-arm rows and 9 context-arm rows. The 9 context-arm rows are 3 loads (`0.00`, `0.15`, `0.40`) × 3 adjacent cells (K8, K16, unrevised): 3 + 3 + 3 = 9. The carried-arm rows (24) and the context-arm rows (9) together are the 33 unavailable rows.

### Preemptive PATH_MAX and surrogate hardening

`preflight_new_path` now checks the raw path and its resolved form, plus the worst-case fixed-width staging sibling `.w35-0000000000000000.tmp` (`write_json_excl` names its staging file `.w35-<16 hex>.tmp`). It rejects any of them above 4095 bytes (`os.fsencode`) or with a component above 255 bytes, and it probes the sibling with `os.lstat`, before any lock is taken. A `UnicodeError` (for example an unpaired surrogate) in `preflight_new_path` or `resolve_pinned_lock` now raises `W35ValidationError` instead of leaking `UnicodeEncodeError`; `lock_is_canonical` therefore returns `False` for such a path. `run_benchmark` calls `preflight_new_path` for validation only and does not forward its return value, so there is no forwarded `Path` whose identity could be asserted. New tests: `test_preflight_rejects_a_staging_sibling_beyond_path_max` (a 4095-byte destination whose sibling is longer) and `test_unpaired_surrogate_paths_raise_a_clean_validation_error` (2 cases, covering `preflight_new_path`, `publish_payload` and `resolve_pinned_lock`).

### Verification and digests

Targeted W35 tests: 66 passed (62 before this note, plus 4 new), run as `test/runtime/test_w35_multiscale_layout.py` on Host R WSL1 (`Ubuntu`, gated venv Python, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `nice -n 10`). Host R was kept light for its active long experiments, so the full 495+ test suite was not rerun here; it will run natively on the Linux VPS in the next re-audit. LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` (unchanged) | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `f34dec9351896b2b6d498d265d684dc775455687cbddb7e3a9de24fed5dac786` |
| `scripts/run_w35_d52_multiscale_fix.py` (unchanged) | `10bebc6431c704fdbc3e01a81154484f08c5f8f1a533f869dd2982665d9b9726` |
| `test/runtime/test_w35_multiscale_layout.py` | `5a9fc9d936dc548f03390159ef137e37aec2d9025149a57afd80fa348d0a738f` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| this report, lines 1–750 (byte-identical prefix of `cdd4066a`) | `88b7a9ccbb214ae744dd8cec91af257c25295403c6b9015a5f3a2c20794203dc` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.

## Post-Audit Remediation Note 3

This note was appended after the `VPS-REAUDIT2-CODEX-W35-D52-MULTISCALE-TEACHER-FIX` re-audit of `5a2d8f27` (0 High, 0 Critical, 1 Medium, 2 Low). Lines 1–785 above are byte-identical to `5a2d8f27` (LF SHA-256 of that prefix: `fa08cf437037e0072dec0e7757e126708ed1d9d5b2cfff7f1b3b07ed96c20d53`; all 497 original table lines and the 60003-byte original prefix are intact). The preregistration, the Wave 34 and earlier files, the model code, the runner script and the held-out benchmark are untouched, and the benchmark was not rerun. The immutable journal was opened read-only.

### M1. `unrestricted_recall` is derived from the integer episode count

`w33.score_arm` computes `unrestricted_recall` over `n = reader['n']` episodes, so a genuine value is `k / n` for an integer `0 <= k <= n`. Inspection of the real Host R journal `/var/tmp/tmt-w35-d52-multiscale-fix/held_out.rows.jsonl` (SHA-256 `30cc4b96c7ce1bd42959151712a7c83ba86cdf7e3495c713575544001cb902ce`, verified first) found 2592 reader leaves, every one with `n = 64`, and `max |unrestricted_recall - round(unrestricted_recall * n) / n| = 0` (every value is exactly `k / 64`, a binary fraction). The existing `RATE_TOLERANCE = 1e-9` therefore accepts every real row and is the tightest tolerance in use.

- `_check_scores` now raises `W35ValidationError` ("unrestricted_recall is not k/n for an integer k") when `n > 0` and `unrestricted_recall` differs from `round(unrestricted_recall * n) / n` by more than `1e-9`.
- `seed_metric` derives `unrestricted_recall` from the validated count, `_count_rate(round(unrestricted_recall * n), n)`, through `_quantized_rate`. Both the registered Holm family and `disclosure` (which reads it only through `seed_metric`) are therefore immune to sub-tolerance float perturbation. No cached float rate now reaches any per-seed metric, contrast, p-value, Holm decision or disclosure row.

Scratch reconciliation (outputs written to a scratch directory under `/tmp`; the journal and the published `held_out.json` were not written): `rebuild_from_journal` was run on the real journal under `5a2d8f27` and under this change. Both payloads are byte-identical as sorted compact JSON (`json.dumps(payload, sort_keys=True)`, SHA-256 `b598414207bba1b623f99d39ca37aee502b6c69932666f99c32dc6b870c28da2` for both, equal to Note 2's value). That gives 0 changes in the 72 conditional contrasts and 0 changes in all 300 contrasts, so every `mean_diff`, interval, `p_raw`, `p_holm` and decision is unchanged. `--publish-from-journal` output differs from the originally published `held_out.json` only in the three run-metadata fields a journal cannot carry (`niceness`, `freeze`, `wall_sec`); the journal-derived content is identical.

New regressions: `test_unrestricted_recall_within_tolerance_cannot_move_any_contrast_or_disclosure` (an eight-seed journal with one arm's `unrestricted_recall` at `1.0 - 1e-12`: contrasts, decisions and disclosure equal the unperturbed payload, every `unrestricted_recall` contrast has `mean_diff == 0.0`, `p_raw == 1.0`, `p_holm == 1.0`) and `test_unrestricted_recall_that_is_not_k_over_n_is_rejected` (3 cases: `0.5 + 1e-3`, `1.0 - 1e-6`, `0.5 / 3`, each raising `W35ValidationError` for `n = 64`).

### L1. All UTF-16 surrogates are rejected

`os.fsencode` uses `surrogateescape`, which silently maps `U+DC80`–`U+DCFF` to raw bytes. A new `_require_encodable` helper first encodes the path with `encode('utf-8', errors='strict')` (rejecting every surrogate in `U+D800`–`U+DFFF`) and then calls `os.fsencode`. `_check_path_budget` (so `preflight_new_path` and `publish_payload`) and `resolve_pinned_lock` both call it and raise `W35ValidationError`; `lock_is_canonical` returns `False`, and the CLI exits `2`. Tests cover `\ud800`, `\udc80`, `\udcff` and `\udfff` on output preflight (str and `Path`), on `resolve_pinned_lock`, and on the CLI for both `--out` and `--lock` (exit `2`).

### L2. Leafless destinations and the `O_EXCL` staging file

`_check_path_budget` and `write_json_excl` raise `W35ValidationError` ("must name a file") when `Path(path).name` is empty (`/` and `.`) before `path.with_name(...)` is called, so the CLI exits `2` instead of leaking a `ValueError`. `write_json_excl` already opened its staging file with `os.open(staging, O_CREAT | O_EXCL | O_WRONLY, 0o644)` before entering the cleanup `try/finally`; that ordering is kept and is now pinned by `test_write_json_excl_never_unlinks_an_occupied_staging_name` (a pre-existing staging name raises `FileExistsError` and its content survives). `test_leafless_destinations_are_rejected_before_any_sibling_is_built` covers `/` and `.` on `preflight_new_path`, `write_json_excl`, `publish_payload` and the CLI (exit `2`).

### Verification and digests

Targeted W35 tests: 81 passed (66 before this note, plus 15 new), run as `test/runtime/test_w35_multiscale_layout.py` on Host R WSL1 (`Ubuntu`, gated venv Python, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `nice -n 10`). Host R was kept light, so the full 502+ test suite was not rerun here; full-suite verification is deferred to the Linux VPS in the next re-audit. LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` (unchanged) | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `16cff89ff113b2ea703401f5a402b5e7d378bd40f538c1049ca455c6a0c4fef3` |
| `scripts/run_w35_d52_multiscale_fix.py` (unchanged) | `10bebc6431c704fdbc3e01a81154484f08c5f8f1a533f869dd2982665d9b9726` |
| `test/runtime/test_w35_multiscale_layout.py` | `00acc0d40c5297f3cda74d63fdcab25751a1ba0288b1c73bb6e75c2c00a36e16` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| this report, lines 1–785 (byte-identical prefix of `5a2d8f27`) | `fa08cf437037e0072dec0e7757e126708ed1d9d5b2cfff7f1b3b07ed96c20d53` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.

## Post-Audit Remediation Note 4

Closes `VPS-REAUDIT3-CODEX-W35-D52-MULTISCALE-TEACHER-FIX` (`0/0/1/2`). The held-out benchmark was not rerun; the prereg, the model, the W33 runtime and the CLI script are unchanged.

### M1. Float32 `unrestricted_recall` for non-dyadic `--per-cell`

`w33_layout_generalization.py` computes `unrestricted_recall` with MLX float32 `mx.mean`, so `--per-cell 12` yields `1/12` as `0.0833333358168602`, which is `2.48e-9` from float64 `1/12` and failed the `1e-9` check of Note 3. `_check_scores` now calls `_is_count_rate(value, n)`: with `k = round(value * n)` it requires `0 <= k <= n`, then accepts `value` when it is within `1e-9` of `k / n` (so `n = 64`, whose rates are all dyadic, keeps exact `1e-9` strictness), or when `value` is exactly representable in float32 and within 4 float32 ulps (`2**-21` relative) of `k / n`. The audit's proposed test, `abs(value - float32(k / n)) <= 1e-9`, is not sufficient: actual `mx.mean` output for `n = 12` is one float32 ulp away from `float32(k / n)` at `k = 5, 7, 10` (for example `0.4166666865348816` against `0.41666665673255920`, a `2.98e-8` gap), so it would still reject real MLX output. The float32 representability requirement keeps float64 values such as `1/12 + 1e-8` rejected.

Regressions: `test_every_float32_mx_mean_unrestricted_recall_is_accepted` (every `k in range(n + 1)` from `mx.mean(bools).item()` for `n` in `12, 64`) and `test_off_grid_unrestricted_recall_is_still_rejected_for_float32_support` (`1/12 + 1e-6`, `1.0 - 1e-6`, `0.5 + 1e-3`, `0.5 / 3`, each raising `W35ValidationError`).

### L1. Precision correction to Note 3

Note 3's `0/72` and `0/300` invariance compares `5a2d8f27` against `89824732` only. Note 1 intentionally changed the conditional contrasts and the disclosure rows relative to the original `2632cf89` publication, so Note 3 must not be read as invariance against that publication. The hash `b598414207bba1b623f99d39ca37aee502b6c69932666f99c32dc6b870c28da2` is the SHA-256 of `json.dumps(payload, sort_keys=True)` with default separators (`', '` and `': '`), not compact JSON, and is distinct from the SHA-256 of the pretty-printed published file (`ab6d953a...`).

### L2. CLI diagnostics for leafless and unencodable outputs

Cause: `publish_from_journal` ran `_guard_publish_path` first, and `/` is an ancestor of the canonical lock, so `--out /` reported "output collides with the held-out lock" rather than the real defect (`.` had no such collision). It now runs `_check_path_budget(out, 'output', probe=False)` first, so `--out /` and `--out .` report "output must name a file, not a root or current directory" and unencodable outputs report the encodability message, both with exit `2` and no `Traceback`. `test_cli_exits_two_for_surrogate_output_and_lock_paths` and `test_leafless_destinations_are_rejected_before_any_sibling_is_built` now read `capsys.readouterr().err`, assert `'Traceback' not in err` and assert the exact diagnostic (the lock-collision message must be absent for leafless paths).

### Verification and digests

Targeted W35 tests: 87 passed (81 before this note, plus 6 new), run as `test/runtime/test_w35_multiscale_layout.py` only, on Host R WSL1 (`Ubuntu`, gated venv Python, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `nice -n 10`). Host R was kept light, so the full 514+ test suite was not rerun; full-suite verification is deferred to the Linux VPS in the next re-audit. Lines 1-823 of this report are byte-identical to `89824732` (LF SHA-256 `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd`). LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` (unchanged) | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `dcc283c2b68a10756b0cc51ee9b318b9d4bb8386fefab0927a873c1e72a00ea7` |
| `scripts/run_w35_d52_multiscale_fix.py` (unchanged) | `10bebc6431c704fdbc3e01a81154484f08c5f8f1a533f869dd2982665d9b9726` |
| `test/runtime/test_w35_multiscale_layout.py` | `a3fa17356852493131adaaf127a8f066f413fa0c41537f2fa997525739d501be` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| this report, lines 1-823 (byte-identical prefix of `89824732`) | `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.

## Post-Audit Remediation Note 5

Closes `VPS-REAUDIT4-CODEX-W35-D52-MULTISCALE-TEACHER-FIX` (`0/0/1/2`). The held-out benchmark was not rerun; the prereg and the model are unchanged.

### M1. Exact dyadic gate and exact 1-ulp float32 bound

Note 4's `2**-21` relative bound accepted `0.5000000596046448` at `n = 64` (`5.96e-8` from `0.5`, beyond `1e-9`) and `0.9166670441627502` at `n = 12` (more than 1 float32 ulp from `float32(11 / 12)`). `_is_count_rate(value, n)` now keeps `k = round(value * n)`, `0 <= k <= n` and `abs(value - k / n) <= 1e-9`; when that gate fails it returns `False` immediately if `n` is a power of two (so `n = 64` has exactly the `1e-9` gate), if `k == 0`, if `k == n`, or if `value < 0.0`. Otherwise (non-dyadic `n`, `0 < k < n`) `value` must be an exact float32 and its IEEE-754 binary32 bit pattern must differ from that of `float32(k / n)` by at most 1. Native MLX `mx.mean` output for every `k` at `n = 12` (13 counts) and at `n = 64` (65 counts) is accepted; `0.5000000596046448` (`n = 64`), `0.9166670441627502` (`n = 12`) and all earlier off-grid values (`1/12 + 1e-6`, `1.0 - 1e-6`, `0.5 + 1e-3`, `0.5 / 3`) are rejected with `unrestricted_recall is not k/n`.

Regressions: `test_off_grid_unrestricted_recall_is_still_rejected_for_float32_support` gained the `(64, 0.5000000596046448)` and `(12, 0.9166670441627502)` cases; `test_unrestricted_recall_that_is_not_k_over_n_is_rejected` gained `0.5000000596046448` through `rebuild_from_journal` (runtime path, `n = 64`).

### L2. Surrogate `--lock` diagnostic and strict leafless assertions

Cause: the CLI called `lock_is_canonical`, which swallows `W35ValidationError` (a `ValueError`), so a lock containing `U+DC80`/`U+DCFF` reported only the generic canonical-lock message. A new `check_lock_text` runs the strict UTF-8 and path-budget validation (`_check_path_budget(..., 'lock path', probe=False)`) before the canonical comparison, in both `resolve_pinned_lock` and the CLI, so `--lock` with a surrogate exits `2` with `lock path is not encodable as a filesystem path` and no `Traceback`. `test_cli_exits_two_for_surrogate_output_and_lock_paths` asserts that text (and the absence of the generic message); the new `test_surrogate_lock_gets_the_encodability_diagnostic_before_the_canonical_check` covers `check_lock_text`, `resolve_pinned_lock` and `lock_is_canonical`. The leafless test (`/` and `.`) now matches the full text `output must name a file, not a root or current directory` anchored at both ends for the three library entry points, and asserts it as a whole stderr line from the CLI.

### L3. Post-freeze change disclosure

`src/tmt/model/w35_multiscale_kv.py` changed after the freeze in `cdd4066` and has a 0-byte diff against `89824732` and `ab23795e`. `scripts/run_w35_d52_multiscale_fix.py` changed in `cdd4066` and again here (L2). The preregistration (`ab5037e3...`) and every Wave 34-and-earlier file keep a 0-byte diff against freeze `2129449e`.

### Verification and digests

Targeted W35 tests: 94 passed, run as `test/runtime/test_w35_multiscale_layout.py` only, on Host R WSL1 (`Ubuntu`, `/root/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `nice -n 10`). Full-suite verification is deferred to the Linux VPS cross-family re-audit. Lines 1-823 of this report remain byte-identical to `89824732`, and Notes 1-4 (lines 1-856) are intact. LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` (unchanged) | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `7929e5d81ed3f7baa14f8b880c5b29d2a40c0fcdf1c1d999651e74ca46863347` |
| `scripts/run_w35_d52_multiscale_fix.py` | `fcbe7ade9866cabcff5ebc07534a1386e04c369991c159015f340e2d79d1a7fb` |
| `test/runtime/test_w35_multiscale_layout.py` | `c4150981b9f34802fcd48f42d68ba05da22e429706812ee95b337e890971a465` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| this report, lines 1-823 (byte-identical prefix of `89824732`) | `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.

## Post-Audit Remediation Note 6

Closes `VPS-REAUDIT5-CODEX-W35` (`0/0/1/1`). The held-out benchmark was not rerun; the prereg and the model are unchanged.

### M1. `unrestricted_recall` implied count bounded by the four-choice `correct`

Both metrics score the same logits and the four choices include the correct token, so the number of unrestricted hits can never exceed the number of four-choice hits. After `_is_count_rate(reader['unrestricted_recall'], n)` passes (for `n > 0`), `_check_scores` now computes `k_unres = round(unrestricted_recall * n)` and raises `W35ValidationError('unrestricted_recall exceeds four-choice correct count at <location>')` when `k_unres > correct`. Equality passes. Before this note a journal with `unrestricted_recall = 1.0` and `correct = 0` at `n = 64` rebuilt cleanly.

Regressions: `test_unrestricted_recall_count_above_correct_is_rejected` (`n` in `12, 64`: `correct = 0` with `1.0`, and `correct = 3` with `4/n`), `test_unrestricted_recall_count_at_or_below_correct_passes` (`n` in `12, 64`, every `correct`, `k_unres` in `0`, `correct - 1`, `correct`, both as exact `k/n` and as native float32 `mx.mean` output, so the `round` and exact-rational boundaries are covered), `test_unrestricted_recall_above_correct_is_rejected_by_rebuild` (synthetic journal, `1.0` against `correct = 0` at `n = 64`, `rebuild_from_journal`), and `test_cli_exits_two_when_unrestricted_recall_exceeds_correct` (`--publish-from-journal`, exit `2`, no `Traceback`, diagnostic on stderr).

### L1. Full-line leafless assertion, and a correction to Note 5

Note 5 said the leafless CLI diagnostic is asserted "as a whole stderr line". That overstated the old assertion: `assert f'{full}\n' in err` only checks a line suffix, so any prefix would have passed. The test now splits stderr with `err.splitlines()` and requires a line that fully matches `[^:]+: error: <full message>` (`re.fullmatch`, message escaped), for both `/` and `.`. A bare `full in err.splitlines()` cannot hold, because argparse always prints `<prog>: error: ` before the message (`python -m pytest: error: output must name a file, not a root or current directory`). The assertion therefore pins that single expected argparse prefix and rejects any other prefix or trailing text on the line.

### Verification and digests

Targeted W35 tests: 100 passed under `umask 0077` and 100 passed under `umask 0022` (94 before this note plus 6 new test cases), run as `test/runtime/test_w35_multiscale_layout.py` only, on Host R WSL1 (`Ubuntu`, `/root/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `nice -n 10`). Full-suite verification is deferred to the Linux VPS cross-family re-audit. Lines 1-823 of this report remain byte-identical to `89824732` (LF SHA-256 `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd`), and Notes 1-5 are intact. LF-normalized SHA-256 (`tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w35_multiscale_kv.py` (unchanged) | `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81` |
| `src/tmt/runtime/w35_multiscale_layout.py` | `790efaebd05de63fb39de19f855351d492febda7d01f1d9f4ec56ca996703a0a` |
| `scripts/run_w35_d52_multiscale_fix.py` (unchanged) | `fcbe7ade9866cabcff5ebc07534a1386e04c369991c159015f340e2d79d1a7fb` |
| `test/runtime/test_w35_multiscale_layout.py` | `638ab297f29d004f0aff2dd74fe476ec960cab790b9b31ce4cec66d7f1d7c4c9` |
| `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md` (unchanged) | `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9` |
| this report, lines 1-823 (byte-identical prefix of `89824732`) | `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd` |

The digest of this report after this note cannot sit inside it; the remediation commit message records it.
