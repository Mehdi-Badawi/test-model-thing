# Wave 34 D#52 multi-scale conditional KV results

The branch-cluster writer puts the recurring value bytes into the 16-slot bank on the adjacent layout and on both broken layouts. The multi-scale reader then matches the carried arm on adjacent K16 and beats it once the key is no longer the preceding byte. It does not match the context arm's conditional accuracy: a retained slot is read correctly about 60–82% of the time on the broken layouts, against 98–99% for the context arm on the smaller set of slots that arm kept. Lexical-overlap code writes are 2.09%, above the 1% bar. The paired recall-given-a-hit tests against the carried arm are unavailable on the broken layouts because that arm retained no probes there.

## Design

Eight held-out seeds, three regimes, and three code loads produced 55,296 probes per arm. The fits took 701.6 seconds on four workers on Host R WSL1 Ubuntu. All three banks hold 16 slots outside a 24-byte window. The base model has 42,646 parameters. Each reader has 32,898 parameters, so the multi-scale reader matches the carried reader and the context reader with no extra tensors. The writer adds none. Context surprise cutoffs were 2.956 to 2.975. The multi-scale gap cutoffs were 0.269 to 0.270, and every seed admitted 4 byte types. [Preregistration](w34-d52-multiscale-conditional-kv-prereg.md)

Holm uses paired within-seed rates of `w34_multiscale_kv` minus each baseline, with seven degrees of freedom. Recall, unrestricted recall, recall given a hit, and retention are families of 72. The code-write family has 12 tests. An unavailable conditional contrast stays in its family with a placeholder raw p-value of 1.0 and therefore ranks last; the published row has no p-value. Pooled count ratios match the seed means for recall and retention because every seed has 192 probes in a cell. The tables below use the pooled ratios. Conditional recall pools correct hits over hits.

The runner fsynced all eight rows to `/var/tmp/tmt-w34-d52-multiscale-kv/held_out.rows.jsonl`, sorted the reloaded journal by seed, and published `/var/tmp/tmt-w34-d52-multiscale-kv/held_out.json` only after the frozen contrast functions agreed. No seed was refit.

## Adjacent control

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 24.09% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 25.13% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 97.27% (1494/1536) | 97.27% | 97.27% | 100.00% (1494 hits) |
| revised | context | 2.02% (31/1536) | 25.52% | 2.21% | 100.00% (31 hits) |
| revised | multi | 100.00% (1536/1536) | 99.87% | 99.87% | 99.87% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 24.35% | 0.26% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 23.57% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 24.67% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 97.20% (1493/1536) | 97.20% | 97.20% | 100.00% (1493 hits) |
| revised | context | 2.08% (32/1536) | 25.07% | 2.41% | 100.00% (32 hits) |
| revised | multi | 100.00% (1536/1536) | 99.93% | 99.93% | 99.93% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 25.26% | 0.39% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0/99507 (0.00%); context 3690/99507 (3.71%); multi 0/99507 (0.00%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K8 | context | 0.00% (0/1536) | 24.48% | 0.00% | — |
| K8 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| K16 | context | 0.00% (0/1536) | 25.33% | 0.00% | — |
| K16 | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| revised | carried | 96.68% (1485/1536) | 96.68% | 96.68% | 100.00% (1485 hits) |
| revised | context | 1.56% (24/1536) | 25.07% | 1.50% | 100.00% (24 hits) |
| revised | multi | 100.00% (1536/1536) | 99.87% | 99.87% | 99.87% (1536 hits) |
| unrevised | carried | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |
| unrevised | context | 0.00% (0/1536) | 25.39% | 0.13% | — |
| unrevised | multi | 100.00% (1536/1536) | 100.00% | 100.00% | 100.00% (1536 hits) |

Code writes: carried 0/193088 (0.00%); context 8060/193088 (4.17%); multi 0/193088 (0.00%).

## Broken adjacency, multi-byte separators

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 25.65% | 0.00% | — |
| K8 | context | 50.26% (772/1536) | 62.04% | 26.24% | 96.76% (772 hits) |
| K8 | multi | 100.00% (1536/1536) | 81.51% | 74.93% | 81.51% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 24.54% | 0.00% | — |
| K16 | context | 29.10% (447/1536) | 45.96% | 21.48% | 98.88% (447 hits) |
| K16 | multi | 100.00% (1536/1536) | 77.67% | 75.52% | 77.67% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 24.67% | 0.00% | — |
| revised | context | 36.59% (562/1536) | 49.02% | 17.45% | 98.04% (562 hits) |
| revised | multi | 100.00% (1536/1536) | 62.43% | 60.09% | 62.43% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.26% | 0.00% | — |
| unrevised | context | 31.84% (489/1536) | 49.22% | 19.40% | 99.39% (489 hits) |
| unrevised | multi | 100.00% (1536/1536) | 81.51% | 76.56% | 81.51% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 24.74% | 0.00% | — |
| K8 | context | 50.26% (772/1536) | 61.98% | 26.24% | 96.76% (772 hits) |
| K8 | multi | 100.00% (1536/1536) | 81.51% | 74.87% | 81.51% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 25.00% | 0.00% | — |
| K16 | context | 29.10% (447/1536) | 45.96% | 21.35% | 98.88% (447 hits) |
| K16 | multi | 100.00% (1536/1536) | 77.67% | 75.52% | 77.67% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 24.74% | 0.00% | — |
| revised | context | 36.52% (561/1536) | 48.70% | 17.77% | 97.68% (561 hits) |
| revised | multi | 100.00% (1536/1536) | 62.43% | 59.83% | 62.43% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.13% | 0.00% | — |
| unrevised | context | 31.71% (487/1536) | 49.15% | 19.79% | 99.38% (487 hits) |
| unrevised | multi | 100.00% (1536/1536) | 81.51% | 76.56% | 81.51% (1536 hits) |

Code writes: carried 368/138924 (0.26%); context 2390/138924 (1.72%); multi 0/138924 (0.00%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 25.59% | 0.00% | — |
| K8 | context | 50.26% (772/1536) | 61.91% | 26.17% | 96.76% (772 hits) |
| K8 | multi | 100.00% (1536/1536) | 81.51% | 75.00% | 81.51% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 24.22% | 0.00% | — |
| K16 | context | 29.04% (446/1536) | 45.90% | 21.35% | 98.88% (446 hits) |
| K16 | multi | 100.00% (1536/1536) | 77.67% | 75.59% | 77.67% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 24.48% | 0.00% | — |
| revised | context | 36.20% (556/1536) | 48.31% | 17.51% | 97.84% (556 hits) |
| revised | multi | 100.00% (1536/1536) | 62.43% | 60.03% | 62.43% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.33% | 0.00% | — |
| unrevised | context | 32.03% (492/1536) | 49.61% | 19.60% | 99.59% (492 hits) |
| unrevised | multi | 100.00% (1536/1536) | 81.51% | 76.82% | 81.51% (1536 hits) |

Code writes: carried 1052/271300 (0.39%); context 4799/271300 (1.77%); multi 0/271300 (0.00%).

## Broken adjacency, lexical overlap

### Load 0.00

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 24.28% | 0.00% | — |
| K8 | context | 50.59% (777/1536) | 61.39% | 25.91% | 98.20% (777 hits) |
| K8 | multi | 100.00% (1536/1536) | 80.86% | 74.80% | 80.86% (1536 hits) |
| K16 | carried | 0.00% (0/1536) | 25.39% | 0.00% | — |
| K16 | context | 31.32% (481/1536) | 48.76% | 22.92% | 99.38% (481 hits) |
| K16 | multi | 100.00% (1536/1536) | 78.39% | 76.37% | 78.39% (1536 hits) |
| revised | carried | 0.00% (0/1536) | 25.26% | 0.00% | — |
| revised | context | 34.64% (532/1536) | 48.44% | 17.32% | 98.31% (532 hits) |
| revised | multi | 100.00% (1536/1536) | 60.87% | 58.01% | 60.87% (1536 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.20% | 0.00% | — |
| unrevised | context | 31.32% (481/1536) | 48.18% | 19.27% | 98.13% (481 hits) |
| unrevised | multi | 100.00% (1536/1536) | 83.40% | 77.28% | 83.40% (1536 hits) |

Code writes: carried 0 offers; context 0 offers; multi 0 offers.

### Load 0.15

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 24.28% | 0.00% | — |
| K8 | context | 36.78% (565/1536) | 52.47% | 21.61% | 98.94% (565 hits) |
| K8 | multi | 99.93% (1535/1536) | 79.04% | 74.15% | 79.09% (1535 hits) |
| K16 | carried | 0.00% (0/1536) | 25.46% | 0.00% | — |
| K16 | context | 29.23% (449/1536) | 46.55% | 24.48% | 99.78% (449 hits) |
| K16 | multi | 99.80% (1533/1536) | 77.47% | 75.52% | 77.56% (1533 hits) |
| revised | carried | 0.00% (0/1536) | 24.74% | 0.00% | — |
| revised | context | 29.95% (460/1536) | 44.99% | 17.84% | 98.91% (460 hits) |
| revised | multi | 99.80% (1533/1536) | 60.61% | 58.01% | 60.67% (1533 hits) |
| unrevised | carried | 0.00% (0/1536) | 25.00% | 0.00% | — |
| unrevised | context | 27.80% (427/1536) | 45.38% | 19.14% | 97.89% (427 hits) |
| unrevised | multi | 99.74% (1532/1536) | 81.90% | 76.17% | 82.05% (1532 hits) |

Code writes: carried 4078/111318 (3.66%); context 47716/111318 (42.86%); multi 2241/111318 (2.01%).

### Load 0.40

| Cell | Arm | Retained | Recall | Unrestricted | Given a hit |
| --- | --- | --- | --- | --- | --- |
| K8 | carried | 0.00% (0/1536) | 24.80% | 0.00% | — |
| K8 | context | 29.69% (456/1536) | 45.51% | 19.60% | 98.68% (456 hits) |
| K8 | multi | 99.67% (1531/1536) | 78.06% | 72.85% | 78.25% (1531 hits) |
| K16 | carried | 0.00% (0/1536) | 25.00% | 0.00% | — |
| K16 | context | 27.02% (415/1536) | 46.09% | 26.56% | 98.55% (415 hits) |
| K16 | multi | 99.61% (1530/1536) | 77.80% | 75.65% | 78.04% (1530 hits) |
| revised | carried | 0.00% (0/1536) | 25.26% | 0.00% | — |
| revised | context | 27.08% (416/1536) | 41.99% | 19.66% | 98.80% (416 hits) |
| revised | multi | 99.67% (1531/1536) | 59.64% | 56.90% | 59.70% (1531 hits) |
| unrevised | carried | 0.00% (0/1536) | 24.93% | 0.00% | — |
| unrevised | context | 25.26% (388/1536) | 43.49% | 21.09% | 97.42% (388 hits) |
| unrevised | multi | 99.41% (1527/1536) | 79.49% | 74.28% | 79.90% (1527 hits) |

Code writes: carried 8926/238637 (3.74%); context 95874/238637 (40.18%); multi 4991/238637 (2.09%).

## Paired contrasts at load 0.40

Differences are multi-scale minus the named baseline, in percentage points of the within-seed rate. An em dash is an unavailable conditional contrast. Its placeholder raw p-value of 1.0 ranked last inside the family of 72 and is not printed as a test result.

| Baseline | Regime | Cell | Metric | Diff | 95% CI | p raw | p Holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| carried | adjacent | K16 | bank_hit | 0.00 | [0.00, 0.00] | 1.0000 | 1.0000 |
| carried | adjacent | K16 | recall | 0.00 | [0.00, 0.00] | 1.0000 | 1.0000 |
| carried | adjacent | K16 | acc_given_hit | 0.00 | [0.00, 0.00] | 1.0000 | 1.0000 |
| carried | adjacent | revised | bank_hit | 3.32 | [1.81, 4.83] | 0.0012 | 0.0124 |
| carried | adjacent | revised | recall | 3.19 | [1.62, 4.76] | 0.0019 | 0.0195 |
| carried | adjacent | revised | acc_given_hit | -0.13 | [-0.33, 0.07] | 0.1705 | 1.0000 |
| carried | multibyte | K16 | bank_hit | 100.00 | [100.00, 100.00] | 0.0000 | 0.0000 |
| carried | multibyte | K16 | recall | 53.45 | [46.46, 60.44] | 3.897e-07 | 1.637e-05 |
| carried | multibyte | K16 | acc_given_hit | — | — | — | — |
| carried | multibyte | revised | bank_hit | 100.00 | [100.00, 100.00] | 0.0000 | 0.0000 |
| carried | multibyte | revised | recall | 37.96 | [31.24, 44.67] | 3.088e-06 | 0.0001 |
| carried | multibyte | revised | acc_given_hit | — | — | — | — |
| carried | lexical_overlap | K16 | bank_hit | 99.61 | [99.22, 100.00] | 8.378e-18 | 3.435e-16 |
| carried | lexical_overlap | K16 | recall | 52.80 | [46.96, 58.64] | 1.237e-07 | 6.306e-06 |
| carried | lexical_overlap | K16 | acc_given_hit | — | — | — | — |
| carried | lexical_overlap | revised | bank_hit | 99.67 | [99.28, 100.07] | 1.051e-17 | 4.202e-16 |
| carried | lexical_overlap | revised | recall | 34.38 | [28.30, 40.45] | 3.064e-06 | 0.0001 |
| carried | lexical_overlap | revised | acc_given_hit | — | — | — | — |
| context | adjacent | K16 | bank_hit | 100.00 | [100.00, 100.00] | 0.0000 | 0.0000 |
| context | adjacent | K16 | recall | 74.67 | [72.59, 76.76] | 8.312e-12 | 5.652e-10 |
| context | adjacent | K16 | acc_given_hit | — | — | — | — |
| context | adjacent | revised | bank_hit | 98.44 | [97.92, 98.96] | 7.376e-17 | 2.803e-15 |
| context | adjacent | revised | recall | 74.80 | [71.98, 77.63] | 6.897e-11 | 4.276e-09 |
| context | adjacent | revised | acc_given_hit | -0.13 | [-0.33, 0.07] | 0.1705 | 1.0000 |
| context | multibyte | K16 | bank_hit | 70.96 | [68.35, 73.57] | 5.786e-11 | 1.909e-09 |
| context | multibyte | K16 | recall | 31.77 | [24.44, 39.10] | 1.820e-05 | 0.0004 |
| context | multibyte | K16 | acc_given_hit | -21.21 | [-28.44, -13.99] | 0.0002 | 0.0126 |
| context | multibyte | revised | bank_hit | 63.80 | [60.57, 67.04] | 5.431e-10 | 1.358e-08 |
| context | multibyte | revised | recall | 14.13 | [8.59, 19.67] | 0.0005 | 0.0077 |
| context | multibyte | revised | acc_given_hit | -35.38 | [-40.93, -29.83] | 1.358e-06 | 9.642e-05 |
| context | lexical_overlap | K16 | bank_hit | 72.59 | [68.02, 77.16] | 2.475e-09 | 4.702e-08 |
| context | lexical_overlap | K16 | recall | 31.71 | [25.33, 38.09] | 7.319e-06 | 0.0002 |
| context | lexical_overlap | K16 | acc_given_hit | -20.60 | [-24.82, -16.38] | 8.256e-06 | 0.0005 |
| context | lexical_overlap | revised | bank_hit | 72.59 | [71.30, 73.89] | 3.661e-13 | 1.318e-11 |
| context | lexical_overlap | revised | recall | 17.64 | [10.24, 25.04] | 0.0008 | 0.0086 |
| context | lexical_overlap | revised | acc_given_hit | -39.10 | [-45.86, -32.35] | 2.619e-06 | 0.0002 |

Code-write differences at loads 0.15 and 0.40, multi-scale minus baseline, pooled within seed:

| Load | Regime | Baseline | Diff | 95% CI | p raw | p Holm |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | adjacent | carried | 0.00 | [0.00, 0.00] | 1.0000 | 1.0000 |
| 0.15 | adjacent | context | -3.71 | [-3.84, -3.58] | 4.937e-11 | 4.937e-10 |
| 0.40 | adjacent | carried | 0.00 | [0.00, 0.00] | 1.0000 | 1.0000 |
| 0.40 | adjacent | context | -4.17 | [-4.23, -4.12] | 3.508e-14 | 4.210e-13 |
| 0.15 | multibyte | carried | -0.27 | [-0.31, -0.22] | 1.551e-06 | 6.205e-06 |
| 0.15 | multibyte | context | -1.72 | [-1.89, -1.55] | 5.677e-08 | 4.542e-07 |
| 0.40 | multibyte | carried | -0.39 | [-0.46, -0.32] | 3.814e-06 | 1.144e-05 |
| 0.40 | multibyte | context | -1.77 | [-1.96, -1.58] | 9.294e-08 | 6.506e-07 |
| 0.15 | lexical_overlap | carried | -1.65 | [-1.90, -1.40] | 1.112e-06 | 5.559e-06 |
| 0.15 | lexical_overlap | context | -40.85 | [-41.99, -39.71] | 8.527e-12 | 9.380e-11 |
| 0.40 | lexical_overlap | carried | -1.65 | [-1.90, -1.41] | 9.079e-07 | 5.447e-06 |
| 0.40 | lexical_overlap | context | -38.08 | [-39.68, -36.47] | 1.496e-10 | 1.346e-09 |

Thirty-three of the 72 recall-given-a-hit contrasts are unavailable. Each one used the placeholder raw p-value of 1.0 when the family was ranked, so those placeholders sit at the bottom of the Holm order and do not take a significant rank ahead of a real test.

## Decision

The adjacent carried targets are met: K16 retention 100.00% and code writes 0.00%. The multi-scale arm also meets the 80% K16 retention target in every regime (100.00%, 100.00%, 99.61%). Its code-write rates at load 0.40 are 0.00% adjacent, 0.00% multi-byte, and 2.09% under lexical overlap. The overlap regime misses the 1% code-write bar.

Against the carried arm, adjacent K16 retention and recall are tied, and adjacent revised retention and recall improve after Holm correction. On both broken layouts, K16 and revised retention and four-choice recall improve after Holm correction. The paired conditional tests against the carried arm are not declared there. Against the context arm, retention and four-choice recall improve on the preregistered cells, including the adjacent layout the context writer had dropped. Conditional accuracy moves the other way: the multi-scale reader is worse than the context reader given a hit, and those negative differences remain after Holm correction. Keeping the value is solved more broadly than reading it back.

## Artifacts

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `held_out.lock` | `f5d93f9a144f3f123c0d2e49f295df1b69c9bf11311d6d4178b3e49f6837a8db` | 964 |
| `held_out.rows.jsonl` | `42469e1a9b9184481defe8a69d39ed5d88cede2b9ddeceabd48ffa6131759613` | 1008055 |
| `held_out.json` | `30c537fae3c3537409d752bdcaa9e67b656a783e79c24ea0859fe7a909010ff1` | 2574356 |

Frozen commit `18c6188722b1b36d9f47978710da360ceca6d338`, parent `71e932be2ccb17add58fd5bf98f84c01c4d2fcef`. LF SHA-256 of the five frozen files:

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/w34_multiscale_kv.py` | `7a6611949cb722ffc069a0ae7e397895badbe2052b8618abe7197304f95c10d2` |
| `src/tmt/runtime/w34_multiscale_layout.py` | `69a947ae1dd8f4c7fccfd7e3b09ed15f3b8bd3cd57a3edcdc2c7277b5f1262cf` |
| `scripts/w34_multiscale_layout_run.py` | `a91e62848bf0f04f25d60e5e72efa4f27079b31d8b41612fa8df8c6bd2c1bc3c` |
| `test/runtime/test_w34_multiscale_layout.py` | `3c8428edc308eb321dcef1cb37bf4e806c05b17c0f80c7f1a7e90da21806b1cc` |
| `docs/w34-d52-multiscale-conditional-kv-prereg.md` | `14fb9ac16b198e6a0e7d026b2aacb20759ad3f034bef6bb927468c970d288d39` |
