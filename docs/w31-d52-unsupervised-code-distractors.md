# Wave 31 D#52 label-free sparse writes under code distractors

The label-free sparse arm suppressed code-origin writes in the 16-slot bank and missed the joint recall criterion. Across the two nonzero code ratios it wrote **941 of 290,351** eligible code-origin offers and displaced zero definition values through code writes. At code ratio 0.40 its K = 16 recall was **27.67%** and its revised-value recall was **25.78%**, against a preregistered floor of 90% for each.

## Findings

- **Code admission.** The sparse arm wrote 335 of 97,980 code offers at ratio 0.15 and 606 of 192,371 at ratio 0.40. The pooled rates of 0.34% and 0.32% were below 1% and below both bank controls. At 0.15 the salience arm made 1,451 writes from 97,980 code offers. At 0.40 the salience and ordinary overwrite arms wrote 1.69% and 14.71% of their aligned code offers, and salience displaced 1,759 definition values through code writes. Code occupied 1.20% of filled sparse-bank slots at query time, compared with 1.91% for salience and 7.29% for ordinary overwrite. The largest sparse seed rates were 1.10% at 0.15 and 1.03% at 0.40.
- **Retention and readout.** The sparse arm wrote all 71,138 eligible definition values at each ratio. It held the target in 1,151 of 1,536 K = 16 probes at every ratio and in 1,403 of 1,536 revised probes at 0.40. When the target was present at 0.40, four-way accuracy was 28.76% for K = 16 and 25.87% for revised probes. Most of the error survived successful admission and retention.
- **Primary comparisons.** At 0.40, sparse minus ordinary overwrite was −4.56 pp for K = 16 recall, with a 95% paired CI of [−18.21, +9.09] pp, and −9.83 pp for revised recall, with a CI of [−30.09, +10.43] pp. Both Holm p-values were 1. The K = 16 and revised load-contrast intervals all included zero.
- **Revision and code sensitivity.** Across the three ratios, ordinary overwrite averaged 10.22–11.52 pp higher revised recall and 1.76–3.58 pp lower obsolete-value intrusion than salience. Ordinary overwrite at seed `33134` drove those averages, with 92.19–94.27% revised recall and 3.65–6.25% obsolete intrusion. That seed alone contributed 8.20–8.53 pp to the eight-seed mean revised-recall gap and 3.32–3.52 pp to the mean drop in obsolete intrusion. Six of the other seven overwrite seeds had revised recall of 23.44–30.73%. Seed `33101` ranged from 29.69% to 34.90%. Relative to the 25% four-way chance rate, the scores across those seven seeds give no clear evidence of consistent revised-value readout in any arm. The six overwrite-minus-salience contrasts for revised recall and obsolete intrusion across the three ratios all had `p_holm = 1` and paired 95% confidence intervals spanning zero. Among comparisons of changes from zero code, only the exploratory sparse-minus-salience contrast for obsolete intrusion at 0.40 had an adjusted p-value below 0.05. That contrast was +2.99 pp, with a 95% paired CI of [+1.12, +4.87] pp and `p_holm = 0.0275` after adjustment across the four obsolete-intrusion load contrasts.

The earlier supervised Wave 31 run at `24327c85` reached 100% recall with zero code-origin writes using definition-position and address supervision. This run used raw next-byte targets with zero explicit definition-position, code/prose, or token-type annotations reaching the block or any loss. All arms share a stream-end positional prior. In addition to inverse-square-root byte-frequency weighting, `byte_weights` multiplies each non-padding target weight by `1 + 32*exp(-d/12)`, where `d` counts bytes after the target through the end of the stream. The four `?Kv` training queries occupy the final 12 bytes. The multiplier decays smoothly from 33× on the last byte to about 13× at `d = 12` and 5× at `d = 24`. Only the sparse arm adds a write-budget loss and `raw_cache_loss`. The cache loss hard-codes induction by matching the current byte to earlier occurrences outside the local window and using the bytes immediately after those matches to predict the next byte. That key-to-value structure matches the adjacent key and value in both the definition and query grammar. The held-out sparse-arm comparisons combine changes to the training objective and write policy. The four-byte definition grammar reserves the uppercase keys and answer digits, so the result applies to this code-fragment generator. [Preregistered design](w31-d52-unsupervised-code-distractors-prereg.md) · [Supervised run](https://github.com/Mehdi-Badawi/test-model-thing/commit/24327c85)

## Frozen run

`R-W31-CODEX-D52-UNSUPERVISED-CODE-DISTRACTORS` ran once from freeze `46e3c4406f04818a00d08b73b36b38afadaa9a6e`, whose parent is `9b991119da2fec77838c964c96e6377b0a075ab1`. The eight verified-unused fit seeds were `33101, 33112, 33123, 33134, 33145, 33156, 33167, 33178`. The 32 arm-by-seed fits produced 73,728 evaluation probes in 1,589.4 seconds on Host R WSL1 `Ubuntu` with four spawned workers at niceness 10. Counts were 42,545 trainable parameters for dense SWA and 42,646 for each bank arm, a spread of 0.2374%.

The full Host R suite passed 368 tests before the freeze and 368 after the report, running `/root/tmt-venv-cpu/bin/pytest -q -ra` with the preregistered environment. Future-token logit differences were exactly 0.0 in both hard paths and the relaxed training path. The frozen initialization probe measured a maximum step–batch deviation of `8.20e-7` across arms, below the `1e-5` test tolerance. Synthetic checks using the streaming test setup and random input seeds `22`, `23`, and `24` measured maximum deviations of `8.34e-7` to `8.94e-7`, on the order of `1e-6`. The label-boundary tests forced failure on annotation reads in training and verified identical logits and bank traces under altered scoring annotations at evaluation.

The final JSON and its 32-row journal agreed exactly. The verifier checked paired seed membership, shared offer counts, empty conditional denominators, and monotone Holm p-values with seven degrees of freedom. The permanent lock, raw row journal, and atomic JSON are under `/var/tmp/tmt-w31-d52-unsupervised/runs/` on Host R. The checkout has zero `.local/` or `runs/` directories.

`frozen_identity` checks the freeze commit and its parent, the set of added files, and worktree cleanliness. It computes LF-normalized SHA-256 digests for the run record without asserting them against expected values. The runner records those digests in the result JSON.

| Frozen file | LF SHA-256 |
| --- | --- |
| `src/tmt/model/w31_unsup_salience_sparse.py` | `25300a3270092281e8b07269b30a62c2bc6f9394eaac07a7b755492399f9fd03` |
| `src/tmt/runtime/w31_unsup_code_distractors.py` | `b39ca09ee360561dd0ba2b20efacd46e70fe2d22494eb350ec485e67ebbe36ff` |
| `scripts/run_w31_unsup_code_distractors.py` | `38a7a335364509e77b527d9497260bcd0b8e0377683e524f7ac156dc17bd5877` |
| `test/runtime/test_w31_unsup_code_distractors.py` | `c0f66ff591c3eb08489a4938f0bba67f758ab1aaa40a6b2e9c3b57a051da96bf` |
| `docs/w31-d52-unsupervised-code-distractors-prereg.md` | `841f2666d2cd5f6fa7529b8f6b4e14dbd1b324ae51cb11536f46d71b629f69dd` |

## Reading the tables

Recall and obsolete intrusion average over seeds and spans. Admission and occupancy are pooled counts over eligible offers and filled bank slots. Conditional recall uses pooled hits or misses, with `None` for an empty denominator. Code-write intervals below are descriptive t intervals of the equally weighted seed rates. Paired comparisons use unadjusted 95% intervals and monotone Holm step-down p-values. The correction families are 18 arm contrasts and four load contrasts per outcome, with a separate family for each outcome.

## Recall by arm
| Code ratio | Arm | K8 | K16 | Revised | Unrevised | Obsolete intrusion |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | Dense SWA | 24.22% | 24.80% | 24.41% | 24.67% | 26.11% |
| 0.0 | Salience | 26.04% | 24.41% | 23.96% | 25.39% | 27.34% |
| 0.0 | Overwrite | 36.65% | 33.85% | 35.48% | 36.07% | 23.76% |
| 0.0 | Sparse overwrite | 25.91% | 28.52% | 27.02% | 25.91% | 25.00% |
| 0.15 | Dense SWA | 24.80% | 25.26% | 25.07% | 24.15% | 25.72% |
| 0.15 | Salience | 24.15% | 25.98% | 24.74% | 25.39% | 27.15% |
| 0.15 | Overwrite | 37.11% | 33.20% | 35.74% | 36.20% | 25.00% |
| 0.15 | Sparse overwrite | 26.30% | 27.93% | 26.69% | 26.76% | 25.39% |
| 0.4 | Dense SWA | 25.20% | 24.15% | 25.78% | 26.17% | 25.65% |
| 0.4 | Salience | 24.80% | 26.11% | 25.39% | 27.15% | 25.78% |
| 0.4 | Overwrite | 35.29% | 32.23% | 35.61% | 35.74% | 24.02% |
| 0.4 | Sparse overwrite | 26.95% | 27.67% | 25.78% | 26.82% | 26.43% |

## Bank writes
| Code ratio | Arm | Code writes / offers | Code write rate | Definition write rate | Definitions displaced by code | Code occupancy | K16 target hit | Revised target hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | Salience | 0 / 0 | None | 75.17% | 0 | 0.00% | 11.98% | 23.70% |
| 0.0 | Overwrite | 0 / 0 | None | 99.62% | 0 | 0.00% | 75.52% | 96.16% |
| 0.0 | Sparse overwrite | 0 / 0 | None | 100.00% | 0 | 0.00% | 74.93% | 90.76% |
| 0.15 | Salience | 1,451 / 97,980 | 1.48% | 75.22% | 785 | 0.86% | 11.98% | 22.79% |
| 0.15 | Overwrite | 14,023 / 97,980 | 14.31% | 99.59% | 83 | 3.76% | 75.65% | 95.70% |
| 0.15 | Sparse overwrite | 335 / 97,980 | 0.34% | 100.00% | 0 | 0.67% | 74.93% | 90.43% |
| 0.4 | Salience | 3,259 / 192,371 | 1.69% | 75.22% | 1759 | 1.91% | 11.91% | 22.66% |
| 0.4 | Overwrite | 28,291 / 192,371 | 14.71% | 99.57% | 180 | 7.29% | 75.65% | 96.22% |
| 0.4 | Sparse overwrite | 606 / 192,371 | 0.32% | 100.00% | 0 | 1.20% | 74.93% | 91.34% |

## Recall conditional on membership
| Code ratio | Arm | K16 hit | K16 miss | Revised hit | Revised miss | Old value present | Latest present alone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | Salience | 24.46% | 24.41% | 25.55% | 23.46% | 29.56% | 8.20% |
| 0.0 | Overwrite | 36.47% | 25.80% | 35.88% | 25.42% | 30.01% | 67.51% |
| 0.0 | Sparse overwrite | 29.63% | 25.19% | 27.40% | 23.24% | 32.36% | 59.31% |
| 0.15 | Salience | 23.37% | 26.33% | 24.57% | 24.79% | 29.75% | 7.42% |
| 0.15 | Overwrite | 36.49% | 22.99% | 35.99% | 30.30% | 30.27% | 67.25% |
| 0.15 | Sparse overwrite | 28.15% | 27.27% | 26.57% | 27.89% | 32.16% | 59.44% |
| 0.4 | Salience | 24.59% | 26.31% | 24.14% | 25.76% | 30.08% | 7.68% |
| 0.4 | Overwrite | 34.68% | 24.60% | 35.99% | 25.86% | 28.91% | 68.75% |
| 0.4 | Sparse overwrite | 28.76% | 24.42% | 25.87% | 24.81% | 31.77% | 60.48% |

## Unrestricted decoding

The K = 16 and revised recall columns below use argmax over the full byte vocabulary. For every arm and code ratio, those aggregate accuracies equal the four-way argmax accuracies tabulated in Recall by arm. Four-choice mass is the mean probability assigned to the four answer bytes.

| Code ratio | Arm | K16 unrestricted recall | Revised unrestricted recall | K16 four-choice mass | Revised four-choice mass |
| --- | --- | --- | --- | --- | --- |
| 0.0 | Dense SWA | 24.80% | 24.41% | 99.80% | 99.81% |
| 0.0 | Salience | 24.41% | 23.96% | 99.70% | 99.68% |
| 0.0 | Overwrite | 33.85% | 35.48% | 99.71% | 99.76% |
| 0.0 | Sparse overwrite | 28.52% | 27.02% | 99.79% | 99.78% |
| 0.15 | Dense SWA | 25.26% | 25.07% | 99.77% | 99.79% |
| 0.15 | Salience | 25.98% | 24.74% | 99.62% | 99.68% |
| 0.15 | Overwrite | 33.20% | 35.74% | 99.69% | 99.70% |
| 0.15 | Sparse overwrite | 27.93% | 26.69% | 99.76% | 99.66% |
| 0.4 | Dense SWA | 24.15% | 25.78% | 99.75% | 99.76% |
| 0.4 | Salience | 26.11% | 25.39% | 99.63% | 99.63% |
| 0.4 | Overwrite | 32.23% | 35.61% | 99.67% | 99.65% |
| 0.4 | Sparse overwrite | 27.67% | 25.78% | 99.67% | 99.68% |

## Code-write rates by seed
| Code ratio | Arm | Maximum seed rate | 95% CI for seed-mean rate | Sparse criterion |
| --- | --- | --- | --- | --- |
| 0.15 | Salience | 6.47% | [-0.34%, 3.26%] | None |
| 0.15 | Overwrite | 22.54% | [8.62%, 20.29%] | None |
| 0.15 | Sparse overwrite | 1.10% | [0.01%, 0.67%] | Fail |
| 0.4 | Salience | 7.57% | [-0.42%, 3.79%] | None |
| 0.4 | Overwrite | 22.89% | [8.67%, 20.85%] | None |
| 0.4 | Sparse overwrite | 1.03% | [0.02%, 0.61%] | Fail |

<details>
<summary>Paired arm contrasts</summary>

| Metric | Code ratio | Difference | Difference (pp) | 95% Paired CI (pp) | p_holm |
| --- | --- | --- | --- | --- | --- |
| K8 | 0.00 | Salience - Dense SWA | +1.82 | [-0.94, +4.59] | 1 |
| K8 | 0.00 | Overwrite - Dense SWA | +12.43 | [-9.14, +34.01] | 1 |
| K8 | 0.00 | Sparse overwrite - Dense SWA | +1.69 | [-0.70, +4.09] | 1 |
| K8 | 0.00 | Overwrite - Salience | +10.61 | [-11.98, +33.21] | 1 |
| K8 | 0.00 | Sparse overwrite - Salience | -0.13 | [-3.19, +2.93] | 1 |
| K8 | 0.00 | Sparse overwrite - Overwrite | -10.74 | [-31.17, +9.68] | 1 |
| K8 | 0.15 | Salience - Dense SWA | -0.65 | [-3.07, +1.76] | 1 |
| K8 | 0.15 | Overwrite - Dense SWA | +12.30 | [-8.80, +33.41] | 1 |
| K8 | 0.15 | Sparse overwrite - Dense SWA | +1.50 | [-2.29, +5.28] | 1 |
| K8 | 0.15 | Overwrite - Salience | +12.96 | [-7.32, +33.23] | 1 |
| K8 | 0.15 | Sparse overwrite - Salience | +2.15 | [-1.55, +5.85] | 1 |
| K8 | 0.15 | Sparse overwrite - Overwrite | -10.81 | [-29.45, +7.83] | 1 |
| K8 | 0.40 | Salience - Dense SWA | -0.39 | [-3.20, +2.42] | 1 |
| K8 | 0.40 | Overwrite - Dense SWA | +10.09 | [-9.20, +29.38] | 1 |
| K8 | 0.40 | Sparse overwrite - Dense SWA | +1.76 | [-0.60, +4.12] | 1 |
| K8 | 0.40 | Overwrite - Salience | +10.48 | [-9.32, +30.28] | 1 |
| K8 | 0.40 | Sparse overwrite - Salience | +2.15 | [-0.43, +4.72] | 1 |
| K8 | 0.40 | Sparse overwrite - Overwrite | -8.33 | [-27.73, +11.06] | 1 |
| K16 | 0.00 | Salience - Dense SWA | -0.39 | [-3.13, +2.35] | 1 |
| K16 | 0.00 | Overwrite - Dense SWA | +9.05 | [-7.64, +25.73] | 1 |
| K16 | 0.00 | Sparse overwrite - Dense SWA | +3.71 | [-1.13, +8.55] | 1 |
| K16 | 0.00 | Overwrite - Salience | +9.44 | [-5.31, +24.19] | 1 |
| K16 | 0.00 | Sparse overwrite - Salience | +4.10 | [+0.45, +7.76] | 0.5564 |
| K16 | 0.00 | Sparse overwrite - Overwrite | -5.34 | [-19.85, +9.17] | 1 |
| K16 | 0.15 | Salience - Dense SWA | +0.72 | [-3.80, +5.23] | 1 |
| K16 | 0.15 | Overwrite - Dense SWA | +7.94 | [-8.60, +24.49] | 1 |
| K16 | 0.15 | Sparse overwrite - Dense SWA | +2.67 | [+0.02, +5.32] | 0.7779 |
| K16 | 0.15 | Overwrite - Salience | +7.23 | [-5.54, +19.99] | 1 |
| K16 | 0.15 | Sparse overwrite - Salience | +1.95 | [-0.18, +4.08] | 0.9923 |
| K16 | 0.15 | Sparse overwrite - Overwrite | -5.27 | [-19.83, +9.28] | 1 |
| K16 | 0.40 | Salience - Dense SWA | +1.95 | [-1.59, +5.50] | 1 |
| K16 | 0.40 | Overwrite - Dense SWA | +8.07 | [-8.67, +24.81] | 1 |
| K16 | 0.40 | Sparse overwrite - Dense SWA | +3.52 | [-0.31, +7.34] | 0.9923 |
| K16 | 0.40 | Overwrite - Salience | +6.12 | [-8.11, +20.35] | 1 |
| K16 | 0.40 | Sparse overwrite - Salience | +1.56 | [+0.25, +2.88] | 0.4732 |
| K16 | 0.40 | Sparse overwrite - Overwrite | -4.56 | [-18.21, +9.09] | 1 |
| revised | 0.00 | Salience - Dense SWA | -0.46 | [-2.53, +1.62] | 1 |
| revised | 0.00 | Overwrite - Dense SWA | +11.07 | [-7.50, +29.63] | 1 |
| revised | 0.00 | Sparse overwrite - Dense SWA | +2.60 | [-0.99, +6.19] | 1 |
| revised | 0.00 | Overwrite - Salience | +11.52 | [-6.91, +29.96] | 1 |
| revised | 0.00 | Sparse overwrite - Salience | +3.06 | [-0.41, +6.53] | 1 |
| revised | 0.00 | Sparse overwrite - Overwrite | -8.46 | [-27.10, +10.18] | 1 |
| revised | 0.15 | Salience - Dense SWA | -0.33 | [-2.56, +1.91] | 1 |
| revised | 0.15 | Overwrite - Dense SWA | +10.68 | [-7.99, +29.34] | 1 |
| revised | 0.15 | Sparse overwrite - Dense SWA | +1.63 | [+0.02, +3.23] | 0.8533 |
| revised | 0.15 | Overwrite - Salience | +11.00 | [-8.12, +30.12] | 1 |
| revised | 0.15 | Sparse overwrite - Salience | +1.95 | [-0.84, +4.74] | 1 |
| revised | 0.15 | Sparse overwrite - Overwrite | -9.05 | [-28.28, +10.19] | 1 |
| revised | 0.40 | Salience - Dense SWA | -0.39 | [-2.81, +2.03] | 1 |
| revised | 0.40 | Overwrite - Dense SWA | +9.83 | [-9.50, +29.16] | 1 |
| revised | 0.40 | Sparse overwrite - Dense SWA | +0.00 | [-3.79, +3.79] | 1 |
| revised | 0.40 | Overwrite - Salience | +10.22 | [-9.46, +29.90] | 1 |
| revised | 0.40 | Sparse overwrite - Salience | +0.39 | [-1.65, +2.43] | 1 |
| revised | 0.40 | Sparse overwrite - Overwrite | -9.83 | [-30.09, +10.43] | 1 |
| obsolete | 0.00 | Salience - Dense SWA | +1.24 | [-2.38, +4.86] | 1 |
| obsolete | 0.00 | Overwrite - Dense SWA | -2.34 | [-8.30, +3.61] | 1 |
| obsolete | 0.00 | Sparse overwrite - Dense SWA | -1.11 | [-3.97, +1.76] | 1 |
| obsolete | 0.00 | Overwrite - Salience | -3.58 | [-12.09, +4.93] | 1 |
| obsolete | 0.00 | Sparse overwrite - Salience | -2.34 | [-5.06, +0.37] | 1 |
| obsolete | 0.00 | Sparse overwrite - Overwrite | +1.24 | [-7.20, +9.67] | 1 |
| obsolete | 0.15 | Salience - Dense SWA | +1.43 | [-2.77, +5.64] | 1 |
| obsolete | 0.15 | Overwrite - Dense SWA | -0.72 | [-7.36, +5.92] | 1 |
| obsolete | 0.15 | Sparse overwrite - Dense SWA | -0.33 | [-4.52, +3.87] | 1 |
| obsolete | 0.15 | Overwrite - Salience | -2.15 | [-10.61, +6.31] | 1 |
| obsolete | 0.15 | Sparse overwrite - Salience | -1.76 | [-6.22, +2.71] | 1 |
| obsolete | 0.15 | Sparse overwrite - Overwrite | +0.39 | [-6.08, +6.86] | 1 |
| obsolete | 0.40 | Salience - Dense SWA | +0.13 | [-2.17, +2.43] | 1 |
| obsolete | 0.40 | Overwrite - Dense SWA | -1.63 | [-9.38, +6.13] | 1 |
| obsolete | 0.40 | Sparse overwrite - Dense SWA | +0.78 | [-2.95, +4.51] | 1 |
| obsolete | 0.40 | Overwrite - Salience | -1.76 | [-10.46, +6.94] | 1 |
| obsolete | 0.40 | Sparse overwrite - Salience | +0.65 | [-2.74, +4.04] | 1 |
| obsolete | 0.40 | Sparse overwrite - Overwrite | +2.41 | [-6.61, +11.43] | 1 |
| unrevised | 0.00 | Salience - Dense SWA | +0.72 | [-1.69, +3.12] | 1 |
| unrevised | 0.00 | Overwrite - Dense SWA | +11.39 | [-9.52, +32.31] | 1 |
| unrevised | 0.00 | Sparse overwrite - Dense SWA | +1.24 | [-1.35, +3.83] | 1 |
| unrevised | 0.00 | Overwrite - Salience | +10.68 | [-10.39, +31.75] | 1 |
| unrevised | 0.00 | Sparse overwrite - Salience | +0.52 | [-2.39, +3.43] | 1 |
| unrevised | 0.00 | Sparse overwrite - Overwrite | -10.16 | [-29.92, +9.61] | 1 |
| unrevised | 0.15 | Salience - Dense SWA | +1.24 | [-2.56, +5.03] | 1 |
| unrevised | 0.15 | Overwrite - Dense SWA | +12.04 | [-7.56, +31.65] | 1 |
| unrevised | 0.15 | Sparse overwrite - Dense SWA | +2.60 | [+0.86, +4.35] | 0.1715 |
| unrevised | 0.15 | Overwrite - Salience | +10.81 | [-11.35, +32.97] | 1 |
| unrevised | 0.15 | Sparse overwrite - Salience | +1.37 | [-1.73, +4.46] | 1 |
| unrevised | 0.15 | Sparse overwrite - Overwrite | -9.44 | [-30.01, +11.13] | 1 |
| unrevised | 0.40 | Salience - Dense SWA | +0.98 | [-1.93, +3.89] | 1 |
| unrevised | 0.40 | Overwrite - Dense SWA | +9.57 | [-9.01, +28.15] | 1 |
| unrevised | 0.40 | Sparse overwrite - Dense SWA | +0.65 | [-2.02, +3.32] | 1 |
| unrevised | 0.40 | Overwrite - Salience | +8.59 | [-12.03, +29.22] | 1 |
| unrevised | 0.40 | Sparse overwrite - Salience | -0.33 | [-3.91, +3.26] | 1 |
| unrevised | 0.40 | Sparse overwrite - Overwrite | -8.92 | [-26.84, +9.00] | 1 |

</details>

<details>
<summary>Paired changes from zero code</summary>

| Metric | Code ratio | Difference | Difference (pp) | 95% Paired CI (pp) | p_holm |
| --- | --- | --- | --- | --- | --- |
| K8 | 0.15 | Sparse overwrite - Salience | +2.28 | [-1.24, +5.80] | 0.3668 |
| K8 | 0.15 | Sparse overwrite - Overwrite | -0.07 | [-4.73, +4.60] | 0.9746 |
| K8 | 0.40 | Sparse overwrite - Salience | +2.28 | [+0.22, +4.33] | 0.1372 |
| K8 | 0.40 | Sparse overwrite - Overwrite | +2.41 | [-0.83, +5.65] | 0.3668 |
| K16 | 0.15 | Sparse overwrite - Salience | -2.15 | [-6.71, +2.42] | 0.9071 |
| K16 | 0.15 | Sparse overwrite - Overwrite | +0.07 | [-3.35, +3.48] | 1 |
| K16 | 0.40 | Sparse overwrite - Salience | -2.54 | [-5.60, +0.53] | 0.3639 |
| K16 | 0.40 | Sparse overwrite - Overwrite | +0.78 | [-2.37, +3.93] | 1 |
| revised | 0.15 | Sparse overwrite - Salience | -1.11 | [-3.49, +1.27] | 0.9228 |
| revised | 0.15 | Sparse overwrite - Overwrite | -0.59 | [-3.02, +1.85] | 1 |
| revised | 0.40 | Sparse overwrite - Salience | -2.67 | [-6.89, +1.55] | 0.7128 |
| revised | 0.40 | Sparse overwrite - Overwrite | -1.37 | [-6.48, +3.74] | 1 |
| obsolete | 0.15 | Sparse overwrite - Salience | +0.59 | [-3.56, +4.73] | 1 |
| obsolete | 0.15 | Sparse overwrite - Overwrite | -0.85 | [-4.59, +2.90] | 1 |
| obsolete | 0.40 | Sparse overwrite - Salience | +2.99 | [+1.12, +4.87] | 0.02753 |
| obsolete | 0.40 | Sparse overwrite - Overwrite | +1.17 | [-0.98, +3.33] | 0.7183 |
| unrevised | 0.15 | Sparse overwrite - Salience | +0.85 | [-1.91, +3.60] | 1 |
| unrevised | 0.15 | Sparse overwrite - Overwrite | +0.72 | [-2.52, +3.95] | 1 |
| unrevised | 0.40 | Sparse overwrite - Salience | -0.85 | [-4.01, +2.32] | 1 |
| unrevised | 0.40 | Sparse overwrite - Overwrite | +1.24 | [-2.40, +4.87] | 1 |

</details>

<details>
<summary>Per-seed recall</summary>

| Seed | Arm | K8 at 0 / .15 / .40 | K16 at 0 / .15 / .40 | revised at 0 / .15 / .40 | unrevised at 0 / .15 / .40 | obsolete at 0 / .15 / .40 |
| --- | --- | --- | --- | --- | --- | --- |
| 33101 | Dense SWA | 24.48% / 20.83% / 21.35% | 25.52% / 26.04% / 29.17% | 26.56% / 22.40% / 24.48% | 21.35% / 21.88% / 25.00% | 21.88% / 23.44% / 26.56% |
| 33101 | Salience | 22.40% / 23.44% / 24.48% | 26.04% / 25.52% / 23.96% | 27.60% / 27.60% / 25.52% | 26.56% / 23.96% / 24.48% | 21.35% / 19.79% / 21.35% |
| 33101 | Overwrite | 37.50% / 38.54% / 37.50% | 33.33% / 33.85% / 30.73% | 34.90% / 32.81% / 29.69% | 41.67% / 44.27% / 40.10% | 25.00% / 21.35% / 26.56% |
| 33101 | Sparse overwrite | 23.96% / 23.96% / 27.08% | 26.56% / 29.17% / 26.56% | 23.44% / 22.92% / 26.04% | 23.44% / 24.48% / 25.52% | 20.83% / 23.44% / 27.08% |
| 33112 | Dense SWA | 23.96% / 27.60% / 20.31% | 23.96% / 26.56% / 25.00% | 21.88% / 27.08% / 28.65% | 24.48% / 23.44% / 23.44% | 27.60% / 20.31% / 19.27% |
| 33112 | Salience | 28.65% / 20.83% / 26.56% | 26.04% / 24.48% / 27.60% | 17.71% / 23.96% / 22.40% | 22.92% / 20.83% / 26.56% | 23.44% / 27.08% / 21.35% |
| 33112 | Overwrite | 26.56% / 26.04% / 22.92% | 25.52% / 24.48% / 23.44% | 25.52% / 26.56% / 27.08% | 22.40% / 24.48% / 23.96% | 22.40% / 24.48% / 23.44% |
| 33112 | Sparse overwrite | 23.96% / 24.48% / 23.44% | 27.60% / 28.12% / 26.56% | 26.04% / 28.12% / 19.79% | 26.56% / 23.96% / 26.56% | 23.96% / 20.83% / 22.40% |
| 33123 | Dense SWA | 26.56% / 30.21% / 29.69% | 24.48% / 22.92% / 20.83% | 21.88% / 23.44% / 26.04% | 22.92% / 23.44% / 27.60% | 26.56% / 29.69% / 28.12% |
| 33123 | Salience | 32.29% / 31.25% / 27.08% | 23.44% / 25.00% / 25.00% | 25.00% / 21.35% / 25.00% | 27.60% / 32.29% / 32.29% | 30.21% / 25.00% / 28.65% |
| 33123 | Overwrite | 26.56% / 32.81% / 26.56% | 23.96% / 23.96% / 23.44% | 25.00% / 26.56% / 27.08% | 25.00% / 23.44% / 29.69% | 29.69% / 27.60% / 29.17% |
| 33123 | Sparse overwrite | 29.17% / 23.96% / 27.60% | 26.04% / 26.04% / 26.04% | 26.56% / 26.56% / 24.48% | 26.04% / 25.52% / 24.48% | 24.48% / 25.00% / 27.60% |
| 33134 | Dense SWA | 22.92% / 23.44% / 25.52% | 24.48% / 23.44% / 22.40% | 26.56% / 28.12% / 27.60% | 24.48% / 26.56% / 28.12% | 22.92% / 24.48% / 27.60% |
| 33134 | Salience | 22.92% / 24.48% / 22.92% | 29.69% / 35.42% / 32.29% | 26.56% / 26.04% / 26.04% | 23.44% / 20.83% / 23.44% | 33.33% / 32.81% / 30.73% |
| 33134 | Overwrite | 98.44% / 96.35% / 90.62% | 82.29% / 79.69% / 79.69% | 92.19% / 93.23% / 94.27% | 94.79% / 93.23% / 90.62% | 5.21% / 6.25% / 3.65% |
| 33134 | Sparse overwrite | 28.65% / 32.29% / 26.04% | 35.94% / 31.77% / 35.42% | 30.21% / 28.65% / 25.00% | 28.65% / 26.56% / 31.25% | 28.65% / 22.40% / 30.21% |
| 33145 | Dense SWA | 23.96% / 23.44% / 28.12% | 29.17% / 29.17% / 22.40% | 25.52% / 22.92% / 23.96% | 27.60% / 25.00% / 29.69% | 31.77% / 32.81% / 28.12% |
| 33145 | Salience | 28.12% / 23.96% / 27.08% | 23.44% / 21.88% / 24.48% | 22.40% / 24.48% / 27.60% | 26.04% / 26.04% / 27.08% | 31.25% / 30.21% / 29.69% |
| 33145 | Overwrite | 25.52% / 27.60% / 29.17% | 26.04% / 26.04% / 25.00% | 25.00% / 26.56% / 27.08% | 21.88% / 25.00% / 24.48% | 30.21% / 30.21% / 30.73% |
| 33145 | Sparse overwrite | 23.96% / 26.56% / 26.56% | 25.00% / 26.04% / 26.56% | 23.96% / 24.48% / 26.04% | 21.88% / 27.08% / 26.04% | 31.77% / 31.25% / 31.25% |
| 33156 | Dense SWA | 25.00% / 23.96% / 25.00% | 25.00% / 26.56% / 24.48% | 25.00% / 24.48% / 25.00% | 23.44% / 23.44% / 25.00% | 29.69% / 32.29% / 30.21% |
| 33156 | Salience | 22.92% / 23.96% / 24.48% | 21.88% / 26.04% / 24.48% | 22.92% / 22.92% / 24.48% | 25.52% / 23.96% / 25.00% | 31.25% / 31.25% / 28.65% |
| 33156 | Overwrite | 28.12% / 26.56% / 24.48% | 28.65% / 27.08% / 22.40% | 26.04% / 29.17% / 23.44% | 27.60% / 31.25% / 29.17% | 34.38% / 36.46% / 32.29% |
| 33156 | Sparse overwrite | 25.52% / 25.52% / 28.65% | 25.00% / 28.65% / 25.00% | 24.48% / 22.92% / 26.04% | 24.48% / 26.56% / 23.44% | 23.44% / 25.52% / 20.83% |
| 33167 | Dense SWA | 24.48% / 22.40% / 26.04% | 22.40% / 22.40% / 22.92% | 25.52% / 26.04% / 22.92% | 29.17% / 25.00% / 27.60% | 22.92% / 22.92% / 22.92% |
| 33167 | Salience | 23.96% / 20.83% / 22.92% | 22.40% / 23.44% / 24.48% | 25.52% / 25.52% / 24.48% | 27.60% / 30.73% / 30.73% | 21.88% / 26.56% / 21.35% |
| 33167 | Overwrite | 26.04% / 20.31% / 22.40% | 25.52% / 23.44% / 27.60% | 30.73% / 27.60% / 28.12% | 29.17% / 23.44% / 25.00% | 19.79% / 27.08% / 20.31% |
| 33167 | Sparse overwrite | 23.44% / 23.96% / 26.56% | 25.52% / 24.48% / 25.00% | 28.65% / 30.21% / 29.69% | 29.17% / 31.77% / 29.17% | 21.88% / 25.00% / 24.48% |
| 33178 | Dense SWA | 22.40% / 26.56% / 25.52% | 23.44% / 25.00% / 26.04% | 22.40% / 26.04% / 27.60% | 23.96% / 24.48% / 22.92% | 25.52% / 19.79% / 22.40% |
| 33178 | Salience | 27.08% / 24.48% / 22.92% | 22.40% / 26.04% / 26.56% | 23.96% / 26.04% / 27.60% | 23.44% / 24.48% / 27.60% | 26.04% / 24.48% / 24.48% |
| 33178 | Overwrite | 24.48% / 28.65% / 28.65% | 25.52% / 27.08% / 25.52% | 24.48% / 23.44% / 28.12% | 26.04% / 24.48% / 22.92% | 23.44% / 26.56% / 26.04% |
| 33178 | Sparse overwrite | 28.65% / 29.69% / 29.69% | 36.46% / 29.17% / 30.21% | 32.81% / 29.69% / 29.17% | 27.08% / 28.12% / 28.12% | 25.00% / 29.69% / 27.60% |

</details>

## Post-Audit Disclosure Note

The documentation on top of report commit `e5a3a6371fa072ce1749911d4a48530430d44adb` addresses M1, M2, L1, L2, and L3 from `VPS-AUDIT-CLAUDE-W31-D52-UNSUPERVISED-CODE-DISTRACTORS` (`aba24fcc`). It discloses the two training priors and the seed concentration of the overwrite results, clarifies decoding and parity scope and how the freeze digests are recorded, and gives comma-formatted counts in the prose.

All table rows match the original report byte for byte. The diff from freeze `46e3c4406f04818a00d08b73b36b38afadaa9a6e` is 0 bytes for `src/`, `test/`, `scripts/`, and `docs/w31-d52-unsupervised-code-distractors-prereg.md`.

The full Host R WSL1 `Ubuntu` suite returned 368 passed, 0 failed, and 0 skipped with `pytest -q -p no:cacheprovider`, the gated `g++` on `PATH`, and `TMPDIR=/var/tmp`.

The pre-note LF SHA-256 is `53646a658800d3b8d0e6ee50ff67530f1e2bd6121bdde05a8c0d11f8090b5467`. Hash the UTF-8 report with LF line endings through the LF ending the final `</details>` line. Exclude the additional LF that creates the single separating blank line, then exclude this heading and the rest of the note.
