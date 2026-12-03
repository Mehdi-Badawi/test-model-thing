# Wave 31 D#52. Supervised sparse salience KV across code ratios

Run `R-W31-CODEX-D52-SALIENCE-KV-CODE-DISTRACTORS-OVERWRITE`. The sparse arm received **oracle training-time layout supervision** (ground-truth `is_definition` positions and key-identity margin targets), whereas `salience_kv` and `salience_kv_overwrite` baselines were unsupervised. There is **no ablation isolating architecture from supervision**; there was **0 evaluation-time label leakage**, and label-free regularization is evaluated separately. The sparse arm **met** the preregistered absolute recall and false-write criterion. At 40% code pieces its K = 16 recall was **100.00%**, latest recall was **100.00%**, and it wrote **0 of 194,163** eligible code-origin tokens. Ordinary overwrite **did not meet the joint criterion at any ratio**.

The baselines showed no statistically significant degradation across 0% / 15% / 40% code ratios in K = 8, K = 16 and latest recall (all corresponding load-change Holm p >= 0.44). At 40%, latest recall changed by -0.07 pp for salience and -0.78 pp for overwrite. Ordinary overwrite already failed the joint criterion at 0% code. The sparse advantage is constant across ratios rather than code-load-specific. The result applies to the combined supervised admission, write regularization and margin-gated overwrite recipe. The task uses compact synthetic function definitions, disjoint distractor and function vocabularies, and mixed-ratio training. Code distractors contain no `~`, `?`, newline, or uppercase letters, making definitions and distractors separable at the byte-class level. It measures code-load sensitivity at evaluation and differs from the Wave 30 training setup. [Frozen protocol](w31-d52-salience-kv-code-distractors-prereg.md)

## Overwrite resolution

| Code ratio | Latest Δ pp | Latest Holm p | Obsolete Δ pp | Obsolete Holm p | Joint criterion |
| --- | --- | --- | --- | --- | --- |
| 0.00 | +21.29 | 0.1057 | -20.25 | 0.002456 | No |
| 0.15 | +21.42 | 0.1057 | -20.38 | 0.007294 | No |
| 0.40 | +20.57 | 0.1057 | -19.79 | 0.007294 | No |

Differences are ordinary overwrite minus salience KV. Positive latest recall and negative obsolete intrusion favor overwrite. This is the prespecified joint criterion at each ratio. The eight independent units are seeds and the paired two-sided tests have seven degrees of freedom.

## Recall and intrusion by code ratio

| Code ratio | Arm | K = 8 recall | K = 16 recall | Latest recall | Obsolete intrusion | Unrevised recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Dense | 43.16% | 37.63% | 36.59% | 31.58% | 40.17% |
| 0.00 | Salience | 65.36% | 52.47% | 51.24% | 33.33% | 58.92% |
| 0.00 | Overwrite | 77.41% | 71.22% | 72.53% | 13.09% | 75.78% |
| 0.00 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| 0.15 | Dense | 42.97% | 35.87% | 36.65% | 32.68% | 39.58% |
| 0.15 | Salience | 66.80% | 50.98% | 50.91% | 33.20% | 58.59% |
| 0.15 | Overwrite | 76.50% | 70.96% | 72.33% | 12.83% | 74.67% |
| 0.15 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| 0.40 | Dense | 42.84% | 36.65% | 37.50% | 31.58% | 39.91% |
| 0.40 | Salience | 66.02% | 51.63% | 51.17% | 33.14% | 59.31% |
| 0.40 | Overwrite | 76.50% | 71.09% | 71.74% | 13.35% | 74.61% |
| 0.40 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |

Neither K = 16 recall nor latest recall showed a positive code-load interaction at Holm-adjusted `p < 0.05`. A load interaction compares each arm's change from its own zero-code score. At 0.40 code, mean latest recall moved by −0.07 percentage points for salience and −0.78 for ordinary overwrite. These controls had similar recall across code ratios after mixed-ratio training. The sparse arm's absolute recall advantage was also present in the zero-code condition.

## Bank behavior

Hit rates average across seeds and spans. Code and definition write rates pool eligible offers over all four layouts and three spans. Code occupancy divides code-origin slots by filled slots at the query. In the zero-code condition, the code write rate and gate mass have no denominator. Dense SWA has no bank.

| Code ratio | Bank arm | K8 hit | K16 hit | Latest hit | Obsolete hit | Latest without obsolete | Code writes / offers | Code write rate | Code gate ≥ 0 | Mean code gate mass | Code slot occupancy | Values displaced by code | Definition write rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience | 39.65% | 31.38% | 35.16% | 32.94% | 23.89% | 0 / 0 | — | — | — | 0.00% | 0 | 65.76% |
| 0.00 | Overwrite | 61.85% | 54.36% | 52.21% | 3.91% | 50.98% | 0 / 0 | — | — | — | 0.00% | 0 | 92.66% |
| 0.00 | Sparse | 100.00% | 100.00% | 100.00% | 0.26% | 99.74% | 0 / 0 | — | — | — | 0.00% | 0 | 100.00% |
| 0.15 | Salience | 39.52% | 31.18% | 34.90% | 32.62% | 23.96% | 11,066 / 98,266 | 11.26% | 44.14% | 45.31% | 6.70% | 1,000 | 65.75% |
| 0.15 | Overwrite | 59.18% | 53.91% | 50.00% | 3.71% | 48.89% | 51,083 / 98,266 | 51.98% | 51.59% | 48.46% | 14.59% | 5,180 | 92.62% |
| 0.15 | Sparse | 100.00% | 100.00% | 100.00% | 0.26% | 99.74% | 0 / 98,266 | 0.00% | 0.00% | 0.01% | 0.00% | 0 | 100.00% |
| 0.40 | Salience | 39.45% | 31.12% | 34.90% | 32.49% | 24.09% | 21,928 / 194,163 | 11.29% | 43.84% | 45.18% | 12.97% | 2,066 | 65.71% |
| 0.40 | Overwrite | 58.79% | 53.26% | 48.70% | 3.78% | 47.66% | 100,723 / 194,163 | 51.88% | 51.71% | 48.54% | 27.21% | 10,907 | 92.55% |
| 0.40 | Sparse | 100.00% | 100.00% | 100.00% | 0.26% | 99.74% | 0 / 194,163 | 0.00% | 0.00% | 0.01% | 0.00% | 0 | 100.00% |

At 0.40 code, code tokens occupied 12.97% of filled salience slots and 27.21% of ordinary overwrite slots at the query. Code-origin offers displaced 2,066 and 10,907 definition values, respectively. Sparse admission prevented all such displacements. Pooled sparse code-origin writes: 0/98,266 at 15% + 0/194,163 at 40% = **0/292,429**. On revised probes the sparse bank always held the latest value and retained the obsolete value in 0.26% of cases. Prediction chose the latest value on every probe.

## Per-seed results

### Code ratio 0.00

| Seed | Arm | K = 8 recall | K = 16 recall | Latest recall | Obsolete intrusion | Unrevised recall | K16 hit | Latest hit | Code writes / offers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28601 | Dense | 48.44% | 34.38% | 36.98% | 32.81% | 42.19% | — | — | — |
| 28601 | Salience | 82.81% | 63.02% | 58.85% | 35.94% | 67.71% | 35.94% | 43.23% | 0 / 0 |
| 28601 | Overwrite | 78.12% | 61.98% | 67.19% | 12.50% | 76.04% | 42.19% | 34.90% | 0 / 0 |
| 28601 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28612 | Dense | 41.67% | 37.50% | 30.73% | 33.85% | 35.94% | — | — | — |
| 28612 | Salience | 56.25% | 49.48% | 51.56% | 28.12% | 47.40% | 57.81% | 61.46% | 0 / 0 |
| 28612 | Overwrite | 82.29% | 74.48% | 81.25% | 9.90% | 76.56% | 55.73% | 56.77% | 0 / 0 |
| 28612 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28623 | Dense | 28.65% | 35.42% | 34.38% | 27.60% | 36.46% | — | — | — |
| 28623 | Salience | 63.54% | 62.50% | 50.52% | 40.62% | 63.54% | 42.71% | 40.10% | 0 / 0 |
| 28623 | Overwrite | 79.17% | 77.60% | 79.17% | 10.94% | 75.00% | 56.25% | 53.12% | 0 / 0 |
| 28623 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28634 | Dense | 42.71% | 34.90% | 40.10% | 30.21% | 40.62% | — | — | — |
| 28634 | Salience | 75.52% | 35.42% | 50.00% | 34.38% | 60.42% | 7.29% | 27.08% | 0 / 0 |
| 28634 | Overwrite | 77.60% | 77.60% | 71.35% | 11.46% | 80.73% | 53.65% | 47.92% | 0 / 0 |
| 28634 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28645 | Dense | 50.52% | 38.54% | 38.02% | 38.02% | 43.75% | — | — | — |
| 28645 | Salience | 72.92% | 60.42% | 57.81% | 30.21% | 67.19% | 32.81% | 34.38% | 0 / 0 |
| 28645 | Overwrite | 83.33% | 72.40% | 76.04% | 13.02% | 82.81% | 47.92% | 46.88% | 0 / 0 |
| 28645 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28656 | Dense | 52.08% | 40.10% | 41.15% | 28.12% | 46.35% | — | — | — |
| 28656 | Salience | 51.56% | 44.27% | 44.79% | 28.12% | 51.04% | 25.52% | 25.00% | 0 / 0 |
| 28656 | Overwrite | 86.46% | 75.00% | 84.90% | 5.73% | 85.94% | 63.02% | 64.06% | 0 / 0 |
| 28656 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28667 | Dense | 40.10% | 32.81% | 33.33% | 30.73% | 35.94% | — | — | — |
| 28667 | Salience | 49.48% | 34.90% | 36.46% | 32.29% | 45.31% | 0.00% | 0.52% | 0 / 0 |
| 28667 | Overwrite | 93.75% | 90.10% | 86.98% | 6.77% | 92.71% | 79.69% | 78.12% | 0 / 0 |
| 28667 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |
| 28678 | Dense | 41.15% | 47.40% | 38.02% | 31.25% | 40.10% | — | — | — |
| 28678 | Salience | 70.83% | 69.79% | 59.90% | 36.98% | 68.75% | 48.96% | 49.48% | 0 / 0 |
| 28678 | Overwrite | 38.54% | 40.62% | 33.33% | 34.38% | 36.46% | 36.46% | 35.94% | 0 / 0 |
| 28678 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 0 |

### Code ratio 0.15

| Seed | Arm | K = 8 recall | K = 16 recall | Latest recall | Obsolete intrusion | Unrevised recall | K16 hit | Latest hit | Code writes / offers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28601 | Dense | 47.40% | 34.90% | 37.50% | 33.33% | 39.58% | — | — | — |
| 28601 | Salience | 82.81% | 63.54% | 58.85% | 36.98% | 70.83% | 35.94% | 43.23% | 80 / 12,186 |
| 28601 | Overwrite | 79.17% | 63.54% | 65.62% | 10.42% | 72.40% | 42.19% | 33.85% | 8,218 / 12,186 |
| 28601 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,186 |
| 28612 | Dense | 42.19% | 38.02% | 29.17% | 33.33% | 35.94% | — | — | — |
| 28612 | Salience | 57.81% | 47.92% | 51.04% | 29.69% | 46.88% | 57.81% | 61.46% | 388 / 12,253 |
| 28612 | Overwrite | 79.69% | 71.88% | 79.17% | 11.46% | 75.00% | 56.77% | 52.08% | 5,036 / 12,253 |
| 28612 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,253 |
| 28623 | Dense | 28.65% | 27.08% | 34.38% | 29.69% | 32.29% | — | — | — |
| 28623 | Salience | 67.19% | 62.50% | 50.00% | 39.06% | 65.10% | 43.23% | 39.58% | 1,407 / 12,570 |
| 28623 | Overwrite | 78.65% | 74.48% | 80.73% | 8.33% | 75.52% | 55.21% | 51.04% | 5,631 / 12,570 |
| 28623 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,570 |
| 28634 | Dense | 41.67% | 31.77% | 38.02% | 32.81% | 38.54% | — | — | — |
| 28634 | Salience | 74.48% | 34.90% | 50.00% | 33.33% | 58.33% | 7.29% | 27.08% | 24 / 12,591 |
| 28634 | Overwrite | 75.52% | 77.60% | 70.31% | 12.50% | 78.12% | 53.65% | 44.27% | 8,059 / 12,591 |
| 28634 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,591 |
| 28645 | Dense | 50.00% | 39.06% | 38.54% | 37.50% | 46.35% | — | — | — |
| 28645 | Salience | 71.35% | 59.90% | 54.17% | 29.69% | 65.62% | 30.73% | 33.33% | 4,580 / 12,557 |
| 28645 | Overwrite | 80.21% | 72.92% | 72.40% | 15.62% | 80.73% | 46.88% | 43.23% | 7,836 / 12,557 |
| 28645 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,557 |
| 28656 | Dense | 51.56% | 38.54% | 41.15% | 30.73% | 47.92% | — | — | — |
| 28656 | Salience | 54.69% | 44.27% | 45.83% | 27.60% | 50.00% | 25.52% | 25.00% | 1,534 / 12,267 |
| 28656 | Overwrite | 86.98% | 74.48% | 81.25% | 6.25% | 84.90% | 60.42% | 63.02% | 5,643 / 12,267 |
| 28656 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,267 |
| 28667 | Dense | 42.19% | 32.29% | 34.38% | 31.25% | 36.46% | — | — | — |
| 28667 | Salience | 49.48% | 31.77% | 35.94% | 35.42% | 46.88% | 0.00% | 0.00% | 1,114 / 12,200 |
| 28667 | Overwrite | 91.67% | 90.62% | 91.67% | 4.17% | 93.23% | 79.69% | 77.60% | 5,972 / 12,200 |
| 28667 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 12,200 |
| 28678 | Dense | 40.10% | 45.31% | 40.10% | 32.81% | 39.58% | — | — | — |
| 28678 | Salience | 76.56% | 63.02% | 61.46% | 33.85% | 65.10% | 48.96% | 49.48% | 1,939 / 11,642 |
| 28678 | Overwrite | 40.10% | 42.19% | 37.50% | 33.85% | 37.50% | 36.46% | 34.90% | 4,688 / 11,642 |
| 28678 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 11,642 |

### Code ratio 0.40

| Seed | Arm | K = 8 recall | K = 16 recall | Latest recall | Obsolete intrusion | Unrevised recall | K16 hit | Latest hit | Code writes / offers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28601 | Dense | 47.40% | 33.33% | 38.02% | 31.25% | 43.23% | — | — | — |
| 28601 | Salience | 82.81% | 62.50% | 56.25% | 38.54% | 68.23% | 35.94% | 43.23% | 167 / 24,579 |
| 28601 | Overwrite | 77.08% | 61.98% | 67.71% | 12.50% | 72.92% | 40.62% | 34.90% | 16,264 / 24,579 |
| 28601 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,579 |
| 28612 | Dense | 44.27% | 35.42% | 30.73% | 33.33% | 36.46% | — | — | — |
| 28612 | Salience | 56.77% | 49.48% | 53.12% | 28.12% | 47.92% | 57.29% | 61.98% | 788 / 24,043 |
| 28612 | Overwrite | 79.69% | 71.88% | 80.21% | 11.46% | 77.60% | 55.73% | 53.12% | 10,001 / 24,043 |
| 28612 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,043 |
| 28623 | Dense | 28.12% | 31.77% | 36.46% | 29.69% | 34.90% | — | — | — |
| 28623 | Salience | 66.15% | 63.02% | 51.04% | 40.10% | 70.31% | 43.23% | 40.62% | 2,767 / 24,210 |
| 28623 | Overwrite | 79.17% | 78.65% | 79.69% | 8.85% | 72.40% | 55.21% | 48.96% | 10,645 / 24,210 |
| 28623 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,210 |
| 28634 | Dense | 42.71% | 35.42% | 40.10% | 31.25% | 40.62% | — | — | — |
| 28634 | Salience | 75.52% | 33.33% | 50.00% | 32.81% | 58.33% | 7.29% | 28.12% | 53 / 24,560 |
| 28634 | Overwrite | 76.04% | 77.60% | 68.75% | 13.54% | 77.60% | 51.56% | 42.71% | 15,630 / 24,560 |
| 28634 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,560 |
| 28645 | Dense | 48.96% | 40.62% | 36.98% | 39.58% | 42.71% | — | — | — |
| 28645 | Salience | 72.92% | 60.94% | 56.25% | 29.69% | 65.62% | 30.73% | 30.73% | 8,616 / 24,689 |
| 28645 | Overwrite | 80.21% | 72.40% | 71.35% | 14.06% | 81.25% | 46.88% | 40.10% | 15,769 / 24,689 |
| 28645 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,689 |
| 28656 | Dense | 52.08% | 41.67% | 43.75% | 27.60% | 46.88% | — | — | — |
| 28656 | Salience | 53.65% | 46.35% | 45.83% | 28.12% | 48.44% | 25.52% | 25.00% | 3,095 / 24,452 |
| 28656 | Overwrite | 86.98% | 76.56% | 82.81% | 5.21% | 85.42% | 61.46% | 60.42% | 10,811 / 24,452 |
| 28656 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 24,452 |
| 28667 | Dense | 40.62% | 31.25% | 32.29% | 29.69% | 38.02% | — | — | — |
| 28667 | Salience | 47.92% | 33.33% | 35.42% | 32.81% | 47.40% | 0.00% | 0.00% | 2,289 / 23,827 |
| 28667 | Overwrite | 93.75% | 89.58% | 89.06% | 5.73% | 91.15% | 78.12% | 77.60% | 12,062 / 23,827 |
| 28667 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 23,827 |
| 28678 | Dense | 38.54% | 43.75% | 41.67% | 30.21% | 36.46% | — | — | — |
| 28678 | Salience | 72.40% | 64.06% | 61.46% | 34.90% | 68.23% | 48.96% | 49.48% | 4,153 / 23,803 |
| 28678 | Overwrite | 39.06% | 40.10% | 34.38% | 35.42% | 38.54% | 36.46% | 31.77% | 9,541 / 23,803 |
| 28678 | Sparse | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 0 / 23,803 |

## Paired contrasts

Effect sizes and nominal 95% paired confidence intervals are in percentage points. The direction column counts seeds with positive, negative and tied differences, in that order. Holm–Bonferroni pools 18 arm/ratio tests per metric, without across-metric correction. The load analysis uses its own family of four tests per metric.

### K = 8 recall

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience − Dense | +22.20 | [+11.18, +33.22] | 7/1/0 | 0.002054 | 0.01722 |
| 0.00 | Overwrite − Dense | +34.24 | [+19.89, +48.60] | 7/1/0 | 0.000781 | 0.00781 |
| 0.00 | Sparse − Dense | +56.84 | [+50.61, +63.06] | 8/0/0 | 1.154e-07 | 1.846e-06 |
| 0.00 | Overwrite − Salience | +12.04 | [-8.23, +32.32] | 6/2/0 | 0.2029 | 0.6087 |
| 0.00 | Sparse − Salience | +34.64 | [+24.53, +44.75] | 8/0/0 | 8.415e-05 | 0.001262 |
| 0.00 | Sparse − Overwrite | +22.59 | [+8.74, +36.44] | 8/0/0 | 0.006244 | 0.02498 |
| 0.15 | Salience − Dense | +23.83 | [+12.15, +35.51] | 8/0/0 | 0.001913 | 0.01722 |
| 0.15 | Overwrite − Dense | +33.53 | [+20.56, +46.49] | 7/0/1 | 0.0004838 | 0.005806 |
| 0.15 | Sparse − Dense | +57.03 | [+51.04, +63.02] | 8/0/0 | 8.616e-08 | 1.551e-06 |
| 0.15 | Overwrite − Salience | +9.70 | [-10.54, +29.94] | 6/2/0 | 0.2943 | 0.6087 |
| 0.15 | Sparse − Salience | +33.20 | [+23.42, +42.99] | 8/0/0 | 8.948e-05 | 0.001262 |
| 0.15 | Sparse − Overwrite | +23.50 | [+10.47, +36.54] | 8/0/0 | 0.003727 | 0.02236 |
| 0.40 | Salience − Dense | +23.18 | [+11.31, +35.05] | 8/0/0 | 0.002434 | 0.01722 |
| 0.40 | Overwrite − Dense | +33.66 | [+20.23, +47.09] | 8/0/0 | 0.0005829 | 0.006412 |
| 0.40 | Sparse − Dense | +57.16 | [+50.96, +63.37] | 8/0/0 | 1.084e-07 | 1.843e-06 |
| 0.40 | Overwrite − Salience | +10.48 | [-10.06, +31.02] | 6/2/0 | 0.2667 | 0.6087 |
| 0.40 | Sparse − Salience | +33.98 | [+23.86, +44.11] | 8/0/0 | 9.593e-05 | 0.001262 |
| 0.40 | Sparse − Overwrite | +23.50 | [+9.95, +37.06] | 8/0/0 | 0.004575 | 0.02288 |

**Load change from 0.00**

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | Sparse − Salience | -1.43 | [-3.56, +0.70] | 2/4/2 | 0.1558 | 0.4675 |
| 0.15 | Sparse − Overwrite | +0.91 | [-0.59, +2.42] | 5/3/0 | 0.1949 | 0.4675 |
| 0.40 | Sparse − Salience | -0.65 | [-1.79, +0.48] | 1/4/3 | 0.2168 | 0.4675 |
| 0.40 | Sparse − Overwrite | +0.91 | [-0.27, +2.09] | 4/2/2 | 0.1108 | 0.4431 |

### K = 16 recall

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience − Dense | +14.84 | [+5.17, +24.52] | 8/0/0 | 0.00841 | 0.05046 |
| 0.00 | Overwrite − Dense | +33.59 | [+18.12, +49.06] | 7/1/0 | 0.001346 | 0.009425 |
| 0.00 | Sparse − Dense | +62.37 | [+58.52, +66.22] | 8/0/0 | 2.153e-09 | 3.876e-08 |
| 0.00 | Overwrite − Salience | +18.75 | [-3.16, +40.66] | 6/2/0 | 0.0827 | 0.1714 |
| 0.00 | Sparse − Salience | +47.53 | [+36.35, +58.70] | 8/0/0 | 2.063e-05 | 0.0002681 |
| 0.00 | Sparse − Overwrite | +28.78 | [+16.60, +40.96] | 8/0/0 | 0.0008276 | 0.009104 |
| 0.15 | Salience − Dense | +15.10 | [+4.44, +25.76] | 7/1/0 | 0.01225 | 0.05732 |
| 0.15 | Overwrite − Dense | +35.09 | [+19.89, +50.29] | 7/1/0 | 0.0009455 | 0.009104 |
| 0.15 | Sparse − Dense | +64.13 | [+59.45, +68.80] | 8/0/0 | 6.848e-09 | 1.096e-07 |
| 0.15 | Overwrite − Salience | +19.99 | [-0.80, +40.77] | 6/1/1 | 0.05713 | 0.1714 |
| 0.15 | Sparse − Salience | +49.02 | [+38.09, +59.96] | 8/0/0 | 1.452e-05 | 0.0002178 |
| 0.15 | Sparse − Overwrite | +29.04 | [+17.46, +40.62] | 8/0/0 | 0.0005823 | 0.006988 |
| 0.40 | Salience − Dense | +14.97 | [+4.56, +25.39] | 7/1/0 | 0.01146 | 0.05732 |
| 0.40 | Overwrite − Dense | +34.44 | [+19.35, +49.53] | 7/1/0 | 0.001013 | 0.009104 |
| 0.40 | Sparse − Dense | +63.35 | [+59.37, +67.32] | 8/0/0 | 2.418e-09 | 4.11e-08 |
| 0.40 | Overwrite − Salience | +19.47 | [-1.63, +40.56] | 6/2/0 | 0.06543 | 0.1714 |
| 0.40 | Sparse − Salience | +48.37 | [+37.47, +59.28] | 8/0/0 | 1.561e-05 | 0.0002185 |
| 0.40 | Sparse − Overwrite | +28.91 | [+16.60, +41.21] | 8/0/0 | 0.0008563 | 0.009104 |

**Load change from 0.00**

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | Sparse − Salience | +1.50 | [-0.52, +3.52] | 5/1/2 | 0.1233 | 0.4933 |
| 0.15 | Sparse − Overwrite | +0.26 | [-1.21, +1.73] | 3/4/1 | 0.6882 | 1 |
| 0.40 | Sparse − Salience | +0.85 | [-1.13, +2.82] | 4/3/1 | 0.3444 | 1 |
| 0.40 | Sparse − Overwrite | +0.13 | [-0.90, +1.16] | 3/2/3 | 0.7746 | 1 |

### Latest recall

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience − Dense | +14.65 | [+7.96, +21.34] | 8/0/0 | 0.001281 | 0.01248 |
| 0.00 | Overwrite − Dense | +35.94 | [+20.54, +51.34] | 7/1/0 | 0.0008893 | 0.01067 |
| 0.00 | Sparse − Dense | +63.41 | [+60.46, +66.36] | 8/0/0 | 2.994e-10 | 5.39e-09 |
| 0.00 | Overwrite − Salience | +21.29 | [+1.81, +40.77] | 7/1/0 | 0.03624 | 0.1057 |
| 0.00 | Sparse − Salience | +48.76 | [+42.15, +55.38] | 8/0/0 | 5.035e-07 | 7.119e-06 |
| 0.00 | Sparse − Overwrite | +27.47 | [+13.13, +41.82] | 8/0/0 | 0.002702 | 0.01248 |
| 0.15 | Salience − Dense | +14.26 | [+7.78, +20.74] | 8/0/0 | 0.001248 | 0.01248 |
| 0.15 | Overwrite − Dense | +35.68 | [+20.38, +50.97] | 7/1/0 | 0.0008919 | 0.01067 |
| 0.15 | Sparse − Dense | +63.35 | [+60.11, +66.58] | 8/0/0 | 5.703e-10 | 9.696e-09 |
| 0.15 | Overwrite − Salience | +21.42 | [+1.97, +40.87] | 7/1/0 | 0.03524 | 0.1057 |
| 0.15 | Sparse − Salience | +49.09 | [+42.49, +55.69] | 8/0/0 | 4.746e-07 | 7.119e-06 |
| 0.15 | Sparse − Overwrite | +27.67 | [+14.14, +41.20] | 8/0/0 | 0.001886 | 0.01248 |
| 0.40 | Salience − Dense | +13.67 | [+7.15, +20.20] | 8/0/0 | 0.001646 | 0.01248 |
| 0.40 | Overwrite − Dense | +34.24 | [+18.07, +50.42] | 7/1/0 | 0.001555 | 0.01248 |
| 0.40 | Sparse − Dense | +62.50 | [+58.79, +66.21] | 8/0/0 | 1.635e-09 | 2.615e-08 |
| 0.40 | Overwrite − Salience | +20.57 | [+0.95, +40.20] | 7/1/0 | 0.0423 | 0.1057 |
| 0.40 | Sparse − Salience | +48.83 | [+42.21, +55.45] | 8/0/0 | 5.028e-07 | 7.119e-06 |
| 0.40 | Sparse − Overwrite | +28.26 | [+14.20, +42.31] | 8/0/0 | 0.002076 | 0.01248 |

**Load change from 0.00**

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | Sparse − Salience | +0.33 | [-0.97, +1.62] | 4/2/2 | 0.5708 | 1 |
| 0.15 | Sparse − Overwrite | +0.20 | [-2.56, +2.95] | 5/3/0 | 0.8715 | 1 |
| 0.40 | Sparse − Salience | +0.07 | [-1.22, +1.35] | 3/4/1 | 0.9079 | 1 |
| 0.40 | Sparse − Overwrite | +0.78 | [-1.10, +2.66] | 4/4/0 | 0.3577 | 1 |

### Obsolete intrusion

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience − Dense | +1.76 | [-3.73, +7.24] | 5/2/1 | 0.4731 | 1 |
| 0.00 | Overwrite − Dense | -18.49 | [-26.17, -10.81] | 1/7/0 | 0.0007432 | 0.007294 |
| 0.00 | Sparse − Dense | -31.58 | [-34.38, -28.77] | 0/8/0 | 2.686e-08 | 4.565e-07 |
| 0.00 | Overwrite − Salience | -20.25 | [-27.05, -13.44] | 0/8/0 | 0.0002047 | 0.002456 |
| 0.00 | Sparse − Salience | -33.33 | [-37.06, -29.60] | 0/8/0 | 1.34e-07 | 1.876e-06 |
| 0.00 | Sparse − Overwrite | -13.09 | [-20.60, -5.57] | 0/8/0 | 0.004461 | 0.02677 |
| 0.15 | Salience − Dense | +0.52 | [-3.97, +5.01] | 5/3/0 | 0.7917 | 1 |
| 0.15 | Overwrite − Dense | -19.86 | [-27.13, -12.58] | 1/7/0 | 0.0003494 | 0.003843 |
| 0.15 | Sparse − Dense | -32.68 | [-34.65, -30.71] | 0/8/0 | 1.831e-09 | 3.296e-08 |
| 0.15 | Overwrite − Salience | -20.38 | [-28.88, -11.87] | 0/7/1 | 0.0007623 | 0.007294 |
| 0.15 | Sparse − Salience | -33.20 | [-36.52, -29.89] | 0/8/0 | 6.067e-08 | 9.101e-07 |
| 0.15 | Sparse − Overwrite | -12.83 | [-20.54, -5.11] | 0/8/0 | 0.005671 | 0.02734 |
| 0.40 | Salience − Dense | +1.56 | [-3.93, +7.05] | 6/2/0 | 0.5224 | 1 |
| 0.40 | Overwrite − Dense | -18.23 | [-26.43, -10.03] | 1/7/0 | 0.001177 | 0.008238 |
| 0.40 | Sparse − Dense | -31.58 | [-34.61, -28.54] | 0/8/0 | 4.663e-08 | 7.46e-07 |
| 0.40 | Overwrite − Salience | -19.79 | [-27.99, -11.59] | 1/7/0 | 0.0007294 | 0.007294 |
| 0.40 | Sparse − Salience | -33.14 | [-36.92, -29.36] | 0/8/0 | 1.53e-07 | 1.989e-06 |
| 0.40 | Sparse − Overwrite | -13.35 | [-21.32, -5.38] | 0/8/0 | 0.005467 | 0.02734 |

**Load change from 0.00**

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | Sparse − Salience | +0.13 | [-1.51, +1.77] | 5/3/0 | 0.8565 | 1 |
| 0.15 | Sparse − Overwrite | +0.26 | [-1.42, +1.94] | 4/4/0 | 0.7245 | 1 |
| 0.40 | Sparse − Salience | +0.20 | [-0.99, +1.38] | 4/2/2 | 0.7084 | 1 |
| 0.40 | Sparse − Overwrite | -0.26 | [-1.45, +0.93] | 3/4/1 | 0.6198 | 1 |

### Unrevised recall

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Salience − Dense | +18.75 | [+11.17, +26.33] | 8/0/0 | 0.00063 | 0.006422 |
| 0.00 | Overwrite − Dense | +35.61 | [+21.22, +50.00] | 7/1/0 | 0.0006291 | 0.006422 |
| 0.00 | Sparse − Dense | +59.83 | [+56.59, +63.07] | 8/0/0 | 8.572e-10 | 1.543e-08 |
| 0.00 | Overwrite − Salience | +16.86 | [-2.97, +36.70] | 7/1/0 | 0.08434 | 0.2528 |
| 0.00 | Sparse − Salience | +41.08 | [+33.05, +49.11] | 8/0/0 | 6.025e-06 | 8.435e-05 |
| 0.00 | Sparse − Overwrite | +24.22 | [+10.05, +38.39] | 8/0/0 | 0.004925 | 0.0197 |
| 0.15 | Salience − Dense | +19.01 | [+10.02, +28.00] | 8/0/0 | 0.001562 | 0.0125 |
| 0.15 | Overwrite − Dense | +35.09 | [+21.09, +49.09] | 7/1/0 | 0.0005838 | 0.006422 |
| 0.15 | Sparse − Dense | +60.42 | [+56.03, +64.80] | 8/0/0 | 6.644e-09 | 1.063e-07 |
| 0.15 | Overwrite − Salience | +16.08 | [-2.83, +34.99] | 7/1/0 | 0.08427 | 0.2528 |
| 0.15 | Sparse − Salience | +41.41 | [+33.46, +49.35] | 8/0/0 | 5.329e-06 | 7.994e-05 |
| 0.15 | Sparse − Overwrite | +25.33 | [+11.61, +39.05] | 8/0/0 | 0.003295 | 0.01647 |
| 0.40 | Salience − Dense | +19.40 | [+9.72, +29.08] | 8/0/0 | 0.002106 | 0.01474 |
| 0.40 | Overwrite − Dense | +34.70 | [+22.41, +46.99] | 8/0/0 | 0.0002834 | 0.003401 |
| 0.40 | Sparse − Dense | +60.09 | [+56.62, +63.56] | 8/0/0 | 1.343e-09 | 2.283e-08 |
| 0.40 | Overwrite − Salience | +15.30 | [-4.21, +34.81] | 7/1/0 | 0.1061 | 0.2528 |
| 0.40 | Sparse − Salience | +40.69 | [+32.26, +49.12] | 8/0/0 | 8.861e-06 | 0.0001152 |
| 0.40 | Sparse − Overwrite | +25.39 | [+12.13, +38.65] | 8/0/0 | 0.002707 | 0.01624 |

**Load change from 0.00**

| Code ratio | Contrast A − B | Δ pp | 95% CI pp | +/−/0 | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | Sparse − Salience | +0.33 | [-1.55, +2.20] | 5/3/0 | 0.6938 | 1 |
| 0.15 | Sparse − Overwrite | +1.11 | [-0.30, +2.51] | 5/3/0 | 0.1048 | 0.4191 |
| 0.40 | Sparse − Salience | -0.39 | [-2.91, +2.12] | 4/4/0 | 0.7243 | 1 |
| 0.40 | Sparse − Overwrite | +1.17 | [-0.44, +2.78] | 6/2/0 | 0.1286 | 0.4191 |

## Execution and integrity

Freeze commit `427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d`. The single held-out attempt completed 32 fits and 73,728 probes in **23.54 minutes** on Host R WSL1 `Ubuntu` with four workers at niceness 10. The full suite passed before freeze and after the report (341 passed on each run, zero failures and zero skips). The raw JSON is local at `runs/w31_d52_held_out.json`. The permanent lock is `/var/tmp/tmt-w31-d52-code-distractors-21b79393.lock`. The report commit has a zero-byte diff from freeze across `src/`, `test/`, `scripts/`, and the preregistration.

| Arm | Trainable parameters | Mean fit time (s) |
| --- | --- | --- |
| Dense | 42,545 | 85.6 |
| Salience | 42,646 | 91.6 |
| Overwrite | 42,646 | 244.6 |
| Sparse | 42,646 | 266.9 |

Trainable-parameter spread was **0.24%**.

**LF-normalized freeze SHA-256**

```text
ed508ff57ee94cc0bc8038afb7989ff924f32fa781f7f069678b4b5eec682d9c  src/tmt/model/w31_salience_sparse.py
9286975344eb94389d9e8704d0612a6ac0196f6abdfd889c6f931e33317534ff  src/tmt/runtime/w31_code_distractor_benchmark.py
23a7ae141ac2260b7d30024d99ba88c93e5563804e1ec14ff04414fa6157678c  scripts/run_w31_code_distractors.py
9426d0bdc2f0c6ea8cd7af477c2a8c0650e270722dfdc982280c6a58ce308a3d  test/runtime/test_w31_code_distractors.py
4b993abe28f7d5230090c2de9e106dc0eb0c0883ccafa142929c94431bd636b9  docs/w31-d52-salience-kv-code-distractors-prereg.md
```

## Post-Audit Disclosure Note

Remediation of VPS-AUDIT-CLAUDE-W31-D52-CODE-DISTRACTORS addresses M1, M2, L1, L2 and L3 through disclosures only. All held-out numeric table rows are unchanged. LF SHA-256 of this document before this appended note (all preceding bytes, excluding the separating blank line): a8481e7863cab93da2418ea5bf71b076a9c8264df655327594c6402283f10123. This explicit scope avoids a self-referential checksum. Freeze diff against 427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d across src/, test/, scripts/ and the preregistration: **0B**.
