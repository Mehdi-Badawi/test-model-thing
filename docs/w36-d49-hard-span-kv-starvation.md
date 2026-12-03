# Wave 36 · D#49 × D#52 hard-span recall

With eight paired seeds, stronger GDN recurrence changed mean live recall by +13.06 pp at mix 1.0 versus 0.5 (95% paired CI [-0.49, +26.61], Holm p = 0.23652). The contrast remains inconclusive after Holm adjustment.

The salience arm changed live recall by -10.05 pp versus plain GDN at mix 0.5 (Holm p = 0.40505) and by +12.98 pp versus SMT (Holm p = 0.23652). The selective Titans reset changed SMT recall by -0.69 pp in the live-minus-reset direction (Holm p = 0.074336). Across the two seven-contrast families, 2/7 live and 2/7 all-state reliance contrasts survived Holm correction.

The same two contrasts survived in both families. GDN 1.0 beat TMT0 by 45.86 pp in live recall (Holm p = 0.00004419), and CMS beat SMT at mix 0.5 by 29.95 pp (Holm p = 0.01142). The GDN mix interval allows a small decrease and a substantially larger increase. This run did not establish a mix effect or a salience advantage. The measured Titans read norm coexisted with an inconclusive selective ablation effect.

## Arm results

Means ± sample SD across eight seeds. Recall uses percent, reliance gaps use percentage points, and norms are L2 units. Chance from uniformly guessing among the eight values is 12.5%. Each span contributes equally to each seed mean.

| Arm | Width | Parameters | Live @32 | Live @64 | Live @96 | Live mean | Reset Titans | Titans gap | Reset all | All-state gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tmt0` | 44 | 24941 | 20.77 ± 3.46 | 19.34 ± 4.00 | 18.95 ± 2.10 | 19.68 ± 2.30 | 19.68 ± 2.30 | 0.00 ± 0.00 | 10.00 ± 1.67 | 9.68 ± 2.12 |
| `gdn@0.5` | 40 | 25221 | 53.26 ± 14.26 | 53.97 ± 16.32 | 50.20 ± 12.17 | 52.47 ± 13.94 | 52.47 ± 13.94 | 0.00 ± 0.00 | 12.65 ± 1.81 | 39.82 ± 14.56 |
| `gdn@1.0` | 40 | 25221 | 66.47 ± 9.75 | 65.69 ± 11.46 | 64.45 ± 12.33 | 65.54 ± 10.83 | 65.54 ± 10.83 | 0.00 ± 0.00 | 13.15 ± 1.13 | 52.39 ± 11.11 |
| `gdn@0.5+cms` | 38 | 24929 | 57.81 ± 17.40 | 60.29 ± 15.95 | 60.09 ± 18.74 | 59.40 ± 17.06 | 59.40 ± 17.06 | 0.00 ± 0.00 | 12.72 ± 1.30 | 46.68 ± 17.81 |
| `gdn@0.5+smt` | 38 | 25231 | 31.45 ± 20.81 | 28.06 ± 21.80 | 28.84 ± 20.84 | 29.45 ± 21.04 | 30.14 ± 20.98 | -0.69 ± 0.94 | 12.43 ± 1.56 | 17.01 ± 21.72 |
| `gdn@0.5+salience_kv` | 34 | 25404 | 41.15 ± 11.56 | 43.75 ± 11.93 | 42.38 ± 13.80 | 42.43 ± 12.15 | 42.43 ± 12.15 | 0.00 ± 0.00 | 13.80 ± 1.38 | 28.62 ± 12.58 |

Parameter spread was **1.905%**.

| Arm | Local residual norm | Titans read norm | Prose BPB | Shifted OOD BPB | Stale-value rate (%) |
| --- | --- | --- | --- | --- | --- |
| `tmt0` | 6.659 ± 0.358 | 0.000 ± 0.000 | 13.036 ± 5.766 | 13.340 ± 5.845 | 17.17 ± 1.62 |
| `gdn@0.5` | 2.639 ± 0.486 | 0.000 ± 0.000 | 11.433 ± 1.040 | 11.627 ± 1.098 | 19.62 ± 4.23 |
| `gdn@1.0` | 4.190 ± 0.614 | 0.000 ± 0.000 | 12.983 ± 1.935 | 13.109 ± 1.841 | 14.52 ± 3.05 |
| `gdn@0.5+cms` | 2.836 ± 0.762 | 0.000 ± 0.000 | 13.131 ± 1.404 | 13.119 ± 1.219 | 16.64 ± 5.11 |
| `gdn@0.5+smt` | 1.809 ± 1.216 | 2.477 ± 0.776 | 12.503 ± 1.694 | 12.614 ± 1.638 | 15.36 ± 4.04 |
| `gdn@0.5+salience_kv` | 1.783 ± 0.168 | 0.000 ± 0.000 | 14.876 ± 2.008 | 14.679 ± 1.986 | 21.03 ± 3.68 |

## Paired Student-t tests

Two-sided tests use seed-level differences with **df = 7**. The intervals are ordinary 95% paired intervals. Holm–Bonferroni adjustment is applied separately to each family for the rejection decision.

### Mean live recall

| Contrast (first minus second) | Δ (pp) | 95% paired CI (pp) | t(7) | Raw p | p_holm | Reject |
| --- | --- | --- | --- | --- | --- | --- |
| `gdn@1.0 vs tmt0` | +45.86 | [+36.83, +54.88] | 12.013 | 6.312182e-06 | 4.418527e-05 | Yes |
| `gdn@0.5+smt vs gdn@0.5+cms` | -29.95 | [-44.61, -15.28] | -4.8285 | 0.001902826 | 0.01141696 | Yes |
| `gdn@0.5+smt vs gdn@0.5` | -23.03 | [-45.69, -0.36] | -2.4023 | 0.04730466 | 0.2365233 | No |
| `gdn@1.0 vs gdn@0.5` | +13.06 | [-0.49, +26.61] | 2.2799 | 0.05664138 | 0.2365233 | No |
| `gdn@0.5+salience_kv vs gdn@0.5+smt` | +12.98 | [-1.67, +27.62] | 2.0955 | 0.07436569 | 0.2365233 | No |
| `gdn@0.5+salience_kv vs gdn@0.5` | -10.05 | [-26.95, +6.85] | -1.406 | 0.2025253 | 0.4050506 | No |
| `gdn@0.5+cms vs gdn@0.5` | +6.92 | [-10.63, +24.47] | 0.93285 | 0.3819466 | 0.4050506 | No |

### All-state reliance gap

| Contrast (first minus second) | Δ (pp) | 95% paired CI (pp) | t(7) | Raw p | p_holm | Reject |
| --- | --- | --- | --- | --- | --- | --- |
| `gdn@1.0 vs tmt0` | +42.71 | [+34.31, +51.10] | 12.031 | 6.250155e-06 | 4.375109e-05 | Yes |
| `gdn@0.5+smt vs gdn@0.5+cms` | -29.67 | [-45.81, -13.52] | -4.3444 | 0.003378018 | 0.02026811 | Yes |
| `gdn@0.5+smt vs gdn@0.5` | -22.81 | [-45.65, +0.03] | -2.3616 | 0.05022342 | 0.2511171 | No |
| `gdn@1.0 vs gdn@0.5` | +12.57 | [-0.81, +25.94] | 2.222 | 0.0616974 | 0.2511171 | No |
| `gdn@0.5+salience_kv vs gdn@0.5+smt` | +11.61 | [-3.99, +27.21] | 1.7596 | 0.1218738 | 0.3656215 | No |
| `gdn@0.5+salience_kv vs gdn@0.5` | -11.20 | [-28.43, +6.03] | -1.5369 | 0.1681976 | 0.3656215 | No |
| `gdn@0.5+cms vs gdn@0.5` | +6.86 | [-10.72, +24.43] | 0.92269 | 0.3868643 | 0.3868643 | No |

### Selective Titans reliance gap

| Contrast (first minus second) | Δ (pp) | 95% paired CI (pp) | t(7) | Raw p | p_holm | Reject |
| --- | --- | --- | --- | --- | --- | --- |
| `gdn@0.5+smt live vs reset` | -0.69 | [-1.48, +0.09] | -2.0957 | 0.07433645 | 0.07433645 | No |

## Interpretation

The GDN 1.0 anchor averaged 65.5%, with per-span means 66.5%, 65.7%, 64.5% at spans 32, 64, and 96. The highest observed mean arm was `gdn@1.0`. 8/48 seed-arm cells ended at or below 20% mean live recall, and 0/48 reached at least 95% on any span. At equal variance of paired differences, increasing five to eight seeds multiplies the ordinary 95% half-width by 0.673. Wave 25 reported Holm-adjusted intervals, which are wider than the ordinary intervals used in these tables. Its mix 1.0 minus 0.5 contrast was +10.17 pp (Holm p = 0.5175). Several Wave 36 contrasts are different, so the family-level rejection counts do not measure a pure sample-size effect.

Only the SMT arm contains Titans state. Its selective reset preserves local GDN and permits the normal query update. The other arms have structural zero Titans norms and gaps. All-state reset measures dependence on any persistent memory, including SalienceKV in the two-block arm. The design compares SalienceKV and SMT as alternatives at mix 0.5, and has no joint SalienceKV + SMT arm or salience arm at mix 1.0. Width, depth, and cache capacity also vary with the matched-budget intervention. The GDN mix directly scales the local read, so a norm increase has a mechanical component. Both BPB splits diagnose transfer from answer-only training to unseen byte streams. They do not measure quality after language-model training.

## Dev calibration

Dev used only seeds 11, 22, and 33. Widths were selected against the fixed GDN 1.0 parameter anchor. The table reports the single full-budget calibration using the same task and optimizer defaults as the freeze. The initial dev-only run was stopped after a unit test caught an invalid SMT vmap argument. The full calibration started afresh after the correction.

| Arm | Seed 11 | Seed 22 | Seed 33 |
| --- | --- | --- | --- |
| `tmt0` | 18.23% | 20.83% | 17.01% |
| `gdn@0.5` | 63.89% | 59.38% | 74.83% |
| `gdn@1.0` | 74.83% | 59.38% | 81.08% |
| `gdn@0.5+cms` | 69.62% | 61.28% | 41.32% |
| `gdn@0.5+smt` | 54.51% | 34.20% | 50.35% |
| `gdn@0.5+salience_kv` | 14.76% | 55.56% | 50.87% |

## Per-seed metrics

| Arm | Seed | Live @32 | Live @64 | Live @96 | Live mean | Reset Titans | Titans gap | Reset all | All-state gap | Local norm | Titans norm | Prose BPB | OOD BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tmt0` | 735001 | 23.44% | 18.75% | 20.31% | 20.83% | 20.83% | 0.00% | 9.55% | 11.28% | 6.594 | 0.000 | 8.243 | 8.228 |
| `tmt0` | 735012 | 20.31% | 22.92% | 19.27% | 20.83% | 20.83% | 0.00% | 12.85% | 7.99% | 6.990 | 0.000 | 8.682 | 8.733 |
| `tmt0` | 735023 | 19.27% | 20.31% | 15.62% | 18.40% | 18.40% | 0.00% | 8.51% | 9.90% | 6.649 | 0.000 | 8.347 | 8.452 |
| `tmt0` | 735034 | 21.88% | 20.31% | 18.75% | 20.31% | 20.31% | 0.00% | 9.03% | 11.28% | 6.872 | 0.000 | 24.333 | 24.106 |
| `tmt0` | 735045 | 22.92% | 19.79% | 19.79% | 20.83% | 20.83% | 0.00% | 10.76% | 10.07% | 6.636 | 0.000 | 16.885 | 16.751 |
| `tmt0` | 735056 | 13.02% | 15.10% | 16.15% | 14.76% | 14.76% | 0.00% | 9.55% | 5.21% | 6.415 | 0.000 | 14.252 | 14.116 |
| `tmt0` | 735067 | 23.44% | 12.50% | 21.88% | 19.27% | 19.27% | 0.00% | 7.99% | 11.28% | 7.132 | 0.000 | 8.478 | 8.708 |
| `tmt0` | 735078 | 21.88% | 25.00% | 19.79% | 22.22% | 22.22% | 0.00% | 11.81% | 10.42% | 5.984 | 0.000 | 15.070 | 17.622 |
| `gdn@0.5` | 735001 | 76.56% | 82.81% | 70.83% | 76.74% | 76.74% | 0.00% | 10.42% | 66.32% | 3.632 | 0.000 | 13.168 | 13.569 |
| `gdn@0.5` | 735012 | 30.73% | 31.77% | 35.42% | 32.64% | 32.64% | 0.00% | 12.15% | 20.49% | 2.446 | 0.000 | 10.108 | 10.496 |
| `gdn@0.5` | 735023 | 56.77% | 60.42% | 51.56% | 56.25% | 56.25% | 0.00% | 12.33% | 43.92% | 2.640 | 0.000 | 11.224 | 11.679 |
| `gdn@0.5` | 735034 | 41.67% | 45.83% | 42.71% | 43.40% | 43.40% | 0.00% | 11.81% | 31.60% | 2.655 | 0.000 | 11.495 | 11.429 |
| `gdn@0.5` | 735045 | 47.92% | 42.71% | 38.54% | 43.06% | 43.06% | 0.00% | 13.02% | 30.03% | 1.991 | 0.000 | 9.989 | 9.978 |
| `gdn@0.5` | 735056 | 53.65% | 57.81% | 46.35% | 52.60% | 52.60% | 0.00% | 16.67% | 35.94% | 2.646 | 0.000 | 12.199 | 12.075 |
| `gdn@0.5` | 735067 | 51.56% | 43.23% | 52.60% | 49.13% | 49.13% | 0.00% | 12.85% | 36.28% | 2.235 | 0.000 | 11.643 | 12.276 |
| `gdn@0.5` | 735078 | 67.19% | 67.19% | 63.54% | 65.97% | 65.97% | 0.00% | 11.98% | 53.99% | 2.863 | 0.000 | 11.637 | 11.511 |
| `gdn@1.0` | 735001 | 80.21% | 82.29% | 76.04% | 79.51% | 79.51% | 0.00% | 12.50% | 67.01% | 4.782 | 0.000 | 12.605 | 13.099 |
| `gdn@1.0` | 735012 | 70.83% | 59.90% | 63.02% | 64.58% | 64.58% | 0.00% | 12.33% | 52.26% | 4.828 | 0.000 | 10.024 | 10.527 |
| `gdn@1.0` | 735023 | 69.79% | 69.79% | 67.71% | 69.10% | 69.10% | 0.00% | 12.67% | 56.42% | 4.160 | 0.000 | 14.089 | 14.025 |
| `gdn@1.0` | 735034 | 70.83% | 71.88% | 80.73% | 74.48% | 74.48% | 0.00% | 15.28% | 59.20% | 4.053 | 0.000 | 16.349 | 15.494 |
| `gdn@1.0` | 735045 | 56.77% | 55.73% | 52.08% | 54.86% | 54.86% | 0.00% | 13.72% | 41.15% | 4.279 | 0.000 | 11.963 | 11.799 |
| `gdn@1.0` | 735056 | 54.69% | 57.29% | 50.52% | 54.17% | 54.17% | 0.00% | 14.06% | 40.10% | 3.203 | 0.000 | 12.561 | 12.712 |
| `gdn@1.0` | 735067 | 73.96% | 78.12% | 75.00% | 75.69% | 75.69% | 0.00% | 11.81% | 63.89% | 4.764 | 0.000 | 14.457 | 15.627 |
| `gdn@1.0` | 735078 | 54.69% | 50.52% | 50.52% | 51.91% | 51.91% | 0.00% | 12.85% | 39.06% | 3.449 | 0.000 | 11.815 | 11.589 |
| `gdn@0.5+cms` | 735001 | 75.00% | 70.31% | 71.35% | 72.22% | 72.22% | 0.00% | 12.33% | 59.90% | 2.879 | 0.000 | 12.315 | 13.757 |
| `gdn@0.5+cms` | 735012 | 75.52% | 75.00% | 74.48% | 75.00% | 75.00% | 0.00% | 14.06% | 60.94% | 3.965 | 0.000 | 13.436 | 14.051 |
| `gdn@0.5+cms` | 735023 | 41.67% | 53.12% | 54.17% | 49.65% | 49.65% | 0.00% | 12.85% | 36.81% | 2.476 | 0.000 | 12.218 | 12.148 |
| `gdn@0.5+cms` | 735034 | 64.06% | 59.38% | 65.10% | 62.85% | 62.85% | 0.00% | 10.94% | 51.91% | 2.985 | 0.000 | 16.212 | 15.069 |
| `gdn@0.5+cms` | 735045 | 66.67% | 67.19% | 70.31% | 68.06% | 68.06% | 0.00% | 12.33% | 55.73% | 2.514 | 0.000 | 13.690 | 13.524 |
| `gdn@0.5+cms` | 735056 | 42.19% | 50.52% | 47.92% | 46.88% | 46.88% | 0.00% | 13.72% | 33.16% | 2.493 | 0.000 | 12.541 | 12.020 |
| `gdn@0.5+cms` | 735067 | 29.69% | 29.17% | 20.83% | 26.56% | 26.56% | 0.00% | 14.41% | 12.15% | 1.602 | 0.000 | 11.717 | 11.391 |
| `gdn@0.5+cms` | 735078 | 67.71% | 77.60% | 76.56% | 73.96% | 73.96% | 0.00% | 11.11% | 62.85% | 3.778 | 0.000 | 12.919 | 12.991 |
| `gdn@0.5+smt` | 735001 | 58.85% | 56.25% | 50.00% | 55.03% | 56.42% | -1.39% | 10.24% | 44.79% | 3.209 | 1.679 | 13.300 | 13.814 |
| `gdn@0.5+smt` | 735012 | 63.02% | 59.38% | 64.06% | 62.15% | 62.50% | -0.35% | 12.15% | 50.00% | 2.355 | 2.782 | 11.194 | 11.439 |
| `gdn@0.5+smt` | 735023 | 13.54% | 10.42% | 9.90% | 11.28% | 11.46% | -0.17% | 11.63% | -0.35% | 0.647 | 3.203 | 13.676 | 13.614 |
| `gdn@0.5+smt` | 735034 | 24.48% | 17.19% | 15.62% | 19.10% | 18.06% | 1.04% | 11.46% | 7.64% | 1.512 | 1.523 | 14.444 | 14.054 |
| `gdn@0.5+smt` | 735045 | 44.27% | 45.83% | 44.79% | 44.97% | 45.14% | -0.17% | 12.85% | 32.12% | 3.800 | 3.365 | 11.099 | 11.115 |
| `gdn@0.5+smt` | 735056 | 15.10% | 14.58% | 19.27% | 16.32% | 17.88% | -1.56% | 14.76% | 1.56% | 1.627 | 1.534 | 14.090 | 14.361 |
| `gdn@0.5+smt` | 735067 | 18.75% | 11.46% | 15.10% | 15.10% | 16.49% | -1.39% | 11.81% | 3.30% | 0.789 | 3.058 | 12.567 | 12.654 |
| `gdn@0.5+smt` | 735078 | 13.54% | 9.38% | 11.98% | 11.63% | 13.19% | -1.56% | 14.58% | -2.95% | 0.535 | 2.671 | 9.655 | 9.858 |
| `gdn@0.5+salience_kv` | 735001 | 41.67% | 47.40% | 44.79% | 44.62% | 44.62% | 0.00% | 12.15% | 32.47% | 2.017 | 0.000 | 16.345 | 15.549 |
| `gdn@0.5+salience_kv` | 735012 | 46.35% | 52.60% | 52.60% | 50.52% | 50.52% | 0.00% | 14.93% | 35.59% | 1.848 | 0.000 | 13.279 | 13.217 |
| `gdn@0.5+salience_kv` | 735023 | 26.04% | 23.96% | 14.58% | 21.53% | 21.53% | 0.00% | 16.32% | 5.21% | 1.573 | 0.000 | 14.344 | 14.696 |
| `gdn@0.5+salience_kv` | 735034 | 45.31% | 46.88% | 44.27% | 45.49% | 45.49% | 0.00% | 13.54% | 31.94% | 1.975 | 0.000 | 12.288 | 11.573 |
| `gdn@0.5+salience_kv` | 735045 | 58.85% | 55.73% | 57.29% | 57.29% | 57.29% | 0.00% | 13.37% | 43.92% | 1.554 | 0.000 | 15.031 | 15.114 |
| `gdn@0.5+salience_kv` | 735056 | 44.27% | 45.31% | 48.96% | 46.18% | 46.18% | 0.00% | 14.41% | 31.77% | 1.722 | 0.000 | 18.679 | 18.137 |
| `gdn@0.5+salience_kv` | 735067 | 22.92% | 26.56% | 29.69% | 26.39% | 26.39% | 0.00% | 12.33% | 14.06% | 1.766 | 0.000 | 13.572 | 13.370 |
| `gdn@0.5+salience_kv` | 735078 | 43.75% | 51.56% | 46.88% | 47.40% | 47.40% | 0.00% | 13.37% | 34.03% | 1.809 | 0.000 | 15.471 | 15.777 |

## Reproducibility

The single attempt started at 2026-12-03 11:37:16 UTC and finished at 12:22:53 UTC (45m 37s). The Git tar commit identifier matched the freeze SHA before extraction. Python tarfile extracted the archive after GNU tar encountered ENOSYS on WSL1.

Freeze commit `5c54e3c0fd3cb5912dc7c7418428665297637dd9`. The held-out run used a clean Git archive of that commit, four spawned CPU workers and `nice -n 10` on Host R WSL1 with Python 3.14.4 and CPU MLX 0.32.5. The canonical exclusive lock recorded the frozen cohort and run settings. The artifact contains all 48 successful cells. The seed freshness check used `git log --all -G` and excluded `swarm/`. Both the unrestricted substring search and the integer-boundary search returned zero hits before the freeze.

All previously tracked showcase files and all frozen code, tests, launcher, and preregistration were verified byte-identical across the requested Git ranges.

| Frozen file | LF-normalized SHA-256 |
| --- | --- |
| `docs/w36-d49-hard-span-kv-starvation-prereg.md` | `8e2a5e07d61a2493b51a38141b6b1e551e822c4b5353c9ec1bf4a5f978238b25` |
| `scripts/run_w36_d49_hard_span_kv_starvation.py` | `dfd8ceec5b0e85b893fbfdf2828c45b089f85845cb446188b9cf81170d6f6fbe` |
| `src/tmt/runtime/w36_d49_hard_span_kv_starvation.py` | `ab99379d709593b127b27daf0d6d4e2b22a0c8e4781caead283052b24c9c9a8e` |
| `test/runtime/test_w36_d49_hard_span_kv_starvation.py` | `c32be028616dbffc5446c4900d896ce8cef4b1de039228b78e69632965911f6a` |

Artifacts are retained on Host R under `/var/tmp/tmt-w36-d49-kv-starvation/`.

| Artifact | SHA-256 |
| --- | --- |
| `freeze.sha` | `cd07fe3f8b4401134c00d915259c6f67790884636c97735fc64aa3cb1c7bd487` |
| `freeze.tar` | `ecb58e11a518b23dda6f78c37b7c6dd20b4f4f696270b350c9861b57e4d2c5fa` |
| `dev.json` | `15ab44a2fa475310fd7647bd31b6a490c3cca5c02ab36cdd234eeb549a1f4e21` |
| `dev.log` | `0957ec0c19df116583775e269991600e40abb1bc6eab6438c625b19da42dd77a` |
| `dev-preflight.log` | `047dd50944f9b7b87ef2c2fd3366d9925d75f7ac3a01500f247691f4b94d36bf` |
| `freeze-pytest.log` | `a9ccd98e09855ed78c3138eb89d042f3f26455163c285beb9faa2bdc49327b22` |
| `held_out.json` | `1a5310cfb32033d6660ce7c66198d9f8fa6f39734ac4798831da50c5af13b960` |
| `held_out.log` | `95f09e631ef88d8f4f643031a16bc04956e3f3554137b5403c54bf90f7f733f7` |
| `held_out_w36_d49_kv_starvation.lock` | `83104d22f4d7f563f18e722064ffc0b5aa8939c6f8cc38f7e4c70d7db86ae52f` |
| `full-pytest.log` | `9d180de8ba3d87d7df0d2acf170f6a08ed955134fa005e3aecbe3480b30c8fb8` |
| `skip-proof.log` | `a5d4e26e887030ecf2228bd28da1f3fdb9b91258a5bd44728647d4d09742b20d` |
| `SHA256SUMS` | `82d0cf6ad20c9851a6c5a329497b856a04af9190f5a2eb5bf3f0195c66199732` |
| `wave36-evidence.tar.gz` | `2d0432a1c04df76b9891024262e79befb1f0c350fa11341214666dc72c9887f7` |

- Targeted freeze gate · `65 passed in 18.60s`
- Full Host R gate · `1526 passed, 1 skipped in 503.49s (0:08:23)`
- The sole skip was the established WSL1 `renameat2(RENAME_NOREPLACE)` `ENOSYS` skip from #131.
