# Wave 22 contextual adapter OOD calibration on Host R CPU

Wave 22 addresses M2 from `R-AUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT`. The earlier canonical single-byte test recorded 0/96 trained-name and 0/96 untrained-byte activations at the 0.99 cosine floor. The new test scores byte-entity lookalikes and preserves the original query context. It records every probe's enrolled cosine, background cosine, their difference and the margin to 0.99.

## Held-out findings

The development calibration recovered contextual routes at both dimensions and activated substantially more near-collision queries. Near-collision AUROC stayed almost unchanged while AUPRC and FPR@99%TPR worsened at both dimensions. At the frozen operating points, empirical near-collision false activation reached 93.36% at dimension 256 and 61.72% at dimension 512.

| Dim | Correct contextual routes raw / calibrated | Near-collision activations raw / calibrated | Near AUROC raw / calibrated | Near AUPRC raw / calibrated | Near FPR@99 raw / calibrated |
| --- | --- | --- | --- | --- | --- |
| 256 | 41.41% / 75.78% | 23.63% / 93.36% | 0.5970 / 0.5945 | 0.3782 / 0.2449 | 96.88% / 97.46% |
| 512 | 17.45% / 89.06% | 3.06% / 61.72% | 0.7134 / 0.7133 | 0.4030 / 0.3283 | 82.62% / 89.65% |

The raw gate routed all 192 Save self-matches per dimension. It routed 158/192 Read keys and 1/192 paraphrases to the correct slot at dimension 256, compared with 67/192 and 0/192 at dimension 512. The calibrated gate kept all Save self-matches and routed 181/192 and 110/192 to the correct slot at 256, and 190/192 and 152/192 at 512. Among the 384 contextual probes per dimension, calibrated exact-prototype recall was 245/384 and 313/384, respectively.

Raw trained-OOD activations on the matched Read template were 40/96 at 256 and 5/96 at 512. The matched untrained-byte controls activated 0/96 at each dimension. At 256, 52 trained OOD probes crossed the cosine floor and the background veto caught 12. The highest near-collision cosines were 0.998936 and 0.997416. The highest background-row cosines against enrolled prototypes were 0.998651 and 0.992746. These tails explain why a binary count at one threshold obscures the overlap.

Across 12 configurations, all 5,376 probe rows had a maximum detached logit difference of exactly `0.0`. The learned readout also produced exactly `0.0` maximum difference on 4,304 rejected rows with the raw gate and 1,225 with the calibrated gate while attached. The smallest forced-active maximum difference across configurations was 2.381175. Detachment checked the base parameters against a separate warmup snapshot and compared the logits on every probe, including off-key inputs that activated while the adapter was attached.

Each trained entity appeared 4 times in the consumed warmup stream. The smallest entity-byte update beyond shared optimizer decay was 0.145624. The largest residual on never-presented high control bytes was 1.967e-6. The embedding update check is at byte level because the model represents each entity as a byte sequence.
## Setup

Each of the two TMT0 configurations, dimensions 256 and 512, uses four blocks, four routing slots and a frozen base during the readout check. The base receives 48 warmup updates of 256 targets, and the rank-8 routed readout receives four updates from the Save enrollment examples. Readout training uses the prototype's slot assignment, which is available at enrollment. Evaluation takes the winning slot from the contextual cosine scores.

A key contains two three-byte segments separated by a hyphen. Each seed has 32 enrolled keys, 16 background keys, 16 disjoint trained OOD keys, 16 high-byte controls and 128 near-collision keys. The disjoint OOD keys share neither segment with any enrolled key. For each enrolled key, four trained lookalikes change the case of its first or last byte or replace its first or last segment. Segment replacements change all three bytes. The one-segment edit distance is defined by the synthetic delimiter. The model tokenizes bytes. Near-collision keys share the original's answer code, and each near-collision set retains the other segment. The high-byte controls share the hyphen and use byte values absent from warmup.

Save rows provide the enrolled and background prototypes. The router computes the final-key-byte feature difference against a neutral seven-byte span in the same query, normalizes it, and compares it with both prototype banks. Read and the longer `Please look up the code for` template preserve the query context. Both templates are applied to the enrolled and OOD rows, with the Save self-match counted separately. The experiment measures routing recall as correct slot activations over all enrolled probes. The raw output also records winning prototype identity and reports exact prototype recall, since multiple prototypes can share a slot.

The raw gate requires enrolled cosine of at least 0.99 and a strictly positive margin over the highest background cosine. The alternative score is `top1 - weight × background`. For each dimension and weight, the dev threshold is the highest inclusive threshold that activates at least 99% of pooled contextual enrolled probes. Selection minimizes near-collision activations, then maximizes correct-slot recall, then minimizes all OOD activations, then chooses the smaller weight. Freeze records the selected decimal values in the runner.

AUROC, average-precision AUPRC and FPR@99%TPR use the scalar raw cosine or calibrated score. Single-template negatives are ranked against positives in the same template. For pooled negatives, the positive set includes both contextual templates. The empirical FPR threshold includes all ties at the 99% rank. With 32 or 64 positives per seed it must reach all positives. Fixed-gate activations use the raw and frozen thresholds shown in the dev sweep and measure a different operating point.

The tables use descriptive pooling within each dimension. Query templates are paired within a key and dimensions reuse each seed's key set. The experiment uses short synthetic byte keys and a single readout training stage, so the results characterize this routing stress test.

## Development sweep

Seed order was `11, 22, 33`. The exact frozen `(weight, threshold)` choices were `(1.0, -0.007993519306182861)` at dimension 256 and `(0.5, 0.4451846182346344)` at dimension 512. Each selected setting activated 191/192 contextual dev probes. The negative threshold at 256 permits a small negative background margin. Weight zero denotes the raw 0.99 gate with its background veto.

| Dim | Weight | Threshold | Correct contextual routes | Near-collision activations | All OOD activations |
| --- | --- | --- | --- | --- | --- |
| 256 | 0.0 | 0.990000000 | 103/192 | 193/768 | 215/1056 |
| 256 | 0.25 | 0.651237473 | 163/192 | 741/768 | 965/1056 |
| 256 | 0.5 | 0.433117062 | 163/192 | 742/768 | 962/1056 |
| 256 | 0.75 | 0.214590564 | 163/192 | 746/768 | 965/1056 |
| 256 | 1.0 | -0.007993519 | 163/192 | 741/768 | 926/1056 |
| 512 | 0.0 | 0.990000000 | 45/192 | 29/768 | 29/1056 |
| 512 | 0.25 | 0.656155944 | 184/192 | 548/768 | 705/1056 |
| 512 | 0.5 | 0.445184618 | 184/192 | 542/768 | 664/1056 |
| 512 | 0.75 | 0.216706738 | 184/192 | 595/768 | 729/1056 |
| 512 | 1.0 | -0.023157954 | 184/192 | 666/768 | 842/1056 |

## Per-seed held-out results

Held-out seed order was `755, 766, 777, 788, 799, 810`. The runtime rejects any held-out seed at or below 599 and requires the complete declared sequence. Enrolled cosine statistics below use Read and paraphrase probes. Trained OOD, background and near maxima use both contexts. Seconds are per worker and overlap with concurrent jobs.

| Dim | Seed | Routes raw | Routes calibrated | Near FP raw | Near FP calibrated | Near AUROC raw / calibrated | Near FPR@99 raw / calibrated | Enrolled min | Enrolled median | Trained OOD max | Background max | Near max | Detach | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 755 | 32/64 | 60/64 | 92/256 | 253/256 | 0.6340 / 0.6656 | 92.58% / 97.66% | 0.94602 | 0.98986 | 0.99746 | 0.99624 | 0.99894 | 0.0 | 111.26 |
| 256 | 766 | 32/64 | 51/64 | 20/256 | 229/256 | 0.6167 / 0.6313 | 97.66% / 95.31% | 0.78844 | 0.96900 | 0.99039 | 0.99387 | 0.99603 | 0.0 | 108.56 |
| 256 | 777 | 32/64 | 58/64 | 87/256 | 249/256 | 0.6970 / 0.6700 | 92.97% / 97.27% | 0.94948 | 0.99278 | 0.99679 | 0.99773 | 0.99879 | 0.0 | 110.19 |
| 256 | 788 | 30/64 | 34/64 | 98/256 | 256/256 | 0.5964 / 0.5479 | 94.14% / 96.48% | 0.94819 | 0.98611 | 0.99878 | 0.99865 | 0.99890 | 0.0 | 115.51 |
| 256 | 799 | 33/64 | 55/64 | 66/256 | 249/256 | 0.6975 / 0.5914 | 94.14% / 95.70% | 0.94424 | 0.99274 | 0.99383 | 0.99376 | 0.99670 | 0.0 | 126.65 |
| 256 | 810 | 0/64 | 33/64 | 0/256 | 198/256 | 0.5804 / 0.5577 | 95.31% / 98.83% | 0.68375 | 0.93465 | 0.97486 | 0.97484 | 0.98350 | 0.0 | 109.80 |
| 512 | 755 | 30/64 | 64/64 | 29/256 | 216/256 | 0.7379 / 0.7717 | 78.52% / 61.72% | 0.89559 | 0.98425 | 0.99531 | 0.99033 | 0.99742 | 0.0 | 405.09 |
| 512 | 766 | 0/64 | 49/64 | 0/256 | 137/256 | 0.7022 / 0.6617 | 67.97% / 96.09% | 0.73884 | 0.93656 | 0.95947 | 0.96156 | 0.98379 | 0.0 | 399.35 |
| 512 | 777 | 0/64 | 53/64 | 0/256 | 124/256 | 0.7390 / 0.7192 | 78.52% / 87.89% | 0.76177 | 0.95663 | 0.97775 | 0.97685 | 0.98238 | 0.0 | 439.15 |
| 512 | 788 | 0/64 | 50/64 | 0/256 | 119/256 | 0.7274 / 0.7491 | 82.42% / 82.81% | 0.78612 | 0.90101 | 0.94638 | 0.95052 | 0.96747 | 0.0 | 409.09 |
| 512 | 799 | 27/64 | 62/64 | 17/256 | 177/256 | 0.7983 / 0.7880 | 78.52% / 60.55% | 0.84430 | 0.98455 | 0.99254 | 0.99275 | 0.99615 | 0.0 | 415.77 |
| 512 | 810 | 10/64 | 64/64 | 1/256 | 175/256 | 0.7993 / 0.7495 | 51.17% / 62.50% | 0.92861 | 0.97210 | 0.98108 | 0.98036 | 0.99121 | 0.0 | 401.82 |

## Pooled held-out distributions and ranking by regime

The suffix `_jitter` denotes the paraphrase template. Unsuffixed negative subgroups use Read. The `near_collision` and `all_ood` rows pool both templates. Cosines are top-one scores against enrolled prototypes. Background margin subtracts top-one background cosine. The raw files preserve every individual score, the complete quantiles for each dimension and seed, the 0.99 offsets, and the observed activation and ranking metrics.

### Dimension 256

| Regime | N | Cos min | p05 | Median | p95 | p99 | Cos max | Background margin p05 | Median | p95 | Max | Raw crossings at 0.99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enrolled_exact | 192 | 0.999999 | 0.999999 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.002084 | 0.007487 | 0.029784 | 0.050497 | 192 |
| enrolled | 192 | 0.959828 | 0.967627 | 0.996780 | 0.999067 | 0.999160 | 0.999210 | -0.001378 | 0.005703 | 0.031901 | 0.056741 | 160 |
| enrolled_jitter | 192 | 0.683748 | 0.815412 | 0.965558 | 0.986795 | 0.988962 | 0.991372 | -0.007086 | 0.006019 | 0.026036 | 0.060076 | 1 |
| enrolled_contextual | 384 | 0.683748 | 0.837133 | 0.983316 | 0.998988 | 0.999135 | 0.999210 | -0.006043 | 0.005751 | 0.031089 | 0.060076 | 161 |
| trained_ood | 96 | 0.933150 | 0.959388 | 0.991298 | 0.996901 | 0.998123 | 0.998780 | -0.012186 | 0.001569 | 0.012850 | 0.021754 | 52 |
| background | 96 | 0.945774 | 0.955037 | 0.992034 | 0.997538 | 0.998650 | 0.998651 | -0.029133 | -0.005503 | 0.000711 | 0.013066 | 55 |
| untrained_bytes | 96 | 0.751510 | 0.779192 | 0.935159 | 0.975941 | 0.980017 | 0.981314 | -0.031546 | 0.006611 | 0.021977 | 0.032465 | 0 |
| char_first | 192 | 0.942410 | 0.964258 | 0.995499 | 0.998643 | 0.998800 | 0.998936 | -0.001485 | 0.004535 | 0.031945 | 0.063740 | 134 |
| char_last | 192 | 0.854020 | 0.919395 | 0.976652 | 0.994178 | 0.995489 | 0.997086 | -0.008230 | 0.001920 | 0.027229 | 0.077808 | 30 |
| subword_prefix | 192 | 0.931562 | 0.967197 | 0.994999 | 0.998470 | 0.998619 | 0.998661 | -0.002581 | 0.003759 | 0.027780 | 0.041878 | 131 |
| subword_suffix | 192 | 0.918847 | 0.955422 | 0.991254 | 0.997136 | 0.998295 | 0.998896 | -0.013085 | 0.001244 | 0.016549 | 0.031436 | 107 |
| trained_ood_jitter | 96 | 0.678479 | 0.767019 | 0.965409 | 0.984199 | 0.987078 | 0.988959 | -0.013889 | 0.002614 | 0.024119 | 0.050222 | 0 |
| background_jitter | 96 | 0.718763 | 0.795880 | 0.963213 | 0.984280 | 0.986171 | 0.988125 | -0.013988 | -0.000556 | 0.016676 | 0.050383 | 0 |
| untrained_bytes_jitter | 96 | 0.357504 | 0.375594 | 0.883923 | 0.934122 | 0.947152 | 0.961196 | -0.016351 | 0.003323 | 0.066897 | 0.077067 | 0 |
| char_first_jitter | 192 | 0.658514 | 0.786406 | 0.964104 | 0.985277 | 0.988622 | 0.990314 | -0.008437 | 0.006068 | 0.026678 | 0.071966 | 1 |
| char_last_jitter | 192 | 0.520606 | 0.674038 | 0.934799 | 0.977721 | 0.982375 | 0.983677 | -0.014924 | 0.004286 | 0.039616 | 0.069905 | 0 |
| subword_prefix_jitter | 192 | 0.669782 | 0.808657 | 0.964580 | 0.986278 | 0.988671 | 0.988896 | -0.012002 | 0.004644 | 0.024348 | 0.054989 | 0 |
| subword_suffix_jitter | 192 | 0.684607 | 0.803268 | 0.962250 | 0.984391 | 0.987161 | 0.988342 | -0.015340 | 0.003440 | 0.018984 | 0.046572 | 0 |
| near_collision | 1536 | 0.520606 | 0.817824 | 0.974575 | 0.997877 | 0.998617 | 0.998936 | -0.010711 | 0.003409 | 0.026572 | 0.077808 | 403 |
| all_ood | 2112 | 0.357504 | 0.789485 | 0.971865 | 0.997572 | 0.998583 | 0.998936 | -0.014253 | 0.002794 | 0.027483 | 0.077808 | 510 |

| Negative regime | OOD act. raw | OOD act. calibrated | AUROC raw / calibrated | AUPRC raw / calibrated | FPR@99 raw / calibrated |
| --- | --- | --- | --- | --- | --- |
| trained_ood | 40/96 | 87/96 | 0.7548 / 0.7544 | 0.8807 / 0.8510 | 92.71% / 90.62% |
| background | 6/96 | 67/96 | 0.7472 / 0.9666 | 0.8735 / 0.9816 | 89.58% / 70.83% |
| untrained_bytes | 0/96 | 64/96 | 0.9701 / 0.5928 | 0.9859 / 0.7273 | 34.38% / 66.67% |
| char_first | 132/192 | 190/192 | 0.6062 / 0.5404 | 0.6812 / 0.5276 | 95.83% / 98.96% |
| char_last | 23/192 | 182/192 | 0.8875 / 0.7154 | 0.9147 / 0.6476 | 67.19% / 94.79% |
| subword_prefix | 120/192 | 185/192 | 0.6392 / 0.6179 | 0.7146 / 0.6053 | 96.35% / 96.35% |
| subword_suffix | 87/192 | 173/192 | 0.7493 / 0.7749 | 0.7984 / 0.7541 | 89.58% / 90.10% |
| trained_ood_jitter | 0/96 | 88/96 | 0.5266 / 0.6002 | 0.7031 / 0.7283 | 98.96% / 97.92% |
| background_jitter | 0/96 | 76/96 | 0.5552 / 0.6710 | 0.7312 / 0.7775 | 100.00% / 96.88% |
| untrained_bytes_jitter | 0/96 | 79/96 | 0.8444 / 0.5321 | 0.9303 / 0.6285 | 72.92% / 97.92% |
| char_first_jitter | 1/192 | 181/192 | 0.5217 / 0.4974 | 0.5312 / 0.5007 | 99.48% / 99.48% |
| char_last_jitter | 0/192 | 174/192 | 0.6619 / 0.5291 | 0.7144 / 0.4926 | 93.75% / 97.40% |
| subword_prefix_jitter | 0/192 | 177/192 | 0.5089 / 0.5415 | 0.5167 / 0.5382 | 99.48% / 98.44% |
| subword_suffix_jitter | 0/192 | 172/192 | 0.5328 / 0.5749 | 0.5541 / 0.5755 | 98.96% / 98.44% |
| near_collision | 363/1536 | 1434/1536 | 0.5970 / 0.5945 | 0.3782 / 0.2449 | 96.88% / 97.46% |
| all_ood | 409/2112 | 1895/2112 | 0.6214 / 0.6189 | 0.3451 / 0.1967 | 95.08% / 95.36% |

### Dimension 512

| Regime | N | Cos min | p05 | Median | p95 | p99 | Cos max | Background margin p05 | Median | p95 | Max | Raw crossings at 0.99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enrolled_exact | 192 | 0.999999 | 0.999999 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.010785 | 0.085792 | 0.265834 | 0.390039 | 192 |
| enrolled | 192 | 0.855587 | 0.920283 | 0.980566 | 0.996447 | 0.997396 | 0.997760 | 0.007446 | 0.079145 | 0.253461 | 0.364991 | 67 |
| enrolled_jitter | 192 | 0.738844 | 0.781417 | 0.925945 | 0.975780 | 0.985372 | 0.987714 | -0.016986 | 0.067042 | 0.214783 | 0.296736 | 0 |
| enrolled_contextual | 384 | 0.738844 | 0.806684 | 0.955472 | 0.995609 | 0.997069 | 0.997760 | -0.003877 | 0.071119 | 0.234926 | 0.364991 | 67 |
| trained_ood | 96 | 0.635843 | 0.729744 | 0.918531 | 0.988310 | 0.992676 | 0.995308 | -0.093444 | 0.018094 | 0.163699 | 0.270856 | 5 |
| background | 96 | 0.614802 | 0.739841 | 0.924371 | 0.984118 | 0.990449 | 0.992746 | -0.230616 | -0.053090 | -0.005614 | 0.000931 | 2 |
| untrained_bytes | 96 | 0.168480 | 0.217310 | 0.666287 | 0.917742 | 0.928902 | 0.937094 | -0.077048 | 0.001876 | 0.114144 | 0.167242 | 0 |
| char_first | 192 | 0.675364 | 0.880329 | 0.963004 | 0.993770 | 0.995107 | 0.997270 | -0.002715 | 0.076074 | 0.249619 | 0.365259 | 19 |
| char_last | 192 | 0.153992 | 0.472663 | 0.771516 | 0.933875 | 0.949757 | 0.959462 | -0.046510 | 0.007236 | 0.122683 | 0.291108 | 0 |
| subword_prefix | 192 | 0.782002 | 0.873127 | 0.958659 | 0.993433 | 0.996568 | 0.997416 | -0.011018 | 0.063420 | 0.243162 | 0.346725 | 24 |
| subword_suffix | 192 | 0.707999 | 0.753749 | 0.931127 | 0.986109 | 0.990817 | 0.993380 | -0.102263 | 0.024535 | 0.192270 | 0.313589 | 4 |
| trained_ood_jitter | 96 | 0.640274 | 0.711665 | 0.869076 | 0.962504 | 0.975025 | 0.977579 | -0.136646 | 0.019978 | 0.155448 | 0.218671 | 0 |
| background_jitter | 96 | 0.610641 | 0.660470 | 0.857836 | 0.944300 | 0.975415 | 0.982175 | -0.197366 | -0.047608 | 0.042264 | 0.190351 | 0 |
| untrained_bytes_jitter | 96 | 0.219855 | 0.294298 | 0.673263 | 0.877940 | 0.904752 | 0.912390 | -0.041049 | -0.000683 | 0.081877 | 0.105234 | 0 |
| char_first_jitter | 192 | 0.590678 | 0.742840 | 0.887736 | 0.966229 | 0.974578 | 0.977933 | -0.037655 | 0.058554 | 0.204392 | 0.333546 | 0 |
| char_last_jitter | 192 | 0.182136 | 0.453480 | 0.750359 | 0.904374 | 0.921622 | 0.930732 | -0.044430 | 0.017633 | 0.108401 | 0.186554 | 0 |
| subword_prefix_jitter | 192 | 0.687818 | 0.767206 | 0.905371 | 0.971787 | 0.980741 | 0.989296 | -0.027961 | 0.052805 | 0.212078 | 0.318263 | 0 |
| subword_suffix_jitter | 192 | 0.599508 | 0.687895 | 0.864596 | 0.961869 | 0.977327 | 0.981812 | -0.077692 | 0.022755 | 0.185061 | 0.281279 | 0 |
| near_collision | 1536 | 0.153992 | 0.644818 | 0.900854 | 0.986600 | 0.994227 | 0.997416 | -0.045831 | 0.038000 | 0.209406 | 0.365259 | 47 |
| all_ood | 2112 | 0.153992 | 0.540771 | 0.882987 | 0.984472 | 0.993490 | 0.997416 | -0.088624 | 0.025525 | 0.192287 | 0.365259 | 54 |

| Negative regime | OOD act. raw | OOD act. calibrated | AUROC raw / calibrated | AUPRC raw / calibrated | FPR@99 raw / calibrated |
| --- | --- | --- | --- | --- | --- |
| trained_ood | 5/96 | 62/96 | 0.8392 / 0.8231 | 0.9046 / 0.8833 | 56.25% / 56.25% |
| background | 0/96 | 42/96 | 0.8440 / 0.9867 | 0.9139 / 0.9938 | 57.29% / 28.12% |
| untrained_bytes | 0/96 | 21/96 | 0.9945 / 0.9989 | 0.9973 / 0.9995 | 12.50% / 2.08% |
| char_first | 19/192 | 190/192 | 0.6708 / 0.5832 | 0.6947 / 0.5608 | 91.67% / 94.27% |
| char_last | 0/192 | 49/192 | 0.9871 / 0.9942 | 0.9874 / 0.9932 | 16.15% / 9.38% |
| subword_prefix | 24/192 | 181/192 | 0.6775 / 0.6061 | 0.6730 / 0.5866 | 91.15% / 90.62% |
| subword_suffix | 4/192 | 130/192 | 0.8285 / 0.8116 | 0.8372 / 0.7617 | 63.54% / 57.81% |
| trained_ood_jitter | 0/96 | 51/96 | 0.6668 / 0.7115 | 0.7942 / 0.8050 | 89.58% / 94.79% |
| background_jitter | 0/96 | 23/96 | 0.7069 / 0.8759 | 0.8307 / 0.9310 | 84.38% / 84.38% |
| untrained_bytes_jitter | 0/96 | 2/96 | 0.9492 / 0.9665 | 0.9710 / 0.9844 | 17.71% / 59.38% |
| char_first_jitter | 0/192 | 134/192 | 0.5804 / 0.5852 | 0.5997 / 0.5462 | 94.79% / 98.96% |
| char_last_jitter | 0/192 | 24/192 | 0.9056 / 0.9303 | 0.9100 / 0.9459 | 54.17% / 81.25% |
| subword_prefix_jitter | 0/192 | 142/192 | 0.5432 / 0.5562 | 0.5463 / 0.5341 | 95.83% / 99.48% |
| subword_suffix_jitter | 0/192 | 98/192 | 0.6618 / 0.7126 | 0.6577 / 0.6554 | 85.94% / 96.88% |
| near_collision | 47/1536 | 948/1536 | 0.7134 / 0.7133 | 0.4030 / 0.3283 | 82.62% / 89.65% |
| all_ood | 52/2112 | 1149/2112 | 0.7410 / 0.7598 | 0.3688 / 0.3076 | 78.03% / 84.42% |

## Freeze and evidence

The branch starts at `1455bc19bd721291add3e94698c5a3fcee9519d9` from `origin/feat/mlx-metal-trained-ood-8night`. Code and tests were committed at `95d9028872ccce7f503218e97a13d5697837c61f` after the dev sweep and before any held-out evaluation. The CPU runner verified the exact SHA and clean Git tree through Windows PowerShell before and after the held-out jobs. MLX 0.32.5 ran in the CPU stream on Host R WSL1. Development ran serially and held-out evaluation used three independent CPU workers. The focused CPU suite passed all 14 tests before the freeze. The reported summaries were recomputed from the two archived sets of probe scores.

Ignored artifacts and SHA-256 digests:

- `runs/wave22-dev.json` — `aae949e7a307b3527265652f5bfcc26813ce64d9804aebdb67749a41dedc8498`
- `runs/wave22-heldout.json` — `3262873b743397c7f941c19a10be8997cef314220bd33e2ba78c114263656632`

Run from the repository root at the frozen commit, in the Host R WSL CPU environment. Use fresh output paths.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m tmt.runtime.adapter_ood_margin dev \
  --seeds 11 22 33 --output runs/new-wave22-dev.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m tmt.runtime.adapter_ood_margin heldout \
  --seeds 755 766 777 788 799 810 --workers 3 \
  --freeze 95d9028872ccce7f503218e97a13d5697837c61f \
  --output runs/new-wave22-heldout.json
```
