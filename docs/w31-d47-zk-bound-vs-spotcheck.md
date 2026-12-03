# Wave 31 / D#47: ZK-bound gradient verification vs committed Freivalds-style checks vs `p_audit` spot checks

Preregistration: [`w31-d47-zk-bound-vs-spotcheck-prereg.md`](w31-d47-zk-bound-vs-spotcheck-prereg.md). Freeze commit `68a8ada`; one held-out run (`O_EXCL` lock, 5 fresh seeds, 30 cells, `--workers 4`, `nice 10`, 769.5 s wall), 0 violations, all primary clauses PASS.

## Answer to the D#47 engineering question

1. **Cost of binding the full step (arithmetization count, not a prover time).** For a padded 129-token batch, 2 layers, the analytic gradient-step accountant estimates 10.5 M / 27.0 M / 78.9 M constraints (`tmt0`, `dim` 64/128/256) and 12.7 M / 31.1 M / 86.9 M (`gdn`). Fitted exponent vs `dim`: **1.455 (`tmt0`), 1.386 (`gdn`)**: below 2 because the `257 x dim` embedding/decoder matmuls dominate at these widths and only the `dim^2` block terms push it toward 2. Witness is 0.08 to 0.70 GB at 8 B per wire. At dim=256, 126 tokens instead gives 77.1 M / 84.9 M constraints; fitted exponents still round to 1.455 / 1.386. The analytic accountant approximates backward rescaling as 2x the forward count despite different backward matmul output shapes (w31_d47_zk_bound_benchmark.py:303). These are counts under a stated gate model; a real prover's cost per constraint is not measured here.
2. **What the exact relation costs a re-executing verifier:** 2.07x a bare step (witness-generation equivalent, no proof). It is the only mechanism besides a hash that is deterministic: 100% detection of all four attacks, 0 false rejections, 0/6150 integer drift among honest replicas.
3. **A lightweight random-projection check is not cheaper end to end.** The sound-without-a-trusted-witness version (k Fiat-Shamir directions vs a forward-mode JVP of the batch loss) detected 100% with k=4 and k=16 (poison scores 0.11 to 0.70 vs honest noise <= 1.5e-4, tolerance 0.01), but costs **4.0x (k=4) and 10.9x (k=16)** a bare step, i.e. 2.8x and 9.2x the re-execution overhead. The O(k D^2) saving only exists if the verifier trusts a committed witness and also projection-checks every layer's forward and backward matmuls plus recomputes the nonlinearities. That variant is only computed analytically here (4.7 M MACs at `dim` 256 for `tmt0`, k=4, about 1.0 exponent vs 78.9 M constraints), is NOT executed, and is not soundness-tested.
4. **`p_audit` spot checks trade detection for cost almost linearly:** overhead 1.16x / 1.31x / 1.57x for p = 0.10 / 0.25 / 0.50; realized per-round detection of consistent poisons 9.7% / 24.0% / 48.1% (all inside the 99% Wilson interval of p). Mean first detection round 2.8 / 2.4 / 0.9 excludes zero-detection scenarios: at p=0.10, 39/90 consistent-poison scenarios had zero detections within 8 rounds. Accepted poison rounds already hurt.
5. **Commitments alone only stop equivocation** (25% pooled = 100% of equivocation, 0% of consistent poison), at 1.06x. A stealth poison (norm ratio 1.000, cosine +0.575) passes commitments and norm screens.
6. **Training impact is small in this setup:** under attack with plain-mean aggregation, BPB 5.058 (unverified) vs 4.934 to 4.940 (commit-only and full/projection verification); the three spot-check arms fell at 4.8434 to 4.9152 BPB, but no BPB contrast survives Holm (`df=4`, p_holm >= 0.08738): 1 attacker in 3 clients, 8 rounds, clipped SGD, so verification's benefit here is demonstrated by detection rate, not by BPB.

## Honesty limits

No proof system, prover or succinct verifier was built; "constraints" and "witness bytes" are analytic. Projection-check soundness is statistical (float32 + tolerance), not a finite-field bound. Overhead ratios come from microbenchmarks on a shared CPU host. Replica parity is bitwise on one machine/CPU; cross-platform drift was not tested. Batches are public (data-availability assumption). Audit coins are not cryptographically aggregator-secret here: the frozen schedule is keyed by public (cell, scenario) inputs (w31_d47_zk_bound_benchmark.py:453), so audit unpredictability is modeled. Dev v1 had correlated audit coins across cells (fixed in the freeze; documented in the prereg).

## Generated report (`scripts/w31_d47_report.py runs/w31_d47_heldout.json --per-cell`)

#### Run: mode `held_out`, seeds [28701, 28712, 28723, 28734, 28745], 30 cells, workers 4, wall 769.5s

Rounds 8, clients 3 (1 attacker, 2 honest), batch 3 sequences, SGD lr 0.3 with norm clip 2.0, fixed point 2^-20, Freivalds tolerance 0.01.

#### What each mechanism actually establishes

| Mechanism | Establishes | Soundness kind |
| --- | --- | --- |
| `unverified_mean` | nothing | none |
| `commit_only` | post-commit equivocation only (SHA-256 binding of weights/batch/gradient); a poison consistent with its commitment passes | cryptographic (collision resistance), for equivocation only |
| `full_backprop_zk_bound` | exact integer re-execution of the committed step: every wrong gradient is rejected. NOT a proof system: constraints are an analytic count | exact for the executed relation; a real ZK proof adds a prover, not measured here |
| `freivalds_k4` | 4 Fiat-Shamir directions: claimed <u,g> vs forward-mode JVP of the batch loss (end-to-end, no trusted witness) | probabilistic and float-tolerance based (not a finite-field proof) |
| `freivalds_k16` | 16 Fiat-Shamir directions, same check | probabilistic and float-tolerance based (not a finite-field proof) |
| `spotcheck_p0.10` | exact replica re-execution on an audited 10% of submissions | probabilistic: undetected per round with prob 0.90 |
| `spotcheck_p0.25` | exact replica re-execution on an audited 25% of submissions | probabilistic: undetected per round with prob 0.75 |
| `spotcheck_p0.50` | exact replica re-execution on an audited 50% of submissions | probabilistic: undetected per round with prob 0.50 |

#### Detection rate of the Byzantine submission (pooled over seeds x backbones x dims x rounds; 99% Wilson CI)

| Mechanism | sign_flip | scale_10x | stealth_poison_0.2x | post_commit_equivocation | false rejection | mean first-detect round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unverified_mean` | 0.0% [0.0%, 2.7%] | 0.0% [0.0%, 2.7%] | 0.0% [0.0%, 2.7%] | 0.0% [0.0%, 2.7%] | 0.000% (0/2640) | — |
| `commit_only` | 0.0% [0.0%, 2.7%] | 0.0% [0.0%, 2.7%] | 0.0% [0.0%, 2.7%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | — |
| `full_backprop_zk_bound` | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 0.00 |
| `freivalds_k4` | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 0.00 |
| `freivalds_k16` | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 0.00 |
| `spotcheck_p0.10` | 9.6% [5.7%, 15.6%] | 11.7% [7.3%, 18.1%] | 7.9% [4.5%, 13.6%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 2.80 |
| `spotcheck_p0.25` | 24.6% [18.2%, 32.4%] | 22.5% [16.4%, 30.1%] | 25.0% [18.5%, 32.8%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 2.37 |
| `spotcheck_p0.50` | 49.2% [41.0%, 57.4%] | 44.2% [36.2%, 52.5%] | 50.8% [42.6%, 59.0%] | 100.0% [97.3%, 100.0%] | 0.000% (0/2640) | 0.86 |

#### Eval BPB and verifier cost (mean over seeds)

| Mechanism | benign BPB | BPB under attack (3 poison + equivocation) | overhead vs `unverified_mean` | per-seed overhead range |
| --- | ---: | ---: | ---: | --- |
| `unverified_mean` | 4.7769 | 5.0580 | 1.000x | 1.000x – 1.000x |
| `commit_only` | 4.7769 | 4.9341 | 1.061x | 1.055x – 1.067x |
| `full_backprop_zk_bound` | 4.7769 | 4.9400 | 2.073x | 2.027x – 2.165x |
| `freivalds_k4` | 4.7769 | 4.9400 | 4.035x | 3.948x – 4.248x |
| `freivalds_k16` | 4.7769 | 4.9400 | 10.867x | 10.080x – 11.360x |
| `spotcheck_p0.10` | 4.7769 | 4.8941 | 1.162x | 1.152x – 1.177x |
| `spotcheck_p0.25` | 4.7769 | 4.9152 | 1.314x | 1.298x – 1.341x |
| `spotcheck_p0.50` | 4.7769 | 4.8434 | 1.567x | 1.541x – 1.616x |

The k=16 wall-clock overhead (10.9x) measures the full-budget microbenchmark evaluating all 16 projections in one batch (w31_d47_zk_bound_benchmark.py:630). The trajectory verifier checks 4 first and runs the remaining 12 only when needed (:527). Thus this timing is not the adaptive trajectory verifier cost.

Overhead = (client step + verifier work) / client step, from dedicated per-cell microbenchmarks (median of replicated runs) and independent of the cached trajectory runs.

#### Attack geometry (submitted vs honest gradient) and projection-check margin

| Attack | norm ratio | cosine | min projection score (worst cell) | honest max score (all cells) |
| --- | ---: | ---: | ---: | ---: |
| `sign_flip` | 1.000 | -1.000 | 7.049e-01 | 1.514e-04 |
| `scale_10x` | 10.000 | +1.000 | 2.231e-01 | 1.514e-04 |
| `stealth_poison_0.2x` | 1.000 | +0.575 | 1.096e-01 | 1.514e-04 |
| `post_commit_equivocation` | 0.000 | +0.000 | — | 1.514e-04 |

The equivocation geometry row prints 0.0 norm ratio and cosine because its samples are stored under sign_flip (w31_d47_zk_bound_benchmark.py:510); these are empty-category reporting defaults, not zero submitted gradients. The submitted sign-flipped nonzero gradients have norm ratio 1.0 and cosine -1.0.

#### Arithmetization scaling with width (analytic gate counts; batch tokens fixed per cell)

##### `tmt0` (2 layers)

| dim | params | constraints | witness bytes | forward matmul MACs | JVP-projection k=4 mults | JVP-projection k=16 mults | witness-Freivalds k=4 MACs (analytic) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 41,729 | 10,493,497 | 83,947,976 | 3,178,560 | 29,823,491 | 109,408,439 | 1,188,876 |
| 128 | 99,585 | 26,956,985 | 215,655,880 | 8,470,656 | 78,427,971 | 287,702,007 | 2,176,524 |
| 256 | 264,449 | 78,905,785 | 631,246,280 | 25,395,456 | 232,899,011 | 854,315,639 | 4,741,644 |

Log-log exponent vs `dim` (64→256): constraints **1.455**, witness bytes 1.455, forward matmul MACs 1.499, JVP-projection k=4 1.483, k=16 1.483, witness-Freivalds k=4 0.998, parameters 1.332.

| wall-clock (median s) | dim 64 | dim 128 | dim 256 | exponent |
| --- | ---: | ---: | ---: | ---: |
| `step_sec` | 0.0255 | 0.0506 | 0.1114 | 1.064 |
| `reexec_sec` | 0.0266 | 0.0432 | 0.1151 | 1.058 |
| `freivalds_k4_sec` | 0.0920 | 0.1620 | 0.4558 | 1.154 |
| `freivalds_k16_sec` | 0.3178 | 0.5782 | 1.6661 | 1.195 |

##### `gdn` (2 layers)

| dim | params | constraints | witness bytes | forward matmul MACs | JVP-projection k=4 mults | JVP-projection k=16 mults | witness-Freivalds k=4 MACs (analytic) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 46,217 | 12,716,981 | 101,735,848 | 3,739,968 | 35,589,599 | 130,556,819 | 2,337,084 |
| 128 | 108,553 | 31,111,349 | 248,890,792 | 9,593,472 | 89,560,735 | 328,534,099 | 4,367,676 |
| 256 | 282,377 | 86,921,909 | 695,375,272 | 27,641,088 | 254,765,087 | 934,515,155 | 9,018,684 |

Log-log exponent vs `dim` (64→256): constraints **1.386**, witness bytes 1.386, forward matmul MACs 1.443, JVP-projection k=4 1.420, k=16 1.420, witness-Freivalds k=4 0.974, parameters 1.306.

| wall-clock (median s) | dim 64 | dim 128 | dim 256 | exponent |
| --- | ---: | ---: | ---: | ---: |
| `step_sec` | 0.1179 | 0.1367 | 0.1729 | 0.276 |
| `reexec_sec` | 0.1175 | 0.1404 | 0.1953 | 0.367 |
| `freivalds_k4_sec` | 0.2090 | 0.2923 | 0.4643 | 0.576 |
| `freivalds_k16_sec` | 0.4426 | 0.7679 | 1.4158 | 0.839 |

#### Per-submission bytes (k=16 / p_audit rows reveal data only on demand)

| Mechanism | commitment bytes | extra witness bytes shipped | note |
| --- | ---: | ---: | --- |
| `commit_only` | 96 + 32 | 0 | three SHA-256 digests + binding digest |
| `full_backprop_zk_bound` | 96 + 32 | up to witness bytes above (8 B per wire, analytic) | witness lives with the prover; a succinct proof would replace it (not built) |
| `freivalds_k4/16` | 96 + 32 | 0 | verifier recomputes the forward-mode pass; needs `(weights, batch)` |
| `spotcheck_*` | 96 + 32 | batch reveal on audit | verifier re-executes on audit |

#### Preregistered criteria

| Clause | Result |
| --- | :---: |
| K1 `full_backprop_zk_bound` detects 100% of every poison and falsely rejects 0 | PASS |
| K2 honest replicas match to 0 integer drift (0/6150) | PASS |
| K3 `freivalds_k16` detects ≥99% of consistent poisons, 0 false rejections | PASS |
| K4 spot-check realized detection inside the 99% Wilson interval of `p_audit` | p=0.1: 9.7% [7.2%, 12.9%] PASS, p=0.25: 24.0% [20.2%, 28.4%] PASS, p=0.5: 48.1% [43.3%, 52.8%] PASS |
| K5 fitted constraint exponent in [1.0, 2.0] | tmt0: 1.455 PASS, gdn: 1.386 PASS |
| K6 end-to-end projection check costs MORE than re-execution (k=4: 2.83x, k=16: 9.20x of re-execution overhead) | PASS |
| **all primary clauses** | **PASS** |

#### Detection rate of poison attacks (pp, higher better): paired Student-t (df=4) with Holm over 10 comparisons

| Comparison | Mean diff (pp) | 95% paired CI | Holm CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `commit_only - unverified_mean` | +25.00 | [+25.00, +25.00] | [+25.00, +25.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `full_backprop_zk_bound - unverified_mean` | +100.00 | [+100.00, +100.00] | [+100.00, +100.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `freivalds_k4 - unverified_mean` | +100.00 | [+100.00, +100.00] | [+100.00, +100.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `freivalds_k16 - unverified_mean` | +100.00 | [+100.00, +100.00] | [+100.00, +100.00] | inf | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `spotcheck_p0.25 - unverified_mean` | +43.02 | [+40.71, +45.33] | [+38.98, +47.06] | +51.625 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `spotcheck_p0.10 - unverified_mean` | +32.29 | [+30.25, +34.34] | [+28.90, +35.68] | +43.841 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `spotcheck_p0.50 - unverified_mean` | +61.04 | [+55.07, +67.01] | [+51.77, +70.32] | +28.392 | <0.00001 | 0.00004 | Yes | 5/0/0 |
| `freivalds_k16 - spotcheck_p0.50` | +38.96 | [+32.99, +44.93] | [+30.44, +47.47] | +18.120 | 0.00005 | 0.00016 | Yes | 5/0/0 |
| `spotcheck_p0.50 - spotcheck_p0.10` | +28.75 | [+23.84, +33.66] | [+22.57, +34.93] | +16.249 | 0.00008 | 0.00017 | Yes | 5/0/0 |
| `full_backprop_zk_bound - freivalds_k16` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |

#### Eval BPB under attack (lower better): paired Student-t (df=4) with Holm over 10 comparisons

| Comparison | Mean diff (BPB) | 95% paired CI | Holm CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `commit_only - unverified_mean` | −0.1239 | [−0.1958, −0.0520] | [−0.2688, +0.0210] | -4.786 | 0.00874 | 0.08738 | No | 0/5/0 |
| `spotcheck_p0.10 - unverified_mean` | −0.1639 | [−0.2800, −0.0478] | [−0.3913, +0.0634] | -3.921 | 0.01724 | 0.15515 | No | 0/5/0 |
| `spotcheck_p0.50 - unverified_mean` | −0.2147 | [−0.3668, −0.0626] | [−0.5029, +0.0735] | -3.919 | 0.01726 | 0.15515 | No | 0/5/0 |
| `spotcheck_p0.25 - unverified_mean` | −0.1428 | [−0.2708, −0.0148] | [−0.3765, +0.0909] | -3.097 | 0.03634 | 0.25439 | No | 0/5/0 |
| `full_backprop_zk_bound - unverified_mean` | −0.1181 | [−0.3205, +0.0843] | [−0.4717, +0.2355] | -1.620 | 0.18059 | 1.00000 | No | 1/4/0 |
| `freivalds_k4 - unverified_mean` | −0.1181 | [−0.3205, +0.0843] | [−0.4537, +0.2175] | -1.620 | 0.18059 | 1.00000 | No | 1/4/0 |
| `freivalds_k16 - unverified_mean` | −0.1181 | [−0.3205, +0.0843] | [−0.4326, +0.1964] | -1.620 | 0.18059 | 1.00000 | No | 1/4/0 |
| `freivalds_k16 - spotcheck_p0.50` | +0.0966 | [−0.0832, +0.2765] | [−0.1599, +0.3532] | +1.492 | 0.21004 | 1.00000 | No | 4/1/0 |
| `spotcheck_p0.50 - spotcheck_p0.10` | −0.0508 | [−0.1872, +0.0856] | [−0.2225, +0.1210] | -1.033 | 0.35990 | 1.00000 | No | 2/3/0 |
| `full_backprop_zk_bound - freivalds_k16` | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |

#### Verifier overhead ratio (x of a bare step): paired Student-t (df=4) with Holm over 10 comparisons

| Comparison | Mean diff (x) | 95% paired CI | Holm CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `freivalds_k4 - unverified_mean` | +3.035 | [+2.883, +3.187] | [+2.728, +3.341] | +55.425 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `freivalds_k16 - unverified_mean` | +9.867 | [+9.236, +10.497] | [+8.631, +11.102] | +43.421 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `spotcheck_p0.50 - spotcheck_p0.10` | +0.405 | [+0.379, +0.431] | [+0.356, +0.454] | +43.155 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `full_backprop_zk_bound - unverified_mean` | +1.073 | [+1.004, +1.142] | [+0.946, +1.200] | +42.924 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `spotcheck_p0.50 - unverified_mean` | +0.567 | [+0.530, +0.604] | [+0.502, +0.631] | +42.646 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `freivalds_k16 - spotcheck_p0.50` | +9.300 | [+8.688, +9.911] | [+8.285, +10.314] | +42.212 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `spotcheck_p0.25 - unverified_mean` | +0.314 | [+0.293, +0.334] | [+0.281, +0.346] | +42.028 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `full_backprop_zk_bound - freivalds_k16` | −8.794 | [−9.389, −8.198] | [−9.643, −7.944] | -41.008 | <0.00001 | 0.00002 | Yes | 0/5/0 |
| `spotcheck_p0.10 - unverified_mean` | +0.162 | [+0.151, +0.173] | [+0.148, +0.176] | +40.238 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `commit_only - unverified_mean` | +0.061 | [+0.055, +0.066] | [+0.055, +0.066] | +32.031 | <0.00001 | 0.00002 | Yes | 5/0/0 |

#### Per-cell

| seed | backbone | dim | params | step ms | reexec ms | fv4 ms | fv16 ms | wall s | parity |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28701 | tmt0 | 64 | 41,729 | 24.5 | 24.8 | 83.3 | 314.7 | 30.2 | 0/189 |
| 28701 | tmt0 | 128 | 99,585 | 35.3 | 34.9 | 148.6 | 510.9 | 52.7 | 0/216 |
| 28701 | tmt0 | 256 | 264,449 | 101.7 | 88.8 | 388.9 | 1544.1 | 141.4 | 0/210 |
| 28701 | gdn | 64 | 46,217 | 112.4 | 115.2 | 209.0 | 476.6 | 88.8 | 0/201 |
| 28701 | gdn | 128 | 108,553 | 121.6 | 122.4 | 239.9 | 676.7 | 94.7 | 0/189 |
| 28701 | gdn | 256 | 282,377 | 169.4 | 172.2 | 424.6 | 1340.1 | 164.8 | 0/201 |
| 28712 | tmt0 | 64 | 41,729 | 25.5 | 26.6 | 92.5 | 317.8 | 31.5 | 0/213 |
| 28712 | tmt0 | 128 | 99,585 | 38.1 | 43.2 | 158.7 | 548.7 | 50.7 | 0/195 |
| 28712 | tmt0 | 256 | 264,449 | 120.5 | 130.7 | 518.6 | 1770.0 | 138.5 | 0/201 |
| 28712 | gdn | 64 | 46,217 | 120.1 | 121.7 | 215.5 | 484.1 | 93.3 | 0/222 |
| 28712 | gdn | 128 | 108,553 | 136.7 | 146.7 | 302.0 | 809.4 | 106.3 | 0/204 |
| 28712 | gdn | 256 | 282,377 | 158.0 | 196.2 | 472.4 | 1415.8 | 164.4 | 0/207 |
| 28723 | tmt0 | 64 | 41,729 | 27.0 | 27.4 | 95.1 | 319.3 | 30.3 | 0/183 |
| 28723 | tmt0 | 128 | 99,585 | 54.7 | 42.3 | 190.8 | 614.1 | 57.6 | 0/195 |
| 28723 | tmt0 | 256 | 264,449 | 102.7 | 103.8 | 421.0 | 1733.5 | 124.6 | 0/186 |
| 28723 | gdn | 64 | 46,217 | 117.9 | 122.8 | 214.3 | 442.6 | 94.9 | 0/195 |
| 28723 | gdn | 128 | 108,553 | 126.7 | 125.3 | 243.6 | 688.1 | 112.2 | 0/219 |
| 28723 | gdn | 256 | 282,377 | 172.9 | 172.4 | 464.3 | 1467.8 | 169.9 | 0/222 |
| 28734 | tmt0 | 64 | 41,729 | 24.5 | 25.3 | 92.0 | 302.4 | 31.1 | 0/207 |
| 28734 | tmt0 | 128 | 99,585 | 50.6 | 46.5 | 164.8 | 578.2 | 55.5 | 0/192 |
| 28734 | tmt0 | 256 | 264,449 | 112.7 | 115.9 | 475.6 | 1666.1 | 139.4 | 0/231 |
| 28734 | gdn | 64 | 46,217 | 124.9 | 117.5 | 200.5 | 425.2 | 97.0 | 0/213 |
| 28734 | gdn | 128 | 108,553 | 155.9 | 149.2 | 357.1 | 793.8 | 113.3 | 0/222 |
| 28734 | gdn | 256 | 282,377 | 196.8 | 195.3 | 463.6 | 1388.3 | 175.0 | 0/237 |
| 28745 | tmt0 | 64 | 41,729 | 26.1 | 26.8 | 86.0 | 508.2 | 32.8 | 0/204 |
| 28745 | tmt0 | 128 | 99,585 | 56.8 | 51.0 | 162.0 | 601.5 | 55.6 | 0/207 |
| 28745 | tmt0 | 256 | 264,449 | 111.4 | 115.1 | 455.8 | 1624.8 | 128.5 | 0/207 |
| 28745 | gdn | 64 | 46,217 | 108.0 | 111.9 | 182.8 | 398.4 | 88.1 | 0/195 |
| 28745 | gdn | 128 | 108,553 | 139.6 | 140.4 | 292.3 | 767.9 | 107.7 | 0/198 |
| 28745 | gdn | 256 | 282,377 | 209.8 | 243.4 | 694.1 | 1666.2 | 159.3 | 0/189 |

## Post-Audit Disclosure Note

Remediates M1-M3 and L1-L3 from VPS-AUDIT-CODEX-W31-D47-ZK-BOUND. Pre-note LF SHA-256 (UTF-8, all bytes preceding this heading): 85f24d6ddf5ef456d0cc486c5f17e88a2b2aa6d80141e52793357eb4a122c1ef. The protected-path binary diff against freeze 68a8ada8baa8b2b57db429ba83afc1be905d1142 is 0B. Held-out numeric table rows are unchanged.
