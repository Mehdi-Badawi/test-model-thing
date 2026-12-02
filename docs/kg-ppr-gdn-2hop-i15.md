# KG-PPR LayerNorm residual gate on TMT0 and GDN

Held-out comparison of a zero-initialized, affine-free LayerNorm residual gate for two-hop personalized PageRank reinjection. The code and tests were frozen at `0b082d41fe48641ac98d48c9d9df72057abeb5ed` before the only held-out run. That run's result file records the same commit. Development used seeds `(11, 22, 33)`. Held-out seeds were `(7501, 7512, 7523, 7534, 7545)`.

A word search of every commit in this repository (`git grep -w`) found no earlier use of those five integers. A source-and-docs search of the sibling worktrees found them only in this branch's new gate module and its unit test.

## Question

Wave 24's confidence-gated KG-PPR reinjection left two gaps: GDN accuracy and prose likelihood collapsed after unnormalized KG vectors were added into its hidden state, and 2-hop contrasts stayed non-significant. This wave asks whether an affine-free LayerNorm of the PPR vector, multiplied by a residual gate that starts at 0, keeps both TMT0 and GDN finite and raises 1-hop recall, 2-hop recall, and revised-fact recall without inflating out-of-distribution prose BPB.

## Method

The graph has 12 people in four chains of three and four cities. Eight mother edges are 1-hop. Four grandmother queries are 2-hop and never appear in the training text. Each person also has a city. After the original city facts, every city edge is replaced and training continues for fewer passes, so the weights still see more of the old fact than the new one while the graph used at evaluation is the revised graph.

Four modes share the frozen model recipe (dimension 32, one layer, cross-entropy loss, learning-rate schedule `(1, 100000, 0.01)`):

| Mode | Reinjection |
| --- | --- |
| `weight_only` | none |
| `flat_rag` | raw one-hop neighbor mix |
| `kg_ppr_naive_add` | raw two-hop truncated PPR |
| `kg_ppr_ln_gated` | `gate * LayerNorm(PPR)`, gate initialized at 0 |

Truncated PPR uses restart `(1 - alpha)`, one-hop coefficient `alpha * (1 - alpha)`, and an explicit second-hop coefficient `two_hop_weight * alpha^2`. The entity table is a frozen normal draw with scale 8. On an entity byte the gated mode trains the scalar with step size 0.08 and clips it to `[-8, 8]`. ASCII prose contains none of the entity bytes, so evaluation does not inject into prose. Prose BPB gaps are side effects of training.

TMT0 adds the residual onto its recurrent state, which its own LayerNorm then rescales. GDN has no LayerNorm on the value write, so the same residual is projected into the value at its own RMS and added again on the block output. A closed gate is a multiply by zero: the block output matches the no-injection output exactly, and the unit tests check that on both blocks, along with a finite open-gate pass, prose logit parity, and the seed and single-attempt guards.

Dev search, gated mode only, was `alpha` in `{0.45, 0.7, 0.85}` and `two_hop_weight` in `{1, 2, 4}`. The pre-specified rule picks the higher mean of 1-hop, 2-hop, and revised recall, then the lower prose BPB, then the smaller alpha and the smaller hop weight. It selected `alpha = 0.85` and `two_hop_weight = 2` (mean recall 0.694, mean prose BPB 12.451 on the six dev cells). Those constants were written into the freeze. Held-out does not search.

Each accuracy is a fraction of 8 one-hop items, 4 two-hop items, or 12 revised items. Two-hop accuracy therefore moves in steps of 0.25. Chance is 1/12 on person answers and 1/4 on city answers.

## Held-out means

Seeds in order are 7501, 7512, 7523, 7534, 7545. Every cell finished with a finite loss.

| Architecture | Mode | 1-hop | 2-hop | Revised | Prose BPB |
| --- | --- | ---: | ---: | ---: | ---: |
| TMT0 | weight_only | 0.900 | 0.050 | 0.900 | 9.517 |
| TMT0 | flat_rag | 1.000 | 0.000 | 1.000 | 17.285 |
| TMT0 | kg_ppr_naive_add | 0.950 | 0.000 | 1.000 | 12.964 |
| TMT0 | kg_ppr_ln_gated | 0.975 | 0.000 | 0.983 | 14.325 |
| GDN | weight_only | 0.875 | 0.050 | 0.833 | 9.944 |
| GDN | flat_rag | 1.000 | 0.000 | 1.000 | 11.489 |
| GDN | kg_ppr_naive_add | 0.900 | 0.000 | 1.000 | 9.379 |
| GDN | kg_ppr_ln_gated | 0.925 | 0.050 | 1.000 | 8.817 |

Per seed, TMT0 `kg_ppr_ln_gated` was `1.000/0.000/1.000/12.069`, `0.875/0.000/0.917/8.045`, `1.000/0.000/1.000/15.722`, `1.000/0.000/1.000/17.368`, `1.000/0.000/1.000/18.422` (1-hop / 2-hop / revised / BPB), with gates `2.512, 1.951, 1.953, -2.389, -1.963`.

GDN `kg_ppr_ln_gated` was `1.000/0.000/1.000/8.932`, `1.000/0.000/1.000/8.852`, `0.750/0.000/1.000/9.075`, `0.875/0.250/1.000/8.670`, `1.000/0.000/1.000/8.556`, with gates `-1.942, -1.468, 1.677, -1.689, -1.680`.

## Paired tests

The family is 24 two-sided paired Student-t tests: both architectures, four metrics, and three baselines (`weight_only`, `flat_rag`, `kg_ppr_naive_add`). The difference is `kg_ppr_ln_gated` minus the baseline. For prose BPB a negative difference favors the gate. Holm adjustment uses all 24 tests. All 24 were defined (`n = 5`, df = 4). A Holm win requires adjusted `p < 0.05` and a difference in the favorable direction. There are **0 Holm wins**.

Intervals are uncorrected 95% Student-t intervals for the paired mean. Two of them exclude 0. Neither survives Holm.

| Architecture | Metric | Baseline | Mean diff | 95% CI | Raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| TMT0 | 1-hop | weight_only | 0.075 | [-0.064, 0.214] | 0.208 | 1.000 |
| TMT0 | 1-hop | flat_rag | -0.025 | [-0.094, 0.044] | 0.374 | 1.000 |
| TMT0 | 1-hop | kg_ppr_naive_add | 0.025 | [-0.105, 0.155] | 0.621 | 1.000 |
| TMT0 | 2-hop | weight_only | -0.050 | [-0.189, 0.089] | 0.374 | 1.000 |
| TMT0 | 2-hop | flat_rag | 0.000 | [0.000, 0.000] | 1.000 | 1.000 |
| TMT0 | 2-hop | kg_ppr_naive_add | 0.000 | [0.000, 0.000] | 1.000 | 1.000 |
| TMT0 | revised | weight_only | 0.083 | [-0.063, 0.230] | 0.189 | 1.000 |
| TMT0 | revised | flat_rag | -0.017 | [-0.063, 0.030] | 0.374 | 1.000 |
| TMT0 | revised | kg_ppr_naive_add | -0.017 | [-0.063, 0.030] | 0.374 | 1.000 |
| TMT0 | prose BPB | weight_only | 4.808 | [-1.284, 10.901] | 0.094 | 1.000 |
| TMT0 | prose BPB | flat_rag | -2.959 | [-11.806, 5.887] | 0.406 | 1.000 |
| TMT0 | prose BPB | kg_ppr_naive_add | 1.362 | [-4.396, 7.120] | 0.547 | 1.000 |
| GDN | 1-hop | weight_only | 0.050 | [-0.158, 0.258] | 0.541 | 1.000 |
| GDN | 1-hop | flat_rag | -0.075 | [-0.214, 0.064] | 0.208 | 1.000 |
| GDN | 1-hop | kg_ppr_naive_add | 0.025 | [-0.105, 0.155] | 0.621 | 1.000 |
| GDN | 2-hop | weight_only | 0.000 | [-0.219, 0.219] | 1.000 | 1.000 |
| GDN | 2-hop | flat_rag | 0.050 | [-0.089, 0.189] | 0.374 | 1.000 |
| GDN | 2-hop | kg_ppr_naive_add | 0.050 | [-0.089, 0.189] | 0.374 | 1.000 |
| GDN | revised | weight_only | 0.167 | [0.003, 0.330] | 0.047 | 1.000 |
| GDN | revised | flat_rag | 0.000 | [0.000, 0.000] | 1.000 | 1.000 |
| GDN | revised | kg_ppr_naive_add | 0.000 | [0.000, 0.000] | 1.000 | 1.000 |
| GDN | prose BPB | weight_only | -1.127 | [-2.345, 0.090] | 0.062 | 1.000 |
| GDN | prose BPB | flat_rag | -2.672 | [-4.274, -1.070] | 0.010 | 0.235 |
| GDN | prose BPB | kg_ppr_naive_add | -0.561 | [-1.339, 0.216] | 0.116 | 1.000 |

## What this does and does not show

The 2-hop contrast does not replicate. On the selected dev setting the gated mode's 2-hop rates were `0.25, 0.25, 0.00` on TMT0 and `0.25, 0.25, 0.50` on GDN, against zeros for `weight_only`. On held-out, TMT0 gated 2-hop is `0` on all five seeds, and the GDN paired mean against `weight_only` is `0`. Four items per seed and five seeds do not support a 2-hop claim. Explicit second-hop weight 2 at alpha 0.85 was the dev pick and still left the held-out walk at chance.

Revised facts move together for every graph mode. On GDN, flat retrieval, naive PPR, and the LayerNorm gate all score 1.000, so the uncorrected gain against `weight_only` (mean `0.167`, raw `p = 0.047`, Holm `p = 1`) is the revised edge being visible to retrieval, not the normalizer or the gate. The same contrast on TMT0 has a confidence interval that includes 0.

GDN did not diverge. Naive addition stayed finite on every held-out seed, and its revised accuracy matches the gate exactly. At this embedding scale the unnormalized vector did not reproduce the earlier GDN collapse, so this run cannot credit LayerNorm with preventing a failure that did not occur. The gate itself is unstable: four of five GDN gates and two of five TMT0 gates finished negative, which subtracts the normalized PPR vector.

Prose is the costly side. TMT0 gated BPB sits about 4.8 above `weight_only` (interval includes 0). GDN gated BPB is a bit lower than `weight_only` and lower than flat retrieval (raw `p = 0.010` against flat, Holm `p = 0.235`). Because prose never contains an entity byte, those gaps come from weight updates during fact training, not from an open gate at evaluation.

1-hop is already near the ceiling for `weight_only`, so the gate has little room to improve it. The held-out point estimates there are small and every interval includes 0.

## Digests

SHA-256 of the frozen files and the held-out result file:

| File | SHA-256 |
| --- | --- |
| `src/tmt/model/kg_ppr.py` | `cd2952c11bec62691ddb7083cb5f55fed4b2a20e509a2722469f45023192e615` |
| `src/tmt/model/blocks.py` | `7eacadbc7e2e91cf14a403f1420d11fde774122f903b3652d419ea78ba97eeca` |
| `src/tmt/model/model.py` | `c80eb9f160ce60d075dfdfaf4c0731c2c8c11e7b9f29e214e3f6493c73aabbdd` |
| `src/tmt/model/modern_blocks.py` | `dc0339f3227c959edc5b433005ff1f01a10e70580194dccd227a013cf663fd94` |
| `src/tmt/runtime/kg_ppr_protocol.py` | `2b6c0fbdf8917686de33b5f86595c7755bccfb65af4bf83ad3105a8c6eebaba1` |
| `test/model/test_kg_ppr.py` | `505e438ae5ccb8213e9dfbdb2d9a7416a7adf4dbfc395842d448bb55e8efc40b` |
| held-out `results.json` | `ed87b11c8feaf5adf81331a92cf0fc95950fbc2075fff59b5be8349d6294ca71` |

The CPU suite on this freeze, run after the held-out file was written, reported `117 passed in 5.39s`. This document does not change `src/` or `test/`.
