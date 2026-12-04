# Wave 55 report · D#41 × I#48 × D#52

Wave 55 ran the preregistered protocol frozen at `9e3b057effe24b4f18e996a185af32597da04a4b`, a direct child of `a727d0f7bd3fee62075cf13c8da885d647fe8e66`. It reuses the Wave 53 exchangeable all-colon benchmark, which has no delimiter cue and no positional or grid cue. It tests whether a 100% label-free change reliably breaks the symmetry-breaking barrier: a longer scheduled horizon alone, an exchangeable lag curriculum, a normalized key-query read, or the curriculum with the normalized read. The registered key-blind readers measured at most 25.17% overall, 27.81% beyond-window and 27.81% for the cutoff-aware reader (4,096 episodes; ceilings 30%, 30% and 35%). An eligible-binding majority-value reader reaches 31.28%, still below the 35% ceiling.

**Headline.** No label-free arm passed Q1 or Q2. The curriculum raised mean beyond-window recall (45.51% for the curriculum, 48.27% for normkey + curriculum, against 33.38% for the horizon arm and 25.38% for pure GDN) and let more seeds break through, but the gains are not statistically distinguishable from zero: none of the 96 recall tests is Holm-significant. Seed-level behaviour stays bimodal. A seed either stays near the 25% floor or reaches 87–100% beyond-window recall, and 5 to 7 of 8 seeds still collapse below 40% for every label-free soft arm. The normalized key-query read alone did not help (34.32%, 7 of 8 collapses). The supervised in-place reference reached 62.75% with 1 of 8 collapses, below its 71.94% in Wave 53.

## Run

The held-out run used 1,100 updates (not the 1,500–1,800 target, which did not fit the wall-time gate on this host), Adam at a 0.0035 peak with 5% warmup and cosine decay to 10%, eight seeds `9993001, 9993012, 9993023, 9993034, 9993045, 9993056, 9993067, 9993078`, two workers at nice 10 on Host R WSL1 (Python 3.14.4, MLX 0.32.5, CPU), and 48 cells in 2,007.13 s (hard cap 2,400 s; dev projection 2,026.96 s, gate 2,150 s). Every held-out untrained control was strictly below 45% (maximum 31.13%). The journal SHA-256 is `58ca318613a1fc457e87db42e610cea11de6628560dbc630e004a2c41cfda709` and the canonical payload SHA-256 is `bc2e41367248ae72220da4568ea973c8d6701f12575b340b32f6273431df3e1f`. The independent audit rebuilt the payload byte for byte, and its Student-t and Holm p-values matched to 9.07e-14 (limit 1e-12). Evidence lives in `/var/tmp/tmt-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum` (root mode 0700, files mode 0600). The scored prose is 3,363 transitions (11 records, 1 overlapping record excluded) with held-out unigram and bigram references of 4.849529 and 4.084265 BPB.

## Results

Means over eight seeds (about 800 beyond-window episodes per seed).

| Arm | In-Window ≤24 | Mid 25–64 | Far 65–104 | Deep 105–156 | Beyond-window | Latest-of-4 | Stale-of-4 | Latest-of-2 | Prose BPB | Seeds < 40% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 23.48% | 24.95% | 25.03% | 26.45% | 25.38% | 25.12% | 24.88% | 49.90% | 3.498253 | 8/8 |
| `gdn_soft_kv_s16_horizon` | 31.61% | 33.25% | 33.83% | 33.15% | 33.38% | 33.01% | 22.09% | 55.96% | 3.507669 | 7/8 |
| `gdn_soft_kv_s16_curriculum` | 44.83% | 47.00% | 46.78% | 42.20% | 45.51% | 45.92% | 18.24% | 65.58% | 3.507174 | 6/8 |
| `gdn_soft_kv_s16_normkey` | 33.82% | 33.91% | 34.03% | 35.26% | 34.32% | 34.08% | 21.51% | 56.98% | 3.521509 | 7/8 |
| `gdn_soft_kv_s16_normkey_curriculum` | 46.73% | 48.71% | 47.83% | 48.06% | 48.27% | 47.80% | 17.63% | 66.48% | 3.506439 | 5/8 |
| `gdn_salience_kv_sup_inplace_s16` | 74.07% | 70.13% | 63.13% | 52.49% | 62.75% | 67.65% | 11.82% | 78.61% | 3.631710 | 1/8 |

Per-seed beyond-window correct counts (seeds in the order above):

- Pure GDN: 195/797, 189/814, 220/802, 198/798, 204/786, 207/817, 204/816, 220/820.
- Horizon: 207, 714, 206, 200, 204, 207, 211, 209. Only seed `9993012` broke through (87.7%).
- Curriculum: 318, 300, 281, 723, 194, 708, 204, 208. Two seeds broke through (`9993034` at 90.6% and `9993056` at 86.7%). The others were at or near the floor.
- Normkey: 193, 195, 802/802, 197, 195, 210, 212, 207. One seed reached exactly 100%, and the rest stayed at the floor.
- Normkey + curriculum: 294, 209, 234, 346, 207, 817/817, 202, 820/820. Two seeds reached 100%, three more sat between 29% and 43% (above the pure-GDN floor), and three stayed near 25%.
- Supervised in-place: 263, 468, 619, 633, 407, 657, 617, 387. The weakest seed was 33.0% and the strongest 80.4%.

Recall is flat across lag bands for the label-free arms, which fits seed-level all-or-nothing success. The supervised arm declines with lag (74.07% In-Window, 52.49% Deep). Parameters (backbone/total) are 2,572/15,213 (pure), 2,595/15,236 (horizon, curriculum), 2,596/15,237 (normkey arms) and 2,594/15,235 (supervised), with spreads of 0.93% and 0.16%. Peak attention state is 0, 1,536 (four soft arms) and 1,592 bytes. Mean cell wall times were 69.4, 86.4, 72.1, 90.9, 76.2 and 96.1 s in the table order, and streamed throughput was 619, 499, 501, 466, 462 and 410 tokens/s.

## Contrasts

The recall family (96 tests) had no Holm-significant result. The prose family (12 tests) had three, all against the supervised arm, which is 0.110 to 0.125 BPB worse than each of the three treatments (Holm 0.003 to 0.042).

Beyond-window contrasts (mean difference in points, raw p, Holm p, wins/losses/ties):

| Contrast | Diff | Raw p | Holm p | W/L/T |
| --- | ---: | ---: | ---: | --- |
| Horizon − Pure GDN | +8.00 | 0.355 | 1 | 4/2/2 |
| Curriculum − Horizon | +12.13 | 0.389 | 1 | 4/4/0 |
| Normkey − Horizon | +0.94 | 0.945 | 1 | 3/5/0 |
| Normkey + curriculum − Horizon | +14.89 | 0.372 | 1 | 6/2/0 |
| Normkey + curriculum − Curriculum | +2.76 | 0.825 | 1 | 3/5/0 |
| Normkey + curriculum − Normkey | +13.95 | 0.423 | 1 | 6/2/0 |
| Curriculum − Pure GDN | +20.13 | 0.078 | 1 | 5/2/1 |
| Normkey − Pure GDN | +8.94 | 0.358 | 1 | 4/4/0 |
| Normkey + curriculum − Pure GDN | +22.89 | 0.084 | 1 | 7/1/0 |
| Curriculum − Supervised | −17.24 | 0.075 | 1 | 3/5/0 |
| Normkey − Supervised | −28.43 | 0.019 | 1 | 1/7/0 |
| Normkey + curriculum − Supervised | −14.48 | 0.300 | 1 | 3/5/0 |

Prose BPB differences against pure GDN are +0.009 (curriculum), +0.023 (normkey) and +0.008 (normkey + curriculum), none significant. The label-free arms' prose is within 0.023 BPB of each other and of pure GDN.

## Decisions

- **Q1 fails for all three treatments.** Mean beyond-window recall reached 60% for none (45.51%, 34.32%, 48.27%), no arm beat both pure GDN and the horizon arm with Holm p < 0.05, and collapsed seeds were 6, 7 and 5 of 8 (limit 3). Every treatment also fails the collapse-reduction gate (limit 60% of the horizon's 7, i.e. at most 4). The prose gate fails too: the unadjusted 95% upper bounds of the treatment minus pure GDN BPB difference are +0.068, +0.064 and +0.066, all at or above the +0.05 margin.
- **Q2 fails for all three**, because Q2 requires Q1. The normkey − supervised lower bound (−50.6 points) is also far below the −10-point margin; the curriculum (−36.7) and normkey + curriculum (−45.0) bounds are too.
- No label-free arm reached 75%, and all four soft arms exceeded the 30% key-blind ceiling in the mean, driven by breakthrough seeds. Only the supervised reference reached 60% (62.75%). It beat the held-out unigram by 1.218 BPB and the bigram by 0.453 BPB, so it is the only joint recall/prose pass.
- **Contrasts are bundled recipes.** Each contrast compares preregistered bundled recipes, not isolated factors. Normkey changes the cosine read and the dev-selected write-gate offset (+0.4 against −1.2) together. Horizon uses 1,100 updates against Wave 53's 1,125 on a new cohort and schedule. The curriculum changes recall exposure from 1,399,200 to 876,048 input bytes at a fixed update count. The individual factor effects therefore remain unresolved.
- **What the curriculum did.** It moved the mean up by 12 to 15 points over the horizon arm and raised the share of breakthrough seeds (2 of 8 for the curriculum, 2 of 8 at 100% plus three partial for normkey + curriculum, against 1 of 8 for the horizon arm). With eight bimodal seeds the effect cannot be separated from seed luck at α = 0.05.
- **What the normalized read did.** On its own it did not help (+0.94 points over horizon). With the curriculum it was +2.76 points over the curriculum alone and +13.95 over normkey alone, both not significant.
- **Dev did not predict held-out.** The normkey arm reached 79.3% on the dev seeds (two of three seeds above 98%), but 34.3% held out. The write gate (+0.4) was chosen on those same dev seeds, so the dev number is optimistic and the held-out number is the unbiased estimate.
- The Wave 53 numbers are descriptive comparisons: the update budget (1,100 against 1,125), the learning-rate schedule and the seed cohort differ. Horizon (33.38%) is close to the Wave 53 S16 result (37.01%), so the warmup/cosine schedule and the longer horizon alone did not explain the Wave 53 barrier.

## Limitations

The budget of 1,100 updates is below the 1,500–1,800 target, which did not fit the 2,150 s projection gate. The beyond-window pool excludes the last 24 bytes, which raises the registered key-blind readers' measured beyond-window and cutoff-aware accuracy above 25% mechanically (27.81%; the eligible-binding majority-value reader reaches 31.28%, still below 35%). Eight seeds cannot separate seed-level bimodality from a real improvement, and the Holm correction over 96 tests is demanding, so a modest curriculum benefit may exist that this design cannot detect. One normkey write gate and one curriculum schedule (hold 30%, ramp to 80%) were tried, so other schedules may behave differently. The causes of collapse were not diagnosed here. Wall times on Host R WSL1 depend on other jobs sharing the host; the held-out run was started when no other registered jobs were running.

## Verification

The default `audit_journal(evidence=True)` and `--mode audit` now authenticate the raw journal and the canonical payload against the SHA-256 digests above before anything is rebuilt, and the exact-payload audit reuses that single authenticated read. The wall-time cap is also enforced in the publication path. In a fresh full-history WSL1 clone, `test/runtime/test_w55_zero_pos_cue_grokking_curriculum.py` reports `360 passed` under both `umask 0077` and `umask 0022`. `--mode audit` on the unchanged locked artifacts prints:

```
Byte-for-byte reconstruction SHA-256 bc2e41367248ae72220da4568ea973c8d6701f12575b340b32f6273431df3e1f
Maximum absolute independent Student-t and Holm p-value error 9.07e-14
```

The held-out run was not repeated.
