# Wave 53 report · D#41 × I#48 × D#52

Wave 53 ran the preregistered protocol frozen at `2d1a90934abd985d565d6740f301c1e8cef27070`, a direct child of `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. The benchmark removes the `:` versus `;` delimiter cue and every positional or grid cue from the all-colon recall task: binding positions are uniform, non-overlapping and exchangeable, and the eight latest values hold each value twice. The registered key-blind control scored two reader families, colon-position and full-context-minus-query-key, each fitted on a disjoint set, at 1,054/4,096 = 25.73% overall and 904/3,220 = 28.07% beyond-window on 4,096 episodes, against the 95.31% a key-blind reader reached on the Wave 48 layout.

**Headline.** Without positional cues, no label-free arm learned reliable content-addressed recall. Beyond-window recall was 25.35% for soft S8, 37.01% for soft S16 and 25.53% for balanced S16, against 24.67% for pure GDN and 38.44% for global attention. The label-supervised 16-slot in-place reference reached 71.94% and is the only arm that cleared 60%. No label-free contrast against pure GDN or global attention was significant after Holm correction.

## Run

The held-out run used 1,125 updates, Adam at 0.0035, eight seeds `9951001, 9951012, 9951023, 9951034, 9951045, 9951056, 9951067, 9951078`, two workers at nice 10 on Host R WSL1 (Python 3.14.4, MLX 0.32.5, CPU), and 48 cells in 2,270.61 s (cap 2,400 s; dev projection 2,076.52 s). Every held-out untrained control was strictly below 45% (maximum 31.84%). Journal SHA-256 is `2bce5915aae5de3bd649595f2de95a0c9aa0730501824705126873e48fb92864`, and the canonical payload SHA-256 is `493f49378921c7d811532e31cdc26a5702eafade933374443ba7aabf9617eeea`. The independent audit rebuilt the payload byte for byte and the Student-t and Holm p-values matched to 3.55e-13 (limit 1e-12). Evidence lives in `/var/tmp/tmt-w53-d41-i48-d52-zero-pos-cue-jittered-allcolon` (mode 0700, lock mode 0600). The scored prose is 3,363 transitions with held-out unigram and bigram references of 4.849529 and 4.084265 BPB. The post-audit remediation made the journal audit and the canonical payload builder enforce `0 < wall_seconds ≤ 2,400` (the recorded 2,270.61 s passes), and evidence audits now report every defect as `JournalError`. No held-out figure changed.

## Results

Means over eight seeds (about 800 beyond-window episodes per seed; counts vary slightly by seed).

| Arm | In-Window ≤24 | Mid 25–64 | Far 65–104 | Deep 105–156 | Beyond-window | Latest-of-4 | Stale-of-4 | Latest-of-2 | Prose BPB | Seeds < 40% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 25.19% | 24.31% | 24.07% | 25.80% | 24.67% | 24.29% | 25.95% | 49.73% | 3.481064 | 8/8 |
| `tmt0_global_attn` | 37.13% | 38.25% | 37.82% | 39.33% | 38.44% | 35.62% | 25.17% | 55.44% | 3.627364 | 6/8 |
| `gdn_soft_kv_e2e_s8` | 25.99% | 26.03% | 25.33% | 24.30% | 25.35% | 25.56% | 25.32% | 51.00% | 3.514738 | 8/8 |
| `gdn_soft_kv_e2e_s16` | 37.40% | 36.94% | 35.91% | 38.36% | 37.01% | 37.28% | 20.90% | 59.67% | 3.511919 | 6/8 |
| `gdn_soft_kv_e2e_s16_bal` | 25.88% | 24.75% | 25.32% | 26.96% | 25.53% | 25.37% | 24.29% | 51.37% | 3.498637 | 8/8 |
| `gdn_salience_kv_sup_inplace_s16` | 86.13% | 79.03% | 71.54% | 61.93% | 71.94% | 77.81% | 8.81% | 85.11% | 3.591286 | 0/8 |

Chance is 25% (four-choice) and 50% (latest-of-2). The registered key-blind gate is 30%, applied to those two reader families (1,054/4,096 = 25.73% overall, 904/3,220 = 28.07% beyond-window); it is not a ceiling over every key-blind reader (see Limitations). Mean beyond-window recall exceeded 30% for global attention (38.44%), S16 (37.01%) and the supervised arm (71.94%), but for the first two this comes from a few seeds. Per-seed beyond-window correct counts:

- Pure GDN: 203/822, 200/797, 195/790, 205/788, 205/801, 188/776, 197/798, 183/819. Seeds ranged from 22.34% (`9951078`) to 26.02% (`9951034`).
- Global attention: 209/822, 360/797, 241/790, 193/788, 748/801, 300/776, 202/798, 201/819. Seed `9951045` reached 93.4%.
- S16: 206/822, 196/797, 568/790, 489/788, 204/801, 289/776, 200/798, 202/819. Two seeds exceeded 60% (71.9% and 62.1%), one reached 37.2% and five sat near 25%.
- S8: 212/822, 201/797, 198/790, 207/788, 204/801, 190/776, 204/798, 204/819. Seeds ranged from 24.48% to 26.27% (`9951034`, 207/788). On dev seed 11 it had reached 90.3%.
- Balanced S16: 205, 200, 190, 211, 205, 225, 202, 192 of about 800. The balance regularizer did not rescue S16.
- Supervised in-place S16: 597/822, 675/797, 594/790, 500/788, 350/801, 568/776, 622/798, 694/819. The weakest seed was 43.7%.

Recall declines with lag for the supervised arm (86.1% in-window, 61.9% deep) and is flat across lags for every other arm, which is consistent with lag-independent seed-level success or failure, not graded capacity limits. Parameters are 2,572/15,213 (pure), 2,545/15,186 (global), 2,595/15,236 (three soft arms) and 2,594/15,235 (supervised) backbone/total, with spreads of 1.96% and 0.33%. Peak attention state is 0, 20,580, 768, 1,536, 1,536 and 1,592 bytes. Mean cell wall time was 80.6, 81.9, 85.5, 98.3, 99.6 and 110.3 s, and streamed throughput was 571, 689, 442, 471, 473 and 356 tokens/s.

## Contrasts

The recall family (96 tests) had 16 Holm-significant results and the prose family (12 tests) had 6. All 16 recall results are the supervised in-place arm beating a soft arm, on every band, beyond-window and latest-of-4; for example, beyond-window supervised minus S8 is +46.60 points (Holm p = 0.0023), minus balanced S16 +46.42 (0.0028), and minus S16 +34.94 (raw 0.0048, Holm 0.367, not significant). Every other recall contrast, including S16 − S8 (+11.66 points beyond-window, Holm 1), balanced S16 − S16 (−11.48, Holm 1), S16 − pure GDN (+12.34, raw 0.106), S8 − pure GDN (+0.68, raw 0.061) and global attention − pure GDN (+13.77, raw 0.136), had Holm p = 1. Each paired test asks whether the mean difference between two arms across the eight seeds differs from zero. With only eight bimodal seeds, the large mean differences involving S16 and global attention are not statistically distinguishable from zero. Prose contrasts: global attention is 0.146 BPB worse than pure GDN (Holm 0.0005) and 0.113–0.129 worse than every soft arm (Holm ≤ 0.0008). The soft arms are within 0.034 BPB of pure GDN with Holm p ≥ 0.79. The supervised arm is 0.077 BPB behind S8 (Holm 0.038), 0.079 behind S16 (Holm 0.054) and 0.093 behind balanced S16 (Holm 0.0098).

Two registered contrasts change more than one factor. S16 versus S8 changes both the slot count (16 versus 8) and the routing dimension (16-D with six lexical coordinates versus the 10-D key space; `src/tmt/model/w53_zero_pos_cue_jittered_allcolon.py:198`), and balanced S16 versus S16 changes both the balance regularizer (0.05 versus 0) and the write-gate offset (−0.4 versus −1.2; `src/tmt/model/w53_zero_pos_cue_jittered_allcolon.py:30`). Their paired differences therefore estimate combined configuration effects, not isolated single-factor ablations.

## Decisions

- No label-free arm reached a 60% beyond-window mean, and none reached 75%. Soft S16 and global attention exceeded the registered 30% key-blind gate in the mean, driven by few seeds. Seeds below 40% were 8/8 (pure GDN, S8, balanced S16), 6/8 (global, S16) and 0/8 (supervised).
- Only the supervised in-place arm reached 60%. It beat the held-out unigram by 1.258 BPB and the bigram by 0.493 BPB, so it is the only joint recall/prose pass. Its contrasts against pure GDN and global attention are outside the registered family, so the preregistered claim of content-addressed recall without positional cues is **not supported** for any label-free arm. The supervised result shows that exchangeable all-colon recall with 12 bindings is learnable at this scale when the address and salience teachers are given.
- Headroom: S16 over S8 was +11.66 points beyond-window with 3 wins, 4 losses and one tie, which is not significant. Balance effect: −11.48 points, also not significant. Neither combined configuration change has a detectable effect, and neither isolates its named factor: S16 versus S8 confounds slot count with routing dimension, and balanced S16 versus S16 confounds the balance regularizer with the write-gate offset.
- The dev calibration predicted this seed instability: S8 ranged from 25.7% to 90.3% across dev seeds, and S16 from 26.6% to 48.1%. Held-out S8 did not reproduce its dev success on any of the eight seeds, so the best dev arm was a high-variance outcome.
- Comparisons with Wave 48 and Wave 50 are descriptive: the generator, lag bands, slot counts and seeds differ.

## Limitations

The 30% line is the registered gate on two reader families (position-only and full-context, each fitted on a disjoint set), which scored 1,054/4,096 = 25.73% overall and 904/3,220 = 28.07% beyond-window. It is not a universal ceiling over every key-blind reader. Scoring only beyond-window episodes (lag > 24) conditions on the answer position and raises key-blind accuracy mechanically even though binding positions are exchangeable. A key-blind latest-binding majority reader, which retains each key's latest binding, drops those within lag 24 and predicts the modal remaining value (ties to the lowest value), scored 1,033/3,220 = 32.08% on the registered control set and 1,013/3,248 = 31.19% on a second independent synthetic set (the audit's own independent set gave 31.26%). A deterministic unit test pins both counts. Means above 30% should therefore be compared with this roughly 32% reader as well as the 30% gate: S16 (37.01%) and global attention (38.44%) clear it only through a few seeds, and the supervised arm (71.94%) clears it by a wide margin. The run is one 1,125-update budget with one learning rate, so unstable arms may need longer or different training. The causes of collapse in the label-free arms are not diagnosed here.
