# Wave 54 · BPE ResHead and Hadamard Soft-KV under exchangeable all-colon recall

Under the zero-positional-cue control, 0/6 arms met the 60% joint criterion. For ResHead S16, 6/8 seeds collapsed to roughly 24%–27% beyond-window recall, near chance. Its 40.87% beyond-window mean was carried by 2/8 seeds, `9992067` at 100.00% (826/826) and `9992023` at 72.14%. ResHead S16 averaged 3.4049 BPB and used 45.17% fewer trainable parameters than untied S16.

Every beyond-window paired recall contrast had Holm p = 1 except Soft S16 minus Pure GDN, which had a negative effect and Holm p = 0.458. ResHead's prose gains over Soft S16 and Hard S8 both fell short after Holm correction (raw p ≈ 0.008, Holm p = 0.069 for both). The registered ResHead mean recall preservation check passed, but that pass is vacuous in this regime because every arm collapsed to near chance on 6/8 to 8/8 seeds. The S16-versus-S8 contrasts vary both slot count and key width (8 × 10 to 16 × 16) and add 420 backbone parameters. Untied Soft S8 and S16 averaged 28.51% and 24.44% beyond-window recall.

## What the positional control establishes

The generator removed fixed lags, stride grids and role-dependent delimiters. The colon-position-only and fitted full-context key-blind readers scored 24.45% and 27.76% beyond-window on the 3,231 beyond-window cases among 4,096 control episodes. A separately measured full-context predictor chose the modal eligible value using the known 24-byte cutoff. It achieved 30.89% beyond-window (998/3,231) and 24.39% overall. Its conditional Bayes estimate was 31.68%. A uniform hidden query gives 25% unconditional chance. The analytical pigeonhole floor of 31.32% (31.28% on sampled contexts) is a lower bound on the expected accuracy of the best cutoff-aware reader. The observed 30.89% lies within sampling noise (SE ≈ 0.8 percentage points). The fitted reader meets its 30% ceiling, and the cutoff-aware reader meets its 35% ceiling.

## Held-out recall and prose

Lag bands are In-Window ≤24, Mid 25–64, Far 65–104 and Deep 105–156. The Beyond column pools per-band counts within each seed before averaging seeds. Latest-4, Stale-4 and Latest-2 use the revised subset. Higher is better for recall and lower is better for Stale-4 and BPB.

| Arm | In-Window | Mid | Far | Deep | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB | Collapses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 24.74% | 24.99% | 25.38% | 25.47% | 25.22% | 25.22% | 24.66% | 50.61% | 3.5574 | 8/8 |
| Hard S8 | 25.65% | 23.68% | 25.45% | 23.81% | 24.23% | 24.93% | 25.44% | 50.37% | 3.5161 | 8/8 |
| Soft S8 | 27.12% | 27.90% | 29.26% | 28.44% | 28.51% | 27.78% | 24.41% | 52.76% | 3.5559 | 7/8 |
| Soft S16 | 23.69% | 23.57% | 24.46% | 25.65% | 24.44% | 24.68% | 25.29% | 49.80% | 3.5070 | 8/8 |
| Full tied S16 | 31.59% | 33.30% | 33.69% | 33.84% | 33.58% | 33.47% | 22.56% | 55.37% | 3.4519 | 7/8 |
| ResHead S16 | 40.24% | 39.44% | 41.59% | 42.09% | 40.87% | 40.58% | 20.34% | 60.25% | 3.4049 | 6/8 |

The two held-out documents contributed 11 scoring paragraphs after 1 exclusion. A training-only BPE fit produced 1,025 vocabulary entries and 768 merges. All arms scored 1,463 targets over 3,374 UTF-8 bytes. The 1,474 total sequence tokens include 11 unscored boundary inputs, one per paragraph. The training-only add-0.5 unigram and contextual bigram references were 4.8640 and 4.0892 BPB.

| Arm | Beyond SD | Beyond range | BPB SD | BPB range | Gain vs unigram | Joint criterion |
| --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 0.51% | 24.28%–26.00% | 0.0322 | 3.5165–3.6183 | +1.3066 | Fail |
| Hard S8 | 1.03% | 22.15%–25.25% | 0.0588 | 3.3902–3.5766 | +1.3479 | Fail |
| Soft S8 | 6.73% | 23.76%–40.92% | 0.0359 | 3.4981–3.6130 | +1.3081 | Fail |
| Soft S16 | 0.82% | 23.23%–25.62% | 0.0563 | 3.4271–3.5951 | +1.3571 | Fail |
| Full tied S16 | 21.96% | 24.75%–87.89% | 0.0497 | 3.3987–3.5462 | +1.4122 | Fail |
| ResHead S16 | 28.89% | 24.24%–100.00% | 0.0385 | 3.3577–3.4547 | +1.4591 | Fail |

| Seed | Beyond trials | Pure GDN | Hard S8 | Soft S8 | Soft S16 | Full tied S16 | ResHead S16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9992001 | 800 | 26.00% | 25.25% | 25.37% | 25.62% | 26.38% | 27.12% |
| 9992012 | 795 | 24.28% | 23.27% | 24.03% | 23.77% | 25.53% | 25.16% |
| 9992023 | 804 | 25.37% | 24.38% | 23.76% | 24.75% | 26.00% | 72.14% |
| 9992034 | 792 | 24.87% | 24.24% | 25.00% | 23.23% | 25.38% | 24.24% |
| 9992045 | 805 | 25.59% | 24.84% | 27.08% | 25.09% | 26.83% | 25.59% |
| 9992056 | 808 | 25.37% | 24.88% | 24.50% | 23.64% | 24.75% | 26.73% |
| 9992067 | 826 | 25.18% | 22.15% | 40.92% | 24.58% | 87.89% | 100.00% |
| 9992078 | 785 | 25.10% | 24.84% | 37.45% | 24.84% | 25.86% | 25.99% |

<details>
<summary>Held-out per-seed prose and band counts</summary>

| Arm | Seed | In-Window | Mid | Far | Deep | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 9992001 | 59/224 | 84/321 | 61/235 | 63/244 | 208/800 | 137/512 | 125/512 | 258/512 | 3.618348 |
| Hard S8 | 9992001 | 54/224 | 78/321 | 65/235 | 59/244 | 202/800 | 128/512 | 125/512 | 258/512 | 3.521896 |
| Soft S8 | 9992001 | 48/224 | 83/321 | 56/235 | 64/244 | 203/800 | 126/512 | 131/512 | 253/512 | 3.583858 |
| Soft S16 | 9992001 | 48/224 | 81/321 | 58/235 | 66/244 | 205/800 | 127/512 | 127/512 | 256/512 | 3.427087 |
| Full tied S16 | 9992001 | 50/224 | 88/321 | 57/235 | 66/244 | 211/800 | 133/512 | 126/512 | 255/512 | 3.476974 |
| ResHead S16 | 9992001 | 54/224 | 79/321 | 66/235 | 72/244 | 217/800 | 136/512 | 124/512 | 256/512 | 3.377197 |
| Pure GDN | 9992012 | 59/229 | 72/336 | 61/223 | 60/236 | 193/795 | 127/512 | 128/512 | 252/512 | 3.541514 |
| Hard S8 | 9992012 | 72/229 | 68/336 | 60/223 | 57/236 | 185/795 | 132/512 | 120/512 | 266/512 | 3.390179 |
| Soft S8 | 9992012 | 59/229 | 72/336 | 53/223 | 66/236 | 191/795 | 128/512 | 121/512 | 268/512 | 3.545710 |
| Soft S16 | 9992012 | 59/229 | 66/336 | 57/223 | 66/236 | 189/795 | 129/512 | 133/512 | 257/512 | 3.480250 |
| Full tied S16 | 9992012 | 57/229 | 75/336 | 64/223 | 64/236 | 203/795 | 132/512 | 126/512 | 253/512 | 3.468534 |
| ResHead S16 | 9992012 | 56/229 | 67/336 | 64/223 | 69/236 | 200/795 | 128/512 | 125/512 | 255/512 | 3.424594 |
| Pure GDN | 9992023 | 59/220 | 87/306 | 69/262 | 48/236 | 204/804 | 133/512 | 125/512 | 258/512 | 3.563271 |
| Hard S8 | 9992023 | 57/220 | 86/306 | 60/262 | 50/236 | 196/804 | 121/512 | 136/512 | 240/512 | 3.565954 |
| Soft S8 | 9992023 | 55/220 | 72/306 | 73/262 | 46/236 | 191/804 | 128/512 | 137/512 | 261/512 | 3.613005 |
| Soft S16 | 9992023 | 55/220 | 72/306 | 72/262 | 55/236 | 199/804 | 132/512 | 133/512 | 245/512 | 3.499746 |
| Full tied S16 | 9992023 | 47/220 | 73/306 | 68/262 | 68/236 | 209/804 | 131/512 | 134/512 | 247/512 | 3.425603 |
| ResHead S16 | 9992023 | 167/220 | 215/306 | 191/262 | 174/236 | 580/804 | 376/512 | 41/512 | 417/512 | 3.357702 |
| Pure GDN | 9992034 | 59/232 | 73/300 | 64/260 | 60/232 | 197/792 | 127/512 | 144/512 | 253/512 | 3.554991 |
| Hard S8 | 9992034 | 54/232 | 75/300 | 62/260 | 55/232 | 192/792 | 125/512 | 142/512 | 253/512 | 3.519823 |
| Soft S8 | 9992034 | 61/232 | 76/300 | 64/260 | 58/232 | 198/792 | 120/512 | 142/512 | 261/512 | 3.577679 |
| Soft S16 | 9992034 | 60/232 | 68/300 | 63/260 | 53/232 | 184/792 | 122/512 | 141/512 | 250/512 | 3.478630 |
| Full tied S16 | 9992034 | 59/232 | 80/300 | 61/260 | 60/232 | 201/792 | 127/512 | 130/512 | 254/512 | 3.401599 |
| ResHead S16 | 9992034 | 56/232 | 69/300 | 65/260 | 58/232 | 192/792 | 122/512 | 144/512 | 251/512 | 3.432734 |
| Pure GDN | 9992045 | 44/219 | 78/326 | 64/250 | 64/229 | 206/805 | 128/512 | 120/512 | 261/512 | 3.563693 |
| Hard S8 | 9992045 | 52/219 | 72/326 | 70/250 | 58/229 | 200/805 | 128/512 | 135/512 | 260/512 | 3.482321 |
| Soft S8 | 9992045 | 41/219 | 79/326 | 71/250 | 68/229 | 218/805 | 128/512 | 127/512 | 253/512 | 3.561347 |
| Soft S16 | 9992045 | 44/219 | 70/326 | 68/250 | 64/229 | 202/805 | 123/512 | 125/512 | 257/512 | 3.503821 |
| Full tied S16 | 9992045 | 50/219 | 84/326 | 66/250 | 66/229 | 216/805 | 140/512 | 130/512 | 263/512 | 3.475461 |
| ResHead S16 | 9992045 | 48/219 | 72/326 | 66/250 | 68/229 | 206/805 | 120/512 | 139/512 | 255/512 | 3.454729 |
| Pure GDN | 9992056 | 54/216 | 86/336 | 63/256 | 56/216 | 205/808 | 125/512 | 117/512 | 259/512 | 3.577386 |
| Hard S8 | 9992056 | 54/216 | 76/336 | 71/256 | 54/216 | 201/808 | 131/512 | 127/512 | 262/512 | 3.576558 |
| Soft S8 | 9992056 | 55/216 | 88/336 | 61/256 | 49/216 | 198/808 | 117/512 | 134/512 | 255/512 | 3.498082 |
| Soft S16 | 9992056 | 51/216 | 85/336 | 54/256 | 52/216 | 191/808 | 124/512 | 127/512 | 257/512 | 3.584890 |
| Full tied S16 | 9992056 | 52/216 | 85/336 | 62/256 | 53/216 | 200/808 | 128/512 | 114/512 | 266/512 | 3.546218 |
| ResHead S16 | 9992056 | 64/216 | 100/336 | 66/256 | 50/216 | 216/808 | 140/512 | 139/512 | 262/512 | 3.368286 |
| Pure GDN | 9992067 | 48/198 | 85/334 | 58/256 | 65/236 | 208/826 | 127/512 | 129/512 | 262/512 | 3.516486 |
| Hard S8 | 9992067 | 51/198 | 73/334 | 51/256 | 59/236 | 183/826 | 125/512 | 132/512 | 258/512 | 3.525793 |
| Soft S8 | 9992067 | 75/198 | 128/334 | 107/256 | 103/236 | 338/826 | 199/512 | 104/512 | 315/512 | 3.538282 |
| Soft S16 | 9992067 | 49/198 | 84/334 | 55/256 | 64/236 | 203/826 | 129/512 | 120/512 | 264/512 | 3.486125 |
| Full tied S16 | 9992067 | 175/198 | 297/334 | 228/256 | 201/236 | 726/826 | 451/512 | 37/512 | 471/512 | 3.398679 |
| ResHead S16 | 9992067 | 198/198 | 334/334 | 256/256 | 236/236 | 826/826 | 512/512 | 0/512 | 512/512 | 3.445688 |
| Pure GDN | 9992078 | 58/239 | 81/329 | 66/255 | 50/201 | 197/785 | 129/512 | 122/512 | 270/512 | 3.523797 |
| Hard S8 | 9992078 | 62/239 | 83/329 | 68/255 | 44/201 | 195/785 | 131/512 | 125/512 | 266/512 | 3.546257 |
| Soft S8 | 9992078 | 87/239 | 126/329 | 102/255 | 66/201 | 294/785 | 192/512 | 104/512 | 295/512 | 3.529310 |
| Soft S16 | 9992078 | 55/239 | 84/329 | 61/255 | 50/201 | 195/785 | 125/512 | 130/512 | 254/512 | 3.595056 |
| Full tied S16 | 9992078 | 56/239 | 86/329 | 70/255 | 47/201 | 203/785 | 129/512 | 127/512 | 259/512 | 3.421777 |
| ResHead S16 | 9992078 | 52/239 | 85/329 | 66/255 | 53/201 | 204/785 | 128/512 | 121/512 | 260/512 | 3.378264 |

</details>

## Registered comparisons

**Capacity and key width. Fail.** Untied S16 versus Soft S8 changed beyond-window recall by -4.07 points (Holm p = 1). Versus Hard S8 the change was +0.21 points (Holm p = 1). These S16-versus-S8 contrasts vary slot count and key width together (8 × 10 to 16 × 16), adding 420 backbone parameters, so they cannot isolate either factor.

**ResHead mean recall preservation. Pass under the registered rule.** The mean differences versus untied S16 and full tying were +16.43 and +7.29 points, with Holm p = 1 and 1. This pass is vacuous as evidence of recall preservation because every arm collapsed to near chance on 6/8 to 8/8 seeds. **Prose non-inferiority. Pass.** The ResHead-minus-full-tied difference was -0.0470 BPB. The paired 90% upper endpoint was +0.0011 BPB against the +0.05 margin.

The paired tests use eight seeds and seven degrees of freedom. The table gives raw and Holm p-values for each contrast, with 72 recall comparisons in one family and nine prose comparisons in a second family. Effects and cross-wave comparisons are subject to the variation visible in the per-seed table.

| Left minus right | In-Window | Mid | Far | Deep | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | 0.0563210532 / 1 | 0.903987961 / 1 | 0.42737746 / 1 | 0.0217031794 / 1 | 0.611248463 / 1 | 0.575314707 / 1 | 0.798411728 / 1 | 0.229320076 / 1 | 0.689459637 / 1 |
| Soft S16 − Soft S8 | 0.157661165 / 1 | 0.0580852106 / 1 | 0.151617415 / 1 | 0.265420466 / 1 | 0.123106031 / 1 | 0.211639712 / 1 | 0.322271237 / 1 | 0.0767867364 / 1 | 0.146065584 / 0.593404855 |
| Soft S8 − Hard S8 | 0.553801744 / 1 | 0.131327324 / 1 | 0.284787947 / 1 | 0.103096056 / 1 | 0.140208585 / 1 | 0.2545364 / 1 | 0.285698498 / 1 | 0.166314467 / 1 | 0.14894026 / 0.593404855 |
| Soft S16 − Pure GDN | 0.139868202 / 1 | 0.0548773236 / 1 | 0.164674174 / 1 | 0.809720592 / 1 | 0.00635956797 / 0.457888893 | 0.0970619203 / 1 | 0.19459451 / 1 | 0.143355675 / 1 | 0.0989008092 / 0.593404855 |
| Soft S8 − Pure GDN | 0.35244501 / 1 | 0.257387373 / 1 | 0.223010383 / 1 | 0.219954206 / 1 | 0.21041136 / 1 | 0.309457531 / 1 | 0.816520352 / 1 | 0.170214273 / 1 | 0.916213057 / 1 |
| ResHead S16 − Soft S16 | 0.157319939 / 1 | 0.16258665 / 1 | 0.139695731 / 1 | 0.147604919 / 1 | 0.150190838 / 1 | 0.164190369 / 1 | 0.202259465 / 1 | 0.169293215 / 1 | 0.00761722689 / 0.068555042 |
| ResHead S16 − Full tied S16 | 0.240910296 / 1 | 0.342430683 / 1 | 0.210893318 / 1 | 0.180242977 / 1 | 0.24587849 / 1 | 0.278769301 / 1 | 0.421158768 / 1 | 0.281219464 / 1 | 0.106536464 / 0.593404855 |
| Full tied S16 − Soft S16 | 0.355533226 / 1 | 0.248993107 / 1 | 0.306407951 / 1 | 0.290309861 / 1 | 0.276495607 / 1 | 0.29335565 / 1 | 0.207664743 / 1 | 0.30131291 / 1 | 0.0481312167 / 0.336918517 |
| ResHead S16 − Hard S8 | 0.214523973 / 1 | 0.170251847 / 1 | 0.18759157 / 1 | 0.115807115 / 1 | 0.156014924 / 1 | 0.181879525 / 1 | 0.221221896 / 1 | 0.210503508 / 1 | 0.00854565274 / 0.068555042 |

<details>
<summary>All paired effects and confidence intervals</summary>

### In-Window (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -1.9574 | 2.4242 | -3.9841, +0.069285 | -6.8549, +2.9402 | 0.0563210532 | 1 | 1/7/0 |
| Soft S16 − Soft S8 | -3.4292 | 6.1309 | -8.5548, +1.6964 | -15.231, +8.3725 | 0.157661165 | 1 | 1/4/3 |
| Soft S8 − Hard S8 | +1.4718 | 6.6953 | -4.1256, +7.0692 | -7.4113, +10.355 | 0.553801744 | 1 | 4/4/0 |
| Soft S16 − Pure GDN | -1.0546 | 1.7916 | -2.5524, +0.44319 | -4.589, +2.4798 | 0.139868202 | 1 | 2/4/2 |
| Soft S8 − Pure GDN | +2.3746 | 6.7435 | -3.2632, +8.0123 | -7.4121, +12.161 | 0.35244501 | 1 | 4/3/1 |
| ResHead S16 − Soft S16 | +16.549 | 29.56 | -8.1634, +41.262 | -40.539, +73.638 | 0.157319939 | 1 | 5/3/0 |
| ResHead S16 − Full tied S16 | +8.6483 | 19.091 | -7.3125, +24.609 | -24.525, +41.821 | 0.240910296 | 1 | 4/4/0 |
| Full tied S16 − Soft S16 | +7.9012 | 22.593 | -10.987, +26.789 | -24.284, +40.086 | 0.355533226 | 1 | 5/3/0 |
| ResHead S16 − Hard S8 | +14.592 | 30.238 | -10.687, +39.872 | -39.456, +68.64 | 0.214523973 | 1 | 4/3/1 |

### Mid (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.11334 | 2.5632 | -2.2563, +2.0296 | -2.2563, +2.0296 | 0.903987961 | 1 | 4/4/0 |
| Soft S16 − Soft S8 | -4.3336 | 5.4167 | -8.862, +0.19487 | -15.25, +6.5825 | 0.0580852106 | 1 | 0/7/1 |
| Soft S8 − Hard S8 | +4.2202 | 6.9873 | -1.6213, +10.062 | -9.6416, +18.082 | 0.131327324 | 1 | 7/1/0 |
| Soft S16 − Pure GDN | -1.4285 | 1.7556 | -2.8963, +0.039241 | -4.984, +2.127 | 0.0548773236 | 1 | 1/7/0 |
| Soft S8 − Pure GDN | +2.9051 | 6.6643 | -2.6664, +8.4765 | -8.3699, +14.18 | 0.257387373 | 1 | 5/2/1 |
| ResHead S16 − Soft S16 | +15.871 | 28.766 | -8.1771, +39.92 | -39.316, +71.059 | 0.16258665 | 1 | 7/1/0 |
| ResHead S16 − Full tied S16 | +6.1389 | 17.051 | -8.1163, +20.394 | -19.026, +31.304 | 0.342430683 | 1 | 3/5/0 |
| Full tied S16 − Soft S16 | +9.7326 | 21.896 | -8.5727, +28.038 | -27.829, +47.294 | 0.248993107 | 1 | 7/0/1 |
| ResHead S16 − Hard S8 | +15.758 | 29.161 | -8.6213, +40.138 | -38.989, +70.506 | 0.170251847 | 1 | 5/2/1 |

### Far (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.99781 | 3.35 | -3.7985, +1.8029 | -5.564, +3.5684 | 0.42737746 | 1 | 3/5/0 |
| Soft S16 − Soft S8 | -4.8059 | 8.4473 | -11.868, +2.2563 | -21.224, +11.612 | 0.151617415 | 1 | 2/6/0 |
| Soft S8 − Hard S8 | +3.808 | 9.3 | -3.967, +11.583 | -11.299, +18.915 | 0.284787947 | 1 | 5/3/0 |
| Soft S16 − Pure GDN | -0.91977 | 1.6766 | -2.3214, +0.48186 | -4.1141, +2.2746 | 0.164674174 | 1 | 2/6/0 |
| Soft S8 − Pure GDN | +3.8861 | 8.2205 | -2.9864, +10.759 | -10.569, +18.341 | 0.223010383 | 1 | 4/3/1 |
| ResHead S16 − Soft S16 | +17.137 | 29.098 | -7.1893, +41.463 | -40.429, +74.703 | 0.139695731 | 1 | 7/1/0 |
| ResHead S16 − Full tied S16 | +7.9058 | 16.237 | -5.6689, +21.48 | -21.411, +37.223 | 0.210893318 | 1 | 5/1/2 |
| Full tied S16 − Soft S16 | +9.2313 | 23.667 | -10.555, +29.017 | -27.212, +45.674 | 0.306407951 | 1 | 4/4/0 |
| ResHead S16 − Hard S8 | +16.139 | 31.26 | -9.995, +42.273 | -41.848, +74.127 | 0.18759157 | 1 | 5/3/0 |

### Deep (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | +1.8421 | 1.772 | +0.36068, +3.3235 | -1.7552, +5.4394 | 0.0217031794 | 1 | 6/2/0 |
| Soft S16 − Soft S8 | -2.7957 | 6.5331 | -8.2575, +2.6661 | -13.767, +8.176 | 0.265420466 | 1 | 3/4/1 |
| Soft S8 − Hard S8 | +4.6378 | 7.0004 | -1.2147, +10.49 | -9.3623, +18.638 | 0.103096056 | 1 | 6/2/0 |
| Soft S16 − Pure GDN | +0.18065 | 2.0433 | -1.5276, +1.8889 | -2.0787, +2.44 | 0.809720592 | 1 | 3/3/2 |
| Soft S8 − Pure GDN | +2.9763 | 6.2497 | -2.2485, +8.2012 | -8.1356, +14.088 | 0.219954206 | 1 | 5/3/0 |
| ResHead S16 − Soft S16 | +16.438 | 28.563 | -7.4415, +40.317 | -39.419, +72.295 | 0.147604919 | 1 | 7/1/0 |
| ResHead S16 − Full tied S16 | +8.2414 | 15.661 | -4.8515, +21.334 | -21.046, +37.529 | 0.180242977 | 1 | 6/2/0 |
| Full tied S16 − Soft S16 | +8.1966 | 20.269 | -8.7486, +25.142 | -24.095, +40.488 | 0.290309861 | 1 | 5/2/1 |
| ResHead S16 − Hard S8 | +18.28 | 28.812 | -5.8072, +42.367 | -39.189, +75.749 | 0.115807115 | 1 | 7/1/0 |

### Beyond (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | +0.20916 | 1.1122 | -0.72069, +1.139 | -1.167, +1.5853 | 0.611248463 | 1 | 5/2/1 |
| Soft S16 − Soft S8 | -4.0729 | 6.5727 | -9.5678, +1.422 | -17.148, +9.002 | 0.123106031 | 1 | 2/6/0 |
| Soft S8 − Hard S8 | +4.2821 | 7.2818 | -1.8056, +10.37 | -10.042, +18.606 | 0.140208585 | 1 | 6/2/0 |
| Soft S16 − Pure GDN | -0.77889 | 0.57344 | -1.2583, -0.29949 | -1.9458, +0.38799 | 0.00635956797 | 0.457888893 | 0/8/0 |
| Soft S8 − Pure GDN | +3.294 | 6.7574 | -2.3553, +8.9434 | -9.0233, +15.611 | 0.21041136 | 1 | 4/4/0 |
| ResHead S16 − Soft S16 | +16.43 | 28.763 | -7.6158, +40.477 | -39.646, +72.507 | 0.150190838 | 1 | 8/0/0 |
| ResHead S16 − Full tied S16 | +7.2941 | 16.291 | -6.3253, +20.913 | -20.835, +35.423 | 0.24587849 | 1 | 5/3/0 |
| Full tied S16 − Soft S16 | +9.1363 | 21.897 | -9.1702, +27.443 | -27.355, +45.628 | 0.276495607 | 1 | 8/0/0 |
| ResHead S16 − Hard S8 | +16.64 | 29.613 | -8.1173, +41.396 | -40.735, +74.014 | 0.156014924 | 1 | 7/0/1 |

### Latest-4 (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.24414 | 1.1754 | -1.2268, +0.73848 | -1.755, +1.2667 | 0.575314707 | 1 | 2/6/0 |
| Soft S16 − Soft S8 | -3.1006 | 6.3798 | -8.4343, +2.2331 | -14.563, +8.3614 | 0.211639712 | 1 | 5/3/0 |
| Soft S8 − Hard S8 | +2.8564 | 6.5096 | -2.5857, +8.2986 | -8.2351, +13.948 | 0.2545364 | 1 | 3/4/1 |
| Soft S16 − Pure GDN | -0.53711 | 0.79336 | -1.2004, +0.12616 | -2.1279, +1.0537 | 0.0970619203 | 1 | 2/6/0 |
| Soft S8 − Pure GDN | +2.5635 | 6.6171 | -2.9686, +8.0955 | -7.4939, +12.621 | 0.309457531 | 1 | 3/4/1 |
| ResHead S16 − Soft S16 | +15.894 | 28.932 | -8.2946, +40.082 | -39.425, +71.212 | 0.164190369 | 1 | 5/2/1 |
| ResHead S16 − Full tied S16 | +7.1045 | 17.116 | -7.2046, +21.414 | -21.189, +35.397 | 0.278769301 | 1 | 4/4/0 |
| Full tied S16 − Soft S16 | +8.7891 | 21.883 | -9.506, +27.084 | -25.707, +43.285 | 0.29335565 | 1 | 7/1/0 |
| ResHead S16 − Hard S8 | +15.649 | 29.866 | -9.319, +40.618 | -39.979, +71.278 | 0.181879525 | 1 | 4/4/0 |

### Stale-4 (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.14648 | 1.5616 | -1.452, +1.1591 | -1.988, +1.695 | 0.798411728 | 1 | 3/4/1 |
| Soft S16 − Soft S8 | +0.87891 | 2.3344 | -1.0727, +2.8305 | -2.6195, +4.3774 | 0.322271237 | 1 | 3/5/0 |
| Soft S8 − Hard S8 | -1.0254 | 2.5094 | -3.1233, +1.0725 | -5.0634, +3.0126 | 0.285698498 | 1 | 4/3/1 |
| Soft S16 − Pure GDN | +0.63477 | 1.2517 | -0.41168, +1.6812 | -1.6774, +2.9469 | 0.19459451 | 1 | 6/2/0 |
| Soft S8 − Pure GDN | -0.24414 | 2.8662 | -2.6404, +2.1521 | -3.1234, +2.6351 | 0.816520352 | 1 | 4/4/0 |
| ResHead S16 − Soft S16 | -4.9561 | 9.9634 | -13.286, +3.3735 | -23.281, +13.369 | 0.202259465 | 1 | 3/5/0 |
| ResHead S16 − Full tied S16 | -2.2217 | 7.3547 | -8.3704, +3.927 | -12.484, +8.0408 | 0.421158768 | 1 | 3/5/0 |
| Full tied S16 − Soft S16 | -2.7344 | 5.5714 | -7.3922, +1.9234 | -12.936, +7.4675 | 0.207664743 | 1 | 2/6/0 |
| ResHead S16 − Hard S8 | -5.1025 | 10.747 | -14.087, +3.8824 | -24.107, +13.902 | 0.221221896 | 1 | 4/4/0 |

### Latest-2 (percentage points)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.56152 | 1.206 | -1.5697, +0.44669 | -2.6697, +1.5467 | 0.229320076 | 1 | 2/6/0 |
| Soft S16 − Soft S8 | -2.9541 | 4.0291 | -6.3225, +0.4143 | -11.053, +5.1453 | 0.0767867364 | 1 | 3/5/0 |
| Soft S8 − Hard S8 | +2.3926 | 4.3807 | -1.2698, +6.0549 | -5.9244, +10.71 | 0.166314467 | 1 | 5/3/0 |
| Soft S16 − Pure GDN | -0.80566 | 1.3828 | -1.9617, +0.35038 | -3.5178, +1.9065 | 0.143355675 | 1 | 2/6/0 |
| Soft S8 − Pure GDN | +2.1484 | 3.9754 | -1.1751, +5.4719 | -5.3435, +9.6404 | 0.170214273 | 1 | 5/3/0 |
| ResHead S16 − Soft S16 | +10.449 | 19.287 | -5.6751, +26.574 | -26.035, +46.933 | 0.169293215 | 1 | 5/2/1 |
| ResHead S16 − Full tied S16 | +4.8828 | 11.829 | -5.0064, +14.772 | -14.505, +24.271 | 0.281219464 | 1 | 5/3/0 |
| Full tied S16 − Soft S16 | +5.5664 | 14.109 | -6.2293, +17.362 | -16.424, +27.557 | 0.30131291 | 1 | 6/2/0 |
| ResHead S16 − Hard S8 | +9.8877 | 20.288 | -7.0738, +26.849 | -26.921, +46.696 | 0.210503508 | 1 | 2/5/1 |

### Prose BPB (BPB)

| Contrast | Mean | SD | 95% CI | Holm CI | Raw p | Holm p | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Soft S16 − Hard S8 | -0.0091471 | 0.062105 | -0.061068, +0.042774 | -0.071534, +0.053239 | 0.689459637 | 1 | 4/4/0 |
| Soft S16 − Soft S8 | -0.048959 | 0.084695 | -0.11977, +0.021848 | -0.14883, +0.050914 | 0.146065584 | 0.593404855 | 2/6/0 |
| Soft S8 − Hard S8 | +0.039811 | 0.069444 | -0.018245, +0.097868 | -0.036977, +0.1166 | 0.14894026 | 0.593404855 | 6/2/0 |
| Soft S16 − Pure GDN | -0.050485 | 0.075072 | -0.11325, +0.012276 | -0.14699, +0.046016 | 0.0989008092 | 0.593404855 | 2/6/0 |
| Soft S8 − Pure GDN | -0.0015269 | 0.0396 | -0.034633, +0.031579 | -0.034633, +0.031579 | 0.916213057 | 1 | 5/3/0 |
| ResHead S16 − Soft S16 | -0.10205 | 0.077933 | -0.1672, -0.036898 | -0.2108, +0.0066936 | 0.00761722689 | 0.068555042 | 0/8/0 |
| ResHead S16 − Full tied S16 | -0.046956 | 0.071733 | -0.10693, +0.013014 | -0.13571, +0.041796 | 0.106536464 | 0.593404855 | 2/6/0 |
| Full tied S16 − Soft S16 | -0.055095 | 0.065187 | -0.10959, -0.00059708 | -0.14158, +0.031394 | 0.0481312167 | 0.336918517 | 1/7/0 |
| ResHead S16 − Hard S8 | -0.1112 | 0.086958 | -0.1839, -0.0385 | -0.22972, +0.007328 | 0.00854565274 | 0.068555042 | 1/7/0 |

</details>

## Parameters, state and throughput

| Arm | Trainable parameters | Backbone | Attention bytes | Recurrent bytes | CPU stream tok/s | Max untrained recall |
| --- | --- | --- | --- | --- | --- | --- |
| Pure GDN | 31087 | 1334 | 0 | 448 | 506.2 | 29.74% |
| Hard S8 | 31071 | 1318 | 848 | 156 | 315.7 | 30.72% |
| Soft S8 | 31072 | 1319 | 728 | 156 | 407.4 | 29.79% |
| Soft S16 | 31492 | 1739 | 2168 | 156 | 403.1 | 29.79% |
| Full tied S16 | 16117 | 1739 | 2168 | 156 | 384.1 | 30.39% |
| ResHead S16 | 17268 | 1739 | 2168 | 156 | 300.4 | 30.39% |

Each stream covers 256 BPE tokens with explicit evaluation of each step. Throughput pools tokens and measured seconds across seeds. Every arm receives zero auxiliary labels.

## Run integrity

The direct-child freeze is `9bddd71a621c128a85e4e895820a32671a7f1029` on Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. Development ran on seeds 11, 22 and 33 and projected 1881.61 s for the 48 held-out cells. The single locked held-out run took 1777.25 s against a 2,400 s cap. Host R WSL1 used Python 3.14.4, MLX 0.32.5 CPU, two workers and `nice -n 10`.

The original freeze ended at the corpus preflight with zero evaluated seed cells. Its original lock was retained. The corrected freeze launched once in the separate r2 directory. The independent audit reproduced the entire payload and recomputed Student-t tails and Holm adjustments. The maximum absolute error was 3.33e-16. The exclusive lock mode was `0600` and the journal contains 48 rows plus terminal metadata.

| Evidence | SHA-256 |
| --- | --- |
| Freeze controls (LF) | a28245b813a38e86a5d1b0d53dbd2f5b8be0df30d124aa2a721caeca425507e3 |
| Freeze development (LF) | 1edcaf82475d128ab264e81c1e7ec00c8902528d44990aefac4b605af85c2b9d |
| Key-blind record (LF) | 6aa60bfa1d9cf9f3631bf5dc88df7b047317f41e71eb72001cdc18ed5620b7f4 |
| Held-out lock (LF) | c059f28e7eec9b94f14f769b19197f564b0c470d2573889b5483824017b21307 |
| Held-out journal (LF) | 06e91445c4754f3003a32d48adc3330428162adf78d4cc46deabeeb1dcb8c3c5 |
| Held-out payload (LF) | 2c76a3ea5f3f9684834016359adf71b43f70bffff9ba5e9fa0481e10d8fe0d63 |
| Training prose | e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6 |
| Held-out scoring prose | 838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba |
| Tokenizer merges | cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac |

## Prose document manifests

| Split | Pinned document | Paragraphs | Bytes including LF | SHA-256 |
| --- | --- | --- | --- | --- |
| Train | docs/w26-d51-diffusion-blocks-recurrent.md | 2 | 175 | 36e4b325576323cf34c5bab5abcb64bca398fb6a77483d5cb95f7c96fb471e46 |
| Train | docs/w27-d51-unequal-blocks-hnet.md | 3 | 1587 | 923a49fd5b30985b002a467da9aeaf2bedc3b567bfcdde8623f3862bf9b1314b |
| Train | docs/w28-d41-decoupled-tied-head.md | 4 | 2143 | 531c15a02ccc426a10b619003acae05e6d4ec2487387403729097a9c8e9ead39 |
| Train | docs/w29-i48-d52-content-addressed-kv-swa.md | 6 | 2113 | 0e1a1ad3184f06fb89c6d1e1cfa5a69cddc8467c884bebd7852ff5e9f7489ea4 |
| Train | docs/w30-d52-salience-kv-overload-multibind.md | 6 | 2100 | e52df0745c3926f8d3a6b89e478a645ee428c67bc73115d5941f18c73129efe3 |
| Train | docs/w31-d41-partial-vocab-high-power.md | 14 | 4955 | 8df11b2671779b4e89aca27b14c10dec77499be9f61e478818a483cff72be3c9 |
| Train | docs/w33-d52-nonadjacent-layout-generalization.md | 17 | 6751 | 049a16f79920e20b5f3a710b263af319bdd05168d136bbf0b7bb7d5e41e408ee |
| Train | docs/w36-d49-hard-span-kv-starvation.md | 12 | 4168 | c9cdda0d6e5dc22975ec97160c73d9a37ca6d611b6e78ec5c53ea89ba897bedb |
| Scoring | docs/w28-i48-beyond-window-landmark-swa.md | 3 | 1065 | 52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697 |
| Scoring | docs/w39-d41-bpe-long-horizon-tying.md | 8 | 2309 | 2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354 |

## Verification

The independent `VPS-AUDIT-CLAUDE-W54` Linux CPU full-suite result was `2,557 passed in 783.36s (0:13:03)`. Targeted checks passed under both umasks (210 passed in 50.07s under `0077` and 210 passed in 51.86s under `0022`). The Host R WSL1 `test_optimizer_traces_once` failure did not reproduce on VPS Linux CPU.

Host R WSL1 targeted pytest, using the root CPU venv and the accessible equivalent venv for the unprivileged account. Both accounts exercised fixture-level umasks 0177 and 0277.

**root, umask 0077**

> 210 passed in 163.71s (0:02:43)

**root, umask 0022**

> 210 passed in 103.55s (0:01:43)

**unpriv, umask 0077**

> 210 passed in 241.38s (0:04:01)

**unpriv, umask 0022**

> 210 passed in 154.90s (0:02:34)

**Full repository suite**

> 1 failed, 2555 passed, 1 skipped, 1 warning in 988.90s (0:16:28)

> FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2

The optimizer-trace assertion also reproduced on the unchanged Showcase base under the same CPU runtime.

> 1 failed in 1.08s

| Freeze file (LF) | SHA-256 |
| --- | --- |
| src/tmt/model/w54_bpe_reshead_zero_pos_cue_allcolon.py | 13b271285fca558047780b77d25a03711f4d29d25cf350ecd47ad8280190507d |
| src/tmt/runtime/w54_bpe_reshead_zero_pos_cue_allcolon.py | dc33661dbc66dcce69b4b986e9e3db80527c01b6569f5fe2c9d510fbdb1a3107 |
| scripts/run_w54_bpe_reshead_zero_pos_cue_allcolon.py | caba947b43200a3c6b3b1084c9817aefc4bd7e47699bab10145c91c80d7ecf5b |
| test/runtime/test_w54_bpe_reshead_zero_pos_cue_allcolon.py | c7b471d0d3a998ffbfcd148c54ad358eeb5476d5d9eb16f04ef89883d8c47bea |
| docs/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon-prereg.md | 0ccf01c9adc51ef67ea0a6c49809c76edf5918cd374e264c1d6685acbc397ecd |

The [preregistration](w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon-prereg.md) records the generator, training schedule, decision rules and development evidence. The frozen preregistration at `9bddd71a` contains the cosmetic character typo `Gauss?Legendre` and is byte-identical to the freeze. Raw held-out artifacts remain in the private WSL directory.
