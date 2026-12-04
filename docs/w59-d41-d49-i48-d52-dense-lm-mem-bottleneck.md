# Wave 59 · D#41 × D#49 × I#48 × D#52

The dense causal-LM and memory-bottleneck objectives **failed the preregistered joint criterion** on eight new held-out seeds. The primary arm's beyond-window mean was **30.34%** with **7/8** seeds below 40%. Neither isolated factor established a statistically significant improvement over the sparse baseline (24.91%): dense LM alone scored 24.91% (-0.00 pp, Holm p = 1) and the memory bottleneck alone scored 30.83% (+5.92 pp, raw p = 0.3366, Holm p = 1; driven by a single seed, 9997034, at 71.71%).

The primary comparisons are paired by seed with seven degrees of freedom. The recall p-values are adjusted across 72 tests. Prose values below are the one-sided paired 90% upper bounds.

| Comparator | Recall gain (pp) | Raw p | Holm p | 90% prose BPB upper | Recall gate | Prose gate |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | +5.5483 | 0.3385749379560311 | 1.0 | -0.114052 | Fail | Pass |
| `reshead_soft_kv_s16_sparse` | +5.4295 | 0.35869068858100606 | 1.0 | +0.067809 | Fail | Fail |

- Dense LM alone versus sparse: -0.0016 points beyond-window (raw p = 0.9963, Holm-adjusted p = 1).
- Memory bottleneck alone versus sparse: +5.9217 points beyond-window (raw p = 0.3366, Holm-adjusted p = 1).
- Primary versus dense LM alone: +5.4310 points beyond-window (raw p = 0.37, Holm-adjusted p = 1).
- Primary versus memory bottleneck alone: -0.4923 points beyond-window (raw p = 0.0958, Holm-adjusted p = 1).

The oracle was +69.6599 percentage points ahead of the primary arm in beyond-window recall. The recall gate failed on mean recall, on the collapse count and on both Holm tests. The prose gate against the sparse baseline also failed: its upper bound of +0.067809 BPB exceeds +0.05. The weights were calibrated on development seeds only, where every pair collapsed.

## Held-out arm means

| Arm | 16–24 | 25–64 | 65–104 | 105–156 | 25–156 | Latest-4 | Stale-4 | Latest-2 | Prose BPB | <40% seeds | Associative bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 24.68% | 24.60% | 24.55% | 25.44% | 24.79% | 25.12% | 25.10% | 49.73% | 3.548636 | 8 | 0 |
| `reshead_soft_kv_s16_sparse` | 25.58% | 24.62% | 24.74% | 25.60% | 24.91% | 24.95% | 23.95% | 50.10% | 3.376902 | 8 | 1528 |
| `reshead_soft_kv_s16_dense_lm` | 25.41% | 24.33% | 25.32% | 25.43% | 24.91% | 24.88% | 24.39% | 50.76% | 3.381718 | 8 | 1528 |
| `reshead_soft_kv_s16_mem_bottleneck` | 31.20% | 30.38% | 31.01% | 31.40% | 30.83% | 30.96% | 21.53% | 55.40% | 3.422755 | 7 | 1528 |
| `reshead_soft_kv_s16_dense_mem_bottleneck` | 32.13% | 30.95% | 30.13% | 29.65% | 30.34% | 30.42% | 22.88% | 53.83% | 3.408043 | 7 | 1528 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 3.421350 | 0 | 1536 |

The eight-document training-only refit produced 768 merges and vocabulary 1,025. Held-out prose included 1463 targets across 11 paragraphs and 3,374 bytes. The byte-unigram baseline was 4.864044087 BPB and the boundary-aware bigram baseline was 4.089213425 BPB. The BPE record is in the published payload.

## Per-seed scores

Recall entries are exact correct/total counts. NLL is in nats over the full held-out prose corpus.

| Seed | Arm | 16–24 | 25–64 | 65–104 | 105–156 | 25–156 | Latest-4 | Stale-4 | Latest-2 | NLL (nats) | Prose BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9997001 | `pure_gdn_untied` | 21/98 | 97/399 | 68/275 | 61/252 | 226/926 | 124/512 | 133/512 | 247/512 | 8613.426132202148 | 3.6830311695291775 |
| 9997001 | `reshead_soft_kv_s16_sparse` | 24/98 | 99/399 | 69/275 | 65/252 | 233/926 | 128/512 | 123/512 | 250/512 | 7722.549285888672 | 3.302099453992944 |
| 9997001 | `reshead_soft_kv_s16_dense_lm` | 20/98 | 102/399 | 66/275 | 73/252 | 241/926 | 131/512 | 119/512 | 264/512 | 7858.900253295898 | 3.3604020220127477 |
| 9997001 | `reshead_soft_kv_s16_mem_bottleneck` | 18/98 | 96/399 | 77/275 | 61/252 | 234/926 | 131/512 | 109/512 | 273/512 | 7960.1234130859375 | 3.403684224340015 |
| 9997001 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 24/98 | 98/399 | 69/275 | 65/252 | 232/926 | 127/512 | 124/512 | 247/512 | 8174.858581542969 | 3.4955032411264453 |
| 9997001 | `sup_inplace_s16_reshead` | 98/98 | 399/399 | 275/275 | 252/252 | 926/926 | 512/512 | 0/512 | 512/512 | 8095.545791625977 | 3.4615897352899565 |
| 9997012 | `pure_gdn_untied` | 19/96 | 93/391 | 80/306 | 64/231 | 237/928 | 128/512 | 125/512 | 261/512 | 8032.25602722168 | 3.434527545235093 |
| 9997012 | `reshead_soft_kv_s16_sparse` | 19/96 | 93/391 | 80/306 | 64/231 | 237/928 | 128/512 | 125/512 | 261/512 | 7897.056137084961 | 3.376717168522296 |
| 9997012 | `reshead_soft_kv_s16_dense_lm` | 19/96 | 93/391 | 80/306 | 64/231 | 237/928 | 128/512 | 125/512 | 263/512 | 7832.862457275391 | 3.349268471569812 |
| 9997012 | `reshead_soft_kv_s16_mem_bottleneck` | 19/96 | 93/391 | 80/306 | 64/231 | 237/928 | 128/512 | 125/512 | 258/512 | 7900.33219909668 | 3.378117986073556 |
| 9997012 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 18/96 | 96/391 | 87/306 | 56/231 | 239/928 | 129/512 | 128/512 | 249/512 | 7879.890121459961 | 3.3693771194369346 |
| 9997012 | `sup_inplace_s16_reshead` | 96/96 | 391/391 | 306/306 | 231/231 | 928/928 | 512/512 | 0/512 | 512/512 | 8069.591384887695 | 3.4504918414279135 |
| 9997023 | `pure_gdn_untied` | 22/96 | 110/412 | 64/272 | 61/244 | 235/928 | 129/512 | 108/512 | 266/512 | 8318.852416992188 | 3.5570738375464717 |
| 9997023 | `reshead_soft_kv_s16_sparse` | 23/96 | 103/412 | 63/272 | 67/244 | 233/928 | 134/512 | 110/512 | 266/512 | 8012.7930908203125 | 3.4262053514510415 |
| 9997023 | `reshead_soft_kv_s16_dense_lm` | 25/96 | 89/412 | 76/272 | 66/244 | 231/928 | 128/512 | 123/512 | 266/512 | 7974.983383178711 | 3.410038227055072 |
| 9997023 | `reshead_soft_kv_s16_mem_bottleneck` | 24/96 | 104/412 | 62/272 | 64/244 | 230/928 | 125/512 | 105/512 | 274/512 | 8152.8013916015625 | 3.4860717655649713 |
| 9997023 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 24/96 | 91/412 | 70/272 | 69/244 | 230/928 | 126/512 | 125/512 | 267/512 | 7970.497116088867 | 3.408119935625724 |
| 9997023 | `sup_inplace_s16_reshead` | 96/96 | 412/412 | 272/272 | 244/244 | 928/928 | 512/512 | 0/512 | 512/512 | 8018.717819213867 | 3.428738717269653 |
| 9997034 | `pure_gdn_untied` | 22/119 | 95/389 | 73/271 | 71/245 | 239/905 | 129/512 | 135/512 | 263/512 | 8325.787292480469 | 3.560039134071702 |
| 9997034 | `reshead_soft_kv_s16_sparse` | 25/119 | 91/389 | 73/271 | 68/245 | 232/905 | 127/512 | 130/512 | 254/512 | 7946.225814819336 | 3.3977417240141428 |
| 9997034 | `reshead_soft_kv_s16_dense_lm` | 28/119 | 95/389 | 70/271 | 58/245 | 223/905 | 119/512 | 110/512 | 265/512 | 7826.74836730957 | 3.346654136278396 |
| 9997034 | `reshead_soft_kv_s16_mem_bottleneck` | 92/119 | 278/389 | 198/271 | 173/245 | 649/905 | 366/512 | 42/512 | 420/512 | 8115.157974243164 | 3.469975745545684 |
| 9997034 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 86/119 | 293/389 | 180/271 | 158/245 | 631/905 | 362/512 | 60/512 | 419/512 | 7949.223739624023 | 3.399023612351037 |
| 9997034 | `sup_inplace_s16_reshead` | 119/119 | 389/389 | 271/271 | 245/245 | 905/905 | 512/512 | 0/512 | 512/512 | 7880.416015625 | 3.3696019875175316 |
| 9997045 | `pure_gdn_untied` | 26/91 | 79/382 | 80/303 | 61/248 | 220/933 | 126/512 | 137/512 | 244/512 | 8451.098419189453 | 3.6136211557288624 |
| 9997045 | `reshead_soft_kv_s16_sparse` | 24/91 | 104/382 | 76/303 | 57/248 | 237/933 | 130/512 | 129/512 | 250/512 | 7945.9674072265625 | 3.39763123102285 |
| 9997045 | `reshead_soft_kv_s16_dense_lm` | 24/91 | 90/382 | 78/303 | 58/248 | 226/933 | 126/512 | 131/512 | 264/512 | 8015.475524902344 | 3.427352338513181 |
| 9997045 | `reshead_soft_kv_s16_mem_bottleneck` | 20/91 | 95/382 | 76/303 | 74/248 | 245/933 | 133/512 | 131/512 | 251/512 | 8118.097610473633 | 3.4712327101608933 |
| 9997045 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 22/91 | 104/382 | 76/303 | 55/248 | 235/933 | 129/512 | 129/512 | 253/512 | 8084.020278930664 | 3.456661519519586 |
| 9997045 | `sup_inplace_s16_reshead` | 91/91 | 382/382 | 303/303 | 248/248 | 933/933 | 512/512 | 0/512 | 512/512 | 7977.412612915039 | 3.411076945992174 |
| 9997056 | `pure_gdn_untied` | 28/110 | 107/361 | 63/311 | 57/242 | 227/914 | 128/512 | 140/512 | 244/512 | 8092.06120300293 | 3.4600997534505944 |
| 9997056 | `reshead_soft_kv_s16_sparse` | 29/110 | 94/361 | 78/311 | 62/242 | 234/914 | 126/512 | 125/512 | 255/512 | 7868.356033325195 | 3.3644452368781903 |
| 9997056 | `reshead_soft_kv_s16_dense_lm` | 29/110 | 97/361 | 77/311 | 54/242 | 228/914 | 127/512 | 138/512 | 246/512 | 7879.308029174805 | 3.369128221495875 |
| 9997056 | `reshead_soft_kv_s16_mem_bottleneck` | 30/110 | 95/361 | 73/311 | 58/242 | 226/914 | 128/512 | 121/512 | 271/512 | 7833.856918334961 | 3.3496936950549925 |
| 9997056 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 30/110 | 94/361 | 70/311 | 57/242 | 221/914 | 118/512 | 123/512 | 260/512 | 7951.61393737793 | 3.400045641528958 |
| 9997056 | `sup_inplace_s16_reshead` | 110/110 | 361/361 | 311/311 | 242/242 | 914/914 | 512/512 | 0/512 | 512/512 | 8116.804138183594 | 3.470679631898188 |
| 9997067 | `pure_gdn_untied` | 39/115 | 86/371 | 66/291 | 60/247 | 212/909 | 134/512 | 117/512 | 262/512 | 8153.933395385742 | 3.4865558012038878 |
| 9997067 | `reshead_soft_kv_s16_sparse` | 35/115 | 90/371 | 64/291 | 55/247 | 209/909 | 123/512 | 117/512 | 258/512 | 7764.572860717773 | 3.320068393828857 |
| 9997067 | `reshead_soft_kv_s16_dense_lm` | 39/115 | 90/371 | 68/291 | 59/247 | 217/909 | 128/512 | 123/512 | 253/512 | 7796.676742553711 | 3.3337957533777582 |
| 9997067 | `reshead_soft_kv_s16_mem_bottleneck` | 33/115 | 88/371 | 72/291 | 59/247 | 219/909 | 129/512 | 125/512 | 264/512 | 7958.820205688477 | 3.4031269834243165 |
| 9997067 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 39/115 | 90/371 | 67/291 | 59/247 | 216/909 | 128/512 | 123/512 | 251/512 | 7833.552474975586 | 3.349563517543196 |
| 9997067 | `sup_inplace_s16_reshead` | 115/115 | 371/371 | 291/291 | 247/247 | 909/909 | 512/512 | 0/512 | 512/512 | 7936.036422729492 | 3.393384822580328 |
| 9997078 | `pure_gdn_untied` | 25/93 | 91/378 | 81/315 | 60/238 | 232/931 | 131/512 | 133/512 | 250/512 | 8405.528121948242 | 3.594135666149215 |
| 9997078 | `reshead_soft_kv_s16_sparse` | 30/93 | 85/378 | 77/315 | 60/238 | 222/931 | 126/512 | 122/512 | 258/512 | 8022.386688232422 | 3.4303074959118405 |
| 9997078 | `reshead_soft_kv_s16_dense_lm` | 25/93 | 93/378 | 78/315 | 63/238 | 234/931 | 132/512 | 130/512 | 258/512 | 8085.058090209961 | 3.4571052792072035 |
| 9997078 | `reshead_soft_kv_s16_mem_bottleneck` | 29/93 | 89/378 | 78/315 | 59/238 | 226/931 | 128/512 | 124/512 | 258/512 | 7998.593780517578 | 3.4201338415050433 |
| 9997078 | `reshead_soft_kv_s16_dense_mem_bottleneck` | 29/93 | 89/378 | 78/315 | 59/238 | 226/931 | 127/512 | 125/512 | 259/512 | 7918.87922668457 | 3.3860485446758917 |
| 9997078 | `sup_inplace_s16_reshead` | 93/93 | 378/378 | 315/315 | 238/238 | 931/931 | 512/512 | 0/512 | 512/512 | 7916.9822998046875 | 3.385237434123866 |

## Paired statistics

### Prose

| Metric | Contrast | Mean difference | t | Raw p | Holm p | Holm significant |
| --- | --- | --- | --- | --- | --- | --- |
| prose_bpb | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | 0.004816 | 0.3875 | 0.709899 | 1 | no |
| prose_bpb | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | 0.045853 | 2.8072 | 0.0262507 | 0.183755 | no |
| prose_bpb | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | 0.026325 | 1.2998 | 0.234844 | 1 | no |
| prose_bpb | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -0.014712 | -0.701 | 0.50593 | 1 | no |
| prose_bpb | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | 0.031141 | 1.2016 | 0.268578 | 1 | no |
| prose_bpb | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | -0.140593 | -7.4951 | 0.000137873 | 0.00124086 | yes |
| prose_bpb | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | -0.171734 | -4.9896 | 0.00158369 | 0.0126695 | yes |
| prose_bpb | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | 0.013307 | 0.7731 | 0.464765 | 1 | no |
| prose_bpb | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | 0.044448 | 1.7844 | 0.117535 | 0.70521 | no |

### Recall

| Metric | Contrast | Mean difference | t | Raw p | Holm p | Holm significant |
| --- | --- | --- | --- | --- | --- | --- |
| in_window | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | -0.1719 | -0.1559 | 0.880531 | 1 | no |
| in_window | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.6151 | 0.7697 | 0.466676 | 1 | no |
| in_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +6.7188 | 1.1085 | 0.304284 | 1 | no |
| in_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | +0.9317 | 0.7387 | 0.484125 | 1 | no |
| in_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +6.5468 | 1.0203 | 0.341563 | 1 | no |
| in_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +7.4510 | 1.1142 | 0.301973 | 1 | no |
| in_window | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.9042 | 0.8967 | 0.399651 | 1 | no |
| in_window | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +67.8684 | 11.3842 | 9.04795e-06 | 0.000524781 | yes |
| in_window | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +74.4152 | 49.292 | 3.70216e-10 | 2.4064e-08 | yes |
| mid | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | -0.2919 | -0.3918 | 0.706863 | 1 | no |
| mid | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.7504 | 0.9495 | 0.373998 | 1 | no |
| mid | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +6.6157 | 1.0419 | 0.33209 | 1 | no |
| mid | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | +0.5734 | 0.7975 | 0.451375 | 1 | no |
| mid | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +6.3238 | 0.9686 | 0.364998 | 1 | no |
| mid | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +6.3498 | 0.9808 | 0.359385 | 1 | no |
| mid | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.0260 | 0.0244 | 0.981209 | 1 | no |
| mid | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +69.0512 | 10.8534 | 1.24383e-05 | 0.000708982 | yes |
| mid | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +75.3750 | 141.6188 | 2.30918e-13 | 1.61643e-11 | yes |
| far | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | +0.5765 | 0.8606 | 0.417946 | 1 | no |
| far | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +6.2657 | 1.0954 | 0.309602 | 1 | no |
| far | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +4.8136 | 0.9366 | 0.38014 | 1 | no |
| far | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -0.8757 | -0.8177 | 0.440444 | 1 | no |
| far | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.3901 | 1.0994 | 0.307975 | 1 | no |
| far | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +5.5828 | 1.1466 | 0.289234 | 1 | no |
| far | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.1927 | 0.2773 | 0.78959 | 1 | no |
| far | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +69.8682 | 13.3778 | 3.05648e-06 | 0.000189502 | yes |
| far | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +75.2582 | 135.4866 | 3.14765e-13 | 2.17188e-11 | yes |
| deep | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | -0.1674 | -0.1934 | 0.852156 | 1 | no |
| deep | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.8052 | 1.0781 | 0.316732 | 1 | no |
| deep | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +4.2197 | 0.8013 | 0.449297 | 1 | no |
| deep | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -1.7530 | -1.3791 | 0.21032 | 1 | no |
| deep | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +4.0522 | 0.8617 | 0.417399 | 1 | no |
| deep | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +4.2086 | 0.9284 | 0.384089 | 1 | no |
| deep | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.1563 | 0.2563 | 0.80509 | 1 | no |
| deep | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +70.3485 | 14.0215 | 2.22296e-06 | 0.000140047 | yes |
| deep | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +74.4007 | 100.525 | 2.54051e-12 | 1.70214e-10 | yes |
| beyond_window | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | -0.0016 | -0.0048 | 0.996341 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.9217 | 1.0315 | 0.336616 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +5.4310 | 0.958 | 0.369971 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -0.4923 | -1.9237 | 0.0958011 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.4295 | 0.9823 | 0.358691 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +5.5483 | 1.027 | 0.338575 | 1 | no |
| beyond_window | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.1188 | 0.3551 | 0.732973 | 1 | no |
| beyond_window | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +69.6599 | 12.3715 | 5.18058e-06 | 0.000316015 | yes |
| beyond_window | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +75.0893 | 219.463 | 1.07659e-14 | 7.64378e-13 | yes |
| overwrite_latest | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | -0.0732 | -0.2058 | 0.84278 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +6.0059 | 1.0322 | 0.336317 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +5.5420 | 0.9246 | 0.385949 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -0.5371 | -2.1514 | 0.0684744 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.4688 | 0.9455 | 0.375883 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +5.2979 | 0.9209 | 0.387728 | 1 | no |
| overwrite_latest | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | -0.1709 | -0.4575 | 0.661197 | 1 | no |
| overwrite_latest | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +69.5801 | 12.0801 | 6.08075e-06 | 0.000364845 | yes |
| overwrite_latest | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +75.0488 | 335.4009 | 5.53021e-16 | 3.98175e-14 | yes |
| overwrite_stale | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | +0.4395 | 0.5889 | 0.57444 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | -2.4170 | -1.1207 | 0.299379 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | -1.5137 | -1.2063 | 0.266891 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | +1.3428 | 2.1129 | 0.0724742 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | -1.0742 | -0.5855 | 0.57661 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | -2.2217 | -1.156 | 0.285594 | 1 | no |
| overwrite_stale | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | -1.1475 | -2.7116 | 0.0301288 | 1 | no |
| overwrite_stale | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | -22.8760 | -14.2884 | 1.9558e-06 | 0.000125171 | yes |
| overwrite_stale | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | -23.9502 | -53.1687 | 2.18193e-10 | 1.44008e-08 | yes |
| overwrite_pair | `reshead_soft_kv_s16_dense_lm` − `reshead_soft_kv_s16_sparse` | +0.6592 | 1.0951 | 0.309706 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +5.2979 | 1.3513 | 0.218645 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_dense_lm` | +3.0762 | 0.7851 | 0.458161 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_mem_bottleneck` | -1.5625 | -2.4647 | 0.0431691 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_dense_mem_bottleneck` − `reshead_soft_kv_s16_sparse` | +3.7354 | 0.9137 | 0.391277 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_dense_mem_bottleneck` − `pure_gdn_untied` | +4.1016 | 1.072 | 0.319302 | 1 | no |
| overwrite_pair | `reshead_soft_kv_s16_sparse` − `pure_gdn_untied` | +0.3662 | 0.8116 | 0.44373 | 1 | no |
| overwrite_pair | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_dense_mem_bottleneck` | +46.1670 | 11.4664 | 8.62317e-06 | 0.000508767 | yes |
| overwrite_pair | `sup_inplace_s16_reshead` − `reshead_soft_kv_s16_sparse` | +49.9023 | 132.5724 | 3.66492e-13 | 2.49215e-11 | yes |

## Evidence

- Freeze `a95365a22cc742c09285c23cf089e84e70bd7f74`, a direct child of the certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`
- Held-out wall seconds 2234.615 against the 2,400 s cap and the 2208.71 s development projection
- Objective weights (λ_d, λ_m) = (0.25, 1.0), fixed by development calibration
- Controls LF SHA-256 `a28cc3afdf48dd130617933373897a3280190d1b9fb842aed18bed5d35c901c9`
- Dev LF SHA-256 `952d8d3d6c147d5b030ae4a8c9c12a58d038ad1f50e9c0f52dd66ce002d961ee`
- journal_sha256 `a6678f1df1d49cb710d27456d74cb16300966802d383d78f66af8710b0cc0adb`
- payload_sha256 `d78fc2bfe81f31eab850640fe19a167520f866b0fcc14a4cd556a653f4522ce9`

The audit reads the last two hashes from this committed report and fails closed if either is missing or differs from the locked journal and payload.

### Verbatim held-out and independent audit output

~~~text
held_out 9997001/pure_gdn_untied 43.75s
held_out 9997001/reshead_soft_kv_s16_sparse 63.36s
held_out 9997001/reshead_soft_kv_s16_mem_bottleneck 109.78s
held_out 9997001/reshead_soft_kv_s16_dense_lm 141.66s
held_out 9997001/sup_inplace_s16_reshead 47.24s
held_out 9997012/pure_gdn_untied 43.42s
held_out 9997001/reshead_soft_kv_s16_dense_mem_bottleneck 155.50s
held_out 9997012/reshead_soft_kv_s16_sparse 56.42s
held_out 9997012/reshead_soft_kv_s16_mem_bottleneck 105.18s
held_out 9997012/reshead_soft_kv_s16_dense_lm 139.99s
held_out 9997012/sup_inplace_s16_reshead 47.45s
held_out 9997023/pure_gdn_untied 43.62s
held_out 9997012/reshead_soft_kv_s16_dense_mem_bottleneck 149.46s
held_out 9997023/reshead_soft_kv_s16_sparse 54.92s
held_out 9997023/reshead_soft_kv_s16_mem_bottleneck 102.99s
held_out 9997023/reshead_soft_kv_s16_dense_lm 140.92s
held_out 9997023/sup_inplace_s16_reshead 47.69s
held_out 9997034/pure_gdn_untied 43.66s
held_out 9997023/reshead_soft_kv_s16_dense_mem_bottleneck 156.54s
held_out 9997034/reshead_soft_kv_s16_sparse 56.83s
held_out 9997034/reshead_soft_kv_s16_mem_bottleneck 103.66s
held_out 9997034/reshead_soft_kv_s16_dense_lm 134.67s
held_out 9997034/sup_inplace_s16_reshead 47.99s
held_out 9997045/pure_gdn_untied 43.57s
held_out 9997034/reshead_soft_kv_s16_dense_mem_bottleneck 157.26s
held_out 9997045/reshead_soft_kv_s16_sparse 56.10s
held_out 9997045/reshead_soft_kv_s16_mem_bottleneck 104.12s
held_out 9997045/reshead_soft_kv_s16_dense_lm 142.16s
held_out 9997045/sup_inplace_s16_reshead 47.55s
held_out 9997056/pure_gdn_untied 44.03s
held_out 9997045/reshead_soft_kv_s16_dense_mem_bottleneck 156.81s
held_out 9997056/reshead_soft_kv_s16_sparse 56.28s
held_out 9997056/reshead_soft_kv_s16_mem_bottleneck 103.75s
held_out 9997056/reshead_soft_kv_s16_dense_lm 142.19s
held_out 9997056/sup_inplace_s16_reshead 47.79s
held_out 9997067/pure_gdn_untied 43.86s
held_out 9997056/reshead_soft_kv_s16_dense_mem_bottleneck 156.52s
held_out 9997067/reshead_soft_kv_s16_sparse 56.11s
held_out 9997067/reshead_soft_kv_s16_mem_bottleneck 104.23s
held_out 9997067/reshead_soft_kv_s16_dense_lm 142.41s
held_out 9997067/sup_inplace_s16_reshead 47.83s
held_out 9997078/pure_gdn_untied 43.95s
held_out 9997067/reshead_soft_kv_s16_dense_mem_bottleneck 156.33s
held_out 9997078/reshead_soft_kv_s16_sparse 56.54s
held_out 9997078/reshead_soft_kv_s16_mem_bottleneck 104.29s
held_out 9997078/reshead_soft_kv_s16_dense_lm 140.88s
held_out 9997078/sup_inplace_s16_reshead 48.06s
held_out 9997078/reshead_soft_kv_s16_dense_mem_bottleneck 150.66s
Published /var/tmp/tmt-w59-dense-lm-mem-bottleneck-held-out/held_out.json after 2234.62s
Host wall seconds 2234.615
~~~

~~~text
Byte-for-byte reconstruction SHA-256 d78fc2bfe81f31eab850640fe19a167520f866b0fcc14a4cd556a653f4522ce9
Maximum absolute independent Student-t and Holm p-value error 1.19e-15
~~~

### Post-run verification on the clean freeze

~~~text
Root Wave 59 tests, umask 0077
................................................                         [100%]
48 passed in 12.85s
Nobody Wave 59 tests, umask 0077
................................................                         [100%]
48 passed in 12.75s
Root Wave 59 tests, umask 0022
................................................                         [100%]
48 passed in 12.90s
Nobody Wave 59 tests, umask 0022
................................................                         [100%]
48 passed in 13.09s
Root Wave 59 tests, umask 0177
................................................                         [100%]
48 passed in 12.82s
Nobody Wave 59 tests, umask 0177
................................................                         [100%]
48 passed in 12.76s
Root Wave 59 tests, umask 0277
................................................                         [100%]
48 passed in 12.77s
Nobody Wave 59 tests, umask 0277
................................................                         [100%]
48 passed in 12.74s
~~~

- Cross-family VPS Linux CPU audit (`VPS-AUDIT-CODEX-W59`, commit `b4bbd2ff`): 4808 passed in 1101.89s (0:18:21), 0 failures and 0 skips (with `test_optimizer_traces_once` `1 passed in 0.18s`); `48 passed` under `umask 0077` (17.79s) and `umask 0022` (17.53s). Followed by 4-file closure of `M1` exact-bool audit validation, `L1` post-publish deadline guard, and `L3` report wording.
