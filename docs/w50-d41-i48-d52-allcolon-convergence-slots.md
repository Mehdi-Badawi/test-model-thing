# Wave 50 · All-colon convergence and soft-KV capacity

The single locked run completed 48 cells on Host R WSL1 in 2,162.80 seconds. It used three workers at nice 10, Python 3.14.4, MLX 0.32.5 on CPU, and 1,125 updates per cell. The freeze was `0c41d0d181dee1ee1cad745e8a226444695b118a`, a direct child of Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`.

All twelve writes per episode use the same `:` delimiter syntax. Keys (`A–H`) and values (`W–Z`) use disjoint byte alphabets. “All-colon” refers to the removal of the `:` versus `;` delimiter cue.

The [episode generator](../src/tmt/runtime/w50_allcolon_convergence_slots.py#L221) inherits Wave 48’s 3-byte alignment grid. All 12 `K:V` bindings in an episode fall on one residue modulo 3 determined by the query lag (4,800/4,800 episodes per lag). The 12 unbound `W–Z` noise values are sampled across all three residues. This positional cue may aid write-offer filtering. Wave 53 tests the exchangeable zero-positional-cue setting.

## Development and freeze

The [preregistration](w50-d41-i48-d52-allcolon-convergence-slots-prereg.md) records every development calibration. The original seed-11 recipe scored 58.33% for supervised S8 and 81.77% for S16 and projected 2,093.42 seconds. It failed the 80% supervised gate and the 1,800-second limit. The first amendment lowered the supervised threshold to 50%, set a 70% seed-11 S16 requirement and a 2,400-second cap, and added a three-seed S16 stability check. That recipe averaged 69.53% with a 26.82% result on seed 33, failing the zero-collapse rule.

Run 4 replaced the separate seed-11 S16 threshold with the three-seed rule and retained the 50% supervised, six-arm prose, and 2,400-second runtime gates. Recall cross-entropy weight was 3.0 in all arms. Both soft arms used a −0.4 write-gate offset and the activation-only 0.05 marginal load penalty. The soft arms received zero address or salience labels. The supervised arm retained its two original teachers.

| Run 4 dev trial | LR | S16 seed 11 | S16 seed 22 | S16 seed 33 | S16 mean | Collapses | Seed-11 supervised S8 | Projected seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.003 | 89.06% | 68.75% | 68.49% | 75.43% | 0/3 | 32.03% | 2,144.17 |
| 2 (frozen) | 0.0035 | 89.32% | 72.40% | 100.00% | 87.24% | 0/3 | 52.86% | 2,031.16 |

Both trials met the prose and runtime criteria. Trial 2 met the strict rule and kept the optional bimodal gate disabled. All 18 untrained development cells met the 45% control ceiling, with maximum lag recall of 31.25%.

## Held-out results

The eight seeds each scored 128 four-choice probes at each lag of 16, 48, 80, and 128 bytes. Beyond-window recall averages the three longest lags, and a collapse is a seed below 40% on that metric. Overwrite columns pool revised queries across all four lags. Metrics in the summary tables give equal weight to each seed.

| Arm | 16 B | 48 B | 80 B | 128 B | Beyond-window mean ± SD | Range | Collapse rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure GDN | 25.88% | 26.07% | 25.10% | 25.29% | 25.49% ± 0.82% | 24.74%–27.08% | 8/8 (100.0%) |
| Global | 54.00% | 52.83% | 53.81% | 50.98% | 52.54% ± 29.54% | 24.48%–90.10% | 4/8 (50.0%) |
| Hard S8 | 26.66% | 26.76% | 27.64% | 27.25% | 27.21% ± 3.87% | 24.48%–36.20% | 8/8 (100.0%) |
| Ortho S8 | 76.66% | 75.49% | 70.70% | 72.27% | 72.82% ± 21.60% | 33.59%–100.00% | 1/8 (12.5%) |
| Ortho S16 | 88.09% | 84.47% | 79.79% | 75.29% | 79.85% ± 18.90% | 48.18%–100.00% | 0/8 (0.0%) |
| Sup S8 | 43.75% | 41.41% | 38.57% | 36.52% | 38.83% ± 13.89% | 25.52%–66.41% | 5/8 (62.5%) |

| Arm | Latest of four | Stale of four | Latest of two | Prose BPB | Unigram gain | Bigram gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure GDN | 25.73% | 25.05% | 49.17% | 3.466170 | +1.383359 | +0.618095 |
| Global | 46.68% | 26.37% | 60.40% | 3.650740 | +1.198789 | +0.433525 |
| Hard S8 | 27.20% | 24.37% | 51.46% | 3.595593 | +1.253936 | +0.488672 |
| Ortho S8 | 74.17% | 10.30% | 82.67% | 3.541546 | +1.307983 | +0.542719 |
| Ortho S16 | 81.10% | 8.64% | 86.91% | 3.551667 | +1.297862 | +0.532598 |
| Sup S8 | 40.19% | 24.07% | 59.28% | 3.580540 | +1.268988 | +0.503725 |

The held-out prose contained 3,363 scored transitions. The unigram and contextual bigram references were 4.849528671 and 4.084264981 BPB. Joint recall/prose passes were Ortho S8, Ortho S16.

| Arm | Backbone params | Total params | Attention/KV bytes | Recurrent bytes | Stream tokens/s | Max untrained lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure GDN | 2,572 | 15,213 | 0 | 384 | 387.6 | 32.03% |
| Global | 2,545 | 15,186 | 20,580 | 288 | 439.4 | 33.59% |
| Hard S8 | 2,594 | 15,235 | 888 | 240 | 227.4 | 31.25% |
| Ortho S8 | 2,595 | 15,236 | 768 | 240 | 298.2 | 28.91% |
| Ortho S16 | 2,595 | 15,236 | 1,536 | 240 | 321.5 | 29.69% |
| Sup S8 | 2,594 | 15,235 | 888 | 240 | 244.4 | 30.47% |

Backbone spread was 1.9646% and total spread was 0.3293%. Counts include the two orthogonal readers’ trainable temperatures and global attention’s trainable output scale.

| Seed | Pure GDN | Global | Hard S8 | Ortho S8 | Ortho S16 | Sup S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9931001 | 24.74% | 90.10% | 25.26% | 68.75% | 70.31% | 42.19% |
| 9931012 | 24.74% | 31.77% | 27.34% | 33.59% | 59.64% | 27.34% |
| 9931023 | 27.08% | 40.89% | 24.48% | 69.79% | 100.00% | 25.52% |
| 9931034 | 25.52% | 25.00% | 25.00% | 100.00% | 89.84% | 66.41% |
| 9931045 | 26.30% | 24.48% | 28.39% | 78.91% | 99.74% | 33.59% |
| 9931056 | 25.00% | 35.42% | 25.00% | 100.00% | 89.58% | 35.42% |
| 9931067 | 25.26% | 84.38% | 26.04% | 72.40% | 81.51% | 50.78% |
| 9931078 | 25.26% | 88.28% | 36.20% | 59.11% | 48.18% | 29.43% |

## Registered contrasts

Tests are paired and two-sided over eight seeds (df = 7). Holm adjusts all 96 recall tests together and all 12 prose tests together. Recall differences are percentage points and prose differences are BPB. Positive recall differences favor the left arm, and negative prose differences favor the left arm.

- Ortho S8 reached 72.82%. The 60% threshold was met, the 75% threshold was missed, and the registered supported-break criterion was met.
- Ortho S16 reached 79.85%. The 60% threshold was met, the 75% threshold was met, and the registered supported-break criterion was met.
- The S16 minus S8 beyond-window contrast was +7.03 percentage points (raw p = 0.282846141, Holm p = 1). This contrast changes capacity and routing geometry together.

### Recall family

| Metric | Left | Right | Difference (pp) | 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| recall@16 | Ortho S8 | Hard S8 | +50.0000 | [+30.7826, +69.2174] | 0.00046648573941 | 0.0321875160193 |
| recall@16 | Ortho S16 | Ortho S8 | +11.4258 | [+0.7966, +22.0549] | 0.0385597829165 | 1 |
| recall@16 | Ortho S16 | Hard S8 | +61.4258 | [+47.8687, +74.9828] | 1.35553431021e-05 | 0.0012742022516 |
| recall@16 | Hard S8 | Pure GDN | +0.7812 | [-4.2417, +5.8042] | 0.723902460823 | 1 |
| recall@16 | Ortho S8 | Pure GDN | +50.7812 | [+33.5431, +68.0194] | 0.000218081142057 | 0.0178826536487 |
| recall@16 | Ortho S16 | Pure GDN | +62.2070 | [+51.9395, +72.4746] | 1.92085291006e-06 | 0.000184401879366 |
| recall@16 | Global | Pure GDN | +28.1250 | [+1.2655, +54.9845] | 0.0424557588517 | 1 |
| recall@16 | Ortho S8 | Global | +22.6562 | [-12.4089, +57.7214] | 0.170396902586 | 1 |
| recall@16 | Ortho S16 | Global | +34.0820 | [+1.8269, +66.3372] | 0.0410790096587 | 1 |
| recall@16 | Sup S8 | Ortho S8 | -32.9102 | [-47.5125, -18.3078] | 0.0010882712087 | 0.0555018316439 |
| recall@16 | Sup S8 | Ortho S16 | -44.3359 | [-57.1574, -31.5144] | 7.9258992729e-05 | 0.00673701438197 |
| recall@16 | Sup S8 | Hard S8 | +17.0898 | [+1.2657, +32.9140] | 0.0378949054304 | 1 |
| recall@48 | Ortho S8 | Hard S8 | +48.7305 | [+30.4394, +67.0216] | 0.000404262514033 | 0.0299154260384 |
| recall@48 | Ortho S16 | Ortho S8 | +8.9844 | [-3.3884, +21.3572] | 0.129673274077 | 1 |
| recall@48 | Ortho S16 | Hard S8 | +57.7148 | [+41.8599, +73.5697] | 5.69487329579e-05 | 0.0050114885003 |
| recall@48 | Hard S8 | Pure GDN | +0.6836 | [-4.3809, +5.7481] | 0.75890931691 | 1 |
| recall@48 | Ortho S8 | Pure GDN | +49.4141 | [+32.0220, +66.8062] | 0.000272810979891 | 0.0215520674114 |
| recall@48 | Ortho S16 | Pure GDN | +58.3984 | [+45.6246, +71.1723] | 1.27715990745e-05 | 0.00121330191208 |
| recall@48 | Global | Pure GDN | +26.7578 | [+0.3820, +53.1336] | 0.0475448672679 | 1 |
| recall@48 | Ortho S8 | Global | +22.6562 | [-12.0033, +57.3158] | 0.166093923936 | 1 |
| recall@48 | Ortho S16 | Global | +31.6406 | [-3.5806, +66.8618] | 0.0712742464647 | 1 |
| recall@48 | Sup S8 | Ortho S8 | -34.0820 | [-48.3102, -19.8538] | 0.000763144265283 | 0.0451326561497 |
| recall@48 | Sup S8 | Ortho S16 | -43.0664 | [-59.2635, -26.8693] | 0.000409150571511 | 0.0299154260384 |
| recall@48 | Sup S8 | Hard S8 | +14.6484 | [+0.6979, +28.5990] | 0.0420303202619 | 1 |
| recall@80 | Ortho S8 | Hard S8 | +43.0664 | [+21.6121, +64.5207] | 0.00209165921155 | 0.0988445358044 |
| recall@80 | Ortho S16 | Ortho S8 | +9.0820 | [-5.3672, +23.5312] | 0.180793599075 | 1 |
| recall@80 | Ortho S16 | Hard S8 | +52.1484 | [+33.0559, +71.2410] | 0.000347422473587 | 0.026056685519 |
| recall@80 | Hard S8 | Pure GDN | +2.5391 | [-1.9284, +7.0066] | 0.220901375999 | 1 |
| recall@80 | Ortho S8 | Pure GDN | +45.6055 | [+26.8342, +64.3767] | 0.000702046785698 | 0.0435269007133 |
| recall@80 | Ortho S16 | Pure GDN | +54.6875 | [+39.2274, +70.1476] | 6.85081458918e-05 | 0.00591988107514 |
| recall@80 | Global | Pure GDN | +28.7109 | [+3.2642, +54.1577] | 0.0320952304239 | 1 |
| recall@80 | Ortho S8 | Global | +16.8945 | [-19.2050, +52.9940] | 0.305023385658 | 1 |
| recall@80 | Ortho S16 | Global | +25.9766 | [-11.4586, +63.4117] | 0.144837760751 | 1 |
| recall@80 | Sup S8 | Ortho S8 | -32.1289 | [-48.0299, -16.2279] | 0.00201723542458 | 0.0988445358044 |
| recall@80 | Sup S8 | Ortho S16 | -41.2109 | [-59.1039, -23.3180] | 0.000959896359343 | 0.0499186910931 |
| recall@80 | Sup S8 | Hard S8 | +10.9375 | [-3.9318, +25.8068] | 0.125526702007 | 1 |
| recall@128 | Ortho S8 | Hard S8 | +45.0195 | [+25.7580, +64.2811] | 0.000881226155224 | 0.0490188952024 |
| recall@128 | Ortho S16 | Ortho S8 | +3.0273 | [-13.8371, +19.8918] | 0.683960489366 | 1 |
| recall@128 | Ortho S16 | Hard S8 | +48.0469 | [+28.1471, +67.9466] | 0.000728353696307 | 0.0444295754747 |
| recall@128 | Hard S8 | Pure GDN | +1.9531 | [-0.3094, +4.2157] | 0.08056513483 | 1 |
| recall@128 | Ortho S8 | Pure GDN | +46.9727 | [+29.0467, +64.8986] | 0.00044690532732 | 0.0317302782397 |
| recall@128 | Ortho S16 | Pure GDN | +50.0000 | [+31.8962, +68.1038] | 0.000324623354637 | 0.024995998307 |
| recall@128 | Global | Pure GDN | +25.6836 | [+2.5430, +48.8242] | 0.0341860124267 | 1 |
| recall@128 | Ortho S8 | Global | +21.2891 | [-10.9506, +53.5287] | 0.162387000795 | 1 |
| recall@128 | Ortho S16 | Global | +24.3164 | [-11.7316, +60.3644] | 0.154725865179 | 1 |
| recall@128 | Sup S8 | Ortho S8 | -35.7422 | [-50.6269, -20.8575] | 0.000752210935828 | 0.0451326561497 |
| recall@128 | Sup S8 | Ortho S16 | -38.7695 | [-57.9582, -19.5809] | 0.00201790571508 | 0.0988445358044 |
| recall@128 | Sup S8 | Hard S8 | +9.2773 | [-2.0593, +20.6140] | 0.0942130373917 | 1 |
| beyond_window | Ortho S8 | Hard S8 | +45.6055 | [+26.0730, +65.1379] | 0.000886562433538 | 0.0490188952024 |
| beyond_window | Ortho S16 | Ortho S8 | +7.0312 | [-7.2618, +21.3243] | 0.282846141261 | 1 |
| beyond_window | Ortho S16 | Hard S8 | +52.6367 | [+34.4895, +70.7840] | 0.000240101514544 | 0.0194482226781 |
| beyond_window | Hard S8 | Pure GDN | +1.7253 | [-1.6614, +5.1120] | 0.267504027558 | 1 |
| beyond_window | Ortho S8 | Pure GDN | +47.3307 | [+29.3864, +65.2751] | 0.000429519984696 | 0.0309254388981 |
| beyond_window | Ortho S16 | Pure GDN | +54.3620 | [+39.0101, +69.7138] | 6.80446100591e-05 | 0.00591988107514 |
| beyond_window | Global | Pure GDN | +27.0508 | [+2.0963, +52.0052] | 0.0373730016952 | 1 |
| beyond_window | Ortho S8 | Global | +20.2799 | [-13.9826, +54.5425] | 0.204351101774 | 1 |
| beyond_window | Ortho S16 | Global | +27.3112 | [-8.8756, +63.4980] | 0.117493844453 | 1 |
| beyond_window | Sup S8 | Ortho S8 | -33.9844 | [-48.6916, -19.2771] | 0.000941862096096 | 0.0499186910931 |
| beyond_window | Sup S8 | Ortho S16 | -41.0156 | [-58.5440, -23.4873] | 0.000875337414329 | 0.0490188952024 |
| beyond_window | Sup S8 | Hard S8 | +11.6211 | [-1.4655, +24.7077] | 0.0738910112026 | 1 |
| overwrite_latest | Ortho S8 | Hard S8 | +46.9727 | [+28.3318, +65.6136] | 0.00056520262963 | 0.0367381709259 |
| overwrite_latest | Ortho S16 | Ortho S8 | +6.9336 | [-6.1674, +20.0346] | 0.250966025489 | 1 |
| overwrite_latest | Ortho S16 | Hard S8 | +53.9062 | [+38.0348, +69.7777] | 8.89061351519e-05 | 0.00746811535276 |
| overwrite_latest | Hard S8 | Pure GDN | +1.4648 | [-2.4257, +5.3554] | 0.402859893392 | 1 |
| overwrite_latest | Ortho S8 | Pure GDN | +48.4375 | [+31.2215, +65.6535] | 0.000289744988686 | 0.0226001091175 |
| overwrite_latest | Ortho S16 | Pure GDN | +55.3711 | [+41.7871, +68.9551] | 2.72537007694e-05 | 0.00250734047078 |
| overwrite_latest | Global | Pure GDN | +20.9473 | [-1.0437, +42.9382] | 0.0589891398341 | 1 |
| overwrite_latest | Ortho S8 | Global | +27.4902 | [-3.1015, +58.0820] | 0.071205323186 | 1 |
| overwrite_latest | Ortho S16 | Global | +34.4238 | [+3.1409, +65.7067] | 0.0353199703569 | 1 |
| overwrite_latest | Sup S8 | Ortho S8 | -33.9844 | [-47.6179, -20.3509] | 0.000602930104288 | 0.0379845965701 |
| overwrite_latest | Sup S8 | Ortho S16 | -40.9180 | [-56.7093, -25.1266] | 0.000478148189433 | 0.0325140768815 |
| overwrite_latest | Sup S8 | Hard S8 | +12.9883 | [-0.2699, +26.2465] | 0.0536714773837 | 1 |
| overwrite_stale | Ortho S8 | Hard S8 | -14.0625 | [-20.0129, -8.1121] | 0.000826022944299 | 0.0475247016792 |
| overwrite_stale | Ortho S16 | Ortho S8 | -1.6602 | [-7.2481, +3.9278] | 0.505038383655 | 1 |
| overwrite_stale | Ortho S16 | Hard S8 | -15.7227 | [-19.9869, -11.4584] | 5.24208955595e-05 | 0.0046654597048 |
| overwrite_stale | Hard S8 | Pure GDN | -0.6836 | [-2.4006, +1.0334] | 0.377826069377 | 1 |
| overwrite_stale | Ortho S8 | Pure GDN | -14.7461 | [-20.5191, -8.9731] | 0.000521103296713 | 0.0349139208798 |
| overwrite_stale | Ortho S16 | Pure GDN | -16.4062 | [-20.5408, -12.2717] | 3.25011501349e-05 | 0.00295760466228 |
| overwrite_stale | Global | Pure GDN | +1.3184 | [-4.2564, +6.8932] | 0.593457598664 | 1 |
| overwrite_stale | Ortho S8 | Global | -16.0645 | [-23.9746, -8.1543] | 0.00196120151714 | 0.0980600758571 |
| overwrite_stale | Ortho S16 | Global | -17.7246 | [-25.2143, -10.2349] | 0.000819391408262 | 0.0475247016792 |
| overwrite_stale | Sup S8 | Ortho S8 | +13.7695 | [+8.3505, +19.1886] | 0.000537758698661 | 0.0354920741116 |
| overwrite_stale | Sup S8 | Ortho S16 | +15.4297 | [+10.4955, +20.3639] | 0.00015013679666 | 0.0124613541228 |
| overwrite_stale | Sup S8 | Hard S8 | -0.2930 | [-4.3069, +3.7209] | 0.867858025102 | 1 |
| overwrite_pair | Ortho S8 | Hard S8 | +31.2012 | [+19.8542, +42.5481] | 0.000333472326299 | 0.0253438967987 |
| overwrite_pair | Ortho S16 | Ortho S8 | +4.2480 | [-3.8298, +12.3259] | 0.253702229276 | 1 |
| overwrite_pair | Ortho S16 | Hard S8 | +35.4492 | [+26.5044, +44.3940] | 3.27704451536e-05 | 0.00295760466228 |
| overwrite_pair | Hard S8 | Pure GDN | +2.2949 | [+0.7004, +3.8894] | 0.0113904666944 | 0.521622448028 |
| overwrite_pair | Ortho S8 | Pure GDN | +33.4961 | [+21.9451, +45.0471] | 0.000240451175508 | 0.0194482226781 |
| overwrite_pair | Ortho S16 | Pure GDN | +37.7441 | [+29.1606, +46.3277] | 1.65323715623e-05 | 0.0015375105553 |
| overwrite_pair | Global | Pure GDN | +11.2305 | [-1.3387, +23.7997] | 0.0724909285148 | 1 |
| overwrite_pair | Ortho S8 | Global | +22.2656 | [+2.8660, +41.6653] | 0.0300267693799 | 1 |
| overwrite_pair | Ortho S16 | Global | +26.5137 | [+8.1099, +44.9174] | 0.0113396184354 | 0.521622448028 |
| overwrite_pair | Sup S8 | Ortho S8 | -23.3887 | [-32.7165, -14.0609] | 0.00058216455805 | 0.0372585317152 |
| overwrite_pair | Sup S8 | Ortho S16 | -27.6367 | [-38.1997, -17.0737] | 0.000451050198803 | 0.0317302782397 |
| overwrite_pair | Sup S8 | Hard S8 | +7.8125 | [+0.1378, +15.4872] | 0.0469740488437 | 1 |

### Prose family

| Left | Right | Difference (BPB) | 95% CI (BPB) | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Ortho S8 | Hard S8 | -0.054047 | [-0.079154, -0.028940] | 0.00141472101297 | 0.0113177681038 |
| Ortho S16 | Ortho S8 | +0.010121 | [-0.032720, +0.052963] | 0.593819522402 | 0.593819522402 |
| Ortho S16 | Hard S8 | -0.043926 | [-0.076455, -0.011397] | 0.0152116287227 | 0.0760581436133 |
| Hard S8 | Pure GDN | +0.129423 | [+0.094692, +0.164154] | 4.89376108108e-05 | 0.000587251329729 |
| Ortho S8 | Pure GDN | +0.075376 | [+0.035954, +0.114798] | 0.00272798948912 | 0.0190694763946 |
| Ortho S16 | Pure GDN | +0.085497 | [+0.040794, +0.130201] | 0.00272421091352 | 0.0190694763946 |
| Global | Pure GDN | +0.184570 | [+0.134160, +0.234981] | 5.4854196492e-05 | 0.000603396161413 |
| Ortho S8 | Global | -0.109194 | [-0.143782, -0.074606] | 0.000141395566932 | 0.00141395566932 |
| Ortho S16 | Global | -0.099073 | [-0.131877, -0.066269] | 0.000186743557899 | 0.00168069202109 |
| Sup S8 | Ortho S8 | +0.038995 | [+0.000472, +0.077517] | 0.0479156512152 | 0.191662604861 |
| Sup S8 | Ortho S16 | +0.028873 | [-0.001183, +0.058930] | 0.0573475498051 | 0.191662604861 |
| Sup S8 | Hard S8 | -0.015053 | [-0.041200, +0.011095] | 0.215620744079 | 0.431241488158 |

## Precision, verification, and digests

Model weights, scans, logits, and floating-point stream state use MLX float32. Hard-bank ranks and positions use int32. Sequence and streaming reduction order can differ. The tested initial absolute error is below 1e-5, with a perturbed tolerance of 1e-5 + 2e-6 × maximum absolute logit. Future-token causality is exact within its float32 path. BPB conversion, paired Student-t calculations, and Holm adjustment use binary64 over journal scalars. Model loss is reduced in float32 before recording.

The independent audit reproduced the published JSON byte for byte and verified all 108 tests. The maximum absolute raw or Holm p-value error was `1.77e-13`. The six-arm targeted suite passed 188 cases under each of umasks 0077 and 0022 before freeze and after the held-out run.

The VPS Linux CPU full suite finished with 2,535 passed in 861.98s (0:14:21). The targeted suite finished with 188 passed under `umask 0077` (26.78s) and 188 passed under `umask 0022` (49.78s). The Host R WSL1 `test_optimizer_traces_once` failure also occurred on clean Showcase `3c28e2cd` (20 calls versus an expected maximum of two) and did not reproduce on VPS Linux.

| Artifact | SHA-256 |
| --- | --- |
| `run4-controls.json` | `011707ccade634236b7b3f58f2c74bfd71a2380b6832f867de27306411051dee` |
| `run4-trial2-dev.json` | `428fb4c966a2d6cc277479e1fe8db098b218f3f9388b6fe75ef5a86e954b4aa9` |
| `run4-trial2-stability.json` | `b3f5928a18caa1b2eea63e378c52a4b13963adbf508c237d02fca97c786f51dc` |
| `held_out_w50.lock` | `3b52ecd818ba066ea441c9fdaa5ade1d1aeb60b7b6eff642601bb9a219632e2d` |
| `held_out.rows.jsonl` | `554801261f9118ea30a7d60abba03ddab95a2a976630232ad553d3baba56f382` |
| `held_out.json` | `de942e52cc1e4a1fdc55f816c93a52d6f12379c7fd3db4005a65585b4c19fa1e` |
| `run4-audit.log` | `d9f01eb31fd3ce3d2572b91211532274917e5a0129d6b39b8700eed2916aef4e` |
| Training corpus | `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6` |
| Scoring corpus | `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba` |
| `docs/w50-d41-i48-d52-allcolon-convergence-slots-prereg.md` (freeze blob) | `3050f72760662e1e9bd3018966863d0c49bf09aed2132de5311144af41ba7b16` |
| `scripts/run_w50_allcolon_convergence_slots.py` (freeze blob) | `5a62ee5504256e689cce13c1cdb5f5c6661376c15a873553105a68b6ea0f659e` |
| `src/tmt/model/w50_allcolon_convergence_slots.py` (freeze blob) | `44eaaf5703cb34ddeb5adafb0e084528d58b070bf8cd3d3a093f45427df89375` |
| `src/tmt/runtime/w50_allcolon_convergence_slots.py` (freeze blob) | `299df750af7284885245be4c3f951e4bb91d7c270d4800b46b93515aff1f5865` |
| `test/runtime/test_w50_allcolon_convergence_slots.py` (freeze blob) | `052ececbeeaf08f49e5060fb7f749ca6002e65a2cf1741666844d015af915c5c` |

| Corpus document | Normalized records | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `docs/w26-d51-diffusion-blocks-recurrent.md` | 2 | 173 | `36e4b325576323cf34c5bab5abcb64bca398fb6a77483d5cb95f7c96fb471e46` |
| `docs/w27-d51-unequal-blocks-hnet.md` | 3 | 1584 | `923a49fd5b30985b002a467da9aeaf2bedc3b567bfcdde8623f3862bf9b1314b` |
| `docs/w28-d41-decoupled-tied-head.md` | 4 | 2139 | `531c15a02ccc426a10b619003acae05e6d4ec2487387403729097a9c8e9ead39` |
| `docs/w29-i48-d52-content-addressed-kv-swa.md` | 6 | 2107 | `0e1a1ad3184f06fb89c6d1e1cfa5a69cddc8467c884bebd7852ff5e9f7489ea4` |
| `docs/w30-d52-salience-kv-overload-multibind.md` | 6 | 2094 | `e52df0745c3926f8d3a6b89e478a645ee428c67bc73115d5941f18c73129efe3` |
| `docs/w31-d41-partial-vocab-high-power.md` | 14 | 4941 | `8df11b2671779b4e89aca27b14c10dec77499be9f61e478818a483cff72be3c9` |
| `docs/w33-d52-nonadjacent-layout-generalization.md` | 17 | 6734 | `049a16f79920e20b5f3a710b263af319bdd05168d136bbf0b7bb7d5e41e408ee` |
| `docs/w36-d49-hard-span-kv-starvation.md` | 12 | 4156 | `c9cdda0d6e5dc22975ec97160c73d9a37ca6d611b6e78ec5c53ea89ba897bedb` |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

Overlap filtering excluded 1 candidate scoring records.
