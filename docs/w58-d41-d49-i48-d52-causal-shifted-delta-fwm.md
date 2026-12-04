# Wave 58 · D#41 × D#49 × I#48 × D#52

The shifted-key, tied-query delta fast-weight memory with curriculum and regularization **failed the preregistered joint criterion** on eight new held-out seeds. Its beyond-window mean was **25.37%** with **8/8** seeds below 40%.

The primary comparisons are paired by seed with seven degrees of freedom. The recall p-values are adjusted across 72 tests. Prose values below are the one-sided paired 90% upper bounds.

| Comparator | Recall gain (pp) | Raw p | Holm p | 90% prose BPB upper | Recall gate | Prose gate |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | -0.4345 | 0.14822487931185963 | 1.0 | -0.101165 | Fail | Pass |
| `reshead_soft_kv_s16` | +0.4171 | 0.2782366086674113 | 1.0 | +0.041536 | Fail | Pass |

At the fixed schedule, shifted/tied recall was 25.15% versus 25.32% for the same-step baseline (-0.1645 points, Holm-adjusted p = 1).

The oracle was +74.6311 percentage points ahead of the primary arm in beyond-window recall. The primary-versus-shifted contrast bundles curriculum with write-sparsity and retention regularization. The shifted-versus-same contrast bundles key timing with query tying. The slot baseline uses the capped Wave 58 implementation.

## Held-out arm means

| Arm | 16–24 | 25–64 | 65–104 | 105–156 | 25–156 | Latest-4 | Stale-4 | Latest-2 | Prose BPB | <40% seeds | Associative bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 24.02% | 26.33% | 25.45% | 25.40% | 25.80% | 25.90% | 25.59% | 49.95% | 3.577001 | 8 | 0 |
| `reshead_soft_kv_s16` | 22.95% | 24.97% | 24.56% | 25.35% | 24.95% | 24.58% | 24.39% | 50.22% | 3.414388 | 8 | 1528 |
| `reshead_delta_fwm_same` | 21.70% | 26.14% | 24.40% | 25.10% | 25.32% | 25.05% | 25.85% | 50.07% | 3.442895 | 8 | 569 |
| `reshead_delta_fwm_shifted` | 23.33% | 25.96% | 23.93% | 25.22% | 25.15% | 24.80% | 25.42% | 50.27% | 3.404098 | 8 | 569 |
| `reshead_delta_fwm_shifted_curr` | 24.77% | 24.88% | 25.38% | 25.95% | 25.37% | 25.07% | 24.39% | 50.51% | 3.428638 | 8 | 569 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 3.401227 | 0 | 1536 |

The eight-document training-only refit produced 768 merges, vocabulary 1,025, and merge digest `cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac`. Held-out prose included 1,463 targets across 11 paragraphs and 3,374 bytes. The byte-unigram baseline was 4.864044087 BPB and the boundary-aware bigram baseline was 4.089213425 BPB.

## Per-seed scores

Recall entries are exact correct/total counts. NLL is in nats over the full held-out prose corpus.

| Seed | Arm | 16–24 | 25–64 | 65–104 | 105–156 | 25–156 | Latest-4 | Stale-4 | Latest-2 | NLL (nats) | Prose BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9996001 | `pure_gdn_untied` | 36/98 | 98/378 | 64/270 | 67/278 | 229/926 | 130/512 | 143/512 | 248/512 | 8552.684066772461 | 3.6570583548970603 |
| 9996001 | `reshead_soft_kv_s16` | 29/98 | 92/378 | 57/270 | 71/278 | 220/926 | 126/512 | 137/512 | 247/512 | 7914.58854675293 | 3.3842138847294128 |
| 9996001 | `reshead_delta_fwm_same` | 32/98 | 91/378 | 63/270 | 74/278 | 228/926 | 132/512 | 125/512 | 255/512 | 8017.100128173828 | 3.428047005698475 |
| 9996001 | `reshead_delta_fwm_shifted` | 30/98 | 93/378 | 59/270 | 71/278 | 223/926 | 127/512 | 139/512 | 241/512 | 7805.346588134766 | 3.337502909046122 |
| 9996001 | `reshead_delta_fwm_shifted_curr` | 36/98 | 88/378 | 64/270 | 83/278 | 235/926 | 121/512 | 150/512 | 245/512 | 7992.793075561523 | 3.417653507102625 |
| 9996001 | `sup_inplace_s16_reshead` | 98/98 | 378/378 | 270/270 | 278/278 | 926/926 | 512/512 | 0/512 | 512/512 | 8079.916763305664 | 3.4549068895129476 |
| 9996012 | `pure_gdn_untied` | 20/95 | 104/388 | 73/283 | 71/258 | 248/929 | 133/512 | 149/512 | 244/512 | 8208.468887329102 | 3.5098747353411506 |
| 9996012 | `reshead_soft_kv_s16` | 15/95 | 89/388 | 74/283 | 61/258 | 224/929 | 117/512 | 117/512 | 256/512 | 7811.529388427734 | 3.3401466243162683 |
| 9996012 | `reshead_delta_fwm_same` | 13/95 | 103/388 | 67/283 | 64/258 | 234/929 | 125/512 | 135/512 | 260/512 | 8103.593948364258 | 3.465031061850305 |
| 9996012 | `reshead_delta_fwm_shifted` | 19/95 | 113/388 | 68/283 | 56/258 | 237/929 | 128/512 | 139/512 | 266/512 | 8005.526260375977 | 3.423098113678361 |
| 9996012 | `reshead_delta_fwm_shifted_curr` | 21/95 | 103/388 | 70/283 | 67/258 | 240/929 | 135/512 | 110/512 | 267/512 | 7767.8388671875 | 3.3214649117118995 |
| 9996012 | `sup_inplace_s16_reshead` | 95/95 | 388/388 | 283/283 | 258/258 | 929/929 | 512/512 | 0/512 | 512/512 | 8047.266983032227 | 3.440946108218756 |
| 9996023 | `pure_gdn_untied` | 21/109 | 93/353 | 72/285 | 70/277 | 235/915 | 131/512 | 136/512 | 253/512 | 8436.398330688477 | 3.607335517086009 |
| 9996023 | `reshead_soft_kv_s16` | 26/109 | 89/353 | 69/285 | 70/277 | 228/915 | 124/512 | 125/512 | 260/512 | 8079.930480957031 | 3.4549127550694387 |
| 9996023 | `reshead_delta_fwm_same` | 21/109 | 108/353 | 69/285 | 75/277 | 252/915 | 136/512 | 151/512 | 250/512 | 8006.616439819336 | 3.423564265568288 |
| 9996023 | `reshead_delta_fwm_shifted` | 18/109 | 78/353 | 75/285 | 78/277 | 231/915 | 118/512 | 123/512 | 258/512 | 7792.480743408203 | 3.3320015781676817 |
| 9996023 | `reshead_delta_fwm_shifted_curr` | 19/109 | 80/353 | 80/285 | 80/277 | 240/915 | 128/512 | 125/512 | 256/512 | 7918.661880493164 | 3.3859556092068646 |
| 9996023 | `sup_inplace_s16_reshead` | 109/109 | 353/353 | 285/285 | 277/277 | 915/915 | 512/512 | 0/512 | 512/512 | 7833.729522705078 | 3.3496392217166813 |
| 9996034 | `pure_gdn_untied` | 22/92 | 97/381 | 86/296 | 57/255 | 240/932 | 131/512 | 119/512 | 257/512 | 8353.336349487305 | 3.5718188874578694 |
| 9996034 | `reshead_soft_kv_s16` | 21/92 | 97/381 | 80/296 | 58/255 | 235/932 | 128/512 | 118/512 | 261/512 | 8082.949996948242 | 3.456203875622611 |
| 9996034 | `reshead_delta_fwm_same` | 21/92 | 96/381 | 80/296 | 57/255 | 233/932 | 127/512 | 119/512 | 259/512 | 7994.349624633789 | 3.418319074864171 |
| 9996034 | `reshead_delta_fwm_shifted` | 21/92 | 97/381 | 80/296 | 58/255 | 235/932 | 128/512 | 118/512 | 253/512 | 8121.144332885742 | 3.4725354639590305 |
| 9996034 | `reshead_delta_fwm_shifted_curr` | 24/92 | 95/381 | 73/296 | 66/255 | 234/932 | 132/512 | 126/512 | 250/512 | 7990.046142578125 | 3.4164789408332696 |
| 9996034 | `sup_inplace_s16_reshead` | 92/92 | 381/381 | 296/296 | 255/255 | 932/932 | 512/512 | 0/512 | 512/512 | 8037.061233520508 | 3.436582212483987 |
| 9996045 | `pure_gdn_untied` | 25/110 | 98/367 | 68/292 | 66/255 | 232/914 | 130/512 | 130/512 | 266/512 | 8339.074661254883 | 3.565720705214947 |
| 9996045 | `reshead_soft_kv_s16` | 25/110 | 95/367 | 66/292 | 70/255 | 231/914 | 128/512 | 133/512 | 267/512 | 7770.552520751953 | 3.32262524797157 |
| 9996045 | `reshead_delta_fwm_same` | 25/110 | 95/367 | 66/292 | 70/255 | 231/914 | 128/512 | 133/512 | 262/512 | 7859.509033203125 | 3.3606623313646 |
| 9996045 | `reshead_delta_fwm_shifted` | 25/110 | 95/367 | 65/292 | 70/255 | 230/914 | 128/512 | 134/512 | 262/512 | 8005.101776123047 | 3.4229166076538684 |
| 9996045 | `reshead_delta_fwm_shifted_curr` | 30/110 | 97/367 | 63/292 | 66/255 | 226/914 | 129/512 | 114/512 | 267/512 | 7812.964920043945 | 3.340760445994913 |
| 9996045 | `sup_inplace_s16_reshead` | 110/110 | 367/367 | 292/292 | 255/255 | 914/914 | 512/512 | 0/512 | 512/512 | 7951.413650512695 | 3.399960000489471 |
| 9996056 | `pure_gdn_untied` | 28/105 | 96/370 | 75/292 | 59/257 | 230/919 | 129/512 | 117/512 | 263/512 | 8395.353256225586 | 3.589784976072218 |
| 9996056 | `reshead_soft_kv_s16` | 28/105 | 96/370 | 74/292 | 58/257 | 228/919 | 128/512 | 117/512 | 259/512 | 7867.46452331543 | 3.3640640344270962 |
| 9996056 | `reshead_delta_fwm_same` | 28/105 | 96/370 | 74/292 | 58/257 | 228/919 | 128/512 | 117/512 | 271/512 | 8255.305557250977 | 3.5299017156102797 |
| 9996056 | `reshead_delta_fwm_shifted` | 28/105 | 96/370 | 73/292 | 58/257 | 227/919 | 128/512 | 117/512 | 271/512 | 8013.483840942383 | 3.42650071060208 |
| 9996056 | `reshead_delta_fwm_shifted_curr` | 24/105 | 96/370 | 77/292 | 57/257 | 230/919 | 129/512 | 128/512 | 257/512 | 8050.130813598633 | 3.442170658946705 |
| 9996056 | `sup_inplace_s16_reshead` | 105/105 | 370/370 | 292/292 | 257/257 | 919/919 | 512/512 | 0/512 | 512/512 | 7856.707077026367 | 3.359464237623937 |
| 9996067 | `pure_gdn_untied` | 22/97 | 112/390 | 75/292 | 60/245 | 247/927 | 146/512 | 119/512 | 261/512 | 8317.299682617188 | 3.5564099009185433 |
| 9996067 | `reshead_soft_kv_s16` | 24/97 | 93/390 | 78/292 | 66/245 | 237/927 | 129/512 | 114/512 | 260/512 | 8244.539184570312 | 3.525298101954454 |
| 9996067 | `reshead_delta_fwm_same` | 17/97 | 100/390 | 73/292 | 54/245 | 227/927 | 122/512 | 139/512 | 248/512 | 8184.21516418457 | 3.499504039993282 |
| 9996067 | `reshead_delta_fwm_shifted` | 29/97 | 109/390 | 61/292 | 62/245 | 232/927 | 130/512 | 133/512 | 260/512 | 7947.019577026367 | 3.3980811302974057 |
| 9996067 | `reshead_delta_fwm_shifted_curr` | 19/97 | 100/390 | 75/292 | 62/245 | 237/927 | 128/512 | 125/512 | 263/512 | 8301.447219848633 | 3.549631516383253 |
| 9996067 | `sup_inplace_s16_reshead` | 97/97 | 390/390 | 292/292 | 245/245 | 927/927 | 512/512 | 0/512 | 512/512 | 7730.330429077148 | 3.3054266077245567 |
| 9996078 | `pure_gdn_untied` | 22/115 | 90/364 | 72/287 | 79/258 | 241/909 | 131/512 | 135/512 | 254/512 | 8321.026580810547 | 3.55800349236533 |
| 9996078 | `reshead_soft_kv_s16` | 20/115 | 95/364 | 67/287 | 74/258 | 236/909 | 127/512 | 138/512 | 247/512 | 8109.698318481445 | 3.467641241013262 |
| 9996078 | `reshead_delta_fwm_same` | 21/115 | 92/364 | 69/287 | 72/258 | 233/909 | 128/512 | 140/512 | 246/512 | 7993.916366577148 | 3.418133817232357 |
| 9996078 | `reshead_delta_fwm_shifted` | 20/115 | 97/364 | 69/287 | 73/258 | 239/909 | 129/512 | 138/512 | 248/512 | 7998.618881225586 | 3.4201445743642505 |
| 9996078 | `reshead_delta_fwm_shifted_curr` | 30/115 | 86/364 | 81/287 | 61/258 | 228/909 | 125/512 | 121/512 | 264/512 | 8313.969665527344 | 3.5549860126133885 |
| 9996078 | `sup_inplace_s16_reshead` | 115/115 | 364/364 | 287/287 | 258/258 | 909/909 | 512/512 | 0/512 | 512/512 | 8098.58056640625 | 3.462887380377602 |

## Paired statistics

Effects are differences in rates for recall and BPB for prose. All tests use eight seed pairs.

### Prose

| Arm | Comparator | Metric | Mean difference | t (df=7) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | Prose BPB | -0.1626126005311268 | -5.584196752696747 | 0.0008295690513000961 | 0.007466121461700864 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | Prose BPB | 0.02850719338470553 | 1.0001045976655003 | 0.3505694551495757 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | Prose BPB | -0.038797778051619713 | -1.5723584960371835 | 0.15986392746151282 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | Prose BPB | -0.010290584666914182 | -0.32545649682359157 | 0.7543476605400774 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | Prose BPB | 0.02454006437801476 | 0.7140972060937313 | 0.49828036351301647 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | Prose BPB | 0.014249479711100577 | 0.7388942875943604 | 0.48400461479948187 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | Prose BPB | -0.14836312082002623 | -4.44769547986082 | 0.002979909387836513 | 0.023839275102692105 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | Prose BPB | -0.027411118080622465 | -0.6843666857455635 | 0.5157543430300142 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | Prose BPB | -0.013161638369521889 | -0.34908133106119293 | 0.737293199592291 | 1.0 |

### Recall

| Arm | Comparator | Metric | Mean difference | t (df=7) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | 16–24 | -0.010728862950887354 | -0.8068710031723606 | 0.44628505610481334 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | 16–24 | -0.012472655324213867 | -1.0760846530646115 | 0.31757284644236383 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | 16–24 | 0.016280310465499003 | 0.8975955347125171 | 0.3992196223333297 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | 16–24 | 0.0038076551412851364 | 0.28776160610356755 | 0.7818622862814326 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | 16–24 | 0.014410396818366037 | 0.6768355341354566 | 0.52024210417905 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | 16–24 | 0.018218051959651173 | 0.8561077542822567 | 0.42027494779611374 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | 16–24 | 0.00748918900876382 | 0.566575545450756 | 0.5886992169617644 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | 16–24 | 0.752296797830845 | 36.01364688792882 | 3.3054638675913377e-09 | 1.9502236818788892e-07 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | 16–24 | 0.7705148497904962 | 48.017908437500544 | 4.4448453605480473e-10 | 2.6669072163288284e-08 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | 25–64 | -0.01362754079366519 | -1.8562546933952215 | 0.1057915122108976 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | 25–64 | 0.011792952747310365 | 1.4937562511061977 | 0.17888159505120135 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | 25–64 | -0.0018104719746949612 | -0.14595343345913078 | 0.8880722791377665 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | 25–64 | 0.009982480772615404 | 0.9876995596668926 | 0.35620264359455206 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | 25–64 | -0.010803930321533605 | -2.1301503683559746 | 0.07065450837161413 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | 25–64 | -0.000821449548918201 | -0.11132026733708962 | 0.9144870842827942 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | 25–64 | -0.01444899034258339 | -2.796427341508158 | 0.02666080380985736 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | 25–64 | 0.7511650616524614 | 140.77213903425786 | 2.408136194078537e-13 | 1.6134512500326197e-11 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | 25–64 | 0.7503436121035433 | 185.59453523313073 | 3.4797204750672066e-14 | 2.3662099230457004e-12 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | 65–104 | -0.008826318233566582 | -2.037571002158576 | 0.08100272168409199 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | 65–104 | -0.00158342583327295 | -0.3136355988959789 | 0.7629372374141955 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | 65–104 | -0.004771727476340734 | -0.7603800292887993 | 0.4718571746690863 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | 65–104 | -0.006355153309613684 | -0.743999151997954 | 0.48109973217401775 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | 65–104 | 0.014510904320752586 | 1.7485071338797695 | 0.12386250544501667 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | 65–104 | 0.008155751011138902 | 0.8558835819699276 | 0.4203908586607442 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | 65–104 | -0.0006705672224276808 | -0.07790408642578733 | 0.9400844383916295 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | 65–104 | 0.7462198035767517 | 94.92161604371258 | 3.794635194259958e-12 | 2.428566524326373e-10 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | 65–104 | 0.7543755545878906 | 101.10118605527072 | 2.4409363350195832e-12 | 1.5866086177627292e-10 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | 105–156 | -0.0004430571503903878 | -0.060944076031642154 | 0.9531072754279115 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | 105–156 | -0.0025229103811521617 | -0.3446357398685453 | 0.7404906706089143 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | 105–156 | 0.0011852256136845978 | 0.18572438202890185 | 0.857928073886665 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | 105–156 | -0.001337684767467564 | -0.2604746315609169 | 0.8019937186439328 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | 105–156 | 0.007288117395786966 | 0.6654584604223417 | 0.5270682495149903 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | 105–156 | 0.005950432628319402 | 0.515034588319007 | 0.6223887896230186 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | 105–156 | 0.005507375477929014 | 0.3955915825360692 | 0.7041857283074915 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | 105–156 | 0.740500998383922 | 83.71816829479772 | 9.13457576797596e-12 | 5.572091218465336e-10 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | 105–156 | 0.7464514310122414 | 93.72489039831197 | 4.146812027254126e-12 | 2.6124915771700993e-10 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | 25–156 | -0.008515867493305442 | -3.1037310491611105 | 0.017231921013723374 | 0.964987576768509 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | 25–156 | 0.0036749175505743983 | 0.9155057675939147 | 0.39037375590475665 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | 25–156 | -0.001645376753403146 | -0.49278586287294823 | 0.6372440267986219 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | 25–156 | 0.0020295407971712524 | 1.0092027853354417 | 0.346482084909942 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | 25–156 | 0.0021414912056416657 | 0.7597516293142731 | 0.472209512886624 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | 25–156 | 0.004171032002812918 | 1.1754641034706068 | 0.2782366086674113 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | 25–156 | -0.004344835490492523 | -1.624838161846092 | 0.14822487931185963 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | 25–156 | 0.74631057968661 | 431.37520041982276 | 9.500318329520822e-17 | 6.8402291972549925e-15 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | 25–156 | 0.7504816116894228 | 291.04078765690576 | 1.4927481728208985e-15 | 1.059851202702838e-13 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | Latest-4 | -0.01318359375 | -3.04324547361927 | 0.018760900994996933 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | Latest-4 | 0.004638671875 | 1.124336278002723 | 0.2979422253338443 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | Latest-4 | -0.00244140625 | -0.46112546559285356 | 0.6586939942537593 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | Latest-4 | 0.002197265625 | 0.680892108764374 | 0.517821755489922 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | Latest-4 | 0.002685546875 | 0.7136669427059409 | 0.498530475222642 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | Latest-4 | 0.0048828125 | 1.0175966581017657 | 0.34274418668727846 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | Latest-4 | -0.00830078125 | -1.801996396010812 | 0.11454924815274599 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | Latest-4 | 0.749267578125 | 257.9342898509781 | 3.4759176560275745e-15 | 2.3983831826590265e-13 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | Latest-4 | 0.754150390625 | 279.50132494010626 | 1.9813766553578704e-15 | 1.3869636587505094e-13 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | Stale-4 | -0.011962890625 | -1.5071573172061192 | 0.17549944935850137 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | Stale-4 | 0.0146484375 | 1.5424506729713756 | 0.16686977045939752 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | Stale-4 | -0.00439453125 | -0.533113989983183 | 0.6104542983546122 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | Stale-4 | 0.01025390625 | 1.5609177071190494 | 0.16251123747085525 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | Stale-4 | -0.01025390625 | -0.9575175804338617 | 0.370199709119567 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | Stale-4 | 0.0 | 0.0 | 1.0 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | Stale-4 | -0.011962890625 | -1.0126103799524557 | 0.3449608184456731 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | Stale-4 | -0.243896484375 | -29.59710017143561 | 1.295019173020646e-08 | 7.381609286217683e-07 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | Stale-4 | -0.243896484375 | -35.97144171942457 | 3.332576940653854e-09 | 1.9502236818788892e-07 |
| `reshead_soft_kv_s16` | `pure_gdn_untied` | Latest-2 | 0.002685546875 | 0.6358427028131752 | 0.5450980068980339 | 1.0 |
| `reshead_delta_fwm_same` | `reshead_soft_kv_s16` | Latest-2 | -0.00146484375 | -0.2526455763199557 | 0.8078004324581286 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_delta_fwm_same` | Latest-2 | 0.001953125 | 0.34444748191358604 | 0.7406261963017041 | 1.0 |
| `reshead_delta_fwm_shifted` | `reshead_soft_kv_s16` | Latest-2 | 0.00048828125 | 0.09680297825858594 | 0.9255961370143694 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_delta_fwm_shifted` | Latest-2 | 0.00244140625 | 0.4168735004677729 | 0.689257572763389 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `reshead_soft_kv_s16` | Latest-2 | 0.0029296875 | 0.48038446141526137 | 0.6456032135784991 | 1.0 |
| `reshead_delta_fwm_shifted_curr` | `pure_gdn_untied` | Latest-2 | 0.005615234375 | 0.8306365905249491 | 0.43359224075255914 | 1.0 |
| `sup_inplace_s16_reshead` | `reshead_delta_fwm_shifted_curr` | Latest-2 | 0.494873046875 | 88.61032090444641 | 6.140178537472259e-12 | 3.8069106932328004e-10 |
| `sup_inplace_s16_reshead` | `reshead_soft_kv_s16` | Latest-2 | 0.497802734375 | 103.60995545694315 | 2.056288445414989e-12 | 1.3571503739738927e-10 |

## Evidence

The tier restart interrupted the first attempt after six cells, before either a terminal trailer or a payload existed. The partial journal and lock were archived without inspecting scores. The detached run below restarted all 48 cells from the same immutable freeze after the Host R gate cleared again. The reported elapsed time is for that complete run.

The eight-seed run completed 48 cells with 900 updates per cell in 1216.63 s. The preregistered projection was 1329.45 s. The cap was 2400 s.

- Certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`
- Freeze `3957b88d7a7d90bc2b3232c9ef30da30563ce51e`
- Controls LF SHA-256 `c6bdc05279178321308347d232ffc2c645ae43611430c405f87ba6fd114a997d`
- Dev LF SHA-256 `9633c6f79bf6e4b5efa384bfc501acbbc145112c72fd591ea45ede7c9da1cfad`
- journal_sha256 `1c36a31b253f6a40a903f223b8b063308519214d69587fac5f985f47d398afc5`
- payload_sha256 `c87f7e948e788c96f07e73306d861a92e57d0fa44ce14b5947bca530e318effb`

### Verbatim held-out and independent audit output

~~~text
Host R quiet gate cleared 2026-12-04T09:04:06-06:00
held_out 9996001/pure_gdn_untied 44.74s
held_out 9996001/reshead_soft_kv_s16 55.86s
held_out 9996001/reshead_delta_fwm_same 47.76s
held_out 9996001/reshead_delta_fwm_shifted 47.12s
held_out 9996001/reshead_delta_fwm_shifted_curr 48.58s
held_out 9996001/sup_inplace_s16_reshead 48.66s
held_out 9996012/pure_gdn_untied 44.60s
held_out 9996012/reshead_soft_kv_s16 58.76s
held_out 9996012/reshead_delta_fwm_same 48.76s
held_out 9996012/reshead_delta_fwm_shifted 47.44s
held_out 9996012/reshead_delta_fwm_shifted_curr 47.31s
held_out 9996012/sup_inplace_s16_reshead 55.24s
held_out 9996023/pure_gdn_untied 44.54s
held_out 9996023/reshead_soft_kv_s16 57.06s
held_out 9996023/reshead_delta_fwm_same 48.04s
held_out 9996023/reshead_delta_fwm_shifted 47.10s
held_out 9996023/reshead_delta_fwm_shifted_curr 47.56s
held_out 9996023/sup_inplace_s16_reshead 51.69s
held_out 9996034/pure_gdn_untied 48.38s
held_out 9996034/reshead_delta_fwm_same 49.71s
held_out 9996034/reshead_soft_kv_s16 57.68s
held_out 9996034/reshead_delta_fwm_shifted 47.02s
held_out 9996034/reshead_delta_fwm_shifted_curr 47.10s
held_out 9996045/pure_gdn_untied 44.61s
held_out 9996034/sup_inplace_s16_reshead 57.75s
held_out 9996045/reshead_delta_fwm_same 48.29s
held_out 9996045/reshead_soft_kv_s16 57.10s
held_out 9996045/reshead_delta_fwm_shifted 46.89s
held_out 9996045/reshead_delta_fwm_shifted_curr 47.28s
held_out 9996056/pure_gdn_untied 44.19s
held_out 9996045/sup_inplace_s16_reshead 55.98s
held_out 9996056/reshead_delta_fwm_same 48.01s
held_out 9996056/reshead_soft_kv_s16 57.21s
held_out 9996056/reshead_delta_fwm_shifted 46.97s
held_out 9996056/reshead_delta_fwm_shifted_curr 47.20s
held_out 9996067/pure_gdn_untied 44.32s
held_out 9996056/sup_inplace_s16_reshead 52.01s
held_out 9996067/reshead_delta_fwm_same 48.14s
held_out 9996067/reshead_soft_kv_s16 57.25s
held_out 9996067/reshead_delta_fwm_shifted 46.68s
held_out 9996067/reshead_delta_fwm_shifted_curr 47.06s
held_out 9996078/pure_gdn_untied 44.20s
held_out 9996067/sup_inplace_s16_reshead 51.92s
held_out 9996078/reshead_delta_fwm_same 48.12s
held_out 9996078/reshead_soft_kv_s16 57.69s
held_out 9996078/reshead_delta_fwm_shifted 46.63s
held_out 9996078/reshead_delta_fwm_shifted_curr 46.98s
held_out 9996078/sup_inplace_s16_reshead 50.36s
Published /var/tmp/tmt-w58-d41-d49-i48-d52-causal-shifted-delta-fwm/held_out.json after 1216.63s
Host wall seconds 1217.132
~~~

~~~text
Byte-for-byte reconstruction SHA-256 c87f7e948e788c96f07e73306d861a92e57d0fa44ce14b5947bca530e318effb
Maximum absolute independent Student-t and Holm p-value error 4.44e-16
~~~

### Post-run verification on the clean freeze

~~~text
Root Wave 58 tests, umask 0077
.......................................                                  [100%]
39 passed in 10.61s
Nobody Wave 58 tests, umask 0077
.......................................                                  [100%]
39 passed in 12.45s
Root Wave 58 tests, umask 0022
.......................................                                  [100%]
39 passed in 10.29s
Nobody Wave 58 tests, umask 0022
.......................................                                  [100%]
39 passed in 10.40s
~~~
