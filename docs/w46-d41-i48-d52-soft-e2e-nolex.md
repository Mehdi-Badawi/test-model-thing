# Wave 46 results · D#41 × I#48 × D#52

The unified A–P generator assigns each letter to the target group with probability 0.25. Current target and decoy positions use the same sampling rule, apart from the binding at the queried lag. The `:` and `;` markers distinguish current target and decoy writes. The two early target revisions retain the structural cue of a repeated key.

The stabilized zero-teacher bank reached **68.44%** beyond-window recall, versus **24.71%** for hard E2E (+43.72 percentage points, raw p = 7.5704366e-05, Holm p = 0.004542262). The registered barrier-break criterion passed. The Wave 46 soft baseline reached 56.88%, with Holm p = 0.20602188 against hard E2E.

The stabilized-to-baseline ratio of sample variances was **0.5595**. The registered variance-reduction criterion passed. Stabilized recall ranged from 23.44%–91.15% and baseline recall ranged from 23.70%–88.54%. The Wave 45 historical range was 28.12%–81.51% with a different generator and seed cohort. The variance comparison is descriptive. The stabilized range still included one seed near chance.

The direct paired contrast against the Wave 46 soft baseline was +11.56 percentage points (Holm p = 1). The frozen balance coefficient was zero.

[Preregistration](w46-d41-i48-d52-soft-e2e-nolex-prereg.md)

## Held-out recall and prose

Each lag has 1,280 queries across ten seeds. The three revision metrics each pool 2,560 queries. Chance is 25% for four choices and 50% for two. Lower stale selection and prose BPB are favorable. A joint pass needs at least 60% beyond-window recall, at least 0.50 BPB gain over unigram, and a strict bigram gain.

| Arm | @16 | @48 | @80 | @128 | Beyond window |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 26.09% | 24.77% | 26.33% | 24.77% | 25.29% |
| `tmt0_global_attn` | 57.97% | 54.22% | 53.05% | 52.73% | 53.33% |
| `gdn_salience_kv_e2e` | 23.98% | 25.16% | 24.45% | 24.53% | 24.71% |
| `gdn_soft_kv_e2e` | 61.72% | 57.34% | 58.98% | 54.30% | 56.88% |
| `gdn_soft_kv_e2e_ortho_bal` | 77.27% | 71.64% | 68.91% | 64.77% | 68.44% |
| `gdn_salience_kv_sup_inplace` | 99.38% | 97.97% | 97.03% | 93.12% | 96.04% |

| Arm | Latest of 4 | Stale of 4 | Latest of 2 | Prose BPB | Unigram gain | Bigram gain | Joint pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 24.84% | 26.37% | 50.16% | 3.430968 | +1.418561 | +0.653297 | No |
| `tmt0_global_attn` | 47.23% | 28.63% | 59.49% | 3.634229 | +1.215300 | +0.450036 | No |
| `gdn_salience_kv_e2e` | 25.20% | 23.63% | 51.29% | 3.535213 | +1.314316 | +0.549052 | No |
| `gdn_soft_kv_e2e` | 57.42% | 14.80% | 71.80% | 3.506151 | +1.343378 | +0.578114 | No |
| `gdn_soft_kv_e2e_ortho_bal` | 68.98% | 11.37% | 81.29% | 3.501817 | +1.347712 | +0.582448 | Yes |
| `gdn_salience_kv_sup_inplace` | 97.27% | 0.78% | 98.12% | 3.562991 | +1.286538 | +0.521274 | Yes |

The held-out corpus had 3,363 scored transitions in 11 paragraphs after excluding 1 overlapping paragraph. The unigram scored **4.849528671 BPB** and the bigram scored **4.084264981 BPB**. The retained paragraphs had zero normalized paragraph or sentence overlap with train and dev.

| Held-out source | Paragraphs | Scored bytes | Normalized LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

| Arm | Beyond SD (pp) | Beyond range | @128 range | Latest of 4 range | Stale of 4 range | Latest of 2 range |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 1.26 | 23.70%–27.34% | 19.53%–28.12% | 22.27%–28.52% | 23.83%–27.73% | 49.22%–51.56% |
| `tmt0_global_attn` | 24.12 | 28.12%–89.58% | 32.03%–85.16% | 27.73%–83.20% | 16.80%–37.89% | 48.83%–83.20% |
| `gdn_salience_kv_e2e` | 2.88 | 21.88%–30.73% | 14.06%–29.69% | 23.05%–31.64% | 17.19%–27.34% | 46.88%–56.64% |
| `gdn_soft_kv_e2e` | 27.42 | 23.70%–88.54% | 17.19%–85.94% | 21.09%–88.67% | 6.25%–25.78% | 46.88%–93.36% |
| `gdn_soft_kv_e2e_ortho_bal` | 20.51 | 23.44%–91.15% | 25.78%–89.06% | 23.44%–91.02% | 5.08%–20.31% | 53.12%–94.53% |
| `gdn_salience_kv_sup_inplace` | 2.15 | 91.15%–98.70% | 85.94%–98.44% | 94.14%–99.61% | 0.00%–1.56% | 96.48%–99.61% |

| Seed | Pure | Global | Hard | Soft | Stabilized | In-place |
| --- | --- | --- | --- | --- | --- | --- |
| 9661001 | 23.70% | 85.16% | 30.73% | 88.54% | 82.55% | 95.83% |
| 9661012 | 26.04% | 30.99% | 25.26% | 71.61% | 67.45% | 98.70% |
| 9661023 | 25.78% | 89.58% | 28.65% | 29.43% | 67.97% | 98.18% |
| 9661034 | 26.82% | 85.94% | 23.96% | 87.76% | 23.44% | 95.05% |
| 9661045 | 27.34% | 28.12% | 25.00% | 24.48% | 72.66% | 95.83% |
| 9661056 | 24.48% | 47.14% | 22.92% | 23.70% | 58.85% | 97.66% |
| 9661067 | 23.70% | 48.70% | 22.92% | 74.74% | 85.16% | 96.61% |
| 9661078 | 24.48% | 40.36% | 23.70% | 29.69% | 91.15% | 96.61% |
| 9661089 | 25.78% | 33.59% | 22.14% | 82.03% | 85.68% | 94.79% |
| 9661100 | 24.74% | 43.75% | 21.88% | 56.77% | 49.48% | 91.15% |

## Parameters, state and throughput

| Arm | Backbone params | Total params | Attention/KV B | Recurrent B | Pooled tok/s |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | 384 | 556.0 |
| `tmt0_global_attn` | 2,545 | 15,186 | 20,580 | 288 | 704.4 |
| `gdn_salience_kv_e2e` | 2,594 | 15,235 | 888 | 240 | 339.1 |
| `gdn_soft_kv_e2e` | 2,594 | 15,235 | 768 | 240 | 420.1 |
| `gdn_soft_kv_e2e_ortho_bal` | 2,595 | 15,236 | 768 | 240 | 436.1 |
| `gdn_salience_kv_sup_inplace` | 2,594 | 15,235 | 888 | 240 | 369.1 |

The backbone and total parameter spreads were **1.9646%** and **0.3293%**, both within 2%. State counts persistent arrays over a 256-byte stream. Streaming speed pools tokens and seconds across seed cells under four-worker contention. Fixed anchors and learned temperature are model constants and parameters respectively, outside the KV carry.

## Development and untrained gates

All 78 seed–arm controls passed before freeze. The maximum across 312 lag counts was **34.38%**. All 60 held-out untrained count records matched their pre-freeze counterparts. Trained calibration used seed 11 alone, with 1,125 Adam updates and balance coefficient 0.00. The schedule estimate was **1321.66 s**. Dev unigram and bigram scored 4.812775249 and 4.047317753 BPB over 3,444 transitions.

| Seed-11 candidate | Updates | Balance | Stabilized beyond | Predicted seconds | Recall gate | Prose gate | Budget gate | Frozen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dev-1125.json` | 1125 | 0.0 | 73.44% | 1321.66 | Yes | Yes | Yes | Yes |
| `dev.json` | 1200 | 0.0 | 73.18% | 1580.31 | Yes | Yes | No | No |

| Arm | @16 | @48 | @80 | @128 | Beyond | BPB | Unigram gain | Bigram gain | Untrained dev max | Untrained held-out max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 21.88% | 25.00% | 21.88% | 27.34% | 24.74% | 3.538680 | +1.274096 | +0.508638 | 30.47% | 30.47% |
| `tmt0_global_attn` | 99.22% | 94.53% | 93.75% | 87.50% | 91.93% | 3.750091 | +1.062684 | +0.297226 | 34.38% | 30.47% |
| `gdn_salience_kv_e2e` | 25.00% | 17.19% | 23.44% | 29.69% | 23.44% | 3.649672 | +1.163103 | +0.397646 | 28.91% | 31.25% |
| `gdn_soft_kv_e2e` | 92.97% | 80.47% | 83.59% | 78.12% | 80.73% | 3.664463 | +1.148312 | +0.382855 | 28.91% | 33.59% |
| `gdn_soft_kv_e2e_ortho_bal` | 77.34% | 76.56% | 73.44% | 70.31% | 73.44% | 3.624661 | +1.188114 | +0.422657 | 28.91% | 33.59% |
| `gdn_salience_kv_sup_inplace` | 99.22% | 99.22% | 98.44% | 92.97% | 96.88% | 3.694352 | +1.118424 | +0.352966 | 29.69% | 33.59% |

## All registered Holm contrasts

Two-sided paired Student t uses nine degrees of freedom. Holm adjusts 72 recall tests and nine prose tests in their respective families. Recall differences are in percentage points and are first arm minus second. The arm names are abbreviated only in the contrast and per-seed tables.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Stabilized − Hard | +53.28 / 0.002558886 | +46.48 / 0.00507555 | +44.45 / 0.00507555 | +40.23 / 0.004551213 |
| Stabilized − Soft | +15.55 / 1 | +14.30 / 1 | +9.92 / 1 | +10.47 / 1 |
| Soft − Hard | +37.73 / 0.2483687 | +32.19 / 0.2542245 | +34.53 / 0.157306 | +29.77 / 0.2060219 |
| Hard − Pure | -2.11 / 1 | +0.39 / 1 | -1.88 / 1 | -0.23 / 1 |
| Soft − Pure | +35.62 / 0.2516243 | +32.58 / 0.2584962 | +32.66 / 0.1275824 | +29.53 / 0.2542245 |
| Global − Pure | +31.87 / 0.1043624 | +29.45 / 0.2542245 | +26.72 / 0.2584962 | +27.97 / 0.1272093 |
| Stabilized − Global | +19.30 / 1 | +17.42 / 1 | +15.86 / 1 | +12.03 / 1 |
| In-place − Stabilized | +22.11 / 0.4723589 | +26.33 / 0.1787268 | +28.12 / 0.09720151 | +28.36 / 0.04731805 |
| In-place − Hard | +75.39 / 3.846237e-11 | +72.81 / 4.540857e-11 | +72.58 / 2.045899e-10 | +68.59 / 5.023969e-10 |

| Contrast | Beyond Δ / Holm p | Latest of 4 Δ / Holm p | Stale of 4 Δ / Holm p | Latest of 2 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Stabilized − Hard | +43.72 / 0.004542262 | +43.79 / 0.004551213 | -12.27 / 0.000825627 | +30.00 / 0.001739284 |
| Stabilized − Soft | +11.56 / 1 | +11.56 / 1 | -3.44 / 1 | +9.49 / 1 |
| Soft − Hard | +32.16 / 0.2060219 | +32.23 / 0.2483687 | -8.83 / 0.4723589 | +20.51 / 0.2694896 |
| Hard − Pure | -0.57 / 1 | +0.35 / 1 | -2.73 / 1 | +1.13 / 1 |
| Soft − Pure | +31.59 / 0.2236151 | +32.58 / 0.2542245 | -11.56 / 0.1312788 | +21.64 / 0.2483687 |
| Global − Pure | +28.05 / 0.2180441 | +22.38 / 0.2584962 | +2.27 / 1 | +9.34 / 1 |
| Stabilized − Global | +15.10 / 1 | +21.76 / 1 | -17.27 / 0.002490839 | +21.80 / 0.2584962 |
| In-place − Stabilized | +27.60 / 0.09397122 | +28.28 / 0.07897666 | -10.59 / 0.006973954 | +16.84 / 0.1151643 |
| In-place − Hard | +71.33 / 2.840513e-12 | +72.07 / 1.452913e-12 | -22.85 / 3.694723e-07 | +46.84 / 2.76133e-11 |

| Prose contrast | BPB Δ | Raw p | Holm p |
| --- | --- | --- | --- |
| Stabilized − Hard | -0.033396 | 0.096443938 | 0.23547738 |
| Stabilized − Soft | -0.004334 | 0.79726609 | 0.79726609 |
| Soft − Hard | -0.029062 | 0.07849246 | 0.23547738 |
| Hard − Pure | +0.104245 | 0.00014676037 | 0.0010273226 |
| Soft − Pure | +0.075183 | 0.0008924011 | 0.0053544066 |
| Global − Pure | +0.203261 | 2.3510318e-07 | 2.1159287e-06 |
| Stabilized − Global | -0.132412 | 6.0937402e-07 | 4.8749922e-06 |
| In-place − Stabilized | +0.061174 | 0.0080630657 | 0.032252263 |
| In-place − Hard | +0.027778 | 0.0024780816 | 0.012390408 |

## Execution and verification

The single execution completed 60 cells in **1334.58 s (22.24 min)** with four workers at nice 10 on Host R Ubuntu WSL1. Each cell consumed 2,241,000 forward input bytes, including repeats and excluding evaluation and streaming.

Byte-for-byte reconstruction SHA-256 6b82f3522bf5dc5a8a26aef1d419794c44b65f62662c6994e0a04bf0b96f2705. Maximum absolute independent Student-t and Holm p-value error 1.48e-13.

Targeted pytest on the frozen checkout passed under both umasks. The full suite is deferred to the Linux VPS audit.

| Umask | Targeted result |
| --- | --- |
| 0077 | 108 passed in 12.34s |
| 0022 | 108 passed in 12.09s |

| Arm | Future init | Stream error init | Future σ = 0.5 | Stream error σ = 0.5 |
| --- | --- | --- | --- | --- |
| `pure_gdn` | 0.0 | 1.19e-06 | 0.0 | 6.68e-06 |
| `tmt0_global_attn` | 0.0 | 1.01e-06 | 0.0 | 3.81e-06 |
| `gdn_salience_kv_e2e` | 0.0 | 8.34e-07 | 0.0 | 3.81e-06 |
| `gdn_soft_kv_e2e` | 0.0 | 1.07e-06 | 0.0 | 7.75e-06 |
| `gdn_soft_kv_e2e_ortho_bal` | 0.0 | 1.19e-06 | 0.0 | 5.72e-06 |
| `gdn_salience_kv_sup_inplace` | 0.0 | 8.64e-07 | 0.0 | 3.81e-06 |

The initialization and additive Gaussian perturbation checks use identical seeded model weights in batch and streaming paths. The launcher audit mode verifies the full journal and independently reconstructs the published bytes. A separate numerical integral checks the Student-t tails and independently adjusted Holm p-values.

Replay the audit on Host R from a checkout with the Wave 46 files. The locked journal and payload are in `/var/tmp/tmt-w46-d41-i48-d52-soft-e2e-nolex`.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w46_soft_e2e_nolex.py --mode audit
```

## Provenance

Base `431ee975883915220a5d00706916644236229444`. Freeze `e340d5a82e5e3917d8a686bfb51c99a98c4f0c9e`. The prior ref history scan found zero introductions of the ten held-out seed literals outside the two unopened held-out prose paths. The private lock was acquired once before any held-out corpus read.

| Artifact | LF SHA-256 |
| --- | --- |
| `controls.json` | `c15ffba5dc5bac30ed5d229bc840c3bab62d5b99e37e705fb304afe67291a3bb` |
| `dev-1125.json` | `e2ce46df5e722c7b91fc358f3e59540c5bf9296374d456f691deaee077b9abac` |
| `held_out_w46.lock` | `99474b8a0d5c8f5340508ed0178dbce2b39f802de5b11b08a91eb4fcf75d0d5d` |
| `held_out.rows.jsonl` | `4c1726e5411f68c4dcaa9800a57b9b546e016bd54e07f163d5f5962f1e698b7d` |
| `held_out.json` | `6b82f3522bf5dc5a8a26aef1d419794c44b65f62662c6994e0a04bf0b96f2705` |
| `held-run.log` | `64aae1b8c6af1be7b53a140691ba3d7717e770fda509e1537caa46702b0d8770` |
| `audit.log` | `c4ab7e49c41d45cff58465daa5336f4f7726ce747295c1758e062d1907100c66` |
| `parity.json` | `c394ccfc1c84ce000cb05a7fc35569926629169ae5efb51307ff32ad17c858f2` |

Training corpus LF SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`. Held-out corpus LF SHA-256 `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`.

## Note 1 — Post-Audit Scope, Statistical & Verification Clarifications

**M1 — Delimiter role cue.** Wave 46 removes Wave 44/45's letter-class shortcut by using a unified A–P alphabet with uniform `P(target) = 0.25` for each letter. Target bindings use `:` and decoy bindings use `;`. Every arm receives the same delimiter signal. The three label-free bank arms receive zero auxiliary supervision losses and still receive this input-side role cue. A matched-delimiter control using colons for both roles is left to Wave 48.

**L3 — Additional scalar and bundled intervention.** `gdn_soft_kv_e2e_ortho_bal` has 2,595 backbone and 15,236 total parameters. The other bank arms have 2,594 backbone and 15,235 total parameters. The extra parameter is one learnable `log_temperature` scalar. The across-arm spreads remain 1.9646% for the backbone and 0.3293% overall. The stabilized arm bundles Hadamard orthogonal anchors, a learnable temperature, and a gate offset of `-1.2`.

**L4 — Direct contrast and variance.** The paired beyond-window contrast `gdn_soft_kv_e2e_ortho_bal - gdn_soft_kv_e2e` was +11.56 percentage points (two-sided raw `p = 0.340`, Holm `p = 1.0`) and was statistically non-significant. The stabilized-to-soft sample variance ratio is descriptive. It is 0.5596 (-44.04%) from the rounded ten-seed table and 0.5595 from the underlying query counts. The nominal two-sided `F(9,9)` comparison is non-significant at `alpha = 0.05` (`p ≈ 0.400`), and the classical F test assumes independent samples while these scores are paired by seed. The Holm-significant barrier break is the paired comparison against hard E2E (`gdn_salience_kv_e2e`, 24.71% beyond-window recall, `p_holm = 0.004542`).

**L5 — Replay environment.** The held-out evidence directory `/var/tmp/tmt-w46-d41-i48-d52-soft-e2e-nolex` is on Host R WSL1, where replay uses `/root/tmt-venv-cpu/bin/python`. Native Linux VPS audits verify tests with `/home/clresearch/tmt-venv-cpu/bin/python`.

The updated LF SHA-256 of `test/runtime/test_w46_soft_e2e_nolex.py` is `74e115b0fa2b1dfb5bfe153e110e1f70215ff875c39659ecf5a828c22a92ef9f`. The preregistration, launcher, model, and runtime files each have a 0-byte diff against freeze `e340d5a8`.
