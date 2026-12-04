# Wave 47 results · D#41 × I#48 × D#52

Keymatch reached **50.03%** beyond-window recall and **15.39%** Stale-4 with 768 B of persistent attention state. The label-free Ortho control reached 83.72% beyond window and 6.84% Stale-4 on the same ten seeds.

Against Ortho, keymatch changed beyond-window recall by −33.70 pp (Holm p = 0.2782685), Latest-of-4 by −32.93 pp (Holm p = 0.3045871), and Stale-4 by +8.55 pp (Holm p = 0.7508558).

Against Ortho erase, keymatch changed beyond-window recall by −25.60 pp, Latest-of-4 by −23.71 pp, and Stale-4 by +4.77 pp (Holm p = 1 for all three). This contrast combines live-key matching and occupancy-biased routing for novel keys. Both arms use the same erase and add gate parameterization.

Six keymatch seeds reached 21.88%–27.34% beyond-window recall. The other four reached 77.86%–98.44%. The descriptive keymatch-to-Ortho and keymatch-to-Ortho-erase sample variance ratios were 14.8002 and 3.7203. The experiment provides no Holm-corrected evidence of a recall or overwrite gain against either static soft arm.

Keymatch scored 0.115070 BPB lower than global attention (Holm p = 0.00004562) and 0.040988 BPB lower than supervised in-place KV (Holm p = 0.0004525).

[Preregistration](w47-d41-i48-d52-keymatch-soft-e2e-prereg.md)

## Held-out recall and prose

Each lag pools 1,280 probes. The revision metrics each pool 2,560 probes. Four-choice chance is 25%, and two-choice chance is 50%. Lower Stale-4 and BPB are favorable.

| Arm | Recall @16 | Recall @48 | Recall @80 | Recall @128 | Beyond-window | Latest-of-4 | Stale-4 | Latest-of-2 | Prose BPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 25.00% | 24.38% | 24.61% | 25.39% | 24.79% | 25.35% | 24.80% | 49.61% | 3.454126 |
| `tmt0_global_attn` | 49.45% | 48.20% | 48.67% | 44.92% | 47.27% | 44.45% | 26.72% | 58.67% | 3.626767 |
| `gdn_soft_kv_e2e_ortho` | 92.03% | 86.09% | 84.61% | 80.47% | 83.72% | 84.57% | 6.84% | 91.56% | 3.501504 |
| `gdn_soft_kv_e2e_ortho_erase` | 84.92% | 78.44% | 75.62% | 72.81% | 75.62% | 75.35% | 10.62% | 85.08% | 3.495295 |
| `gdn_soft_kv_e2e_keymatch` | 55.47% | 51.33% | 49.53% | 49.22% | 50.03% | 51.64% | 15.39% | 68.83% | 3.511698 |
| `gdn_salience_kv_sup_inplace` | 99.84% | 99.14% | 97.58% | 94.69% | 97.14% | 97.70% | 0.78% | 98.32% | 3.552686 |

The disjoint held-out corpus has 3,363 scored transitions across 11 retained paragraphs after filtering 1 overlapping paragraph. Training-only add-0.5 references were **4.849528671** BPB for unigram and **4.084264981** BPB for bigram.

| Arm | BPB below unigram | BPB below bigram | Beyond-window SD (pp) | Beyond-window range |
| --- | --- | --- | --- | --- |
| `pure_gdn` | +1.395403 | +0.630139 | 1.86 | 21.09%–27.34% |
| `tmt0_global_attn` | +1.222761 | +0.457498 | 24.50 | 22.14%–89.06% |
| `gdn_soft_kv_e2e_ortho` | +1.348024 | +0.582761 | 8.73 | 61.98%–91.41% |
| `gdn_soft_kv_e2e_ortho_erase` | +1.354234 | +0.588970 | 17.40 | 28.91%–89.06% |
| `gdn_soft_kv_e2e_keymatch` | +1.337831 | +0.572567 | 33.57 | 21.88%–98.44% |
| `gdn_salience_kv_sup_inplace` | +1.296843 | +0.531579 | 0.95 | 95.57%–98.44% |

| Seed | Pure GDN | Global attention | Ortho | Ortho erase | Keymatch | Supervised in-place |
| --- | --- | --- | --- | --- | --- | --- |
| 9771001 | 25.26% | 89.06% | 84.11% | 89.06% | 23.44% | 97.14% |
| 9771012 | 25.52% | 33.59% | 76.04% | 28.91% | 27.34% | 97.14% |
| 9771023 | 23.96% | 31.25% | 84.38% | 82.03% | 77.86% | 96.61% |
| 9771034 | 26.82% | 26.82% | 86.98% | 75.00% | 82.29% | 96.88% |
| 9771045 | 23.70% | 65.36% | 87.50% | 74.48% | 26.04% | 96.35% |
| 9771056 | 26.30% | 80.73% | 61.98% | 77.60% | 25.78% | 95.57% |
| 9771067 | 23.44% | 25.00% | 91.41% | 86.46% | 22.14% | 98.18% |
| 9771078 | 24.48% | 59.64% | 86.20% | 72.14% | 95.05% | 98.44% |
| 9771089 | 27.34% | 39.06% | 89.06% | 85.16% | 21.88% | 98.44% |
| 9771100 | 21.09% | 22.14% | 89.58% | 85.42% | 98.44% | 96.61% |

## Parameters and persistent state

| Arm | Backbone params | Total params | Attention/KV B | Recurrent B | Pooled tok/s | Auxiliary labels |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | 384 | 491.5 | 0 |
| `tmt0_global_attn` | 2,546 | 15,187 | 20,580 | 288 | 655.6 | 0 |
| `gdn_soft_kv_e2e_ortho` | 2,595 | 15,236 | 768 | 240 | 402.5 | 0 |
| `gdn_soft_kv_e2e_ortho_erase` | 2,596 | 15,237 | 768 | 240 | 357.5 | 0 |
| `gdn_soft_kv_e2e_keymatch` | 2,596 | 15,237 | 768 | 240 | 335.8 | 0 |
| `gdn_salience_kv_sup_inplace` | 2,594 | 15,235 | 888 | 240 | 321.8 | Salience and address |

Backbone spread was 1.9639% and total spread was 0.3292%. State and pooled throughput use 256 input bytes per cell. The global attention score scale adds one parameter to the Wave 46 global comparator.

## Development gates

All 78 untrained cells and 312 individual lag counts passed. Maximum lag accuracy was 36.72%, strictly below 45%. All 60 held-out untrained records reproduced their controls. Seed 11 calibration used 1,125 updates per arm. Dev references were 4.812775249 unigram and 4.047317753 bigram BPB across 3,444 transitions. The three-worker schedule projected 1600.60 s, within [900, 1800] s.

| Arm | Beyond window | Dev BPB | BPB below unigram | BPB below bigram |
| --- | --- | --- | --- | --- |
| `pure_gdn` | 24.74% | 3.538680 | +1.274096 | +0.508638 |
| `tmt0_global_attn` | 92.71% | 3.757557 | +1.055218 | +0.289761 |
| `gdn_soft_kv_e2e_ortho` | 73.44% | 3.624661 | +1.188114 | +0.422657 |
| `gdn_soft_kv_e2e_ortho_erase` | 80.47% | 3.618558 | +1.194217 | +0.428759 |
| `gdn_soft_kv_e2e_keymatch` | 25.26% | 3.613365 | +1.199410 | +0.433953 |
| `gdn_salience_kv_sup_inplace` | 96.88% | 3.694352 | +1.118424 | +0.352966 |

The future-influence and streaming-parity tests passed for all six arms at default initialization and after σ = 0.5 perturbation of every trainable parameter. `python -m pytest -q test/runtime/test_w47_keymatch_soft_e2e.py` passed all 111 cases at each umask (0077 and 0022) before freeze and after analysis. A fresh `tmt init` workspace also reproduced the audit via the standalone launcher.

The repository-wide `python -m pytest -q` at each umask had 1,957 passes, one skip, and one failure in `test_optimizer_traces_once` (20 calls against the test bound of 2). The same test failed on the untouched Showcase commit at both umasks.

## Registered paired contrasts

Differences are first arm minus second. Recall is in percentage points and prose in BPB. The intervals are paired 95% t intervals. The p-values use nine degrees of freedom with Holm adjustment across 40 recall tests and separately across five prose tests.

### Keymatch − Ortho

| Outcome | Difference | 95% CI | Raw p | Holm p | Seeds above/below/tied |
| --- | --- | --- | --- | --- | --- |
| Prose BPB | +0.010193 | [-0.021020, +0.041407] | 0.478879 | 0.957758 | 5/5/0 |
| Recall @16 | -36.56 | [-61.35, -11.78] | 0.008695892 | 0.2782685 | 3/7/0 |
| Recall @48 | -34.77 | [-58.59, -10.94] | 0.009219221 | 0.2782685 | 2/8/0 |
| Recall @80 | -35.08 | [-58.92, -11.24] | 0.008816923 | 0.2782685 | 2/8/0 |
| Recall @128 | -31.25 | [-53.03, -9.47] | 0.01007159 | 0.2820046 | 2/8/0 |
| Beyond-window | -33.70 | [-56.72, -10.68] | 0.00906026 | 0.2782685 | 2/8/0 |
| Latest-of-4 | -32.93 | [-56.39, -9.47] | 0.011281 | 0.3045871 | 3/7/0 |
| Stale-4 | +8.55 | [+0.97, +16.14] | 0.03114265 | 0.7508558 | 6/3/1 |
| Latest-of-2 | -22.73 | [-39.01, -6.46] | 0.01155837 | 0.3045871 | 3/7/0 |

### Keymatch − Ortho erase

| Outcome | Difference | 95% CI | Raw p | Holm p | Seeds above/below/tied |
| --- | --- | --- | --- | --- | --- |
| Prose BPB | +0.016403 | [-0.010524, +0.043329] | 0.2014851 | 0.6044553 | 7/3/0 |
| Recall @16 | -29.45 | [-56.27, -2.63] | 0.03474552 | 0.7991469 | 4/5/1 |
| Recall @48 | -27.11 | [-54.17, -0.05] | 0.04965762 | 1 | 4/6/0 |
| Recall @80 | -26.09 | [-52.15, -0.04] | 0.0497401 | 1 | 3/7/0 |
| Recall @128 | -23.59 | [-48.23, +1.04] | 0.05843178 | 1 | 3/7/0 |
| Beyond-window | -25.60 | [-51.39, +0.19] | 0.05136659 | 1 | 3/7/0 |
| Latest-of-4 | -23.71 | [-51.21, +3.79] | 0.08290003 | 1 | 4/6/0 |
| Stale-4 | +4.77 | [-4.06, +13.59] | 0.2529682 | 1 | 6/4/0 |
| Latest-of-2 | -16.25 | [-34.91, +2.41] | 0.08029091 | 1 | 4/6/0 |

### Keymatch − Global attention

| Outcome | Difference | 95% CI | Raw p | Holm p | Seeds above/below/tied |
| --- | --- | --- | --- | --- | --- |
| Prose BPB | -0.115070 | [-0.144229, -0.085911] | 9.124696e-06 | 4.562348e-05 | 0/10/0 |
| Recall @16 | +6.02 | [-31.76, +43.79] | 0.7269812 | 1 | 4/5/1 |
| Recall @48 | +3.12 | [-33.89, +40.14] | 0.8527821 | 1 | 4/6/0 |
| Recall @80 | +0.86 | [-35.52, +37.23] | 0.9585457 | 1 | 4/6/0 |
| Recall @128 | +4.30 | [-27.42, +36.01] | 0.7662194 | 1 | 4/6/0 |
| Beyond-window | +2.76 | [-32.17, +37.70] | 0.8620972 | 1 | 4/6/0 |
| Latest-of-4 | +7.19 | [-26.20, +40.57] | 0.6378798 | 1 | 4/6/0 |
| Stale-4 | -11.33 | [-21.29, -1.37] | 0.03003423 | 0.7508558 | 3/7/0 |
| Latest-of-2 | +10.16 | [-11.98, +32.29] | 0.3264133 | 1 | 5/5/0 |

### Keymatch − Supervised in-place

| Outcome | Difference | 95% CI | Raw p | Holm p | Seeds above/below/tied |
| --- | --- | --- | --- | --- | --- |
| Prose BPB | -0.040988 | [-0.055281, -0.026695] | 0.0001131335 | 0.0004525341 | 0/10/0 |
| Recall @16 | -44.38 | [-69.76, -18.99] | 0.003328684 | 0.1098466 | 0/9/1 |
| Recall @48 | -47.81 | [-72.69, -22.93] | 0.001856649 | 0.06683937 | 0/10/0 |
| Recall @80 | -48.05 | [-72.65, -23.44] | 0.001678102 | 0.06376787 | 1/9/0 |
| Recall @128 | -45.47 | [-68.34, -22.60] | 0.001493817 | 0.05975266 | 1/9/0 |
| Beyond-window | -47.11 | [-71.13, -23.09] | 0.001631385 | 0.06362402 | 1/9/0 |
| Latest-of-4 | -46.05 | [-70.80, -21.31] | 0.002272501 | 0.07953753 | 1/9/0 |
| Stale-4 | +14.61 | [+7.07, +22.15] | 0.001761146 | 0.06516239 | 9/0/1 |
| Latest-of-2 | -29.49 | [-46.25, -12.74] | 0.003199114 | 0.1087699 | 1/9/0 |

### Ortho erase − Ortho

| Outcome | Difference | 95% CI | Raw p | Holm p | Seeds above/below/tied |
| --- | --- | --- | --- | --- | --- |
| Prose BPB | -0.006209 | [-0.026696, +0.014278] | 0.5102217 | 0.957758 | 4/6/0 |
| Recall @16 | -7.11 | [-20.86, +6.64] | 0.2721511 | 1 | 2/7/1 |
| Recall @48 | -7.66 | [-20.75, +5.44] | 0.218689 | 1 | 2/7/1 |
| Recall @80 | -8.98 | [-20.01, +2.04] | 0.09837145 | 1 | 2/7/1 |
| Recall @128 | -7.66 | [-19.32, +4.01] | 0.1717035 | 1 | 2/7/1 |
| Beyond-window | -8.10 | [-19.80, +3.60] | 0.1518355 | 1 | 2/8/0 |
| Latest-of-4 | -9.22 | [-22.27, +3.83] | 0.1444053 | 1 | 2/8/0 |
| Stale-4 | +3.79 | [-0.52, +8.10] | 0.078015 | 1 | 8/2/0 |
| Latest-of-2 | -6.48 | [-14.69, +1.72] | 0.1073879 | 1 | 2/8/0 |

## Freeze and evidence

Freeze `668b348c3b5da932f015a91eadb81949db4f620a`. Host R WSL1 executed exactly one held-out run with `nice -n 10 /root/tmt-venv-cpu/bin/python` and three workers. The 60 cells took 1,875.88 s, 275.28 s above the passing pre-freeze estimate and 75.88 s above the estimate gate's upper bound. The lock and journal remain in `/var/tmp/tmt-w47-d41-i48-d52-keymatch-soft-e2e`.

| Artifact | SHA-256 |
| --- | --- |
| Untrained controls | `9e248e6c7e03ef9d82bb3b134d30de4c70d1849a745921776d66fedf652b3d52` |
| Frozen calibration | `d7488e5adf0f5472dda53700db9083ad2ef296aae7ccfe2aaa2b0d94b71d5b7b` |
| Single-use lock | `eeb6d97f0fae98af750ac33f97f0e052221ec45b988bf8d4e9244ec6da77cc9e` |
| Held-out journal | `97fbc427df8ba34766eef4a9ae33aa6fba802b5d03c5dba49cb2dd91d949c0ef` |
| Held-out payload | `60471b8833b3c8797c941a661a998e54251769075e2101d9f64bc812fe9af943` |

| Held-out source | Paragraphs | Scored bytes | Normalized LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

Byte-for-byte reconstruction SHA-256 60471b8833b3c8797c941a661a998e54251769075e2101d9f64bc812fe9af943. Maximum absolute independent Student-t and Holm p-value error 1.88e-13.

## Note 1 — Post-Audit Scope, Validator & Environment Clarifications

**M1.** Wave 47 draws all binding keys from the same `A–P` alphabet. Target and stale bindings use `:`, while distractor bindings use `;`. Every arm receives this input-side role cue, which reduces effective slot competition to about six colon-delimited bindings (four current and two stale) for eight slots. The label-free arms have zero auxiliary supervision losses and receive the same delimiter cue. Wave 48 is the matched-delimiter all-colon control.

**L1–L3.** The lock, journal, and evidence readers report excessive JSON nesting as a journal error. The audit requires a finite positive float for the trailer's elapsed time and verifies the corpus hashes, record counts, and per-document manifests against the registered corpus. It checks exact integer parameter counts against each arm's `ByteModel` and requires total prose NLL to be below 1,000,000 nats. The revised audit reconstructed the existing 60-cell result from the locked evidence.

**L4.** The native Linux VPS CPU audit (`VPS-AUDIT-CLAUDE-W47`) reported 1,959 passed, zero failed, and zero skipped before this remediation. The earlier Host R WSL1 full suite reported 20 calls against a bound of 2 in `test_optimizer_traces_once` at both umasks. The same test failed at both umasks on the untouched Showcase baseline. The streaming-parity assertion retains its strict float32 maximum absolute error bound of `1e-5`. Host R WSL1 passed all 132 targeted tests under each of umasks `0077` and `0022`. Full-suite re-verification of the remediation is deferred to VPS re-audit.

| File | LF SHA-256 |
| --- | --- |
| `src/tmt/runtime/w47_keymatch_soft_e2e.py` | `88c0913b44f5c9152f01179221dbc471630516cc022c6ffc6d39fd89de9fa1a7` |
| `test/runtime/test_w47_keymatch_soft_e2e.py` | `8dd55f2a4904726697166479006785eb4fbd0c06e7abec7c07054f5c4213d03e` |
