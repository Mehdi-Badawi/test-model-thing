# Wave 47B results · D#41 × I#48 × D#52

Question A recall interference was inconclusive under the registered ±10 pp / Holm rules, and Question B reinvestment met neither registered win condition. Over eight fresh seeds, label-free orthogonal soft KV beat the matched pure-GDN arms by **+62.08 percentage points** untied (Holm p = 1.28e-08) and by **+55.24** with the decoupled tied head (Holm p = 0.00126). The two backbone-matched soft-KV arms won 8–0 against their pure baselines, while the reinvested arm went 7–1 against pure untied (losing on seed 9881045).

**Question A (interference).** Against untied soft KV at 85.94% beyond-window recall, full tying scored 72.98% (−12.96 pp, 95% CI −24.35 to −1.57, raw p = 0.0311, Holm p = 1). Decoupled tying scored 80.86% (−5.08 pp, CI −18.21 to +8.06, Holm p = 1). Neither difference is Holm-significant, and neither interval lies inside the registered ±10 pp band, so the registered rule leaves A **inconclusive** for recall. Both tied arms became seed-unstable (SD 12.80 and 14.71 pp against 2.98 pp untied). On prose, full tying was clearly better than untied (−0.131 BPB, Holm p = 0.0183) and decoupled tying was clearly worse than full (+0.170 BPB, Holm p = 0.0105).

**Question B (reinvestment).** The reinvested arm matched the untied total to 0.0322% and **lost**: 53.68% beyond-window recall (−32.26 pp, CI −57.21 to −7.30, Holm p = 0.902) and +0.076 BPB (Holm p = 0.156). Neither registered win condition holds. Its recall was bimodal. Four seeds reached 63–90% and four sat at 23–31%, which is chance for a four-choice probe plus noise. The data cannot separate a capacity limit from an optimisation failure of the three-block, 154-wide stack at 900 updates. Dev seed 11 had shown 90.36% for this arm, so a single calibration seed did not predict held-out behaviour.

[Preregistration](w47b-d41-d52-bpe-tying-soft-kv-prereg.md)

## Held-out recall and prose

Each lag has 1,024 queries across eight seeds. The three revision metrics each pool 2,048 queries. Chance is 25% for four choices and 50% for two. Lower stale selection and lower BPB are favourable. A joint pass needs at least 55% beyond-window recall, at least 0.50 BPB gain over the unigram and a strict bigram gain.

| Arm | @16 | @48 | @80 | @128 | Beyond window |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 26.07% | 21.68% | 25.59% | 24.32% | 23.86% |
| `pure_gdn_tied_decoupled` | 24.80% | 24.90% | 25.39% | 26.56% | 25.62% |
| `gdn_soft_kv_untied` | 94.43% | 89.55% | 86.33% | 81.93% | 85.94% |
| `gdn_soft_kv_tied_full` | 86.43% | 78.32% | 70.70% | 69.92% | 72.98% |
| `gdn_soft_kv_tied_decoupled` | 90.92% | 83.89% | 80.27% | 78.42% | 80.86% |
| `gdn_soft_kv_tied_decoupled_reinvested` | 59.96% | 56.64% | 53.12% | 51.27% | 53.68% |

| Arm | Latest of 4 | Stale of 4 | Latest of 2 | Prose BPB | Unigram gain | Bigram gain | Joint pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 25.44% | 24.95% | 50.20% | 3.611286 | +1.252758 | +0.477927 | No |
| `pure_gdn_tied_decoupled` | 25.68% | 24.56% | 51.12% | 3.633289 | +1.230755 | +0.455925 | No |
| `gdn_soft_kv_untied` | 87.21% | 6.15% | 92.87% | 3.573856 | +1.290188 | +0.515357 | Yes |
| `gdn_soft_kv_tied_full` | 75.29% | 10.60% | 84.81% | 3.443088 | +1.420956 | +0.646125 | Yes |
| `gdn_soft_kv_tied_decoupled` | 81.69% | 8.94% | 88.43% | 3.613408 | +1.250636 | +0.475805 | Yes |
| `gdn_soft_kv_tied_decoupled_reinvested` | 54.93% | 16.31% | 70.85% | 3.650225 | +1.213819 | +0.438988 | No |

The held-out corpus had 3,374 scored bytes in 1,474 BPE tokens across 11 paragraphs, after excluding 1 overlapping paragraph. Every byte is scored once. The unigram scored **4.864044 BPB** and the bigram **4.089213 BPB** on the same bytes. The retained paragraphs had zero normalized paragraph or sentence overlap with train and dev. The held-out byte count was not pinned before the lock.

| Held-out source | Paragraphs | Bytes | Normalized LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

The bytes column counts paragraph text without the added LF, so the scored total is 11 bytes larger.

| Arm | Beyond SD (pp) | Beyond range | @128 range | Latest of 4 range | Stale of 4 range | Latest of 2 range | BPB SD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 1.92 | 20.83%–27.86% | 20.31%–28.12% | 21.48%–29.30% | 18.75%–28.91% | 45.31%–53.91% | 0.0219 |
| `pure_gdn_tied_decoupled` | 2.24 | 20.83%–28.12% | 22.66%–33.59% | 20.31%–28.52% | 18.75%–26.56% | 48.83%–54.69% | 0.0568 |
| `gdn_soft_kv_untied` | 2.98 | 79.43%–89.06% | 72.66%–86.72% | 80.86%–90.23% | 4.30%–10.16% | 87.11%–95.31% | 0.0524 |
| `gdn_soft_kv_tied_full` | 12.80 | 58.33%–87.76% | 50.78%–85.94% | 59.38%–88.28% | 4.69%–19.92% | 72.66%–94.14% | 0.0525 |
| `gdn_soft_kv_tied_decoupled` | 14.71 | 45.57%–91.41% | 42.97%–90.62% | 50.00%–90.62% | 4.69%–15.23% | 69.92%–94.53% | 0.0772 |
| `gdn_soft_kv_tied_decoupled_reinvested` | 30.17 | 23.18%–90.36% | 17.19%–85.94% | 24.22%–90.62% | 5.08%–28.12% | 46.88%–94.53% | 0.0456 |

| Seed | Pure untied | Pure decoupled | Untied | Full | Decoupled | Reinvested |
| --- | --- | --- | --- | --- | --- | --- |
| 9881001 | 23.18% | 28.12% | 87.24% | 84.11% | 45.57% | 63.28% |
| 9881012 | 23.96% | 25.78% | 84.90% | 58.33% | 84.64% | 84.64% |
| 9881023 | 23.70% | 26.56% | 79.43% | 83.85% | 89.32% | 30.47% |
| 9881034 | 20.83% | 20.83% | 87.76% | 87.76% | 79.95% | 27.60% |
| 9881045 | 27.86% | 26.04% | 89.06% | 63.28% | 87.76% | 23.18% |
| 9881056 | 23.96% | 27.60% | 87.24% | 58.33% | 83.07% | 90.36% |
| 9881067 | 23.96% | 24.74% | 86.98% | 83.07% | 91.41% | 85.16% |
| 9881078 | 23.44% | 25.26% | 84.90% | 65.10% | 85.16% | 24.74% |

## Parameters, state and throughput

| Arm | Backbone params | Total params | Attention/KV B | Recurrent B | Pooled tok/s | Mean train s |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 1,334 | 31,087 | 0 | 448 | 393.5 | 74.6 |
| `pure_gdn_tied_decoupled` | 1,334 | 16,849 | 0 | 448 | 369.3 | 75.2 |
| `gdn_soft_kv_untied` | 1,319 | 31,072 | 728 | 156 | 307.2 | 76.5 |
| `gdn_soft_kv_tied_full` | 1,319 | 15,697 | 728 | 156 | 296.6 | 76.2 |
| `gdn_soft_kv_tied_decoupled` | 1,319 | 16,834 | 728 | 156 | 271.9 | 79.4 |
| `gdn_soft_kv_tied_decoupled_reinvested` | 15,547 | 31,062 | 728 | 644 | 163.1 | 209.9 |

Backbone spread across arms 1–5 was **1.1372%**. Arms 3 and 6 differed by **0.0322%** in total. Arms 4 and 5 share a backbone and differ by 1,137 total parameters (7.2434%). Tying saved 15,375 head parameters when full and 14,238 when decoupled. Persistent soft-KV state is 728 B, not the 768 B of Wave 46, because the width is 14. State counts persistent arrays over a 256-token stream. Streaming speed pools tokens and seconds across seed cells under three-worker contention with a concurrent Wave 47 run.

## All registered Holm contrasts

Two-sided paired Student t uses seven degrees of freedom. Holm adjusts 72 recall tests and nine prose tests in their respective families. Recall differences are in percentage points and are first arm minus second. Of the 72 recall tests, 16 are Holm-significant at 0.05, and every one is a soft-KV versus pure contrast. Two prose tests are significant.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | -8.01 / 1 | -11.23 / 1 | -15.62 / 0.370499 | -12.01 / 1 |
| Decoupled − Untied | -3.52 / 1 | -5.66 / 1 | -6.05 / 1 | -3.52 / 1 |
| Decoupled − Full | +4.49 / 1 | +5.57 / 1 | +9.57 / 1 | +8.50 / 1 |
| Reinvested − Untied | -34.47 / 0.967696 | -32.91 / 0.967696 | -33.20 / 0.79868 | -30.66 / 0.967696 |
| Reinvested − Decoupled | -30.96 / 1 | -27.25 / 1 | -27.15 / 1 | -27.15 / 1 |
| Untied − Pure untied | +68.36 / 2.13387e-09 | +67.87 / 1.40181e-09 | +60.74 / 5.49253e-08 | +57.62 / 1.80895e-06 |
| Decoupled − Pure decoupled | +66.11 / 0.000192388 | +58.98 / 0.000492112 | +54.88 / 0.00311709 | +51.86 / 0.0023597 |
| Pure decoupled − Pure untied | -1.27 / 1 | +3.22 / 1 | -0.20 / 1 | +2.25 / 1 |
| Reinvested − Pure untied | +33.89 / 0.959903 | +34.96 / 0.769528 | +27.54 / 1 | +26.95 / 1 |

| Contrast | Beyond Δ / Holm p | Latest of 4 Δ / Holm p | Stale of 4 Δ / Holm p | Latest of 2 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | -12.96 / 1 | -11.91 / 1 | +4.44 / 1 | -8.06 / 1 |
| Decoupled − Untied | -5.08 / 1 | -5.52 / 1 | +2.78 / 1 | -4.44 / 1 |
| Decoupled − Full | +7.88 / 1 | +6.40 / 1 | -1.66 / 1 | +3.61 / 1 |
| Reinvested − Untied | -32.26 / 0.902073 | -32.28 / 0.891413 | +10.16 / 0.468529 | -22.02 / 0.696832 |
| Reinvested − Decoupled | -27.18 / 1 | -26.76 / 1 | +7.37 / 1 | -17.58 / 1 |
| Untied − Pure untied | +62.08 / 1.27903e-08 | +61.77 / 5.82486e-08 | -18.80 / 0.000221028 | +42.68 / 9.0981e-07 |
| Decoupled − Pure decoupled | +55.24 / 0.00125806 | +56.01 / 0.000344236 | -15.62 / 0.000582216 | +37.30 / 0.000173103 |
| Pure decoupled − Pure untied | +1.76 / 1 | +0.24 / 1 | -0.39 / 1 | +0.93 / 1 |
| Reinvested − Pure untied | +29.82 / 1 | +29.49 / 1 | -8.64 / 1 | +20.65 / 0.769528 |

| Prose contrast | BPB Δ | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | -0.130768 | [-0.1970, -0.0646] | 0.00228752 | 0.0183002 |
| Decoupled − Untied | +0.039552 | [-0.0443, +0.1234] | 0.301577 | 1 |
| Decoupled − Full | +0.170320 | [+0.0938, +0.2469] | 0.00117046 | 0.0105342 |
| Reinvested − Untied | +0.076369 | [+0.0145, +0.1382] | 0.0223096 | 0.156167 |
| Reinvested − Decoupled | +0.036817 | [-0.0568, +0.1304] | 0.383267 | 1 |
| Untied − Pure untied | -0.037430 | [-0.0913, +0.0165] | 0.144544 | 0.72272 |
| Decoupled − Pure decoupled | -0.019880 | [-0.1150, +0.0753] | 0.636433 | 1 |
| Pure decoupled − Pure untied | +0.022003 | [-0.0222, +0.0662] | 0.277646 | 1 |
| Reinvested − Pure untied | +0.038939 | [-0.0053, +0.0832] | 0.076088 | 0.456528 |

Beyond-window recall contrasts for the two questions, with intervals:

| Contrast | Δ pp | 95% CI pp | Raw p | Holm p | Seed wins/losses |
| --- | --- | --- | --- | --- | --- |
| Full − Untied | -12.96 | [-24.35, -1.57] | 0.0311017 | 1 | 1/6 |
| Decoupled − Untied | -5.08 | [-18.21, +8.06] | 0.390974 | 1 | 3/5 |
| Decoupled − Full | +7.88 | [-10.69, +26.45] | 0.349274 | 1 | 6/2 |
| Reinvested − Untied | -32.26 | [-57.21, -7.30] | 0.0184096 | 0.902073 | 1/7 |
| Reinvested − Decoupled | -27.18 | [-56.35, +1.99] | 0.0633928 | 1 | 2/5 |

With eight seeds the Holm adjustment over 72 tests leaves little power for contrasts of 5–15 pp when seed SD is 13–30 pp. The non-significant tied-versus-untied differences are weak evidence, not evidence of no effect.

## Development and untrained gates

All 66 seed–arm controls passed before freeze, with a maximum of **37.50%** across 264 lag counts. All 48 held-out untrained records matched their pre-freeze counterparts, and each arm's held-out maximum is in the table below. Trained calibration used seed 11 alone with 900 Adam updates and label smoothing 0.1 on the prose loss. The schedule estimate was **1387.32 s**. Dev unigram and bigram scored 4.825210 and 4.048595 BPB over 3,455 bytes in 1,460 tokens.

| Arm | @16 | @48 | @80 | @128 | Beyond | BPB | Unigram gain | Bigram gain | Untrained dev max | Untrained held-out max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 26.56% | 35.16% | 28.91% | 21.88% | 28.65% | 3.836536 | +0.988674 | +0.212059 | 32.81% | 35.16% |
| `pure_gdn_tied_decoupled` | 24.22% | 25.78% | 25.00% | 28.91% | 26.56% | 3.729567 | +1.095643 | +0.319028 | 30.47% | 30.47% |
| `gdn_soft_kv_untied` | 98.44% | 92.97% | 91.41% | 91.41% | 91.93% | 3.785045 | +1.040165 | +0.263551 | 30.47% | 37.50% |
| `gdn_soft_kv_tied_full` | 93.75% | 88.28% | 89.06% | 78.91% | 85.42% | 3.580417 | +1.244792 | +0.468178 | 32.81% | 35.16% |
| `gdn_soft_kv_tied_decoupled` | 91.41% | 82.81% | 85.94% | 79.69% | 82.81% | 3.824932 | +1.000278 | +0.223663 | 31.25% | 35.16% |
| `gdn_soft_kv_tied_decoupled_reinvested` | 92.97% | 90.62% | 92.19% | 88.28% | 90.36% | 3.796368 | +1.028842 | +0.252227 | 28.12% | 29.69% |

## Execution and verification

The single execution completed 48 cells in **1747.74 s (29.1 min)** with three workers at nice 10 on Host R Ubuntu WSL1, while a Wave 47 run shared the machine. That exceeds the 1,500 s ceiling that the dev estimate (1,387 s) had to meet. The gate applies to the estimate, and the reinvested arm trained for 155.1–251.7 s per cell (mean 209.9 s over its eight cells; 162.7–263.1 s wall, mean 220.1 s), longer than the dev cell's 155 s on average. Each cell consumed 900 updates of eight 177-token recall episodes and twelve 25-token prose windows, excluding evaluation and streaming.

Byte-for-byte reconstruction SHA-256 `4ff861b89934d3b7a4baed8198c77d27c2f543a9eb0435a097b1759a2a757aa8`. Maximum absolute independent Student-t and Holm p-value error 3.17e-13. The audit also refits the BPE merges from the training prose and matched their SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`.

Targeted pytest on the frozen checkout passed under both umasks.

| Umask | Targeted result |
| --- | --- |
| 0077 | 132 passed in 32.26s |
| 0022 | 132 passed in 30.56s |

Parity uses seed 11 and the registered 177-token probe, with merged tokens mixed in after position 120. The gate is the float64 column. Float32 at σ = 0.5 exceeds 1e-5 for three arms, from one-ulp differences amplified by 0.995-retention recurrences.

| Arm | Float32 init | Float32 σ = 0.5 | Float64 init | Float64 σ = 0.5 |
| --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 1.65e-06 | 1.01e-05 | 0.0 | 0.0 |
| `pure_gdn_tied_decoupled` | 7.15e-07 | 3.05e-05 | 0.0 | 0.0 |
| `gdn_soft_kv_untied` | 9.54e-07 | 3.81e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_full` | 3.73e-07 | 3.10e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_decoupled` | 4.02e-07 | 9.54e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_decoupled_reinvested` | 1.49e-06 | 3.96e-05 | 0.0 | 0.0 |

Future-token influence was exactly 0.0 for every arm at both initialization and σ = 0.5.

Replay the audit on Host R from a checkout of the freeze. The locked journal and payload are in `/var/tmp/tmt-w47b-d41-d52-bpe-tying-soft-kv`.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w47b_bpe_tying_soft_kv.py --mode audit
```

## Provenance

Base `431ee975883915220a5d00706916644236229444`. Freeze `4017e742ea0af67890e49446163f1744e04b17d3`. A pickaxe scan of all refs found the held-out seed literals `9881001` and `9881078` only in the Swarm operations commit `35c3b55` that dispatched this wave and names the range `9881001..9881078`. No experiment used them before this run. The private lock was acquired once before any held-out corpus read.

| Artifact | LF SHA-256 |
| --- | --- |
| `controls.json` | `d2e0e5413c938907f56f45cf72223bfbd273173437d7263aa24a3e25aff30919` |
| `dev-b.json` | `3b1128a8fe276e0c7350c303a65e9f716057082701f7a6c147cd91a47d9529b2` |
| `held_out_w47b.lock` | `f0c8b76f90e156ff7c348a9cf7131d0f964bd18885a199083ecd7914aeebc5a4` |
| `held_out.rows.jsonl` | `f741b951fd6a14d173a47824767736b15f76b188c48815d11272cd03ec41276a` |
| `held_out.json` | `4ff861b89934d3b7a4baed8198c77d27c2f543a9eb0435a097b1759a2a757aa8` |
| `held-run.log` | `942ea21a1cff1c7cb08be5217a1bf61508f3aba247b5a543fff064bf0a42fc4a` |

Training corpus LF SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`. Held-out corpus LF SHA-256 `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`.

## Note 1 — Post-Audit Validator & Reporting Remediation

This note answers the `0/0/2/2` findings of `VPS-AUDIT-CODEX-W47B-D41-D52-BPE-TYING-SOFT-KV`. Held-out was **not** re-run, and no recorded metric, contrast or artifact changed. The locked `held_out.json` (`4ff861b8…7aa8`) and `held_out.rows.jsonl` (`f741b951…276a`) still hash to the values in Provenance, and the strengthened audit accepts them (6 arms, 48 cells, byte-identical payload reconstruction).

- **M1, journal validation** (`src/tmt/runtime/w47b_bpe_tying_soft_kv.py`). Each lag holds 64 revised and 64 unrevised probes, so the revised-correct count must lie between the sum of `max(0, hits − 64)` and the sum of `min(64, hits)` over the four lags. Sixty-four correct revised probes with zero correct probes at every lag now raise `JournalError`, as does a stale count above the number of wrong answers. Per-arm `params` and `backbone_params` must be exact `int` values equal to the registered `TokenModel(arm)` counts, which rejects forged counts such as `10**400` in any row. `audit_journal` now checks that every corpus digest is `[0-9a-f]{64}` and recomputes the training and held-out corpus digests, document manifests, record and exclusion counts, baselines and BPE metadata (`vocab` 1025, 768 merges, tokenizer digest, token and byte counts) from the registered documents at the base commit. Any mismatch is rejected even when journal and payload agree. All validation failures from `audit_journal` surface as `JournalError`.
- **M2, recall framing** (this document). The opening no longer says every soft-KV arm won every seed. The two backbone-matched soft-KV arms won 8–0 against their pure baselines, and the reinvested arm went 7–1 against pure untied. The headline now states the registered decisions: Question A is inconclusive and Question B met neither win condition. No number changed.
- **L1, robustness.** `RecursionError` from deeply nested JSON in the lock, journal, payload and evidence artifacts becomes a `JournalError`. A stream duration must be at least the smallest normal float and give finite per-row and pooled throughput, so a value such as `5e-324` is rejected.
- **L2, reinvested timing.** The locked journal, read-only, gives the reinvested arm 155.1 s minimum, 251.7 s maximum and 209.9 s mean training time over eight cells (wall 162.7–263.1 s, mean 220.1 s). The earlier "186–210 s" range was wrong and the table's 209.9 s mean was right. The Execution text is corrected.

Regression tests cover each case above. Targeted `test/runtime/test_w47b_bpe_tying_soft_kv.py` gives 144 passed under both `umask 0077` and `umask 0022` on Host R WSL1. Full-suite re-verification is deferred to the VPS re-audit. The preregistration, model and runner are byte-identical to the freeze.

| File at remediation | LF SHA-256 |
| --- | --- |
| `docs/w47b-d41-d52-bpe-tying-soft-kv-prereg.md` | `c435f3c6f7f4adbf0f2fdc2dde7ca10c0b4c380281cbe6fb2942cbd13b366f74` |
| `scripts/run_w47b_bpe_tying_soft_kv.py` | `2b8b833c765911ce2464a0b464de1b802e70f927e52703fd51118fa4e2b4cffd` |
| `src/tmt/model/w47b_bpe_tying_soft_kv.py` | `d9d0da7ed9c8be2bdb9a0b223a1630ce0c36c7062fadac460380b22b8d48bec6` |
| `src/tmt/runtime/w47b_bpe_tying_soft_kv.py` | `77e964bb2fe71d4f972c4c3bdcab89b40edea7a8e5fe65ee77cf37c3e63aec40` |
| `test/runtime/test_w47b_bpe_tying_soft_kv.py` | `c63fbe5dfd9e96d98cd794993061fdf38229bd73407df8f4270049e4864e4276` |

This report's own digest cannot appear inside it. It is given in the remediation commit report.
