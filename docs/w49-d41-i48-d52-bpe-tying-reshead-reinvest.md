# Wave 49 results · D#41 × I#48 × D#52

The residual-adapter tied head showed no statistically detectable recall difference from the decoupled head and beat it on prose, and the stabilised reinvestment improved prose but did not improve recall or end collapses. Over ten fresh seeds, label-free orthogonal soft KV beat the matched pure-GDN arm by **+53.28 percentage points** untied (Holm p = 0.00159) and by **+42.60** with the stabilised reinvested stack (Holm p = 0.0442). No tied soft-KV arm scored significantly below the untied arm on recall (every Holm p = 1). The beyond-window differences against untied for the full, decoupled and reshead heads range from −0.62 pp (full) to +10.47 pp (decoupled). That range excludes the stabilised tied arm, whose point estimate is −10.68 pp against untied (95% CI −27.17 to +5.82, five seed wins and five losses, 2 of 10 seeds collapsed).

**Q1 (residual-adapter head).** `gdn_soft_kv_tied_reshead` scored 85.76% beyond-window recall at 16,848 parameters. Against the decoupled head at 16,834 parameters (87.66%) the difference is −1.90 pp (95% CI −6.12 to +2.31, Holm p = 1), so no recall difference is statistically detectable. On prose the adapter is clearly better: 3.4373 BPB against 3.6441 (−0.2068, CI −0.2840 to −0.1296, Holm p = 0.00132). It also preserves plain tying's prose. Against full tying the BPB difference is −0.0137 with an upper bound of +0.0486, inside the registered +0.05 margin by 0.0014. Its recall interval against untied soft KV is +8.57 pp (CI −7.05 to +24.18), which the registered ±10 pp rule leaves **inconclusive**. The registered Pareto test is **not met**: arm 5's recall point estimate is below arm 4's, even though its prose gain is Holm-significant. The honest reading is that the adapter showed no detectable recall difference from the decoupled head and beat it on prose, without the registered rule's joint evidence of dominance. The adapter arm never collapsed (0 of 10 seeds) and had a 4.47 pp seed SD, against 11.23 pp for full tying and 20.72 pp for untied.

**Q2 (stabilised reinvestment).** `gdn_soft_kv_tied_reinvested_stab` matched the untied total to 0.2581% and **won on prose only**: 3.3845 BPB against 3.5646 (−0.1801, CI −0.2311 to −0.1291, Holm p = 0.0002), the lowest BPB of any arm. It did **not** win on recall: 66.51% against 77.19% (−10.68 pp, CI −27.17 to +5.82, Holm p = 1; five seed wins and five losses). It did not eliminate collapse. Two of ten seeds (9921001 at 24.48% and 9921056 at 23.96%) stayed at chance, against four of eight for the Wave 47B reinvested arm. The dev gate that required zero collapses on all three dev seeds did not carry over to held-out seeds, which is the single-calibration-seed warning that Wave 47B recorded. The untied arm also collapsed on one seed (9921001, 24.22%) despite its embedding-copy initialisation. The stabilised stack trains 2.6 times slower than the matched arms (140.6 s against 54.4–55.6 s per cell) and streams at 248.9 tok/s against 381.8–488.5.

[Preregistration](w49-d41-i48-d52-bpe-tying-reshead-reinvest-prereg.md)

## Held-out recall and prose

Each lag has 1,280 queries across ten seeds. The three revision metrics each pool 2,560 queries. Chance is 25% for four choices and 50% for two. Lower stale selection and lower BPB are favourable. A joint pass needs at least 55% beyond-window recall, at least 0.50 BPB gain over the unigram and a strict bigram gain.

| Arm | @16 | @48 | @80 | @128 | Beyond window |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 26.17% | 22.11% | 24.69% | 24.92% | 23.91% |
| `gdn_soft_kv_untied` | 85.08% | 80.00% | 76.80% | 74.77% | 77.19% |
| `gdn_soft_kv_tied_full` | 89.06% | 79.92% | 75.62% | 74.14% | 76.56% |
| `gdn_soft_kv_tied_decoupled` | 94.38% | 88.91% | 88.28% | 85.78% | 87.66% |
| `gdn_soft_kv_tied_reshead` | 93.75% | 87.34% | 85.86% | 84.06% | 85.76% |
| `gdn_soft_kv_tied_reinvested_stab` | 75.31% | 69.92% | 67.27% | 62.34% | 66.51% |

| Arm | Latest of 4 | Stale of 4 | Latest of 2 | Prose BPB | Unigram gain | Bigram gain | Joint pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 25.16% | 24.84% | 50.43% | 3.565513 | +1.298531 | +0.523700 | No |
| `gdn_soft_kv_untied` | 76.88% | 10.35% | 84.80% | 3.564608 | +1.299436 | +0.524605 | Yes |
| `gdn_soft_kv_tied_full` | 76.56% | 11.29% | 86.45% | 3.450969 | +1.413075 | +0.638244 | Yes |
| `gdn_soft_kv_tied_decoupled` | 87.19% | 7.77% | 91.80% | 3.644101 | +1.219943 | +0.445112 | Yes |
| `gdn_soft_kv_tied_reshead` | 85.08% | 7.85% | 91.21% | 3.437260 | +1.426785 | +0.651954 | Yes |
| `gdn_soft_kv_tied_reinvested_stab` | 66.91% | 13.59% | 78.20% | 3.384501 | +1.479543 | +0.704713 | Yes |

The held-out corpus had 3,374 scored bytes in 1,474 BPE tokens across 11 paragraphs, after excluding 1 overlapping paragraph. Every byte is scored once. The unigram scored **4.864044 BPB** and the bigram **4.089213 BPB** on the same bytes. The retained paragraphs had zero normalised paragraph or sentence overlap with train and dev. The held-out byte count was not pinned before the lock. These are the same two documents that Wave 47B scored, so the corpus hash below matches that wave's, while every seed is new.

| Held-out source | Paragraphs | Bytes | Normalised LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

The bytes column counts paragraph text without the added LF, so the scored total is 11 bytes larger.

| Arm | Beyond SD (pp) | Beyond range | @128 range | Latest of 4 range | Stale of 4 range | Latest of 2 range | BPB SD | Seeds below 40% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 1.40 | 20.83%–26.56% | 18.75%–30.47% | 22.27%–28.12% | 22.27%–26.56% | 46.48%–55.08% | 0.0512 | 10 of 10 |
| `gdn_soft_kv_untied` | 20.72 | 24.22%–90.89% | 19.53%–88.28% | 23.05%–91.80% | 3.91%–27.34% | 49.22%–95.31% | 0.0479 | 1 of 10 |
| `gdn_soft_kv_tied_full` | 11.23 | 51.30%–89.84% | 50.00%–89.84% | 55.08%–88.28% | 5.47%–17.97% | 75.78%–92.97% | 0.0697 | 0 of 10 |
| `gdn_soft_kv_tied_decoupled` | 3.26 | 82.55%–92.19% | 73.44%–92.19% | 82.42%–93.36% | 3.12%–13.28% | 86.72%–96.88% | 0.0894 | 0 of 10 |
| `gdn_soft_kv_tied_reshead` | 4.47 | 75.26%–90.62% | 73.44%–89.06% | 73.83%–89.45% | 3.91%–14.06% | 83.98%–94.92% | 0.0501 | 0 of 10 |
| `gdn_soft_kv_tied_reinvested_stab` | 25.92 | 23.96%–89.58% | 15.62%–86.72% | 21.09%–90.23% | 4.30%–30.47% | 45.31%–94.92% | 0.0385 | 2 of 10 |

The pure arm sits at chance by design, so its ten seeds "below 40%" are the expected baseline and not collapses.

| Seed | Pure untied | Untied | Full | Decoupled | Reshead | Stabilised |
| --- | --- | --- | --- | --- | --- | --- |
| 9921001 | 23.70% | 24.22% | 71.61% | 84.38% | 85.94% | 24.48% |
| 9921012 | 23.96% | 61.20% | 85.94% | 91.41% | 88.02% | 77.60% |
| 9921023 | 24.48% | 88.28% | 79.69% | 88.54% | 75.26% | 74.22% |
| 9921034 | 24.48% | 88.54% | 89.84% | 90.62% | 87.50% | 60.42% |
| 9921045 | 23.96% | 88.02% | 74.74% | 86.20% | 85.42% | 88.54% |
| 9921056 | 23.96% | 87.76% | 51.30% | 85.68% | 84.64% | 23.96% |
| 9921067 | 23.18% | 90.89% | 66.67% | 85.42% | 90.62% | 88.80% |
| 9921078 | 26.56% | 73.44% | 81.25% | 82.55% | 89.58% | 49.74% |
| 9921089 | 20.83% | 83.33% | 80.21% | 92.19% | 88.54% | 87.76% |
| 9921100 | 23.96% | 86.20% | 84.38% | 89.58% | 82.03% | 89.58% |

Seed 9921001 collapsed both the untied and the stabilised arm to chance while all three tied soft-KV arms with a single block stayed at 71.6–85.9%. The two arms differ in head and depth, so a shared cause could be the seed's training stream, but the data cannot separate that from independent optimisation failures of the untied head and the three-block stack.

## Parameters, state and throughput

| Arm | Backbone params | Total params | Attention/KV B | Recurrent B | Pooled tok/s | Mean train s |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 1,334 | 31,087 | 0 | 448 | 488.5 | 54.4 |
| `gdn_soft_kv_untied` | 1,319 | 31,072 | 728 | 156 | 392.1 | 55.5 |
| `gdn_soft_kv_tied_full` | 1,319 | 15,697 | 728 | 156 | 392.6 | 54.8 |
| `gdn_soft_kv_tied_decoupled` | 1,319 | 16,834 | 728 | 156 | 385.4 | 55.6 |
| `gdn_soft_kv_tied_reshead` | 1,319 | 16,848 | 728 | 156 | 381.8 | 54.6 |
| `gdn_soft_kv_tied_reinvested_stab` | 15,463 | 30,992 | 728 | 644 | 248.9 | 140.6 |

Backbone spread across arms 1–5 was **1.1372%**. Arms 2 and 6 differed by **0.2581%** in total, arms 2 and 1 by 0.0483% and arms 4 and 5 by **0.0832%**. Arms 3 and 5 share a backbone and differ by 1,151 total parameters. Tying saved 14,224 head parameters with the adapter, 14,238 with the decoupled head and 15,375 when full. State counts persistent arrays over a 256-token stream. Streaming speed pools tokens and seconds across seed cells under three-worker contention with other Host R jobs.

## All registered Holm contrasts

Two-sided paired Student t uses nine degrees of freedom. Holm adjusts 80 recall tests and ten prose tests in their respective families. Recall differences are in percentage points and are first arm minus second. Of the 80 recall tests, 14 are Holm-significant at 0.05, and every one is a soft-KV versus pure contrast (untied or stabilised against `pure_gdn_untied`). Six of the ten prose tests are significant.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | +3.98 / 1 | -0.08 / 1 | -1.17 / 1 | -0.62 / 1 |
| Decoupled − Untied | +9.30 / 1 | +8.91 / 1 | +11.48 / 1 | +11.02 / 1 |
| Decoupled − Full | +5.31 / 1 | +8.98 / 1 | +12.66 / 0.0665 | +11.64 / 1 |
| Reshead − Untied | +8.67 / 1 | +7.34 / 1 | +9.06 / 1 | +9.30 / 1 |
| Reshead − Full | +4.69 / 1 | +7.42 / 1 | +10.23 / 1 | +9.92 / 1 |
| Reshead − Decoupled | -0.62 / 1 | -1.56 / 1 | -2.42 / 1 | -1.72 / 1 |
| Stab − Untied | -9.77 / 1 | -10.08 / 1 | -9.53 / 1 | -12.42 / 1 |
| Stab − Reshead | -18.44 / 1 | -17.42 / 1 | -18.59 / 1 | -21.72 / 1 |
| Untied − Pure | +58.91 / 0.00104 | +57.89 / 0.00083 | +52.11 / 0.00234 | +49.84 / 0.0027 |
| Stab − Pure | +49.14 / 0.0307 | +47.81 / 0.0343 | +42.58 / 0.0396 | +37.42 / 0.0889 |

| Contrast | Beyond Δ / Holm p | Latest of 4 Δ / Holm p | Stale of 4 Δ / Holm p | Latest of 2 Δ / Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | -0.62 / 1 | -0.31 / 1 | +0.94 / 1 | +1.64 / 1 |
| Decoupled − Untied | +10.47 / 1 | +10.31 / 1 | -2.58 / 1 | +6.99 / 1 |
| Decoupled − Full | +11.09 / 0.384 | +10.62 / 0.258 | -3.52 / 1 | +5.35 / 0.902 |
| Reshead − Untied | +8.57 / 1 | +8.20 / 1 | -2.50 / 1 | +6.41 / 1 |
| Reshead − Full | +9.19 / 1 | +8.52 / 1 | -3.44 / 1 | +4.77 / 1 |
| Reshead − Decoupled | -1.90 / 1 | -2.11 / 1 | +0.08 / 1 | -0.59 / 1 |
| Stab − Untied | -10.68 / 1 | -9.96 / 1 | +3.24 / 1 | -6.60 / 1 |
| Stab − Reshead | -19.24 / 1 | -18.16 / 1 | +5.74 / 1 | -13.01 / 1 |
| Untied − Pure | +53.28 / 0.00159 | +51.72 / 0.0029 | -14.49 / 0.00866 | +34.38 / 0.00182 |
| Stab − Pure | +42.60 / 0.0442 | +41.76 / 0.0489 | -11.25 / 0.202 | +27.77 / 0.0305 |

| Prose contrast | BPB Δ | 95% CI | Raw p | Holm p |
| --- | --- | --- | --- | --- |
| Full − Untied | -0.113639 | [-0.1763, -0.0510] | 0.00266 | 0.0133 |
| Decoupled − Untied | +0.079493 | [+0.0198, +0.1392] | 0.0147 | 0.0586 |
| Decoupled − Full | +0.193132 | [+0.1356, +0.2506] | 3.33e-05 | 0.000266 |
| Reshead − Untied | -0.127349 | [-0.1840, -0.0707] | 0.000659 | 0.00395 |
| Reshead − Full | -0.013710 | [-0.0760, +0.0486] | 0.63 | 1 |
| Reshead − Decoupled | -0.206842 | [-0.2840, -0.1296] | 0.000188 | 0.00132 |
| Stab − Untied | -0.180107 | [-0.2311, -0.1291] | 2.22e-05 | 0.0002 |
| Stab − Reshead | -0.052759 | [-0.1029, -0.0026] | 0.0412 | 0.123 |
| Untied − Pure | -0.000905 | [-0.0521, +0.0503] | 0.969 | 1 |
| Stab − Pure | -0.181013 | [-0.2268, -0.1352] | 9.03e-06 | 9.03e-05 |

Beyond-window recall contrasts for the two questions, with intervals:

| Contrast | Δ pp | 95% CI pp | Raw p | Holm p | Seed wins/losses |
| --- | --- | --- | --- | --- | --- |
| Full − Untied | -0.62 | [-17.65, +16.40] | 0.936 | 1 | 4/6 |
| Decoupled − Untied | +10.47 | [-3.94, +24.88] | 0.135 | 1 | 7/3 |
| Decoupled − Full | +11.09 | [+4.03, +18.16] | 0.0062 | 0.384 | 10/0 |
| Reshead − Untied | +8.57 | [-7.05, +24.18] | 0.246 | 1 | 4/6 |
| Reshead − Full | +9.19 | [+0.49, +17.90] | 0.0406 | 1 | 7/3 |
| Reshead − Decoupled | -1.90 | [-6.12, +2.31] | 0.334 | 1 | 3/7 |
| Stab − Untied | -10.68 | [-27.17, +5.82] | 0.177 | 1 | 5/5 |
| Stab − Reshead | -19.24 | [-38.11, -0.38] | 0.0464 | 1 | 2/8 |

With ten seeds and 80 Holm-adjusted recall tests, contrasts of 5–15 pp against seed SDs of 11–26 pp have little power. The non-significant recall differences, including the +11.09 pp decoupled advantage over full tying (ten seed wins, no losses, Holm p = 0.384), are weak evidence and not evidence of no effect. The Wave 47B replication contrasts agree in direction: full tying beat untied on prose (−0.114 against −0.131 before) and the decoupled head cost +0.193 BPB against full tying (+0.170 before). Recall did not reproduce Wave 47B's tied-arm instability. Decoupled tying had a 3.26 pp SD here against 14.71 pp there. This wave also changed the recall loss weight and the untied head initialisation, so the two waves are not directly comparable.

## Development and untrained gates

All 78 untrained cells passed before freeze with a maximum of **34.38%** across 312 lag counts. The dev-seed maximum was 32.81% and each arm's held-out-seed maximum is in the list below. All 60 held-out untrained records matched their pre-freeze counterparts. Trained calibration used all three dev seeds with 900 Adam updates, recall weight 3, label smoothing 0.1 on the prose loss and an embedding-copy untied head. The 60-cell schedule estimate was **1,274.86 s**. Dev unigram and bigram scored 4.825210 and 4.048595 BPB over 3,455 bytes in 1,460 tokens.

Beyond-window recall on dev seeds 11, 22 and 33 was 90.4 / 90.1 / 90.6% (untied), 91.7 / 87.0 / 91.4% (reshead) and 81.0 / 81.5 / 89.8% (stabilised). All three gated arms cleared the 70% gate on every dev seed, and every arm beat the dev bigram in every dev cell. The decoupled arm, which was not gated, scored 23.70% on dev seed 33. The preregistration lists the earlier failed calibration attempts. Held-out untrained maxima were 28.91% (pure), 34.38% (untied, full, decoupled and reshead) and 31.25% (stabilised).

## Execution and verification

The single execution completed 60 cells in **1,504.85 s (25.1 min)** with three workers at nice 10 on Host R Ubuntu WSL1, while other Host R jobs ran on the same machine. That is 18.0% above the 1,274.86 s dev estimate and under the 1,800 s cap. The stabilised arm took 120–196 s per cell. Each cell consumed 900 updates of eight 177-token recall episodes and twelve 25-token prose windows, excluding evaluation and streaming. The run took the private lock once before any held-out corpus read and did not restart.

Byte-for-byte reconstruction SHA-256 `8fed0ffa95aadef081e64f191265bffa86a2faeec4de5bb02131edcb9ebafd45`. Maximum absolute independent Student-t and Holm p-value error 2.12e-13. The audit also refits the BPE merges from the training prose and matched their SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`.

Targeted pytest on the frozen checkout passed under both umasks, and the checkout stayed clean.

| Umask | Targeted result |
| --- | --- |
| 0077 | 269 passed in 29.59s |
| 0022 | 269 passed in 29.37s |

Parity uses seed 11 and the registered 177-token probe, with merged tokens mixed in after position 120. The gate is the float64 column. Float32 is reported and bounded at 1e-3. Float32 at σ = 0.5 exceeds 1e-5 for the pure and stabilised arms, from one-ulp differences amplified by 0.995-retention recurrences.

| Arm | Float32 init | Float32 σ = 0.5 | Float64 init | Float64 σ = 0.5 |
| --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 6.56e-07 | 1.03e-05 | 0.0 | 0.0 |
| `gdn_soft_kv_untied` | 3.73e-07 | 3.81e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_full` | 3.73e-07 | 3.10e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_decoupled` | 4.02e-07 | 9.54e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_reshead` | 3.58e-07 | 9.54e-06 | 0.0 | 0.0 |
| `gdn_soft_kv_tied_reinvested_stab` | 2.68e-07 | 1.81e-05 | 0.0 | 0.0 |

Future-token influence was exactly 0.0 for every arm at both initialisation and σ = 0.5.

Replay the audit on Host R from a checkout of the freeze. The locked journal and payload are in `/var/tmp/tmt-w49-d41-i48-d52-bpe-tying-reshead-reinvest`.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w49_bpe_tying_reshead_reinvest.py --mode audit
```

## Limits

The `:` and `;` delimiters separate target from decoy bindings for every arm, which acts as an unmeasured input cue whose effect on absolute recall is not isolated or measured in this wave. Wave 48 is the designated matched-delimiter control. Its artifacts are not part of base `5b68ae1`, and this wave did not read them, so the cue's effect is disclosed and not measured here. The recall weight of 3 and the untied head's embedding-copy initialisation were chosen on dev seeds after the Wave 47B settings failed the zero-collapse gate. They apply to all arms and were fixed before any held-out seed or text was read, but they make the untied baseline different from Wave 47B's. The held-out documents are the same two that Wave 47B used. Ten seeds give limited power for the 5–15 pp contrasts. No recall contrast outside the soft-KV-versus-pure family is Holm-significant, and the stabilised-minus-reshead interval (−38.11 to −0.38 pp) excludes zero only before adjustment.

## Provenance

Base `5b68ae13602e2ac337f71461ed7f3b8e40486727`. Freeze `f6cde0f3605d99b90b478fc4a35b0e57116040f2`. A pickaxe scan of every git ref and of the local operations memory clone (`1f92d19`) found none of the held-out seed literals before this run. The private lock was acquired once before any held-out corpus read.

| Artifact | LF SHA-256 |
| --- | --- |
| `controls.json` | `bae4b07aeabb3ba273e497c64ba73b2fdc0efc952fa1619a39d0f0ecb0a72811` |
| `dev.json` | `cd86ce001b02fb1ba2467d514fb1dda51f84b95ebcaed7137a017ba79ab27dc5` |
| `held_out_w49.lock` | `73f5ee84cb2035fc9d12fbad9d56047a7cff94a475063759b1834f5ad04619c2` |
| `held_out.rows.jsonl` | `8f8c839b55a183b6d7894814b532dfd8513a07b92707032c0ab6fe79cd35c200` |
| `held_out.json` | `8fed0ffa95aadef081e64f191265bffa86a2faeec4de5bb02131edcb9ebafd45` |
| `held-run.log` | `14b7b6a961e3827078a7ff75042661226cd25c90ce5a4ba34d87677399ac699c` |

Training corpus LF SHA-256 `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`. Held-out corpus LF SHA-256 `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`.

## Note 1 — Post-Audit Validator, Umask & Scope Clarifications

A post-run audit found four validator and test defects (M1–M4) and three scope statements that read stronger than the evidence (L1–L3). This note changes no held-out metric, contrast, row, journal byte or payload byte. The frozen preregistration, launcher and model are byte-identical to the freeze, and the held-out mode was not run again.

**Validator and test fixes.**

- **M1 — umask test parent.** The `0177` and `0277` cases of `test_root_and_private_files_are_pinned_whatever_the_umask` created pytest's `tmp_path` after `os.umask`, so an unprivileged user got a `0600` or `0500` parent and `mkdir` raised `PermissionError`. Root hid this. The `umask` fixture now depends on `tmp_path`, so the accessible `0700` parent exists before the umask applies, and the test still checks that the runtime creates the `0700` artifact root and the `0600` lock, journal and output under every umask. It was reproduced and checked as uid 65534 on Host R WSL1: both restrictive cases failed before the fix, and the permission and umask tests pass after it.
- **M2 — strict `audit_journal(evidence=True)`.** Evidence mode now recomputes the registered inputs from the pinned documents at base `5b68ae13` and compares them with the journal, rather than only checking journal against payload. It requires lowercase 64-hex training and held-out corpus digests, both document manifests, the record and exclusion counts, the training-only unigram and bigram baselines, and the exact BPE record (`vocab` 1025, 768 merges, the tokenizer digest, 1,474 scoring tokens and 3,374 scoring bytes). It also requires a real freeze commit that is a direct child of the base with exactly the five registered additions, and a preregistration at that commit that pins the lock's controls and dev digests. A nonexistent or forged freeze is rejected even when the lock agrees with it. A missing, empty or partial `bpe` record is a `JournalError`, never a `KeyError`.
- **M3 — revised keys against per-lag counts.** Each lag has 64 revised and 64 unrevised probes. The pooled revised hits must now satisfy `sum(max(0, hits − 64)) ≤ revised hits ≤ sum(min(hits, 64))` over the four lags, and stale hits cannot exceed wrong answers. This rejects 160 revised hits with no lag hit and also 0 revised hits with perfect lag recall.
- **M4 — numeric checks before arithmetic.** Byte counts must be integers in `(0, 10⁶]` and nats must be below 1,000,000 before any product or quotient, so `10**400` and mismatched corpus byte counts are `ValidationError`s and no longer an `OverflowError`. Stream durations must be at least the smallest normal float with a finite 256-token throughput, per row and pooled. The terminal `wall_seconds` must be a positive, finite, bounded number, and `False`, `NaN` and `inf` are rejected. As a backstop, an arithmetic or structure fault inside the audit is raised as a `JournalError`.

**Clarifications.**

- **L1.** The headline range of beyond-window differences against untied covers the full, decoupled and reshead heads only. The stabilised tied arm is outside it at −10.68 pp, with 2 of 10 seeds collapsed. The reshead recall result is "no detectable difference from the decoupled head", not a demonstrated tie.
- **L2.** The `:` versus `;` delimiter is an unmeasured input cue. It acts together with the repeated-key structure of the episodes, and this wave did not isolate either. The guard test checks the two markers and that no auxiliary loss, label or teacher tensor carries the role. It does not prove that the delimiter is the only cue, so it is now named for what it checks.
- **L3.** The reshead arm starts approximately equal to full tying, not identical to it. With shared embeddings the initial logit difference is 4.83e-6 (seed 5, unit-RMS input). Only the first adapter factor `U` has exactly zero initial gradient. The second factor `V`, the gain and the bias receive non-zero gradients from step 0 (largest absolute values 11.4, 10.1 and 9.0 in the same probe). The preregistration is unchanged and still says "equals the plain tied head at step 0", so read that as approximate.

**Verification of the remediation.** The strengthened audit was replayed read-only against the locked Host R journal and payload. It reconstructed payload SHA-256 `8fed0ffa95aadef081e64f191265bffa86a2faeec4de5bb02131edcb9ebafd45` and matched 1,474 scoring tokens, 3,374 scoring bytes, 11 scoring paragraphs with 1 excluded, and BPE merges SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`. The SHA-256 of `held_out.json`, `held_out.rows.jsonl` and `held_out_w49.lock` was identical before and after the replay. The targeted file `test/runtime/test_w49_bpe_tying_reshead_reinvest.py` passed 391 tests under umask 0077 and 391 under umask 0022. The full Linux CPU suite is deferred to the VPS re-audit. A final re-audit closed the residual M2 and L2: `audit_journal(evidence=True)` now raises `JournalError` when the terminal record omits `bpe`, when the freeze commit is nonexistent or not a direct child of the base, and when the terminal freeze differs from the lock, and the `## Limits` delimiter wording no longer claims a direction for absolute recall. A last remediation closed the lock-only ordering edge case: with a full 60-row journal and only the lock's freeze changed to a real wrong-parent commit, `audit_journal(evidence=True)` previously raised a row-level `ValidationError` before reaching the lock and ancestry check. With evidence every contract failure now raises `JournalError`, while `audit_journal()` without evidence still raises the plain `ValidationError`. The targeted file now passes 398 tests under umask 0077 and 398 under umask 0022, and the locked artifact digests were again unchanged by the read-only replay.
