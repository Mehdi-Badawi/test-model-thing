# Wave 51 report · D#41 × I#48 × D#52

All numbers are from the single locked held-out run of freeze commit `df4d45b1cd9f2f9af64191e60e3fed079302fa99`, a direct child of Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. The experiment is the one in [the preregistration](w51-d41-i48-d52-bpe-reshead-allcolon-s16-prereg.md): real V = 1025 BPE prose plus an all-colon revision-recall task (twelve identical `K:V` bindings, eight current and four revised, no semicolon cue and no role label), with no auxiliary label on any of the six arms. The task is not free of positional cues. See [Cue isolation](#cue-isolation-disclosure) and the [preregistration errata](#preregistration-errata-note) below.

## Verdict

- **Q1 (capacity break): fail.** `gdn_soft_kv_s16_untied` reached 74.02% beyond-window recall, above the 60% bar, but it did not beat `gdn_hard_kv_s8_untied` after Holm correction (+45.44 pp, raw p = 0.0022, Holm p = 0.0935), and it was 13.97 pp *below* `gdn_soft_kv_s8_untied` (raw p = 0.0499, Holm p = 1.0). Its Stale-4 was also higher than the eight-slot soft arm's (10.16% vs 4.00%). Two of its eight seeds collapsed (32.6% and 27.9%).
- **Q2 (residual-adapter efficiency): pass on the registered criteria, with no significant recall gain.** `gdn_soft_kv_s16_tied_reshead` (17,268 parameters, 45.17% fewer than the 31,492 of the untied sixteen-slot arm) reached 89.55% beyond-window recall, +15.53 pp over the untied arm and +7.42 pp over plain tying (Holm p = 1.0 for both). Both differences clear the −5 pp preservation margin, but neither is a significant improvement. Prose is non-inferior to plain tying: the upper limit of the two-sided 90% interval for the BPB difference is −0.0076, far under +0.05. It had 0/8 seed collapses (0%, under the 40% limit).
- **Barrier break at 60%:** four arms cleared it: `gdn_soft_kv_s16_tied_reshead` (89.55%), `gdn_soft_kv_s8_untied` (87.99%), `gdn_soft_kv_s16_tied_full` (82.13%) and `gdn_soft_kv_s16_untied` (74.02%). All four also passed the joint criterion (at least 0.50 BPB over the held-out unigram, strict bigram gain). The pure GDN arm (no bank) and the hard-KV arm stayed near chance. Only `gdn_soft_kv_s8_untied` and `gdn_soft_kv_s16_tied_reshead` hold a significant Holm-adjusted recall advantage over the hard-KV baseline.
- **The brief's premise was not borne out.** Wave 48 reported that soft KV fell to 44.71% in this task in raw bytes. In BPE the eight-slot soft arm reaches 87.99%. Doubling the slots did not help it. Sixteen slots with a sixteen-dimensional anchor space was worse and less stable than eight, though the paired difference is not significant after correction.

## Cue isolation disclosure

The preregistration calls this a zero-role-cue task. That wording is too strong and this report withdraws it. The colon marks a binding and carries no role, staleness or relevance label, and no semicolon appears anywhere. But W51 inherits Wave 48's positional grid: `episode` in `src/tmt/runtime/w51_bpe_reshead_allcolon_s16.py` (the `grid` expression, line 347 at the freeze commit) places every binding at positions congruent to `(anchor - 2) % SUPPORT_STRIDE` modulo `SUPPORT_STRIDE` = 3, where `anchor` is `QUERY - lag`. The phase of the colon positions therefore depends on the lag:

| Lag | Anchor | Colon phase class |
| ---: | ---: | --- |
| 16 | 160 | identifies lag 16 |
| 48 | 128 | identifies lag 48 |
| 80 | 96 | shared with lag 128 |
| 128 | 48 | shared with lag 80 |

A synthetic phase probe that reads only the colon phase, then inspects at most two candidate bindings (anchors 96 and 48, latest first, taking the first whose key matches the query), recovers the answer in 4,000 of 4,000 generated episodes (1,000 per lag, `test_phase_probe_recovers_every_answer_from_the_positional_grid`). No model needs to learn associative recall to score well on this task if it can exploit the positional phase. The result is evidence that the tested arms can reach high recall, not evidence that the recall comes from content-addressed retrieval alone.

In addition, keys (A–H) and values (W–Z) use disjoint byte alphabets, so the role of a symbol is visible from the symbol itself. Both properties are matched across the six W51 arms, so the contrasts between arms remain a controlled comparison. The absolute recall numbers do not isolate cue-free binding. Wave 54 tests BPE with the residual head without positional cues.

## Preregistration errata note

The frozen preregistration is unchanged. Three of its statements need the following clarification, which does not alter any number in this report.

- **Training excerpts.** Each training excerpt supplies 24 BPE prediction targets, not 24 bytes. The preregistration's phrase "twelve 24-byte prose excerpts" means twelve excerpts of 24 targets after tokenization.
- **Scoring size.** Held-out scoring covers 1,463 scored targets plus 11 boundary tokens (one per record), which makes 1,474 sequence tokens over 3,374 bytes. The byte baselines score the same 3,374 bytes (each record's UTF-8 bytes plus one LF).
- **Control timing.** The untrained held-out controls were evaluated before training, from the controls artifact pinned in the preregistration.

## Remediation after the Codex audit

The audit helpers were tightened after the report commit without re-running the held-out experiment or changing any registered number. `audit_journal(evidence=True)` now verifies the freeze commit in Git (direct child of the Showcase, exactly the five registered additions, preregistration identical to the committed one and carrying the lock's evidence digests), the pinned scoring corpus (3,374 bytes, 1,474 sequence tokens, 1,463 scored targets, per-document digests, counts and baselines), the BPE refit (V = 1025, 768 merges, digest) and the 2,400 s wall cap, and it raises `JournalError` for every failure. The post-hoc decision helper now evaluates every registered Q1 and Q2 criterion, including Stale-4 and the prose gates for Q1 and the recall-preservation margins for Q2. On the real summary it still returns Q1 fail and Q2 pass. A second pass closed three further audit findings: a missing artifact root or lock path now raises `JournalError` (not `FileNotFoundError`) in both `recover_freeze()` and `audit_journal(evidence=True)`; the default evidence audit (and `--mode audit`) authenticates the journal and payload against the published SHA-256 digests below, which are pinned in the module and must also appear in the committed report; and the phase-probe test now runs the full 4,000 episodes (1,000 per lag) that the cue-isolation disclosure cites. No held-out table or number changed.

## Run, audit and provenance

| Item | Value |
| --- | --- |
| Freeze commit | `df4d45b1cd9f2f9af64191e60e3fed079302fa99` (5 added files, parent is the Showcase) |
| Host, runtime | Host R WSL1, `/root/tmt-venv-cpu/bin/python` 3.14.4, MLX 0.32.5 CPU, 2 workers, `nice -n 10` |
| Run wall time | 2,314.56 s of the 2,400 s cap (real 38 m 36 s), single invocation, 48 of 48 cells |
| Held-out seeds | `9961001, 9961012, 9961023, 9961034, 9961045, 9961056, 9961067, 9961078` (n = 8, df = 7) |
| Seed pickaxe | `git log --all -S<seed>` over 1,450 commits: zero hits for all eight seeds. Only Git was searched. |
| Controls / dev pins | `17bffdce…ce8f474ade` / `a8f4be5e…89c9cde94f` (full values in the preregistration) |
| Journal SHA-256 | `2081121681dbd3554db18516d1840a53426aaf7e1e38d4382c61153835ac239c` |
| Payload SHA-256 | `ab5fe47fd8810e9b3648c6a2b92d1b5a7e4bee3e901f8355000b5fa3771341c7` |
| Independent audit | Byte-for-byte rebuild matched. Maximum Student-t and Holm error 1.08e-13 (below the 1e-12 gate). |
| BPE | V = 1025, 768 merges, tokenizer digest `cabf81e4…d2eaac`, fit on eight training documents only |
| Held-out prose | `docs/w28-i48-beyond-window-landmark-swa.md` (3 records, 1,062 bytes) and `docs/w39-d41-bpe-long-horizon-tying.md` (8 records, 2,301 bytes). Both contributed, one overlapping record was excluded, 3,374 scored bytes and 1,463 scored tokens. |
| Reference BPB | Held-out unigram 4.8640, bigram 4.0892 |

Every cell filled its bank (`used` equals `capacity` for all 48 rows). Untrained recall maxima per arm were at most 32.03% (limit 45%).

## Parameters and state

| Arm | Backbone | Total | Attention bytes | Streaming tok/s |
| --- | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 1334 | 31087 | 0 | 353.7 |
| `gdn_hard_kv_s8_untied` | 1318 | 31071 | 848 | 234.6 |
| `gdn_soft_kv_s8_untied` | 1319 | 31072 | 728 | 294.7 |
| `gdn_soft_kv_s16_untied` | 1739 | 31492 | 2168 | 295.0 |
| `gdn_soft_kv_s16_tied_full` | 1739 | 16117 | 2168 | 296.4 |
| `gdn_soft_kv_s16_tied_reshead` | 1739 | 17268 | 2168 | 289.9 |

Untied total spread 1.35% (budget 2.00%). The three S16 bank arms share one backbone count. The S8 and S16 backbones differ by 31.8% (420 parameters). The adapter head saves 14,224 head parameters and plain tying saves 15,375.

## Recall

Means over eight seeds, in percent. Chance is 25% (four choices) and 50% (latest-of-two).

| Arm | @16 | @48 | @80 | @128 | Beyond-window | SD | Collapses (<40%) | Latest-of-4 | Stale-4 | Latest-of-2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 26.37 | 24.32 | 25.68 | 26.86 | 25.62 | 2.13 | 8/8 | 26.51 | 24.12 | 51.22 |
| `gdn_hard_kv_s8_untied` | 29.39 | 28.81 | 28.32 | 28.61 | 28.58 | 6.65 | 7/8 | 28.22 | 25.68 | 52.29 |
| `gdn_soft_kv_s8_untied` | 94.92 | 90.82 | 88.57 | 84.57 | 87.99 | 16.03 | 0/8 | 89.55 | 4.00 | 94.19 |
| `gdn_soft_kv_s16_untied` | 80.57 | 77.54 | 73.73 | 70.80 | 74.02 | 29.08 | 2/8 | 75.29 | 10.16 | 82.67 |
| `gdn_soft_kv_s16_tied_full` | 88.38 | 84.86 | 82.81 | 78.71 | 82.13 | 22.29 | 0/8 | 82.86 | 8.11 | 88.53 |
| `gdn_soft_kv_s16_tied_reshead` | 95.02 | 91.99 | 90.92 | 85.74 | 89.55 | 14.93 | 0/8 | 90.19 | 5.47 | 93.12 |

Per-seed beyond-window recall (percent), in seed order:

| Arm | 9961001 | 9961012 | 9961023 | 9961034 | 9961045 | 9961056 | 9961067 | 9961078 | Min–max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pure_gdn_untied` | 29.9 | 24.5 | 24.2 | 26.3 | 25.5 | 22.7 | 25.5 | 26.3 | 22.7–29.9 |
| `gdn_hard_kv_s8_untied` | 34.6 | 24.0 | 24.5 | 24.5 | 26.0 | 42.7 | 26.6 | 25.8 | 24.0–42.7 |
| `gdn_soft_kv_s8_untied` | 100.0 | 100.0 | 87.5 | 57.6 | 88.0 | 100.0 | 100.0 | 70.8 | 57.6–100 |
| `gdn_soft_kv_s16_untied` | 100.0 | 88.3 | 100.0 | 32.6 | 65.6 | 88.8 | 89.1 | 27.9 | 27.9–100 |
| `gdn_soft_kv_s16_tied_full` | 100.0 | 77.6 | 100.0 | 41.1 | 100.0 | 78.1 | 100.0 | 60.2 | 41.1–100 |
| `gdn_soft_kv_s16_tied_reshead` | 57.8 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 87.8 | 79.2 | 57.8–100 |

Eight seeds are a small sample and the distributions are bimodal (many cells at 100%, some at or near chance). SDs and Holm results should be read with that caveat. The hard-KV and pure arms did not learn the task at the registered budget, so their near-chance scores say "not learned in 900 updates", not that the mechanism cannot work.

### Beyond-window contrasts (left minus right, 72-test Holm family)

| Contrast | Mean diff (pp) | Wins/losses | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| `s16_untied` − `hard_s8` | +45.44 | 8/0 | 0.00224 | 0.0935 |
| `s16_untied` − `soft_s8` | −13.96 | 1/6 | 0.04992 | 1.0 |
| `soft_s8` − `hard_s8` | +59.41 | 8/0 | 0.00001 | **0.00046** |
| `s16_untied` − `pure` | +48.40 | 8/0 | 0.00231 | 0.0935 |
| `soft_s8` − `pure` | +62.37 | 8/0 | 0.00001 | **0.00078** |
| `s16_tied_reshead` − `s16_untied` | +15.53 | 5/2 | 0.24419 | 1.0 |
| `s16_tied_reshead` − `s16_tied_full` | +7.42 | 4/2 | 0.49625 | 1.0 |
| `s16_tied_full` − `s16_untied` | +8.11 | 4/2 | 0.22923 | 1.0 |
| `s16_tied_reshead` − `hard_s8` | +60.97 | 8/0 | 0.00002 | **0.00131** |

Contrast differences are computed from the full-precision paired differences in `held_out.json`, so they can differ by 0.01 pp from subtracting the rounded arm-table means.

### Stale-4 contrasts

`soft_s8` − `hard_s8` −21.68 pp (Holm p = 0.0107), `soft_s8` − `pure` −20.12 pp (0.0025), `s16_tied_reshead` − `hard_s8` −20.21 pp (0.0098). The remaining six contrasts, including `s16_untied` against `hard_s8` (−15.53 pp, Holm p = 0.283) and against `soft_s8` (+6.15 pp, Holm p = 0.750), are not significant after correction.

In total, 24 recall tests and one prose test are Holm-significant at α = 0.05. All 24 recall tests come from three contrasts (`soft_s8` against `hard_s8`, `soft_s8` against `pure`, and `s16_tied_reshead` against `hard_s8`), each across all eight recall metrics. The full 72 + 9 test table is in the payload.

## Prose

| Arm | BPB | Gain over unigram | Gain over bigram |
| --- | ---: | ---: | ---: |
| `pure_gdn_untied` | 3.5297 | 1.3343 | 0.5595 |
| `gdn_hard_kv_s8_untied` | 3.5343 | 1.3298 | 0.5549 |
| `gdn_soft_kv_s8_untied` | 3.5249 | 1.3391 | 0.5643 |
| `gdn_soft_kv_s16_untied` | 3.4903 | 1.3737 | 0.5989 |
| `gdn_soft_kv_s16_tied_full` | 3.4320 | 1.4321 | 0.6573 |
| `gdn_soft_kv_s16_tied_reshead` | 3.3964 | 1.4676 | 0.6928 |

Every arm clears the 0.50 BPB unigram margin and the strict bigram gain. Prose contrasts (nine-test Holm family): `s16_tied_reshead` − `s16_tied_full` −0.036 BPB (raw p = 0.0469, Holm p = 0.281), `s16_tied_reshead` − `s16_untied` −0.094 BPB (raw p = 0.0104, Holm p = 0.083), and `s16_tied_reshead` − `hard_s8` −0.138 BPB (raw p = 0.0042, Holm p = 0.0374, the only significant prose test). The adapter head is thus at least as good as the untied head on prose point estimates at 55% of the parameters, but only the comparison with the hard-KV arm survives correction.

## Calibration, deviations and caveats

- **Calibration was honest and visible.** Dev seeds only. Run 1 (300 updates, lr 0.003) and run 2 (900 updates, lr 0.003) failed the collapse gate on `gdn_soft_kv_s16_untied` seed 11. Run 3 changed only the learning rate to 0.005 and passed. The final pinned dev run reproduced run 3's recalls exactly.
- **Runtime margin was thin.** The dev projection was 1,804 s but the held-out wall time was 2,314.56 s, 96% of the cap, because other Host R jobs were running concurrently. The registered gate was met, but with little room. The per-arm held-out means were about 76 s (pure, hard, soft S8) and 110–115 s (S16 arms).
- **Control count.** The brief asked for 78 untrained cells. The registered cohort (3 dev + 8 held-out seeds) has 66, which the audit demanded in full. The 66 cells all stayed below 45%.
- **Float64 gate.** "Float64 exact" was implemented as exactly 0.0 streaming-versus-sequence error in float64 at both noise levels, plus exactly 0.0 future-token influence in all dtypes. This is a Host R WSL1 CPU observation and may not hold on other hardware. Float32 was bounded at 1e-5 (initialization) and 1e-4 (σ = 0.5), with observed maxima of 5.8e-7 and 9.5e-6.
- **Seed cohort provenance** covers Git history only. The Swarm board and ops state were not reachable from this run.
- **S16 is confounded.** Capacity and anchor dimensionality changed together, and the 420-parameter backbone difference means the S8-versus-S16 contrast is not a pure capacity test. The S8 arm's advantage is a descriptive, uncorrected result.
- **Environment.** The Windows worktree's Git metadata is unreadable from WSL1, so the held-out run used a WSL-native clone at the freeze commit (clean tree, `git status` empty). The venv's editable install points at another worktree, so every run set `PYTHONPATH=src`. The full Linux CPU suite was not run here and is deferred to the VPS audit. Wave 50 was not read.
- **Tests.** Targeted `test/runtime/test_w51_bpe_reshead_allcolon_s16.py`: 311 passed under `umask 0077` and `umask 0022` before the freeze, and again at the report commit.
- **Tests after remediation.** The targeted file now has 374 tests (five added for the missing-root `JournalError` and the published-digest pinning; the phase-probe test now runs 4,000 episodes). All pass on Host R WSL1 under `umask 0077` and `umask 0022`. Under an unprivileged uid (`nobody`) 373 pass and one skips (it needs the root-only locked payload). Read-only `--mode audit` against the locked artifacts still reconstructs the payload byte for byte (maximum Student-t and Holm error 1.08e-13), and the locked files' SHA-256 digests are unchanged.
- **Tests after the second re-audit.** `--mode audit` now takes one authenticated in-memory snapshot from `audit_journal(evidence=True)` and never reopens the journal or payload, so a file swapped after authentication cannot change the reconstruction or the printed digest. The synthetic-journal test now mutates a journal row and publishes a self-consistent 48-row payload, and a new regression test swaps both files after the snapshot. The targeted file has 375 tests; all 375 pass on Host R WSL1 under `umask 0077` and `umask 0022`. Read-only `--mode audit` on the locked artifacts again reconstructs the payload byte for byte (`ab5fe47f…1341c7`, maximum Student-t and Holm error 1.08e-13), and the locked files' SHA-256 digests are unchanged. Three contrast means in the table above (−13.96, +48.40 and the Stale-4 −20.21 pp) were corrected to the full-precision values in `held_out.json`; no other number changed.
