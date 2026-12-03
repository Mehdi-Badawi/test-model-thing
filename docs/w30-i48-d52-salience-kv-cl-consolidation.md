# Wave 30 report: SalienceKV x continual learning consolidation (frozen held-out, single execution)

Preregistration: [`w30-i48-d52-salience-kv-cl-consolidation-prereg.md`](w30-i48-d52-salience-kv-cl-consolidation-prereg.md). Freeze commit `2435975`. Held-out seeds `(28101, 28112, 28123, 28134, 28145)` ran once behind an `O_EXCL` lock (path-scoped, see the lock-scope disclosure below; `--workers 3`, `nice -n 10`, wall 10,039 s). Statistics: exact paired Student-t, `df = 4`, Holm-Bonferroni over 8 comparisons per metric; tables show the standard 95% paired CI with exact `p_holm` and `Sig`.

## Verdict

| Question | Answer (held-out) |
| --- | --- |
| Does sequential domain shift cause beyond-window forgetting in SalienceKV? | **Yes.** Zero replay loses **33.2 pp** of D1-D3 beyond-window recall between the end of each domain and D4 (95% CI [19.5, 46.9], `p_holm` 0.0126, 5/5 seeds). Dense SWA forgets 20.2 pp from a ~50% floor. |
| Does the write gate drift? | Yes. Scorer cosine to the D1 snapshot 0.80 (rel. L2 0.82), probe-gate rank drift 0.36 (zero replay). Output-anchored replay cuts probe-gate rank drift to 0.017 and relative L2 to 0.41; uniform replay leaves it at 0.33. Drift tracks forgetting but the frozen-gate arm (drift 0) forgot no more than uniform replay, so scorer drift is not the sole driver. The scorer weights themselves (`sal_cur` + `sal_prev`) stayed at exactly 0.0 drift in the frozen-gate arm (cosine 1.000, rel. L2 0.000); its nonzero probe-gate rank drift (0.173) is measured on the gate's output and reflects upstream input-representation shift (earlier blocks and embeddings kept training), not scorer-weight change. |
| Does a tight 25 KB protector beat plain uniform replay? | **No (preregistered protection verdict: NO for both protectors).** Uniform replay already restores D1-D3 beyond-window recall to **93.0%** (vs 55.7% zero replay, `p_holm` 0.0075). Neither anchor (85.8%) nor frozen gate (93.8%) beat it: clause 1 fails for both (anchor -7.3 pp, `p_holm` 0.61; frozen +0.7 pp, `p_holm` 0.68). |
| Is D4 plasticity blocked? | No. D4 beyond-window recall: frozen gate 98.9%, uniform 97.9%, anchor 92.3% (-5.6 pp vs uniform, within the 10 pp margin, not significant). D4 @16 >= 97.7% for all protectors. |

So the answer to the critical hypothesis: forgetting is real and large, but in this synthetic setting it is fixed almost entirely by the `<= 25,000 B` uniform replay itself; freezing the gate after D1 is statistically indistinguishable from uniform replay (and does not block D4); the gate+KL anchor stabilizes the gate and prose far better but recall is lower, coinciding with anchors consuming ~61% of the byte budget (92 vs 237 stored records). The anchor arm changed both the replay volume and the KL-anchor objective relative to uniform replay, so the byte cost is confounded with the KL weight and is not isolated as the sole cause.

## Honest negatives and trade-offs

- **No protector beat uniform replay on beyond-window recall**; preregistered protection verdict is NO for both protectors (clause 1 fails; clauses 2-6 pass).
- **Anchor arm: better prose, worse recall.** Prose BPB D1-D3 3.057 vs 3.837 uniform (-0.78, `p_holm` 0.0013), but beyond-window recall -7.3 pp (not significant) and D4 prose BPB +0.044 (`p_holm` 0.10). It also has the highest variance (SD 21.5 pp), driven by seed 28123, where SalienceKV only partly learned D1 (zero-replay D1 beyond 31.6%); the anchors then distilled a weak teacher (anchor arm prior beyond 47% vs frozen 80.9% on that seed).
- **Seed 28123 is a weak learner** in every SalienceKV arm after D1 (uniform replay 73.6% prior beyond vs 97-99% on the other seeds), inflating SDs and widening CIs; with n = 5, power is limited to large effects.
- **Negative forgetting** for uniform replay (-3.8 pp) and frozen gate (-7.6 pp): later replay-assisted stages improve earlier domains (the buffer keeps rehearsing them), not an error.
- **Dense arms** sit near 50% beyond-window (inherited from Wave 29); dense-vs-SalienceKV contrasts (+44.4 pp with uniform replay, `p_holm` 0.005) restate Wave 29's wall result under CL.
- **Throughput:** train tok/s is noisy across workers (CV up to 30% from machine sharing); no throughput contrast is significant claim-worthy.
- **Dev-design change disclosed:** the first dev design (shared value alphabet) did not exhibit measurable gate drift in Trial A (where alphabet disjointness and domain-aware evaluation changed together, so a shared 'value digit' detector remains an unisolated plausible explanation rather than an established mechanism); it was replaced by disjoint per-domain value alphabets before any further run (prereg, "Dev calibration"). Results hold only for this synthetic 4-domain protocol.
- **Lock scope:** the single-attempt `O_EXCL` lock (`acquire_heldout_lock`, `w30_salience_kv_cl.py:203-211`) is acquired by every `run_benchmark` call in `held_out` mode, including direct Python API calls, not only runs through the CLI wrapper `scripts/w30_salience_kv_cl_run.py` (`w30_salience_kv_cl.py:986`: `acquire_heldout_lock(lock_path if lock_path is not None else dest.with_suffix('.lock'))`). The lock path is either the default `dest.with_suffix('.lock')` next to the requested output file or a caller-supplied `lock_path`. The actual limitation is path-scoping only: a call that passes a different output path or a different `lock_path` checks a separate lock file, so this run's lock does not block it.
- **Rank ties:** `rank_drift` / `_ranks` (`w30_salience_kv_cl.py:676`) assigns ordinal ranks (ties broken by sort order), not Spearman midranks, so tied gate values can make the reported rank drift slightly differ from a midrank Spearman. The frozen code is unchanged and the reported numbers are as run.
- `salience_proj` in the task text = `sal_cur` + `sal_prev`; only the final salience block exists in the model.

## Key tables (all from `runs/w30_heldout.json`; full generated report appended below)

D1-D3 mean beyond-window recall (@48/80/128), Holm over 8 comparisons:

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig |
| --- | ---: | --- | ---: | ---: | ---: | :---: |
| dense uniform − dense zero | +19.38 | [+15.03, +23.72] | +12.386 | 0.00024 | 0.00195 | Yes |
| salience uniform − dense uniform | +44.35 | [+31.09, +57.62] | +9.282 | 0.00075 | 0.00525 | Yes |
| salience uniform − salience zero | +37.31 | [+24.56, +50.07] | +8.125 | 0.00125 | 0.00749 | Yes |
| salience anchor − dense uniform | +37.08 | [+10.87, +63.30] | +3.928 | 0.01714 | 0.08570 | No |
| salience zero − dense zero | +26.41 | [+5.76, +47.07] | +3.550 | 0.02380 | 0.09519 | No |
| salience anchor − salience uniform | −7.27 | [−20.60, +6.06] | −1.514 | 0.20466 | 0.61398 | No |
| salience anchor − salience frozen | −8.01 | [−25.88, +9.86] | −1.244 | 0.28135 | 0.61398 | No |
| salience frozen − salience uniform | +0.74 | [−3.88, +5.36] | +0.446 | 0.67899 | 0.67899 | No |

D1-D3 prose BPB (lower better): zero-replay 5.57; uniform 3.84; frozen 3.92; **anchor 3.06**. Replay used `24,813 B` (uniform/frozen, 236.8 records, 716 answer facts) and `24,554 B` (anchor: `14,975 B` anchors, 91.6 records, 279 answer facts); max over every seed and stage `<= 25,000 B`.

## Reproduction and hygiene

Dev-only calibration on seeds `(11, 22, 33)`; held-out seeds never inspected before the freeze. Held-out artifact SHA-256 (gitignored `runs/`): `35f0cb487073a220e42726b89a90def187ad68e7d9ffe7afb5065d004341b7bc  runs/w30_heldout.json`.

LF-normalized freeze digests (`git show 2435975:<path> | sha256sum`):

```
d4237d423c0a609f923175f8588672d28abb5bc4785ec367be45fe7ab25b9e1b  src/tmt/runtime/w30_salience_kv_cl.py
1df474e0e2cfd335d2128508e73218c2bc5e0bfeaac48ee1c3ec2523841d1b80  test/runtime/test_w30_salience_kv_cl.py
23eb1d6461a00e42af3541397ea23336b7b3f4be1eca7656b0e8943de867e37e  scripts/w30_salience_kv_cl_run.py
f5b79e899ee768f2b64ddad747fd12f2c02c0cebe1b8ac49c31d1b1dd14650c3  scripts/w30_salience_kv_cl_report.py
90c3a4cd7994b95d50b9077b1883480d9fcc3d34b9139e5b040963f08754f10c  docs/w30-i48-d52-salience-kv-cl-consolidation-prereg.md
```

Command: `nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w30_salience_kv_cl_run.py held_out runs/w30_heldout.json --workers 3`; report: `scripts/w30_salience_kv_cl_report.py runs/w30_heldout.json --per-seed`.

## Full generated report

#### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa :: online_zero_replay` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.00% |
| `tmt0_multiscalex3+swa :: uniform_ce_replay_25kb` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.00% |
| `tmt0_multiscalex3+swa+salience_kv :: online_zero_replay` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |
| `tmt0_multiscalex3+swa+salience_kv :: uniform_ce_replay_25kb` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |
| `tmt0_multiscalex3+swa+salience_kv :: salience_gate_kl_anchor_25kb` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |
| `tmt0_multiscalex3+swa+salience_kv :: frozen_gate_replay_25kb` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |

Parameter spread: **0.24%**; seeds [28101, 28112, 28123, 28134, 28145]; wall 10038.9s; workers 3.

#### After D4: prior domains D1–D3 (mean ± SD over 5 seeds; chance 25%)

| Arm | in-window @16 | beyond @48 | beyond @80 | beyond @128 | beyond mean | D1 @16 | D1 beyond | forgetting (beyond, pp) | prior BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_swa / online_zero_replay` | 27.78 ± 5.69% | 28.68 ± 3.52% | 30.42 ± 3.98% | 28.82 ± 3.04% | 29.31 ± 3.38% | 21.46 ± 8.70% | 26.39 ± 7.43% | 20.19 ± 5.08% | 5.563 ± 0.288 |
| `dense_swa / uniform_ce_replay_25kb` | 45.42 ± 3.52% | 48.54 ± 3.78% | 49.03 ± 2.61% | 48.47 ± 4.18% | 48.68 ± 2.26% | 44.58 ± 3.16% | 51.94 ± 2.99% | 1.53 ± 1.34% | 4.001 ± 0.217 |
| `salience_kv / online_zero_replay` | 57.50 ± 15.41% | 56.94 ± 14.43% | 55.42 ± 14.89% | 54.79 ± 13.52% | 55.72 ± 14.27% | 51.25 ± 12.36% | 48.06 ± 11.01% | 33.19 ± 11.00% | 5.568 ± 0.333 |
| `salience_kv / uniform_ce_replay_25kb` | 94.93 ± 10.95% | 93.33 ± 12.00% | 92.85 ± 10.61% | 92.92 ± 10.16% | 93.03 ± 10.91% | 91.04 ± 20.03% | 88.89 ± 20.25% | -3.80 ± 8.99% | 3.837 ± 0.129 |
| `salience_kv / salience_gate_kl_anchor_25kb` | 90.42 ± 20.85% | 86.74 ± 23.27% | 84.93 ± 21.76% | 85.62 ± 19.55% | 85.76 ± 21.50% | 90.83 ± 19.92% | 86.74 ± 24.28% | 1.25 ± 1.68% | 3.057 ± 0.109 |
| `salience_kv / frozen_gate_replay_25kb` | 96.32 ± 7.85% | 94.72 ± 7.46% | 93.40 ± 8.04% | 93.19 ± 6.54% | 93.77 ± 7.31% | 92.08 ± 17.70% | 90.83 ± 18.06% | -7.55 ± 12.31% | 3.921 ± 0.121 |

#### After D4: current domain D4 (plasticity)

| Arm | @16 | beyond @48 | beyond @80 | beyond @128 | beyond mean | D4 BPB | train tok/s | eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_swa / online_zero_replay` | 50.83 ± 4.13% | 49.17 ± 4.13% | 49.79 ± 2.49% | 50.00 ± 6.21% | 49.65 ± 3.28% | 0.399 ± 0.016 | 3,423 ± 1,034 | 444 ± 78 |
| `dense_swa / uniform_ce_replay_25kb` | 55.62 ± 3.94% | 50.83 ± 4.62% | 51.04 ± 6.29% | 49.58 ± 6.93% | 50.49 ± 3.42% | 0.415 ± 0.013 | 3,682 ± 485 | 453 ± 85 |
| `salience_kv / online_zero_replay` | 91.04 ± 19.45% | 88.54 ± 20.68% | 88.75 ± 18.52% | 89.38 ± 16.46% | 88.89 ± 18.52% | 0.384 ± 0.006 | 3,179 ± 955 | 239 ± 58 |
| `salience_kv / uniform_ce_replay_25kb` | 99.79 ± 0.47% | 99.38 ± 0.57% | 96.88 ± 3.68% | 97.50 ± 2.03% | 97.92 ± 1.95% | 0.400 ± 0.015 | 2,299 ± 111 | 187 ± 12 |
| `salience_kv / salience_gate_kl_anchor_25kb` | 97.71 ± 3.99% | 92.29 ± 9.70% | 92.29 ± 7.78% | 92.29 ± 7.13% | 92.29 ± 7.71% | 0.444 ± 0.018 | 2,959 ± 350 | 223 ± 19 |
| `salience_kv / frozen_gate_replay_25kb` | 100.00 ± 0.00% | 99.79 ± 0.47% | 98.12 ± 3.07% | 98.75 ± 1.14% | 98.89 ± 1.54% | 0.399 ± 0.005 | 2,914 ± 400 | 270 ± 58 |

#### Replay buffer (as used while training D4) and write-gate drift vs the D1 snapshot

| Arm | bytes used (≤ 25,000) | of which anchors | records | unique records | answer facts | bank-hit prior beyond | bank-hit D4 beyond | scorer cosine | scorer rel. L2 | probe-gate rank drift | probe-gate W1 shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_swa / online_zero_replay` | 0 ± 0 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| `dense_swa / uniform_ce_replay_25kb` | 24,813 ± 86 | 0 ± 0 | 236.8 ± 5.1 | 236.8 ± 5.1 | 716.0 ± 13.6 | n/a | n/a | n/a | n/a | n/a | n/a |
| `salience_kv / online_zero_replay` | 0 ± 0 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 89.72 ± 5.02% | 85.00 ± 9.81% | 0.802 ± 0.047 | 0.821 ± 0.104 | 0.358 ± 0.112 | 0.313 ± 0.152 |
| `salience_kv / uniform_ce_replay_25kb` | 24,813 ± 86 | 0 ± 0 | 236.8 ± 5.1 | 236.8 ± 5.1 | 716.0 ± 13.6 | 90.05 ± 11.71% | 91.04 ± 7.55% | 0.812 ± 0.033 | 0.739 ± 0.037 | 0.332 ± 0.098 | 0.438 ± 0.126 |
| `salience_kv / salience_gate_kl_anchor_25kb` | 24,554 ± 203 | 14,975 ± 139 | 91.6 ± 2.2 | 91.6 ± 2.2 | 279.2 ± 6.6 | 79.88 ± 8.06% | 79.86 ± 15.03% | 0.928 ± 0.018 | 0.413 ± 0.023 | 0.017 ± 0.006 | 0.039 ± 0.005 |
| `salience_kv / frozen_gate_replay_25kb` | 24,813 ± 86 | 0 ± 0 | 236.8 ± 5.1 | 236.8 ± 5.1 | 716.0 ± 13.6 | 83.70 ± 13.18% | 84.72 ± 9.29% | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.173 ± 0.027 | 0.412 ± 0.172 |

#### Preregistered criterion

**Forgetting confirmed (zero-replay SalienceKV loses ≥ 10 pp beyond-window recall on D1–D3, 95% CI > 0): YES** (mean loss 33.19 pp, 95% CI [19.54, 46.85], p_holm 0.01257)

| Clause | `salience_kv / salience_gate_kl_anchor_25kb` | `salience_kv / frozen_gate_replay_25kb` |
| --- | :---: | :---: |
| D1–D3 beyond-window recall beats uniform replay (Holm p<0.05) | FAIL | FAIL |
| D1–D3 beyond-window recall > 60% | PASS | PASS |
| D4 beyond-window recall ≥ uniform replay − 10 pp | PASS | PASS |
| D4 in-window @16 ≥ 90% | PASS | PASS |
| D1–D3 prose BPB ≤ uniform replay + 0.10 | PASS | PASS |
| serialized replay + anchors ≤ 25,000 B on every seed | PASS | PASS |
| **all clauses** | **FAIL** | **FAIL** |

**Protection achieved (any protector passes every clause): NO**

#### Forgetting (D1–D3 beyond-window loss, pp) vs 0 (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / online_zero_replay − 0` | +20.19 | [+13.88, +26.49] | +8.884 | 0.00089 | 0.00532 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − 0` | +33.19 | [+19.54, +46.85] | +6.749 | 0.00251 | 0.01257 | Yes | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − 0` | +1.53 | [−0.14, +3.19] | +2.548 | 0.06345 | 0.25379 | No | 4/1/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − 0` | +1.25 | [−0.83, +3.33] | +1.666 | 0.17111 | 0.51332 | No | 4/1/0 |
| `salience_kv / frozen_gate_replay_25kb − 0` | −7.55 | [−22.84, +7.74] | -1.370 | 0.24248 | 0.51332 | No | 1/4/0 |
| `salience_kv / uniform_ce_replay_25kb − 0` | −3.80 | [−14.96, +7.37] | -0.944 | 0.39856 | 0.51332 | No | 2/3/0 |

#### `prior_beyond` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − chance` | +23.68 | [+20.87, +26.49] | +23.383 | 0.00002 | 0.00012 | Yes | 5/0/0 |
| `salience_kv / frozen_gate_replay_25kb − chance` | +68.77 | [+59.69, +77.85] | +21.027 | 0.00003 | 0.00015 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − chance` | +68.03 | [+54.49, +81.58] | +13.946 | 0.00015 | 0.00061 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − chance` | +60.76 | [+34.06, +87.46] | +6.318 | 0.00321 | 0.00963 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − chance` | +30.72 | [+13.00, +48.43] | +4.814 | 0.00856 | 0.01712 | Yes | 5/0/0 |
| `dense_swa / online_zero_replay − chance` | +4.31 | [+0.11, +8.50] | +2.849 | 0.04646 | 0.04646 | Yes | 4/1/0 |

#### `d1_beyond` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − chance` | +26.94 | [+23.23, +30.66] | +20.130 | 0.00004 | 0.00022 | Yes | 5/0/0 |
| `salience_kv / frozen_gate_replay_25kb − chance` | +65.83 | [+43.41, +88.26] | +8.151 | 0.00123 | 0.00616 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − chance` | +63.89 | [+38.74, +89.04] | +7.053 | 0.00213 | 0.00852 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − chance` | +61.74 | [+31.58, +91.89] | +5.684 | 0.00473 | 0.01419 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − chance` | +23.06 | [+9.39, +36.73] | +4.683 | 0.00943 | 0.01886 | Yes | 5/0/0 |
| `dense_swa / online_zero_replay − chance` | +1.39 | [−7.84, +10.62] | +0.418 | 0.69745 | 0.69745 | No | 4/1/0 |

#### `cur_beyond` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / frozen_gate_replay_25kb − chance` | +73.89 | [+71.98, +75.80] | +107.207 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − chance` | +72.92 | [+70.50, +75.34] | +83.666 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − chance` | +67.29 | [+57.72, +76.86] | +19.523 | 0.00004 | 0.00016 | Yes | 5/0/0 |
| `dense_swa / online_zero_replay − chance` | +24.65 | [+20.59, +28.72] | +16.829 | 0.00007 | 0.00022 | Yes | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − chance` | +25.49 | [+21.24, +29.73] | +16.682 | 0.00008 | 0.00022 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − chance` | +63.89 | [+40.89, +86.88] | +7.714 | 0.00152 | 0.00152 | Yes | 5/0/0 |

#### D1–D3 in-window recall @16: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +49.51 | [+34.90, +64.12] | +9.410 | 0.00071 | 0.00569 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +37.43 | [+22.59, +52.27] | +7.003 | 0.00219 | 0.01532 | Yes | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +17.64 | [+10.17, +25.11] | +6.556 | 0.00280 | 0.01680 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +45.00 | [+18.48, +71.52] | +4.711 | 0.00923 | 0.04616 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +29.72 | [+4.50, +54.95] | +3.271 | 0.03075 | 0.12299 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −4.51 | [−16.82, +7.79] | -1.019 | 0.36601 | 1.00000 | No | 1/4/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −5.90 | [−22.06, +10.25] | -1.014 | 0.36780 | 1.00000 | No | 1/4/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +1.39 | [−2.47, +5.25] | +1.000 | 0.37390 | 1.00000 | No | 2/0/3 |

#### D1–D3 recall @48: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +19.86 | [+15.10, +24.62] | +11.594 | 0.00032 | 0.00253 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +44.79 | [+28.97, +60.62] | +7.858 | 0.00142 | 0.00992 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +36.39 | [+22.51, +50.26] | +7.282 | 0.00189 | 0.01134 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +28.26 | [+6.89, +49.63] | +3.672 | 0.02135 | 0.10675 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +38.19 | [+8.96, +67.43] | +3.628 | 0.02220 | 0.10675 | No | 4/1/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −6.60 | [−20.68, +7.48] | -1.301 | 0.26316 | 0.78948 | No | 1/4/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −7.99 | [−27.90, +11.93] | -1.113 | 0.32796 | 0.78948 | No | 2/3/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +1.39 | [−4.51, +7.29] | +0.653 | 0.54927 | 0.78948 | No | 2/3/0 |

#### D1–D3 recall @80: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +18.61 | [+12.78, +24.44] | +8.865 | 0.00089 | 0.00716 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +43.82 | [+29.84, +57.80] | +8.704 | 0.00096 | 0.00716 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +37.43 | [+24.61, +50.25] | +8.104 | 0.00126 | 0.00756 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +35.90 | [+7.88, +63.93] | +3.557 | 0.02365 | 0.11825 | No | 4/1/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +25.00 | [+3.66, +46.34] | +3.252 | 0.03132 | 0.12527 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −7.92 | [−22.00, +6.17] | -1.560 | 0.19372 | 0.58115 | No | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −8.47 | [−25.59, +8.65] | -1.374 | 0.24147 | 0.58115 | No | 0/5/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.56 | [−2.86, +3.97] | +0.451 | 0.67505 | 0.67505 | No | 2/3/0 |

#### D1–D3 recall @128: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +44.44 | [+33.47, +55.42] | +11.239 | 0.00036 | 0.00286 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +38.12 | [+26.27, +49.98] | +8.928 | 0.00087 | 0.00609 | Yes | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +19.65 | [+12.35, +26.96] | +7.467 | 0.00172 | 0.01032 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +37.15 | [+15.21, +59.09] | +4.702 | 0.00930 | 0.04648 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +25.97 | [+6.58, +45.36] | +3.719 | 0.02049 | 0.08197 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −7.29 | [−19.35, +4.77] | -1.679 | 0.16852 | 0.50556 | No | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −7.57 | [−24.27, +9.13] | -1.258 | 0.27678 | 0.55356 | No | 1/4/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.28 | [−4.50, +5.05] | +0.161 | 0.87953 | 0.87953 | No | 1/4/0 |

#### D1–D3 mean beyond-window recall: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +19.38 | [+15.03, +23.72] | +12.386 | 0.00024 | 0.00195 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +44.35 | [+31.09, +57.62] | +9.282 | 0.00075 | 0.00525 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +37.31 | [+24.56, +50.07] | +8.125 | 0.00125 | 0.00749 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +37.08 | [+10.87, +63.30] | +3.928 | 0.01714 | 0.08570 | No | 4/1/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +26.41 | [+5.76, +47.07] | +3.550 | 0.02380 | 0.09519 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −7.27 | [−20.60, +6.06] | -1.514 | 0.20466 | 0.61398 | No | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −8.01 | [−25.88, +9.86] | -1.244 | 0.28135 | 0.61398 | No | 1/4/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.74 | [−3.88, +5.36] | +0.446 | 0.67899 | 0.67899 | No | 2/3/0 |

#### D1 retention @16: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +39.79 | [+20.32, +59.27] | +5.673 | 0.00476 | 0.03810 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +46.25 | [+21.80, +70.70] | +5.252 | 0.00629 | 0.04401 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +46.46 | [+21.86, +71.06] | +5.243 | 0.00633 | 0.04401 | Yes | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +23.12 | [+9.92, +36.33] | +4.863 | 0.00826 | 0.04401 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +29.79 | [+7.34, +52.24] | +3.684 | 0.02112 | 0.08450 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −1.25 | [−4.05, +1.55] | -1.238 | 0.28351 | 0.85053 | No | 0/2/3 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −0.21 | [−0.79, +0.37] | -1.000 | 0.37390 | 0.85053 | No | 0/1/4 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +1.04 | [−1.85, +3.93] | +1.000 | 0.37390 | 0.85053 | No | 1/0/4 |

#### D1 retention beyond-window: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +25.56 | [+17.63, +33.49] | +8.948 | 0.00086 | 0.00690 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +40.83 | [+24.50, +57.16] | +6.942 | 0.00226 | 0.01583 | Yes | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +36.94 | [+11.97, +61.91] | +4.108 | 0.01476 | 0.08854 | No | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +21.67 | [+4.19, +39.14] | +3.443 | 0.02623 | 0.13117 | No | 4/1/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +34.79 | [+4.70, +64.89] | +3.210 | 0.03260 | 0.13117 | No | 4/1/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +1.94 | [−0.88, +4.76] | +1.914 | 0.12815 | 0.38444 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −4.10 | [−12.40, +4.20] | -1.370 | 0.24243 | 0.48486 | No | 1/3/1 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −2.15 | [−8.03, +3.72] | -1.017 | 0.36652 | 0.48486 | No | 2/3/0 |

#### D4 in-window recall @16: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +44.17 | [+39.11, +49.23] | +24.238 | 0.00002 | 0.00014 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +42.08 | [+34.29, +49.88] | +14.994 | 0.00012 | 0.00081 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +40.21 | [+12.08, +68.33] | +3.969 | 0.01655 | 0.09928 | No | 4/0/1 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +4.79 | [−0.27, +9.85] | +2.630 | 0.05821 | 0.29104 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −2.08 | [−6.47, +2.30] | -1.319 | 0.25768 | 1.00000 | No | 0/3/2 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −2.29 | [−7.25, +2.67] | -1.283 | 0.26877 | 1.00000 | No | 0/3/2 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +8.75 | [−14.83, +32.33] | +1.030 | 0.36105 | 1.00000 | No | 2/0/3 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.21 | [−0.37, +0.79] | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |

#### D4 beyond-window recall: paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | +47.43 | [+41.84, +53.02] | +23.545 | 0.00002 | 0.00015 | Yes | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +41.81 | [+29.25, +54.36] | +9.244 | 0.00076 | 0.00533 | Yes | 5/0/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +39.24 | [+13.35, +65.12] | +4.208 | 0.01361 | 0.08164 | No | 5/0/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.97 | [+0.04, +1.91] | +2.888 | 0.04465 | 0.22327 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −6.60 | [−17.06, +3.86] | -1.751 | 0.15478 | 0.61911 | No | 1/4/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −5.63 | [−15.86, +4.61] | -1.526 | 0.20161 | 0.61911 | No | 2/3/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +9.03 | [−13.82, +31.88] | +1.097 | 0.33423 | 0.66847 | No | 4/1/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +0.83 | [−3.10, +4.77] | +0.588 | 0.58813 | 0.66847 | No | 3/1/1 |

#### Forgetting (beyond-window loss D1–D3, lower better): paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | −18.66 | [−23.56, −13.75] | -10.564 | 0.00045 | 0.00363 | Yes | 0/5/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | −36.99 | [−48.04, −25.94] | -9.292 | 0.00075 | 0.00522 | Yes | 0/5/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +13.01 | [+1.31, +24.71] | +3.086 | 0.03671 | 0.22027 | No | 5/0/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | −3.75 | [−9.02, +1.52] | -1.976 | 0.11935 | 0.59675 | No | 1/4/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | −5.32 | [−14.90, +4.25] | -1.544 | 0.19736 | 0.78946 | No | 1/4/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | +8.80 | [−7.48, +25.08] | +1.500 | 0.20794 | 0.78946 | No | 4/1/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | +5.05 | [−6.94, +17.03] | +1.169 | 0.30738 | 0.78946 | No | 3/2/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | −0.28 | [−3.37, +2.81] | -0.249 | 0.81529 | 0.81529 | No | 2/3/0 |

#### D1–D3 prose BPB (lower better): paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −0.864 | [−0.994, −0.734] | -18.435 | 0.00005 | 0.00041 | Yes | 0/5/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | −1.562 | [−1.841, −1.283] | -15.534 | 0.00010 | 0.00070 | Yes | 0/5/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | −1.731 | [−2.104, −1.358] | -12.882 | 0.00021 | 0.00126 | Yes | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | −0.780 | [−0.950, −0.610] | -12.750 | 0.00022 | 0.00126 | Yes | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | −0.944 | [−1.311, −0.577] | -7.140 | 0.00203 | 0.00814 | Yes | 0/5/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +0.084 | [+0.005, +0.163] | +2.968 | 0.04124 | 0.12372 | No | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | −0.164 | [−0.399, +0.071] | -1.934 | 0.12525 | 0.25050 | No | 1/4/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | +0.005 | [−0.239, +0.249] | +0.060 | 0.95471 | 0.95471 | No | 2/3/0 |

#### D4 prose BPB (lower better): paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | +0.045 | [+0.021, +0.069] | +5.111 | 0.00693 | 0.05542 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | +0.044 | [+0.014, +0.073] | +4.090 | 0.01497 | 0.10479 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | +0.029 | [+0.001, +0.057] | +2.847 | 0.04653 | 0.27916 | No | 5/0/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +0.016 | [−0.000, +0.031] | +2.762 | 0.05076 | 0.27916 | No | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | +0.016 | [−0.006, +0.038] | +2.004 | 0.11553 | 0.46211 | No | 4/1/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | −0.015 | [−0.036, +0.006] | -1.924 | 0.12664 | 0.46211 | No | 1/4/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | −0.015 | [−0.037, +0.008] | -1.837 | 0.14005 | 0.46211 | No | 1/4/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | −0.001 | [−0.023, +0.021] | -0.164 | 0.87754 | 0.87754 | No | 1/4/0 |

#### Training throughput (tok/s): paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | −1,383.5 | [−1,849.5, −917.5] | -8.243 | 0.00118 | 0.00945 | Yes | 0/5/0 |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | −244.0 | [−355.7, −132.2] | -6.062 | 0.00374 | 0.02617 | Yes | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | +660.7 | [+96.1, +1,225.3] | +3.249 | 0.03140 | 0.18843 | No | 5/0/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +615.0 | [−17.8, +1,247.8] | +2.698 | 0.05419 | 0.27093 | No | 5/0/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | −880.3 | [−1,929.9, +169.3] | -2.329 | 0.08037 | 0.32149 | No | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | −722.8 | [−1,746.2, +300.6] | -1.961 | 0.12143 | 0.36429 | No | 0/5/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +259.2 | [−426.7, +945.2] | +1.049 | 0.35329 | 0.70657 | No | 3/2/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | +45.7 | [−136.3, +227.7] | +0.697 | 0.52392 | 0.70657 | No | 3/2/0 |

#### Streaming eval throughput (tok/s): paired Student-t (df=4) with Holm over 8 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `salience_kv / online_zero_replay − dense_swa / online_zero_replay` | −204.5 | [−230.7, −178.4] | -21.730 | 0.00003 | 0.00021 | Yes | 0/5/0 |
| `salience_kv / uniform_ce_replay_25kb − dense_swa / uniform_ce_replay_25kb` | −266.4 | [−364.3, −168.5] | -7.553 | 0.00165 | 0.01152 | Yes | 0/5/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − dense_swa / uniform_ce_replay_25kb` | −230.1 | [−359.7, −100.5] | -4.931 | 0.00787 | 0.04721 | Yes | 0/5/0 |
| `salience_kv / frozen_gate_replay_25kb − salience_kv / uniform_ce_replay_25kb` | +82.9 | [+2.7, +163.1] | +2.871 | 0.04540 | 0.22700 | No | 5/0/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / uniform_ce_replay_25kb` | +36.3 | [+0.9, +71.6] | +2.850 | 0.04641 | 0.22700 | No | 4/1/0 |
| `salience_kv / salience_gate_kl_anchor_25kb − salience_kv / frozen_gate_replay_25kb` | −46.7 | [−94.7, +1.4] | -2.698 | 0.05421 | 0.22700 | No | 0/5/0 |
| `salience_kv / uniform_ce_replay_25kb − salience_kv / online_zero_replay` | −52.2 | [−117.4, +13.0] | -2.222 | 0.09043 | 0.22700 | No | 0/5/0 |
| `dense_swa / uniform_ce_replay_25kb − dense_swa / online_zero_replay` | +9.7 | [−18.3, +37.6] | +0.963 | 0.39014 | 0.39014 | No | 3/2/0 |

#### Per-seed (after D4)

| Seed | Arm | prior @16 | prior beyond | D1 beyond | D4 @16 | D4 beyond | forgetting | prior BPB | bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28101 | `dense_swa / online_zero_replay` | 22.2% | 28.5% | 25.7% | 54.2% | 48.6% | 22.0 pp | 5.214 | 0 |
| 28101 | `dense_swa / uniform_ce_replay_25kb` | 49.3% | 51.3% | 52.1% | 59.4% | 53.5% | 1.7 pp | 3.783 | 24,932 |
| 28101 | `salience_kv / online_zero_replay` | 81.9% | 75.9% | 60.1% | 100.0% | 97.9% | 22.9 pp | 5.131 | 0 |
| 28101 | `salience_kv / uniform_ce_replay_25kb` | 100.0% | 97.6% | 95.1% | 100.0% | 99.0% | 1.5 pp | 3.625 | 24,932 |
| 28101 | `salience_kv / salience_gate_kl_anchor_25kb` | 99.7% | 96.9% | 97.6% | 100.0% | 89.9% | 1.3 pp | 3.000 | 24,951 |
| 28101 | `salience_kv / frozen_gate_replay_25kb` | 100.0% | 96.1% | 95.8% | 100.0% | 99.3% | 1.9 pp | 3.716 | 24,932 |
| 28112 | `dense_swa / online_zero_replay` | 21.5% | 24.4% | 14.9% | 46.9% | 45.5% | 24.3 pp | 5.619 | 0 |
| 28112 | `dense_swa / uniform_ce_replay_25kb` | 41.3% | 45.5% | 47.6% | 58.3% | 46.5% | 2.0 pp | 3.765 | 24,907 |
| 28112 | `salience_kv / online_zero_replay` | 59.7% | 58.9% | 44.4% | 100.0% | 91.7% | 37.4 pp | 5.874 | 0 |
| 28112 | `salience_kv / uniform_ce_replay_25kb` | 100.0% | 98.7% | 98.3% | 100.0% | 99.3% | -1.7 pp | 3.873 | 24,907 |
| 28112 | `salience_kv / salience_gate_kl_anchor_25kb` | 99.7% | 95.6% | 97.6% | 99.0% | 91.0% | -1.5 pp | 3.222 | 24,873 |
| 28112 | `salience_kv / frozen_gate_replay_25kb` | 100.0% | 98.8% | 100.0% | 100.0% | 99.7% | -4.1 pp | 4.037 | 24,907 |
| 28123 | `dense_swa / online_zero_replay` | 33.7% | 33.1% | 33.7% | 56.2% | 54.2% | 11.6 pp | 5.341 | 0 |
| 28123 | `dense_swa / uniform_ce_replay_25kb` | 45.8% | 47.8% | 51.4% | 57.3% | 54.2% | -0.8 pp | 4.053 | 24,886 |
| 28123 | `salience_kv / online_zero_replay` | 40.3% | 38.4% | 31.6% | 56.2% | 56.2% | 20.8 pp | 5.306 | 0 |
| 28123 | `salience_kv / uniform_ce_replay_25kb` | 75.3% | 73.6% | 52.8% | 99.0% | 97.2% | -19.4 pp | 3.966 | 24,886 |
| 28123 | `salience_kv / salience_gate_kl_anchor_25kb` | 53.1% | 47.3% | 43.4% | 90.6% | 81.2% | 2.7 pp | 3.112 | 24,807 |
| 28123 | `salience_kv / frozen_gate_replay_25kb` | 82.3% | 80.9% | 58.7% | 100.0% | 99.3% | -29.2 pp | 3.975 | 24,886 |
| 28134 | `dense_swa / online_zero_replay` | 28.8% | 28.7% | 25.3% | 49.0% | 48.6% | 23.1 pp | 5.936 | 0 |
| 28134 | `dense_swa / uniform_ce_replay_25kb` | 42.4% | 50.3% | 55.9% | 53.1% | 50.7% | 2.2 pp | 4.221 | 24,927 |
| 28134 | `salience_kv / online_zero_replay` | 54.5% | 58.9% | 48.6% | 99.0% | 99.7% | 38.1 pp | 5.687 | 0 |
| 28134 | `salience_kv / uniform_ce_replay_25kb` | 100.0% | 99.0% | 99.3% | 100.0% | 94.8% | -2.1 pp | 3.895 | 24,927 |
| 28134 | `salience_kv / salience_gate_kl_anchor_25kb` | 99.7% | 94.2% | 95.1% | 99.0% | 99.7% | 1.3 pp | 2.951 | 24,619 |
| 28134 | `salience_kv / frozen_gate_replay_25kb` | 100.0% | 97.6% | 99.7% | 100.0% | 96.2% | -2.7 pp | 3.928 | 24,927 |
| 28145 | `dense_swa / online_zero_replay` | 32.6% | 31.8% | 32.3% | 47.9% | 51.4% | 19.9 pp | 5.703 | 0 |
| 28145 | `dense_swa / uniform_ce_replay_25kb` | 48.3% | 48.5% | 52.8% | 50.0% | 47.6% | 2.5 pp | 4.183 | 24,972 |
| 28145 | `salience_kv / online_zero_replay` | 51.0% | 46.4% | 55.6% | 100.0% | 99.0% | 46.8 pp | 5.842 | 0 |
| 28145 | `salience_kv / uniform_ce_replay_25kb` | 99.3% | 96.3% | 99.0% | 100.0% | 99.3% | 2.8 pp | 3.827 | 24,972 |
| 28145 | `salience_kv / salience_gate_kl_anchor_25kb` | 100.0% | 94.8% | 100.0% | 100.0% | 99.7% | 2.5 pp | 3.001 | 24,954 |
| 28145 | `salience_kv / frozen_gate_replay_25kb` | 99.3% | 95.5% | 100.0% | 100.0% | 100.0% | -3.7 pp | 3.949 | 24,972 |


## Post-Audit Remediation Note (VPS-AUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION, `4e9badb3`)

Docs-only wording and CLI/report hardening after the cross-family audit; no benchmark re-run, **0 numeric held-out numbers or table cells changed anywhere in the report** (the explanatory prose Answer cell of Verdict table row 2, line 10, was expanded to distinguish the `0.000` scorer-weight drift of `sal_cur` + `sal_prev` from the `0.173` upstream input-representation-driven probe-gate rank drift), and the frozen runtime (`src/tmt/runtime/w30_salience_kv_cl.py`) and preregistration are byte-identical to freeze `24359752acbf9b6cc320a805d1338c3392821135`.

- **M1:** `scripts/w30_salience_kv_cl_run.py` now collects every `--workers` spelling (`--workers=N`, prefix abbreviations such as `--work`) and rejects repeats, conflicts, non-integers, a missing value, and values outside `[1, 3]` before the runtime sees them. The path-scoped `O_EXCL` lock disclosure is under "Honest negatives and trade-offs".
- **M2:** `scripts/w30_salience_kv_cl_report.py` skips empty paired/chance comparison families, so a single-arm dev summary renders instead of raising `IndexError`. Full-matrix output is unchanged.
- **L1:** frozen-gate scorer weights had 0.0 drift; the 0.173 probe-gate rank drift reflects upstream representation shift; `_ranks` uses ordinal tie ranks, not Spearman midranks.
- **L2:** the shared-digit-detector explanation and the anchor byte-cost explanation are now stated as confounded hypotheses.
- Tests: `test_run_script_rejects_repeated_abbreviated_and_over_cap_workers` and `test_report_survives_single_arm_dev_summary` added.

LF SHA-256 of this document before this note: `628add6e533c45491f4bf45ffdc943b41d91fd917a93d7d7e1f1d6d3483199a1`.

Modified file digests (LF-normalised SHA-256):

| File | SHA-256 |
| --- | --- |
| `scripts/w30_salience_kv_cl_run.py` | `f642bfe6e2b46c1183ece4ea8e657c21d54a8aaf71921842d7ebe062492b0cad` |
| `scripts/w30_salience_kv_cl_report.py` | `624c8c6c0fa0d66d909a98e3954826df848e623e58a0e678ac5a0983bc7f9309` |
| `test/runtime/test_w30_salience_kv_cl.py` | `72634b37087cbbcc108ac96b20ae9f4ac7c9aa02d33cc6a872efea99e6bac1ee` |

## Post-Audit Remediation Note 2 (VPS-REAUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION, `8eede9ff`)

Docs-only round 2 closing the reaudit's 1 Medium / 2 Low findings. Only this file changed; no benchmark re-run, and **0 numeric held-out numbers or table cells changed anywhere in the report**.

- **M1:** the "Lock scope" bullet now states that direct Python API calls to `run_benchmark` in `held_out` mode do acquire the same path-scoped `O_EXCL` lock (`w30_salience_kv_cl.py:986`), at the default `dest.with_suffix('.lock')` or a caller-supplied `lock_path`; the only limitation is path-scoping (a different output path or `lock_path` checks a separate lock file).
- **L1:** the dev-design bullet now reads "did not exhibit measurable gate drift in Trial A", keeping the shared "value digit" detector as an unisolated plausible explanation.
- **L2:** the first Remediation Note no longer claims a blanket "no table row changed"; it states that 0 numeric numbers or table cells changed and that only the prose Answer cell of Verdict table row 2 (line 10) was expanded in the earlier round.

LF SHA-256 of this document immediately before this note: `9fa7b07cf00048d78fff8a6284745589a09a2c0462db85c43b5223833e6508f3`. Hash boundary: hash the file's LF-normalised bytes from byte 0 up to and including the final newline of the line preceding the blank line that precedes the `## Post-Audit Remediation Note 2` heading (i.e. `awk '/^## Post-Audit Remediation Note 2/{exit} {print}' | head -n -1`, which drops that one blank separator line).

Unchanged file digests (LF-normalised SHA-256, identical to freeze / prior commit `c2d78394`):

| File | SHA-256 |
| --- | --- |
| `src/tmt/runtime/w30_salience_kv_cl.py` | `d4237d423c0a609f923175f8588672d28abb5bc4785ec367be45fe7ab25b9e1b` |
| `docs/w30-i48-d52-salience-kv-cl-consolidation-prereg.md` | `90c3a4cd7994b95d50b9077b1883480d9fcc3d34b9139e5b040963f08754f10c` |
| `scripts/w30_salience_kv_cl_run.py` | `f642bfe6e2b46c1183ece4ea8e657c21d54a8aaf71921842d7ebe062492b0cad` |
| `scripts/w30_salience_kv_cl_report.py` | `624c8c6c0fa0d66d909a98e3954826df848e623e58a0e678ac5a0983bc7f9309` |
| `test/runtime/test_w30_salience_kv_cl.py` | `72634b37087cbbcc108ac96b20ae9f4ac7c9aa02d33cc6a872efea99e6bac1ee` |
