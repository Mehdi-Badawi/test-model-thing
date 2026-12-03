# Wave 39 D#41 held-out report: BPE long-horizon tying

**Freeze commit:** `2b1dfaab6101206582a2494abadf767fea1409d1`
**Preregistration:** [w39-d41-bpe-long-horizon-tying-prereg.md](w39-d41-bpe-long-horizon-tying-prereg.md)
**Held-out artifact (untracked):** `/var/tmp/tmt-w39-d41-bpe-long-horizon-tying/held_out.json`
**Lock:** `/var/tmp/tmt-w39-d41-bpe-long-horizon-tying/held_out_w39.lock` (`O_EXCL`, one attempt)
**Seeds:** `(7841001, 7841012, 7841023, 7841034, 7841045, 7841056, 7841067, 7841078)`, `n = 8`, `df = 7`
**Wall:** `1287.13 s`, `--workers 4`

Deltas are `arm − untied` on held-out eval BPB. Positive means the arm is worse. The BPB family is the 3 tied arms at all 5 checkpoints (`m = 15`). Each coherence metric has its own `m = 15` family. The slope family is the 3 paired tests of the late delta against the early delta (`m = 3`). Intervals are 95% paired CIs.

## Verdict

The partner's early lag does not show up as a reliable gap at the frozen early checkpoint, and no checkpoint-level BPB contrast survives Holm. What does survive is the slope: from update 20 to update 4000, `tied_full` and the decoupled low-rank head pull away from `untied` in the tied direction (`p_holm` `0.0379` and `0.0308`). That movement is not an improvement in absolute BPB. Every arm is best at update 80 and worse at update 4000. Untied degrades further than the tied arms, so the late deltas are negative. Partial tying has the same shape and does not clear its slope test (`p_holm` `0.144`).

Greedy coherence does not separate the arms after Holm. The decoupled head's late syntactic score is higher than untied in the point estimate (`0.812` vs `0.656`) and partial tying's is lower (`0.312` vs `0.656`). Neither contrast, nor any distinct-n or 4-gram contrast, clears `p_holm < 0.05`.

## Parameter share

`Model.count` matches `estimate_stack_params`. The embedding matrix is stored once.

| Arm | Params | Embed | Head | Block | Embedding-side | Block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `untied` | 49,169 | 14,640 | 14,945 | 19,584 | 60.17% | 39.83% |
| `tied_full` | 34,224 | 14,640 | 0 | 19,584 | 42.78% | 57.22% |
| `tied_decoupled_lowrank_scale` | 34,913 | 14,640 | 689 | 19,584 | 43.91% | 56.09% |
| `partial_vocab_tied` | 40,368 | 14,640 | 6,144 | 19,584 | 51.49% | 48.51% |

Full tying and the decoupled head move the majority into the eight `tmt0` blocks. The `K = 128` prefix does not. Train throughput at the last checkpoint was about `3,000–3,400` tokens/s. Eval forwards were about `9,000–10,300` tokens/s.

## Held-out mean BPB

| Arm | 20 | 80 | 320 | 1280 | 4000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `untied` | 1.716 | 1.270 | 1.493 | 1.761 | 2.659 |
| `tied_full` | 1.723 | 1.250 | 1.408 | 1.774 | 2.060 |
| `tied_decoupled_lowrank_scale` | 1.872 | 1.243 | 1.543 | 1.856 | 1.827 |
| `partial_vocab_tied` | 1.798 | 1.279 | 1.342 | 1.667 | 2.244 |

Training-batch loss still falls, from about `1.2` nats at update 20 to about `0.8` at update 4000, while eval BPB rises after update 80. The online stream keeps moving and the fixed eval documents do not.

## Paired BPB contrasts

| Contrast | Mean | 95% CI | `p_raw` | `p_holm` |
| --- | ---: | --- | ---: | ---: |
| `tied_full` Δ early (20) | +0.008 | [−0.268, +0.283] | 0.949 | 1 |
| `tied_full` Δ mid (320) | −0.085 | [−0.229, +0.059] | 0.206 | 1 |
| `tied_full` Δ late (4000) | −0.599 | [−1.107, −0.091] | 0.0269 | 0.377 |
| decoupled Δ early | +0.156 | [−0.206, +0.518] | 0.342 | 1 |
| decoupled Δ mid | +0.051 | [−0.268, +0.369] | 0.719 | 1 |
| decoupled Δ late | −0.832 | [−1.400, −0.264] | 0.0105 | 0.157 |
| partial Δ early | +0.082 | [−0.211, +0.375] | 0.529 | 1 |
| partial Δ mid | −0.151 | [−0.305, +0.004] | 0.0544 | 0.707 |
| partial Δ late | −0.415 | [−1.160, +0.330] | 0.229 | 1 |
| `tied_full` slope | −0.607 | [−1.079, −0.134] | 0.0189 | **0.0379** |
| decoupled slope | −0.988 | [−1.659, −0.317] | 0.0103 | **0.0308** |
| partial slope | −0.497 | [−1.212, +0.218] | 0.144 | 0.144 |

Seeds whose early delta was positive and whose late delta was not: `tied_full` `5/8` (`0.625`), decoupled `4/8` (`0.500`), partial `4/8` (`0.500`). The `tied_full` early mean is only `+0.008`, so that fraction is a sign count around zero, not the `+0.105` then `+0.086` gap from the partner note. The dev calibration on seeds `(11, 22, 33)` had shown `+0.111` for `tied_full` at update 20. The held-out cohort does not repeat that gap.

## Coherence at update 4000

Means of the greedy continuation (24 tokens, 4 prompts). Deltas are again `arm − untied`. None of the coherence families reject at `p_holm < 0.05`.

| Arm | distinct-1 | distinct-2 | distinct-3 | 4-gram repetition | Balance | Syntax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `untied` | 0.690 | 0.856 | 0.903 | 0.058 | 0.656 | 0.656 |
| `tied_full` | 0.701 | 0.876 | 0.930 | 0.037 | 0.458 | 0.656 |
| `tied_decoupled_lowrank_scale` | 0.714 | 0.872 | 0.938 | 0.030 | 0.469 | 0.812 |
| `partial_vocab_tied` | 0.680 | 0.876 | 0.936 | 0.037 | 0.469 | 0.312 |

`tied_full` matches untied on syntax and is lower on bracket balance (`Δ = −0.198`, `p_raw = 0.148`, `p_holm = 1`). The decoupled head does not give up late syntax (`Δ = +0.156`, `p_raw = 0.558`). Partial tying is the arm whose late syntax moves the wrong way (`Δ = −0.344`, `p_raw = 0.092`, `p_holm = 1`). Repetition rates stay low for every arm.

## LF SHA-256

Frozen tree `2b1dfaab6101206582a2494abadf767fea1409d1`:

| File | SHA-256 |
| --- | --- |
| `docs/w39-d41-bpe-long-horizon-tying-prereg.md` | `982e1001852e22a82bd2952de8c4e1e619c34d962741ebbc5d67ec772cd6af89` |
| `scripts/run_w39_bpe_long_horizon.py` | `e002a92c1bf378237da32be4d6d560068fd96e56578e698d88368ee77f72fbf2` |
| `src/tmt/model/w39_bpe_long_horizon.py` | `a040d4c4ab82936e9c915a43bb357891de9b9bbebdb7c101d7c8a95e276e1955` |
| `src/tmt/runtime/w39_bpe_long_horizon.py` | `50bdc18b1d8c5544c48aa429ef6ea1eb616604673c376c17b0c96904d85bf8de` |
| `test/runtime/test_w39_bpe_long_horizon.py` | `d1b253b52600017703955fe0cee3ee9234e6dfc16bd135985e5b8b3ebbaf508e` |
| `held_out.json` | `0cb37283d41bf038abb93f4ab4823d7e45abc43717aeeccfb2de109fd312623b` |
| `dev.json` | `8ea3aff6d20aed228c1a7e3430c4e99e8996231f44cecdfa7fde7a77c7844bab` |

The dev artifact is the calibration file from before the freeze. It is not part of the held-out test. Neither artifact is tracked.

## Post-Audit Remediation Note 1

- **Delimiter balance.** [`delimiter_balance`](../src/tmt/runtime/w39_bpe_long_horizon.py#L289) scores only the generated continuation. On the two paren-opening prompts, `Ben (held the ` and `Dee (kept the `, a correct continuation such as `key) in the ...` scores `0.0`, while a continuation with zero brackets scores `1.0`. This scoring asymmetry means the frozen `tied_full` delta of `−0.198` (`p_holm = 1`) cannot establish incoherence.
- **Holm families.** The step-20 delta for `tied_full` is near zero (`+0.008`), so its slope contrast (`Δ_4000 − Δ_20`) is nearly the same contrast as its step-4000 late delta. The late contrasts for `tied_full` and the decoupled arm fail in the checkpoint family (`m = 15`, `p_holm = 0.377` and `0.157`, respectively). Pooling the checkpoint and slope tests into `m = 18` would put the adjusted slope p-values above `0.05` (`0.0103 * 18 ≈ 0.185` even for the smallest raw slope p-value). Slope significance holds only within the preregistered `m = 3` family. It reflects slower overfitting degradation relative to `untied`. The evidence does not establish an overall BPB improvement over `untied`.
- **Nonce ranges.** Training nonces start at `000000`, evaluation nonces at `2000000`, and the corpus used to learn the BPE merges at `3000000`. The merges include digit sequences such as `(48, 48)` → `00`. This range shift can change how the nonce suffixes tokenize and how predictable they are. Because evaluation BPB includes those suffixes, the range shift confounds the interpretation of the BPB rise after step 80.
- **Syntax.** The loose regex searches the continuation alone, excluding the prompt prefix. Its opening `\(?` and closing `\)?` parentheses are independently optional, so a matching substring can contain an unmatched parenthesis.
- **Throughput.** The frozen `train_tok_s` uses cumulative wall-clock time under four workers, including evaluation and greedy rollouts at preceding checkpoints. The `eval_tok_s` numerator counts scored BPE tokens.
- **Verification.** Host R WSL1 (`Ubuntu`) ran only `test/runtime/test_w39_bpe_long_horizon.py` using the gated Python environment. All 46 tests passed. Full-suite verification (1,476+ tests) is deferred to Linux VPS in the cross-family re-audit. The held-out benchmark was not rerun.
