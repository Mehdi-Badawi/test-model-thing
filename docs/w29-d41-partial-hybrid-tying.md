# Wave 29 (`R-W29-HYDROGEN-D41-PARTIAL-HYBRID-TYING`) Held-Out Report

**Freeze commit:** `855dd703824d2961ebd8527ba2951b7dbf8c70b4`  
**Preregistration:** `docs/w29-d41-partial-hybrid-tying-prereg.md`  
**Held-out artifact (gitignored):** `runs/held_out_w29_d41_partial_hybrid_tying.json`  
**Lock:** `runs/held_out_w29_d41_partial_hybrid_tying.lock` (`O_EXCL`)  
**Seeds:** `(27601, 27612, 27623, 27634, 27645)`, `df = 4`, `opt_step = 320` on every run  
**Wall:** `3387.75 s`, `--workers 1`  
**Exact-choice mismatches:** `0 / 80`

## Verdict

The preregistered primary criterion fails for both frozen arms. Wave 29 does not show that a higher-rank tied bottleneck or a gradient-decoupled tied head closes the `bpe1025:tmt0x3+swa` live-recall gap while leaving `byte` BPB no worse than plain tying.

| Gate | `tied_lowrank_hi` (`r = 12`) | `tied_grad_decoupled` (`alpha = 0.25`, no adapter) |
| --- | --- | --- |
| Recover `>= 50%` of the untied − plain live-recall gap on `bpe1025:tmt0x3+swa` | **Fail.** Recovery `−3.51%` (`54.37%` vs plain `55.31%`, untied `82.03%`) | **Fail.** Recovery `42.11%` (`66.56%` vs plain `55.31%`) |
| That contrast has mean `> 0` and `p_holm < 0.05` (`m = 24`) | **Fail.** `−0.94 pp`, `t_4 = −0.122`, `p_raw = 0.909`, `p_holm = 1.000` | **Fail.** `+11.25 pp` on `5/5` seeds, `t_4 = +1.672`, `p_raw = 0.170`, `p_holm = 1.000` |
| Mean `byte` prose BPB `<=` `tied_plain` on both byte panels | **Fail.** `+0.188` on `tmt0`, `+0.109` on `tmt0x3+swa` | **Fail.** `+0.009` on `tmt0` (`p_holm = 1.000`); `−0.085` on `tmt0x3+swa` |
| `bpe1025` parameter savings `>= 35%` and lower param+opt MB than `untied` | **Pass.** `43.99%` / `41.19%`; `0.700` / `0.736` MB vs `1.250` / `1.251` | **Pass.** `45.05%` / `42.18%`; `0.687` / `0.724` MB vs `1.250` / `1.251` |

Dev selection had already recorded `fallback_no_byte_safe = true` for both arms (recovery `0.56%` at `r = 12`, `37.99%` at `alpha = 0.25`). Held-out agrees with that direction. The memory budget is the part that holds.

## What was frozen

`tied_lowrank_hi` is `tied_head_mode='lowrank_proj'` at rank `12`, init scale `0.5`. `tied_grad_decoupled` keeps the forward value of the shared embedding and scales the LM-head backward by `alpha * E + (1 - alpha) * stop_gradient(E)` with `alpha = 0.25` and no residual adapter. Plain `tie_weights=False` / `tied_head_mode='plain'` behavior is unchanged. Wave 27 and Wave 28 files were not edited.

Dev grid, before this run: ranks `12/16/24` all missed byte-BPB safety, and higher rank lowered `bpe1025:tmt0x3+swa` live recall (`50.78%`, `43.23%`, `33.85%`). Full detach (`alpha = 0`) improved dev `bpe` BPB but did not move live recall (`50.52%`, tied with plain). The rank-8 adapter did not beat the adapter-free setting at the same alpha. The rule then froze the least-bad byte regression, which was also the best live recall in the gradient grid.

## Held-out means

| Arm | `dim` | Params | Save % | Prose BPB | Live recall (`1h / 2h`, hop-1) | B8 / B32 tok/s | Param+opt MB | Train peak / B32 peak MB |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 | 0.00% | 2.540 ± 0.471 | 49.84% (52.2% / 47.5%, 20.6%) | 6,669 / 9,194 | 0.397 | 12.88 / 14.99 |
| `byte:tmt0:tied_plain` | 48 | 22,128 | 36.27% | 2.776 ± 0.121 | 38.28% (38.8% / 37.8%, 16.6%) | 7,630 / 9,345 | 0.253 | 12.80 / 15.08 |
| `byte:tmt0:tied_lowrank_hi` | 48 | 23,537 | 32.21% | 2.963 ± 0.281 | 42.50% (41.2% / 43.8%, 15.3%) | 6,660 / 8,499 | 0.269 | 12.72 / 15.12 |
| `byte:tmt0:tied_grad_decoupled` | 48 | 22,385 | 35.53% | 2.785 ± 0.411 | 48.44% (49.4% / 47.5%, 18.8%) | 6,639 / 9,118 | 0.256 | 12.66 / 14.78 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 | 0.00% | 2.444 ± 0.142 | 99.69% (99.4% / 100.0%, 100.0%) | 6,563 / 7,996 | 0.393 | 10.97 / 14.42 |
| `byte:tmt0x3+swa:tied_plain` | 40 | 23,792 | 30.69% | 2.849 ± 0.410 | 93.91% (99.7% / 88.1%, 97.2%) | 6,525 / 8,106 | 0.272 | 10.85 / 14.53 |
| `byte:tmt0x3+swa:tied_lowrank_hi` | 40 | 25,009 | 27.15% | 2.958 ± 0.221 | 99.53% (100.0% / 99.1%, 100.0%) | 5,605 / 7,364 | 0.286 | 10.84 / 14.69 |
| `byte:tmt0x3+swa:tied_grad_decoupled` | 40 | 24,049 | 29.95% | 2.764 ± 0.266 | 98.44% (99.7% / 97.2%, 100.0%) | 5,860 / 7,474 | 0.275 | 10.85 / 14.40 |
| `bpe1025:tmt0:untied` | 48 | 109,217 | 0.00% | 1.113 ± 0.084 | 53.59% (56.2% / 50.9%, 21.9%) | 2,203 / 2,445 | 1.250 | 13.38 / 23.65 |
| `bpe1025:tmt0:tied_plain` | 48 | 58,992 | 45.99% | 0.982 ± 0.073 | 45.00% (44.1% / 45.9%, 20.6%) | 3,043 / 3,640 | 0.675 | 12.75 / 23.07 |
| `bpe1025:tmt0:tied_lowrank_hi` | 48 | 61,169 | 43.99% | 1.025 ± 0.065 | 41.25% (40.6% / 41.9%, 16.9%) | 3,323 / 3,682 | 0.700 | 12.93 / 23.04 |
| `bpe1025:tmt0:tied_grad_decoupled` | 48 | 60,017 | 45.05% | 1.077 ± 0.120 | 51.72% (50.6% / 52.8%, 20.0%) | 3,196 / 3,734 | 0.687 | 12.79 / 23.27 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 | 0.00% | 1.102 ± 0.041 | 82.03% (86.6% / 77.5%, 63.1%) | 3,147 / 3,738 | 1.251 | 13.27 / 25.20 |
| `bpe1025:tmt0x3+swa:tied_plain` | 45 | 62,202 | 43.12% | 1.062 ± 0.052 | 55.31% (60.3% / 50.3%, 14.4%) | 2,722 / 3,109 | 0.712 | 12.83 / 24.86 |
| `bpe1025:tmt0x3+swa:tied_lowrank_hi` | 45 | 64,307 | 41.19% | 1.036 ± 0.026 | 54.37% (63.4% / 45.3%, 25.0%) | 2,781 / 3,102 | 0.736 | 12.53 / 24.34 |
| `bpe1025:tmt0x3+swa:tied_grad_decoupled` | 45 | 63,227 | 42.18% | 1.090 ± 0.025 | 66.56% (73.8% / 59.4%, 41.9%) | 3,354 / 3,794 | 0.724 | 12.82 / 24.65 |

`bpe1025:tmt0x3+swa` live recall by seed (`plain / low-rank / grad / untied`): `27601` `54.7 / 53.1 / 89.8 / 100.0`, `27612` `65.6 / 42.2 / 82.8 / 93.8`, `27623` `53.9 / 53.1 / 54.7 / 54.7`, `27634` `57.8 / 53.9 / 58.6 / 62.5`, `27645` `44.5 / 69.5 / 46.9 / 99.2`. The gradient arm is higher than plain on all five seeds, but two seeds (`27601`, `27612`) carry most of the `+11.25 pp` mean. The paired interval still covers zero after Holm (`m = 24`).

## Statistics

Two-sided paired Student-t, Holm-Bonferroni within each metric family, `m = 24` (`4` panels × `6` arm pairs). Full tables are regenerated with `scripts/w29_d41_report.py`. Primary contrasts:

| Comparison | Mean diff | 95% CI | `t_4` | `p_raw` | `p_holm` | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `bpe1025:tmt0x3+swa` live, plain − untied | −26.72 pp | [−56.55, +3.11] | −2.498 | 0.06691 | 1.00000 | 0/5/0 |
| `bpe1025:tmt0x3+swa` live, low-rank − plain | −0.94 pp | [−22.34, +20.46] | −0.122 | 0.90906 | 1.00000 | 1/4/0 |
| `bpe1025:tmt0x3+swa` live, grad − plain | +11.25 pp | [−7.43, +29.93] | +1.672 | 0.16981 | 1.00000 | 5/0/0 |
| `byte:tmt0` BPB, low-rank − plain | +0.188 | [−0.058, +0.433] | +2.119 | 0.10149 | 1.00000 | 4/1/0 |
| `byte:tmt0` BPB, grad − plain | +0.009 | [−0.504, +0.523] | +0.051 | 0.96189 | 1.00000 | 2/3/0 |
| `byte:tmt0x3+swa` BPB, grad − plain | −0.085 | (family `p_holm = 1.000`) | −0.836 | 0.45023 | 1.00000 | — |

The plain-vs-untied live drop on the primary panel is `−26.72 pp` on these seeds (`82.03%` → `55.31%`) and is not Holm-significant (`p_raw = 0.067`). Wave 28's `−36.1 pp` was a different seed cohort. A `50%` recovery of a noisy `27 pp` gap needed both a larger and a steadier effect than `+11 pp` with a CI that crosses zero.

One non-primary contrast does clear Holm: `byte:tmt0` live recall, grad − plain, `+10.16 pp`, `t_4 = +10.987`, `p_raw = 0.00039`, `p_holm = 0.00897`, `5/5` seeds. That is a byte-level recall gain, not the BPE associative-recall target, and it sits next to a `byte:tmt0` BPB that is statistically unchanged (`+0.009`, `p_holm = 1`).

`tied_lowrank_hi` is slightly lower than `tied_plain` on `bpe1025:tmt0x3+swa` train peak (`−0.30 MB`, `p_holm = 0.00054`) and B32 peak (`−0.52 MB`, `p_holm < 0.00001`). The differences are a fraction of a megabyte with almost no seed variance. They are not a quality result.

## Memory, throughput, causality

Both tied arms keep the `bpe1025` savings above `35%` and the AdamW param+optimizer footprint below `untied` (`3 × 4` bytes per parameter). On `bpe1025:tmt0`, B32 throughput stays above untied (`plain 3,640`, `low-rank 3,682`, `grad 3,734`, untied `2,445` tok/s). On `bpe1025:tmt0x3+swa`, B32 is `untied 3,738`, `plain 3,109`, `low-rank 3,102`, `grad 3,794`. The gradient arm's B32 mean matches untied and is not Holm-significant against plain (`+686 tok/s`, `p_holm = 0.692`).

Unit tests in `test/model/test_w29_partial_hybrid_tying.py`, included in the freeze and re-run with the full suite (`199 passed`, `0` failed, `0` skipped):

- Shared embedding is one trainable tensor. Head counts match `estimate_stack_params` (bias, plus `2 · dim · rank` when a residual is present). `alpha` is not a parameter.
- `alpha = 0` zeros the LM-head gradient into `E`; `alpha = 0.5` scales it by one half; the input-token path still carries gradient.
- Forward value at `alpha = 1` matches the plain tied multiply. Prefix causality on a flipped suffix is `0.0`. Checkpoint round-trip restores weights, `tied_head_alpha`, and the adapter rank, and the next step matches.

## Seed audit and digests

Before `27601, 27612, 27623, 27634, 27645` were added on this branch, `git grep` on `33b9cd3d` and `git log --all -E -G '\b(27601|27612|27623|27634|27645)\b'` returned no seed uses. This report is the first held-out training of that cohort.

LF SHA-256 of the freeze blobs (`git show 855dd70:<path>`, no CRLF):

| Path | SHA-256 |
| --- | --- |
| `src/tmt/model/model.py` | `421dd7d82fcbf3937dbe01c3afc77a9d82841595f7d25d2f2d42cf06e648c1f2` |
| `src/tmt/model/hybrid.py` | `6d43b011f75aba56a143121e7308690bc9a063017f44c5d0a47f7172fc44035e` |
| `src/tmt/runtime/checkpoint.py` | `7df85640a23e6cdc12ab752c9940c5f5ebc743945787d60fa890f3de9b31d297` |
| `src/tmt/runtime/w29_partial_hybrid_tying_benchmark.py` | `fb63a9ef6432957e790f16e1124cba5bf42d6722ff4fbefa3c8302117ac3df37` |
| `test/model/test_w29_partial_hybrid_tying.py` | `b808529bd8f05524cd18ac059da0f57a75b1abe70dde0471bf0ab3c4cdb11cbe` |
| `scripts/w29_d41_digests.py` | `a27453af55cf5f2f58e6ff6dc6b7e36ee748c3b652f402fac710c30810e8ebca` |
| `scripts/w29_d41_report.py` | `3e9cc27a733a58eb4fad865adb934957805dc5eb09e82286381744a6bfaf49c9` |
| `docs/w29-d41-partial-hybrid-tying-prereg.md` | `4e187dd6dfd91027d018ec6e8b1185fe7c6d35feed4ee7fbe6efe676b6a7743b` |

## Reading

A rank-`12` to rank-`24` residual in front of `E^T` does not separate input and output geometry under this `320`-step budget. It spends the extra parameters and, on dev, live recall got worse as rank grew. Scaling the LM-head backward by `0.25` is the more interesting of the two: the point estimate moves `+11 pp` toward untied recall and keeps the parameter cut, but the paired interval still covers zero after the preregistered correction, and `byte:tmt0` BPB does not improve. Partial gradient tying is not enough, at this alpha and this sample size, to claim the Wave 29 target.
