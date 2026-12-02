> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w29-d41-partial-hybrid-tying` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `bce56a1e50ef4521430f5a30b0f8720c952aee88` *(freeze `855dd703824d2961ebd8527ba2951b7dbf8c70b4`; Wave 27 and Wave 28 files untouched; preregistration `docs/w29-d41-partial-hybrid-tying-prereg.md` inside freeze; `git diff --binary 855dd703824d2961ebd8527ba2951b7dbf8c70b4..HEAD -- src/ test/ scripts/ docs/w29-d41-partial-hybrid-tying-prereg.md` is `0` bytes; `git diff --name-only 855dd703..HEAD` is docs-only; `0` `.local` emails across `origin/experiments..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W29-D41-PARTIAL-HYBRID-TYING`, `claudeAgent/claude-sonnet-5-5`, **`199 passed, 0 failed, 0 skipped in 13.69s`** [wall `13.97s`] VPS Linux CPU with `PYTHONPATH=$PWD/src` & `/usr/bin/g++`; `8/8` LF freeze digests matched; exact `grad_decoupled` forward + `alpha*E + (1-alpha)*sg(E)` backward verified; `0` double-counting; Grok author `199 passed` pre-freeze & post-docs Host R WSL1 CPU)

# PR Title: Partner `D#41` (Wave 29): Higher-Rank Bottleneck (`r = 12`) & Gradient-Decoupled (`alpha = 0.25`) Tied Output Heads — Honest Negative

## Summary & Held-Out Verdict (`(27601, 27612, 27623, 27634, 27645)`, `opt_step = 320`, `wall = 3,387.75 s`, `--workers 1`, `0 / 80` Exact-Choice Mismatches)
Wave 28 (`50d76c0e`, [PR Draft #114](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/114-w28-d41-decoupled-tied-head.md)) showed that `< 2%` extra-param tied-head adapters did not recover the `bpe1025:tmt0x3+swa` live-recall gap vs `untied` (`-36.09 pp` on Wave 28 seeds). Wave 29 tests **higher-rank low-rank decoupling (`tied_lowrank_hi`, `r = 12`, init scale `0.5`)** and **forward-identical LM-head backward gradient decoupling (`tied_grad_decoupled`, `alpha * E + (1 - alpha) * stop_gradient(E)`, `alpha = 0.25`, no adapter)**.

The preregistered primary criterion **fails** for both frozen arms (`fallback_no_byte_safe = true` from dev selection on `(11, 22, 33)`):

| Gate | `tied_lowrank_hi` (`r = 12`) | `tied_grad_decoupled` (`alpha = 0.25`, no adapter) |
| --- | --- | --- |
| Recover `>= 50%` of the `untied − plain` live-recall gap on `bpe1025:tmt0x3+swa` | **Fail.** Recovery `−3.51%` (`54.37%` vs plain `55.31%`, untied `82.03%`) | **Fail.** Recovery `42.11%` (`66.56%` vs plain `55.31%`) |
| That contrast has mean `> 0` and `p_holm < 0.05` (`m = 24`) | **Fail.** `−0.94 pp`, `t_4 = −0.122`, `p_raw = 0.909`, `p_holm = 1.000` | **Fail.** `+11.25 pp` on `5/5` seeds, `t_4 = +1.672`, `p_raw = 0.170`, `p_holm = 1.000` |
| Mean `byte` prose BPB `<=` `tied_plain` on both byte panels | **Fail.** `+0.188` on `tmt0`, `+0.109` on `tmt0x3+swa` | **Fail.** `+0.009` on `tmt0` (`p_holm = 1.000`); `−0.085` on `tmt0x3+swa` |
| `bpe1025` parameter savings `>= 35%` and lower param+opt MB than `untied` | **Pass.** `43.99%` / `41.19%`; `0.700` / `0.736` MB vs `1.250` / `1.251` | **Pass.** `45.05%` / `42.18%`; `0.687` / `0.724` MB vs `1.250` / `1.251` |

## Held-Out Means (`n = 5`, `80` Runs Total)

| Arm | `dim` | Params | Save % | Prose BPB | Live recall (`1h / 2h`, hop-1) | B8 / B32 tok/s | Param+opt MB | Train peak / B32 peak MB |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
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

## Key Verified Findings (`df = 4`, `m = 24` Holm = `4` Panels × `6` Arm Pairs)

| Comparison | Mean diff | 95% CI | `t_4` | `p_raw` | `p_holm` | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `bpe1025:tmt0x3+swa` live, plain − untied | −26.72 pp | [−56.55, +3.11] | −2.498 | 0.06691 | 1.00000 | 0/5/0 |
| `bpe1025:tmt0x3+swa` live, low-rank − plain | −0.94 pp | [−22.34, +20.46] | −0.122 | 0.90906 | 1.00000 | 1/4/0 |
| `bpe1025:tmt0x3+swa` live, grad − plain | +11.25 pp | [−7.43, +29.93] | +1.672 | 0.16981 | 1.00000 | 5/0/0 |
| `byte:tmt0` BPB, low-rank − plain | +0.188 | [−0.058, +0.433] | +2.119 | 0.10149 | 1.00000 | 4/1/0 |
| `byte:tmt0` BPB, grad − plain | +0.009 | [−0.504, +0.523] | +0.051 | 0.96189 | 1.00000 | 2/3/0 |
| `byte:tmt0x3+swa` BPB, grad − plain | −0.085 | (family `p_holm = 1.000`) | −0.836 | 0.45023 | 1.00000 | — |

- **Gradient-Decoupled Signal (Honest Negative Under Primary Gate):** `tied_grad_decoupled` (`alpha = 0.25`) lifted `bpe1025:tmt0x3+swa` live recall **`+11.25 pp` (`5/5` seeds, `66.56%` vs `55.31%` plain / `82.03%` untied, `42.11%` gap closed)**, `t_4 = +1.672`, `p_raw = 0.16981`, `p_holm = 1.000`, while matching `untied` B32 throughput (`3,794` vs `3,738` / `plain 3,109 tok/s`, NS `p_holm = 0.692` vs plain) and keeping `45.05%` / `42.18%` parameter savings. Two seeds (`27601`, `27612`) carried most of the recall lift.
- **Non-Primary Holm-Significant Byte Recall Win:** On `byte:tmt0`, `tied_grad_decoupled` improved live recall over `tied_plain` by **`+10.16 pp`** (`48.44%` vs `38.28%`, `t_4 = +10.987`, `p_raw = 0.00039`, **`p_holm = 0.00897`**, `5/5` seeds) without degrading `byte:tmt0` BPB significantly (`+0.009`, `p_holm = 1.000`).
- **Higher-Rank Bottleneck Failure:** `tied_lowrank_hi` (`r = 12`) scored `54.37%` (`-3.51%` gap recovery, `p_holm = 1.000`), and on dev (`12, 16, 24`) recall dropped monotonically as rank increased (`50.78% -> 43.23% -> 33.85%`).
- **Causality, Gradient Scaling & Verification (`199 passed`):** `alpha = 0` zeros the LM-head gradient into `E`, `alpha = 0.5` scales by half while input path keeps gradient, `alpha = 1` matches `plain` forward logits, prefix causality is `0.0`, checkpoint round-trip restores `tied_head_alpha` and adapter rank, and `0 / 80` held-out runs had choice mismatches.

## Non-Blocking Audit Disclosures (`0/0/0/2` Low in Approved Audit)
1. **`L1` (Rounded-input `t_4` / CI):** Recomputing `tied_grad_decoupled − plain` from the rounded 1-decimal per-seed report text (`27601..27645`) gives `+11.26 pp` / `t_4 = 1.678` vs the unrounded `runs/` calculation (`+11.25 pp`, `[-7.43, +29.93]`, `t_4 = +1.672`), due solely to display rounding.
2. **`L2` (Table cell formatting):** In the primary contrasts table, the `byte:tmt0x3+swa` BPB `grad − plain` row prints `(family p_holm = 1.000)` in place of the 95% CI (presentation only).

## LF-Normalized SHA-256 Digest Manifest (`855dd703824d2961ebd8527ba2951b7dbf8c70b4`, `8/8` Verified)
- `src/tmt/model/model.py`: `421dd7d82fcbf3937dbe01c3afc77a9d82841595f7d25d2f2d42cf06e648c1f2`
- `src/tmt/model/hybrid.py`: `6d43b011f75aba56a143121e7308690bc9a063017f44c5d0a47f7172fc44035e`
- `src/tmt/runtime/checkpoint.py`: `7df85640a23e6cdc12ab752c9940c5f5ebc743945787d60fa890f3de9b31d297`
- `src/tmt/runtime/w29_partial_hybrid_tying_benchmark.py`: `fb63a9ef6432957e790f16e1124cba5bf42d6722ff4fbefa3c8302117ac3df37`
- `test/model/test_w29_partial_hybrid_tying.py`: `b808529bd8f05524cd18ac059da0f57a75b1abe70dde0471bf0ab3c4cdb11cbe`
- `scripts/w29_d41_digests.py`: `a27453af55cf5f2f58e6ff6dc6b7e36ee748c3b652f402fac710c30810e8ebca`
- `scripts/w29_d41_report.py`: `3e9cc27a733a58eb4fad865adb934957805dc5eb09e82286381744a6bfaf49c9`
- `docs/w29-d41-partial-hybrid-tying-prereg.md`: `4e187dd6dfd91027d018ec6e8b1185fe7c6d35feed4ee7fbe6efe676b6a7743b`
