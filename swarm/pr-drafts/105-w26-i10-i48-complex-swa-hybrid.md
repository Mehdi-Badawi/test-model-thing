> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w26-i10-i48-complex-swa-hybrid` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b6feacdac0a1326f692eca70bc3a47790d6efc73` *(report over freeze `169c5c0c2d2b600fef9a24efa13c3f88f2872733` + post-freeze `06a40f28` `scripts/w26_report.py` table-separator fix & `.gitattributes`; `git diff --binary 169c5c0c2d2b600fef9a24efa13c3f88f2872733..HEAD -- src/ test/` is `0` bytes; `0` `.local` ancestor emails across `origin/main..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `0` blockers)** (`R-AUDIT-GROK-W26-I10-I48-COMPLEX-SWA`, `cursor/grok-4.7`, **`174 passed in 12.56s`** Host R WSL1 CPU; Claude author run **`174 passed in 15.98s`**; `6/6` freeze LF digests + script digests matched, `0.0` causality on all `6` arms, `1.7039%` spread, all `m=7` & `m=6` Holm families rebuilt with `0` mismatches; `L1` expected absent gitignored `runs/` in fresh clone)

# PR Title: Wave 26 (`I#10` x `I#48`): `ComplexRotBlock` & Beyond-Window Hybrid Recurrence + Causal SWA (`docs/w26-i10-i48-complex-swa-hybrid.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `26201..26245`, `W=24` SWA, Exact Span `{16, 48, 80}`)
Connecting Partner **`I#10`** (`dino65-dev`: log-spaced multi-timescale rotational recurrence) and Partner **`I#48`** (`ShadowKingYT444`: `CausalSWABlock` hybrid), we implement `ComplexRotBlock` (`src/tmt/model/complex_rot.py`, registered as `complex_rot` with log-spaced half-lives in `[1, 96]` and input-dependent 2D pair rotation `theta_t`) and evaluate six parameter-matched 4-layer stacks (`42,257–42,977` params, `1.70%` spread, `<= 3%` bound) at SWA window `W = 24`. Hyperparameters were calibrated strictly on dev seeds `(11, 22, 33)`, frozen at `169c5c0c`, and evaluated once behind an `O_EXCL` lock (`runs/held_out_w26_169c5c0.lock`) on fresh seeds `(26201, 26212, 26223, 26234, 26245)` (`25.0%` 4-choice chance matching unrestricted `257`-way argmax across every arm and span; `paired Student-t`, `df = 4`, Holm–Bonferroni per family `m = 7` pairwise and `m = 6` vs chance):

| Arm (`42,257–42,977` params) | `recall @16` (In-Window) | `recall @48` (Beyond) | `recall @80` (Beyond) | `beyond-window` Mean | `257`-way `@16/@48/@80` | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` (`tmt0 x 4`, `dim=56`, `spread=4`) | 29.06 ± 6.38% | 27.03 ± 4.87% | 28.12 ± 4.94% | 27.58 ± 4.63% | 29.06 / 27.03 / 28.12 | **0.334 ± 0.048** | 3,073 ± 86 | 495 ± 76 |
| `tmt0_multiscale` (`tmt0 x 4`, `spread=96`) | 51.25 ± 3.77% | 50.16 ± 4.73% | 50.31 ± 6.26% | 50.23 ± 3.83% | 51.25 / 50.16 / 50.31 | 0.563 ± 0.086 | 2,933 ± 122 | **631 ± 39** |
| `tmt0x3+swa` (`W=24`, `dim=48`, `spread=4`) | **94.38 ± 8.44%** | 47.19 ± 5.11% | 44.53 ± 8.16% | 45.86 ± 5.95% | **94.38 / 47.19 / 44.53** | 0.367 ± 0.038 | 3,253 ± 154 | 338 ± 28 |
| `tmt0_multiscalex3+swa` (`W=24`, `spread=96`) | 65.31 ± 17.69% | **51.09 ± 4.37%** | **50.94 ± 2.73%** | **51.02 ± 3.34%** | 65.31 / 51.09 / 50.94 | 0.461 ± 0.030 | 3,385 ± 66 | 431 ± 32 |
| `complex_rotx3+swa` (`theta_max=0.3` dev-tuned) | 66.56 ± 17.45% | 48.59 ± 6.55% | 47.81 ± 4.86% | 48.20 ± 5.37% | 66.56 / 48.59 / 47.81 | 0.406 ± 0.015 | **4,097 ± 20** | 265 ± 11 |
| `complex_rot` (`theta_max=0.3`) | 47.66 ± 7.37% | 47.81 ± 5.34% | 43.28 ± 4.83% | 45.55 ± 4.35% | 47.66 / 47.81 / 43.28 | 0.387 ± 0.019 | 4,030 ± 41 | 335 ± 44 |

- **Key Findings (`df = 4`, Holm–Bonferroni):**
  - **Window wall breached (`~2x` chance), not solved (`<= 51.1%`):** Every arm with long-memory capacity or learned half-life stretching beats the `25.0%` chance floor significantly beyond `W = 24` at both `span = 48` and `span = 80` (`43.3%–51.1%`, all `p_holm <= 0.01174`, `5/5` seeds), whereas narrow `tmt0` stays at chance (`27.03%` @48 `p_holm = 0.40348`; `28.12%` @80 `p_holm = 0.23020`).
  - **Best all-round stack remains `tmt0x3+swa`:** It reaches `94.38 ± 8.44%` in-window (`@16`, `+65.3 pp` vs `tmt0`, `p_holm = 0.0006`) and still stretches learned half-lives from `max = 4` to `86.6` tokens for `47.19%` @48 (`+20.2 pp`, `p_holm = 0.0054`) and `44.53%` @80 (`+16.4 pp`, `p_holm = 0.019`), statistically indistinguishable beyond the window from `[1, 96]`-init hybrids (`p_holm = 1.000 / 0.497`). Multi-scale init matters most on pure recurrent `tmt0_multiscale` vs `tmt0` (`+23.1 pp` @48 `p_holm = 0.012`; `+22.2 pp` @80 `p_holm = 0.016`).
  - **Honest null (`I#10` rotation vs diagonal multi-timescale decay):** `complex_rotx3+swa - tmt0_multiscalex3+swa` yields `+1.25 pp` @16 (`p_holm = 0.931`), `-2.50 pp` @48 (`p_holm = 1.000`), `-3.12 pp` @80 (`p_holm = 0.384`), and a nominal `-0.055` BPB difference (`p_raw = 0.032`, `p_holm = 0.128`) that does not survive Holm.
  - **Rotation speed tuning & throughput trade-off:** `theta_max = 0.3` (dev-tuned solely on the complex arm from `I#10` default `π/2`, disclosed as a tuning-budget asymmetry) lifts beyond-window recall; `complex_rotx3+swa` trains faster (`4,097` vs `3,385` tok/s, `+711.6 tok/s`, `p_holm = 0.00009`) due to half-sized pair-wise decay kernels while streaming slower step-by-step (`265` vs `431` tok/s, `-166.5 tok/s`, `p_holm = 0.0024`).

## Honest Limitations & Audit Disclosure (`L1`, `0` Blockers)
- `L1`: Gitignored `runs/*.json` artifacts (including `runs/held_out_w26_169c5c0.json`) are not committed in fresh clones, as expected by policy.
- Beyond-window recall saturates near `~50%` on single-token 4-pair bindings across both diagonal and rotational linear states (`W=24`); solving beyond-window exact recall likely requires associative/delta-rule state (`gdn`) or external/sparse routing rather than decay/rotation tuning alone.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`169c5c0c2d2b600fef9a24efa13c3f88f2872733`)
- **Cross-Family Audit (`R-AUDIT-GROK-W26-I10-I48-COMPLEX-SWA`):** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `0` blockers)**, **`174 passed in 12.56s`** Host R WSL1 CPU (Claude author **`174 passed in 15.98s`**), `0` `.local` ancestor emails, `0` tracked `runs/`, `0.0` future-token causality verified on all `6` arms, `0` Holm mismatches.
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests:**
  - `src/tmt/model/blocks.py`: `e5db0909675af21d659ff616d926fa0e9a4c98144546dde4a2ef8dc69ce143f4`
  - `src/tmt/model/complex_rot.py`: `add4ea35288c0b29eea0a1c5e5af162acc75ec887be611ac42a97fbd166f8e7a`
  - `src/tmt/runtime/i48_benchmark.py`: `fcc1546a6839f9ff9141b90f46af444c621fad8c627afb903bf2c9f73dafafb3`
  - `src/tmt/runtime/w26_benchmark.py`: `a79f296aebc44a0a0b7c856076acae454b69026dd1339bc01c9e9dd4062f7cdd`
  - `test/model/test_complex_rot.py`: `435d5d6568512bc42202d3220e5b4a0cf5887df82e88e305b29bd5d10d0398c3`
  - `test/runtime/test_w26_benchmark.py`: `3ca40c2e77b47540fbc02962103810f8535d77d1a24a4fffdf2878475f642ddd`
  - `scripts/w26_run.sh`: `7f05958a3cae6a15f7b4eb7602e1b95e17704c6239a5608251f705dc72ec81a8`
  - `scripts/w26_digests.sh`: `a7cf089740a8d62ea6e49b23fd5e03ba38f53356d4dd87fefbb3342e7e78bda4`
  - `scripts/w26_report.py` *(freeze)*: `d57f04c2012d83839e4e40b9c3ef22a3baac3a5c7db3ddf80290a925a7717c8a`
  - `scripts/w26_report.py` *(post-freeze `06a40f2`)*: `b5c643a7a401b298612323a6aa97d9efc6f2aff4f6d72796812e3d24353abb03`
  - `.gitattributes` *(post-freeze `06a40f2`)*: `1d5d71dcc6ccd28ab46a335349ecc74742ca4b81f4fcad212f8d134f70f1f13e`
  - Gitignored `runs/held_out_w26_169c5c0.json` *(original host)*: `4f51278b2d7ed10f851f13d32e088f377ffd28fcb4cf090a930fa26af3cd2cdb`
