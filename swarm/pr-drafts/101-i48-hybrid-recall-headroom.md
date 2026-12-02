> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/i48-hybrid-recall-headroom` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `0643ff79c5715d46db9da331636eedbde7a44536` *(docs-only `+4/-3` `M1` LF SHA-256 remediation over `67682648dad45f3c995de256d398c4aa1386b33c`, over freeze `271cb14c45320ab88227beefa7d211c365bba27d`; `git diff --binary 271cb14c45320ab88227beefa7d211c365bba27d..HEAD -- src/ test/` is `0` bytes; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`R-REAUDIT-GROK-I48-HYBRID-RECALL-HEADROOM`, `cursor/grok-4.7`, **`0` Critical / `0` High / `0` Medium / `0` Low** — closes prior `M1`; **`135 passed in 10.50s`** Host R WSL1 CPU; prior audit `135 passed in 18.60s`; remediation author run `135 passed in 13.61s`; `6/6` frozen LF SHA-256 digests exact match; `0.0` causality, `1.74%` param spread & all `df=4` Holm-Bonferroni CIs independently verified)

# PR Title: Partner `I#48`/`I#7` Calibrated Causal Sliding-Window Hybrid (`CausalSWABlock`) vs Pure Recurrent & CMS Stacks (`docs/i48-hybrid-recall-headroom.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `7301, 7312, 7323, 7334, 7345`, `~42K` Params)
Wave 24 `I#48` on VPS left associative recall at the `0.25` chance floor (`0.23–0.31`). Wave 25 introduces `CausalSWABlock` (`swa` in `src/tmt/model/hybrid.py`) with a FIFO causal state buffer and 2-tap causal key projection (`k_t = k_proj(norm(x_t)) + k_prev_proj(norm(x_{t-1}))`, learned `rel_bias`, per-example task normalization, `W=48`, `lr=5e-3` calibrated on dev `(11, 22, 33)`), and compares six 4-layer parameter-matched stacks (`41,913–42,641` params, **`1.74%` spread**, identical per-seed tokens `115,360–115,504` and `320` updates: `260` Phase 1 + `60` Phase 2) across fresh seeds `(7301, 7312, 7323, 7334, 7345)` (`25.0%` recall chance floor):

| Arm | Params | P1 Live Recall | 1-Hop Recall | 2-Hop Recall (Hop-1) | P1 Prose BPB | P2 Prose BPB (Drift) | CL Prior P1 -> P2 | CL New P2 | P2 Live Recall | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 42,257 | 47.50 ± 4.40% | 46.88 ± 5.52% | 48.12 ± 10.21% (15.0%) | 2.134 ± 0.970 | 4.504 ± 0.433 (+2.369) | 100.0% -> 23.8 ± 17.3% | 100.0% | 41.56 ± 7.92% | 3,723.5 | 1,865.6 |
| `gdn` | 42,511 | 33.59 ± 10.11% | 35.31 ± 10.10% | 31.87 ± 10.86% (18.8%) | **1.337 ± 0.309** | 4.674 ± 0.232 (+3.337) | 100.0% -> 25.0 ± 15.9% | 100.0% | 31.56 ± 6.12% | 1,284.0 | 837.4 |
| `cms` | 42,181 | 44.53 ± 4.31% | 45.62 ± 5.34% | 43.44 ± 4.34% (17.5%) | 2.326 ± 0.428 | 5.340 ± 0.579 (+3.014) | 100.0% -> 26.2 ± 14.9% | 98.8% | 34.06 ± 4.80% | 2,665.8 | 719.8 |
| `tmt0x3+swa` | 42,641 | 98.59 ± 1.50% | **99.69 ± 0.70%** | 97.50 ± 2.37% (**100.0%**) | 1.681 ± 0.172 | **3.906 ± 0.175** (+2.224) | 100.0% -> 25.0 ± 15.9% | 100.0% | **92.03 ± 4.36%** | **3,717.8** | 1,449.0 |
| `gdnx3+swa` | 41,913 | 88.75 ± 19.18% | 92.50 ± 16.77% | 85.00 ± 21.81% (80.9%) | 1.778 ± 0.153 | 4.165 ± 0.263 (+2.388) | 100.0% -> **30.0 ± 22.3%** | 100.0% | 65.94 ± 19.68% | 1,085.8 | 492.8 |
| `cmsx3+swa` | 42,135 | **98.75 ± 2.38%** | **99.69 ± 0.70%** | **97.81 ± 4.07%** (97.8%) | 2.793 ± 0.748 | 5.034 ± 0.767 (+2.241) | 100.0% -> 27.5 ± 13.0% | 100.0% | 75.31 ± 14.40% | 2,505.9 | 534.2 |

- **Massive Holm-Significant Live & 2-Hop Recall Gains (`5/5` Seeds on Every Base Pair):**
  - `tmt0x3+swa` vs `tmt0`: **`+51.09 pp`** (`Holm CI [+41.92, +60.27]`, `p_holm = 0.00007`), `100.0%` zero-teacher-forced hop-1 bridge accuracy (`97.50%` 2-hop), and **`+50.47 pp`** P2 post-shift live recall (`92.03 ± 4.36%`, `p_holm = 0.00113`) at throughput parity (`3,717.8` vs `3,723.5 tok/s`, `-0.15%`, `p_holm = 0.757`).
  - `cmsx3+swa` vs `cms`: **`+54.22 pp`** (`Holm CI [+42.04, +66.40]`, `p_holm = 0.00017`, `75.31%` P2 live recall `+41.25 pp`, `p_holm = 0.01674`).
  - `gdnx3+swa` vs `gdn`: **`+55.16 pp`** (`Holm CI [+20.57, +89.74]`, `p_holm = 0.00935`, `4/5` seeds `93.8%–100.0%`, seed `7345` `54.7%`).
  - Unrestricted `257`-way argmax matches 4-choice accuracy to two decimals on all six arms.

## Honest Tradeoffs & Limitations
1. **Recall vs Prose BPB Pareto Split:** Pure `gdn` leads Phase-1 prose BPB (`1.337 ± 0.309`), significantly beating `gdnx3+swa` (`1.778`, `+0.441 BPB`, `Holm CI [+0.013, +0.869]`, `p_holm = 0.04503`, `5/5` seeds); `cmsx3+swa` (`2.793`) also trails `cms` (`2.326`, `+0.467`, `5/5` seeds, `p_holm = 0.18451`). `tmt0x3+swa` (`1.681`) wins post-shift P2 prose BPB (`3.906`) without hurting throughput.
2. **Window Span Dependency:** Dev ablation at `W = 20` (`44.8%–45.3%` recall vs `97.4%–98.7%` at `W = 48`) confirms hybrid SWA relies on bindings staying inside `W`.
3. **Zero-Replay Parametric CL Forgetting Wall:** Under `60` zero-replay Phase-2 updates, all stacks forget Domain A to `23.8%–30.0%` (all pairwise `p_holm = 1.000`; addressed in Wave 26 [PR Draft #103](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/103-w26-hybrid-swa-cl-consolidation.md)).

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`271cb14c45320ab88227beefa7d211c365bba27d`)
- **Cross-Family Re-Audit (`R-REAUDIT-GROK-I48-HYBRID-RECALL-HEADROOM`):** **`APPROVED` (`0/0/0/0`)**, **`135 passed in 10.50s`** on Host R WSL1 CPU (prior audit `18.60s`, remediation `13.61s`), `6/6` frozen LF SHA-256 digests exact match, `0` `.local` emails, empty `git ls-files runs`, clean tree, zero PII or local paths.
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests:**
  - `src/tmt/model/blocks.py`: `9b2fdf53c176d4b44c3511f7bcc3b1fa756eaf77933fafd8aa896f0ff443da8d`
  - `src/tmt/model/hybrid.py`: `937699a17256d6b1e6c484dc808e74c53c544bfa52c52182ae0b9b2086824097`
  - `src/tmt/model/model.py`: `d172ca9cc6dbe7e783845e7f5cb92298240797e52a44b51f4afa5a93a88eceb9`
  - `src/tmt/runtime/checkpoint.py`: `5957cd244d4097255490db2b8df90b904a3dd693aaf5f3830aec922197f37bf1`
  - `src/tmt/runtime/i48_benchmark.py`: `218afc82d65983d3856b9b5dc50d7b6355d924941f05493bb468df1f9c594992`
  - `test/model/test_hybrid_swa.py`: `db37259551003df152704cf963904e5e739f64b5b9f2dd8afbbe928b27abd914`
  - Gitignored artifacts: `runs/held_out_w25_i48_271cb14.json` (`5e5e15f768e735812f637975147461a718d67666293d15fc8dc5996f85b8cb9f`), `runs/dev_cal_v1.json` (`52ad03b35ef746e5958066befdf7811751eff0b2d2ab0b26649bbe18646c2ac5`), `runs/dev_ablation.json` (`1f468cbe5b4be35b93912a2b9aea6305a97cf97984dbf990e53f9eba057deee0`).
