> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w26-hybrid-swa-cl-consolidation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `c93d5892a89f653e8aa177be79328fd0da6d0af6` *(report over freeze `c90b4d3e043ff4017f37f3f10e99e11c00973f48`, stacked on `origin/feat/i48-hybrid-recall-headroom`; `git diff --binary c90b4d3e043ff4017f37f3f10e99e11c00973f48..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/w26-hybrid-swa-cl-consolidation.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0` blockers)** (`R-AUDIT-CLAUDE-W26-HYBRID-SWA-CL`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` Low**; **`142 passed in 15.44s`** Host R WSL1 CPU; author run **`142 passed in 13.97s`**; verified `docs/w26-hybrid-swa-cl-consolidation.md:85` already uses correct `swa::salience_micro - tmt0::salience_micro` label; `3/3` LF SHA-256 digests, `0.909%` param parity, `<= 25,000 B` serialized budget enforcement & `df=4` Holm `m=8` math verified)

# PR Title: Wave 26 Hybrid `tmt0x3+swa` Continual Learning Consolidation (`<= 25 KB` Replay, Salience Micro-Replay, Selective LwF & `T0`-KL Anchor, `docs/w26-hybrid-swa-cl-consolidation.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `7701, 7712, 7723, 7734, 7745`, Strict `<= 25,000 B` Serialized Ledger)
Wave 25 `I#48` ([PR Draft #101](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/101-i48-hybrid-recall-headroom.md)) left parametric Phase-1 Domain-A facts forgetting back to `23.8%–30.0%` under zero-replay Phase-2 shift. Wave 26 evaluates `tmt0` (`42,257` params) vs `tmt0x3+swa` (`42,641` params, `0.909%` spread) across `6` continual-learning arms capped strictly at `<= 25,000 B`, calibrated on dev `(11, 22, 33)` (`p2_lr_scale = 0.8, anchor_kl_weight = 0.50` interior optimum) and evaluated once behind an `O_EXCL` lock (`runs/held_out_w26_cl_c90b4d3.lock`) on fresh seeds `(7701, 7712, 7723, 7734, 7745)` (`m = 8` Holm-Bonferroni per metric family, `df = 4`):

| Arm | Domain-A Ret (`P2->A`) | Domain-B Acq (`P2->B`) | P2 Live Recall (1-Hop / 2-Hop) | P1 BPB | P2 BPB | Bytes (`Rep + Anc = Tot`) | Train tok/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0::online_zero_replay` | 20.00 ± 8.15% | 100.00 ± 0.00% | 41.72 ± 5.86% (40.9 / 42.5%) | 1.685 | 3.491 ± 0.197 | `0 + 0 = 0 B` | 7,146.7 | 87.0 MB |
| `tmt0::format_control` | 100.00 ± 0.00% | 20.00 ± 8.15% | 51.09 ± 4.01% (53.1 / 49.1%) | 1.685 | 1.728 ± 0.243 | `0 + 0 = 0 B` | 7,446.2 | 88.0 MB |
| `tmt0::ce_replay_25kb` | 82.50 ± 5.23% | 97.50 ± 5.59% | 50.62 ± 4.80% (50.9 / 50.3%) | 1.685 | 2.140 ± 0.145 | `24,994 + 0 = 24,994 B` | 6,093.7 | 94.1 MB |
| `tmt0::salience_micro_replay_25kb` | 65.00 ± 18.01% | 98.75 ± 2.80% | 48.28 ± 4.60% (49.4 / 47.2%) | 1.685 | 2.236 ± 0.101 | `24,996 + 0 = 24,996 B` | 5,992.7 | 94.5 MB |
| `tmt0::selective_rolling_lwf` | 21.25 ± 7.13% | 100.00 ± 0.00% | 42.34 ± 6.66% (41.6 / 43.1%) | 1.685 | 2.438 ± 0.114 | `0 + 21,281 = 21,281 B` | 6,445.9 | 94.5 MB |
| `tmt0::salience_kl_anchor_25kb` | 48.75 ± 16.77% | 98.75 ± 2.80% | 47.97 ± 1.80% (49.1 / 46.9%) | 1.685 | 1.939 ± 0.100 | `14,341 + 10,658 = 24,999 B` | 5,218.2 | 96.2 MB |
| `tmt0x3+swa::online_zero_replay` | 25.00 ± 8.84% | 100.00 ± 0.00% | 92.03 ± 3.19% (95.0 / 89.1%) | 1.597 | 3.643 ± 0.221 | `0 + 0 = 0 B` | 6,193.8 | 96.2 MB |
| `tmt0x3+swa::format_control` | 100.00 ± 0.00% | 20.00 ± 5.23% | 99.69 ± 0.43% (99.4 / 100.0%) | 1.597 | 1.470 ± 0.145 | `0 + 0 = 0 B` | 6,364.7 | 96.2 MB |
| `tmt0x3+swa::ce_replay_25kb` | **98.75 ± 2.80%** | **100.00 ± 0.00%** | 98.91 ± 0.70% (99.7 / 98.1%) | 1.597 | 1.991 ± 0.166 | `24,994 + 0 = 24,994 B` | 5,284.4 | 96.2 MB |
| `tmt0x3+swa::salience_micro_replay_25kb` | 86.25 ± 5.23% | **100.00 ± 0.00%** | **99.53 ± 0.70%** (99.7 / 99.4%) | 1.597 | 1.985 ± 0.205 | `24,999 + 0 = 24,999 B` | 5,245.4 | 96.2 MB |
| `tmt0x3+swa::selective_rolling_lwf` | 27.50 ± 7.13% | **100.00 ± 0.00%** | 93.75 ± 1.56% (97.2 / 90.3%) | 1.597 | 2.395 ± 0.229 | `0 + 21,529 = 21,529 B` | 5,632.4 | 96.2 MB |
| `tmt0x3+swa::salience_kl_anchor_25kb` | 77.50 ± 9.48% | **100.00 ± 0.00%** | 99.38 ± 0.65% (99.7 / 99.1%) | 1.597 | **1.762 ± 0.155** | `14,329 + 10,658 = 24,987 B` | 4,651.4 | 96.7 MB |

- **Pareto Continual-Learning Solutions Under `25 KB` (`tmt0x3+swa`):**
  - `ce_replay_25kb` maximizes Domain-A retention (**`98.75 ± 2.80%`**, **`+73.75 pp` vs zero-replay**, `Holm CI [+54.58, +92.92]`, `p_holm = 0.00028`, `5/0/0`) while holding `100.00%` Domain-B acquisition and `98.91%` P2 live recall.
  - `salience_micro_replay_25kb` maximizes P2 live recall (**`99.53 ± 0.70%`**, **`+51.25 pp` vs `tmt0::salience_micro`**, `Holm CI [+41.03, +61.47]`, `p_holm = 0.00010`) and holds `86.25%` Domain-A retention (`+61.25 pp` vs zero-replay, `p_holm = 0.00237`, `-12.50 pp` vs `ce_replay_25kb`, `p_holm = 0.01599`).
  - `salience_kl_anchor_25kb` (`14,329` replay + `10,658` top-`8` `T0` anchor = `24,987 B`) achieves the lowest post-shift P2 prose BPB (**`1.762 ± 0.155`**, **`-1.881 BPB`** vs zero-replay `p_holm = 0.00027`, **`-0.229 BPB`** vs `ce_replay_25kb` `p_holm = 0.00480`) with `77.50%` Domain-A retention (`+52.50 pp` vs zero-replay `p_holm = 0.00296`, `+51.41 pp` P2 live recall vs `tmt0`, `p_holm < 0.00001`).
  - Buffer-free `selective_rolling_lwf` (`0 B` replay, `21,529 B` `int4` teacher) reduces prose drift (`-1.247 BPB`, `p_holm = 0.00027`) but stays near chance on Domain A (`27.50%`, `+2.50 pp`, `p_holm = 0.17781`).

## Honest Limitations & Non-Blocking Low Findings (`0/0/0/2`)
- **Scale & Eviction Regimes:** `~42K` params on compact synthetic English prose and `16` Domain-A / `16` Domain-B facts (which fit comfortably inside `25 KB` uniform replay; tighter multi-domain eviction pressure is tested in Wave 26B).
- **Audit Low Findings (`L1–L2`, `0` blockers):**
  - `L1`: Doc formula lists `7 + len + 2*n_ans` B/record while code writes 8-byte header + `n + 1` seq bytes + `2*n_ans` (`8 + len(seq) + 2*n_ans`). Budget enforcement uses exact `len(rec)` so `<= 25,000 B` limits are strictly respected.
  - `L2`: `int4` teacher ledger counts nibbles + `8 B` per tensor (omitting tensor name/shape metadata reconstructible from config) and `dequantize_model_int4` uses Python float64 `scale`/`vmin` rather than serialized float32.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`c90b4d3e043ff4017f37f3f10e99e11c00973f48`)
- **Cross-Family Audit (`R-AUDIT-CLAUDE-W26-HYBRID-SWA-CL`):** **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers)**, **`142 passed in 15.44s`** on Host R WSL1 CPU (author run `142 passed in 13.97s`), `0` `.local` emails, empty `git ls-files runs`, clean working tree, zero PII or local paths.
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests:**
  - `src/tmt/runtime/hybrid_swa_cl.py`: `671c90ba63a6e3c445056e16c33ba15d1fb893c7acc9a9c7bffb3b7692443595`
  - `test/runtime/test_hybrid_swa_cl.py`: `34334bef1a4abd80e227f6d39c71caedf7d3befa44be35c8973d2583682ee1e3`
  - `scripts/run_hybrid_swa_cl.py`: `d4c4d67ad7f54dc29b0288d4df74f458869593f329543f1d2fc63f2295e67214`
  - Gitignored `runs/held_out_w26_cl_c90b4d3.json`: `8f57594b907ee1d7037684bb4e3fdfc25f1a9e37b9893f72cd5ba9a4fe4a3edb`
