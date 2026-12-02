> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w26-swa-cl-tight-budget-4domain` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `2051d3ca05b96e5f5fe99ec084ac36293eaa07ea` *(docs-only `M1` & `L1` remediation over `2aa3166eb4a81e2983596b2f146b129680cd4993` and freeze `54a276715f9be8bbddef807de0f85593702ba7f5`; `git diff --binary 54a276715f9be8bbddef807de0f85593702ba7f5..HEAD -- src/ test/ scripts/` is `0` bytes; `git diff --stat 2aa3166e..HEAD` touches ONLY `docs/w26-swa-cl-tight-budget-4domain.md` `+4/-4`; `0` `.local` emails across `origin/experiments..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `M1` & `L1` closed)** (`VPS-REAUDIT-CLAUDE-W26-SWA-CL-TIGHT-BUDGET`, `claudeAgent/claude-sonnet-5-5`, **`150 passed in 19.23s`** VPS Linux CPU; Grok docs fix `150 passed in 17.57s` Host R WSL1 CPU; prior VPS Claude audit `0/0/1/3` `150 passed in 18.65s`; Grok author `150 passed in 50.16s`; `3/3` freeze LF SHA-256 digests verified)

# PR Title: Wave 26B: Four-Domain Continual Learning Under Hard `4 KB` / `10 KB` / `25 KB` Eviction Caps on `tmt0x3+swa` (`docs/w26-swa-cl-tight-budget-4domain.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `26301..26345`, `O_EXCL` Lock `runs/held_out_w26b_cl_54a2767.lock`, `wall = 804.4s`)
Scaling Wave 26's two-domain `<= 25,000 B` replay experiment ([PR Draft #103](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/103-w26-hybrid-swa-cl-consolidation.md)) to **four sequential domains** (`D1 -> D2 -> D3 -> D4`, `16` facts each = `64` total facts) under strict serialized byte caps (`4,000 B`, `10,000 B`, `25,000 B`, exact record cost `8 + len(seq) + 2 * n_ans` enforced per seed with max `3,998 B`, `9,999 B`, `24,995 B`), we force real eviction pressure on the mixed continual-learning stream (`23.0 / 64`, `37.0 / 64`, and `59.8 / 64` unique facts retained at `4 / 10 / 25 KB` uniform). Hyperparameters were calibrated strictly on dev seeds `(11, 22, 33)`, frozen at `54a27671`, and evaluated once on fresh seeds `(26301, 26312, 26323, 26334, 26345)` (`paired Student-t`, `df = 4`, Holm–Bonferroni inside `versus_zero` [`m = 10`], `within_cap` [`m = 12`], and `architecture` [`m = 1`]):

| Arm | Prior `mean(D1..D3)` | `D1` | `D2` | `D3` | `D4` | P4 recall (1-hop / 2-hop) | P4 BPB | Bytes (`replay + anchor`) | Facts kept | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa::online_zero_replay` | `24.58 ± 4.75%` | `16.25 ± 9.48%` | `25.00 ± 7.65%` | `32.50 ± 14.92%` | `100%` | `67.66 ± 12.83%` (`74.1 / 61.3`) | `5.841 ± 0.480` | `0` | `0` | `2,626` |
| `swa::format_control` | `49.58 ± 4.01%` | `100%` | `23.75 ± 5.23%` | `25.00 ± 9.88%` | `25.00 ± 7.65%` | `100%` (`100 / 100`) | `1.579 ± 0.410` | `0` | `0` | `2,847` |
| `swa::uniform_ce_replay_4kb` | `74.58 ± 2.72%` | `41.25 ± 5.59%` | `83.75 ± 9.48%` | `98.75 ± 2.80%` | `100%` | `93.28 ± 6.41%` (`95.6 / 90.9`) | `3.471 ± 0.639` | `3,993 + 0` | `23.0` | `2,001` |
| `swa::salience_micro_replay_4kb` | `70.00 ± 4.32%` | `37.50 ± 8.84%` | `75.00 ± 7.65%` | `97.50 ± 3.42%` | `98.75 ± 2.80%` | `95.31 ± 1.99%` (`95.6 / 95.0`) | `3.358 ± 0.285` | `3,985 + 0` | `23.8` | `1,748` |
| `swa::salience_kl_anchor_4kb` | `62.92 ± 7.42%` | `30.00 ± 11.18%` | `66.25 ± 11.35%` | `92.50 ± 8.15%` | `100%` | `90.94 ± 6.22%` (`92.2 / 89.7`) | `3.319 ± 0.499` | `2,022 + 1,964` | `16.4` | `1,874` |
| `swa::uniform_ce_replay_10kb` | `81.25 ± 3.90%` | `56.25 ± 7.65%` | `91.25 ± 3.42%` | `96.25 ± 5.59%` | `100%` | `97.34 ± 1.71%` (`98.8 / 95.9`) | `2.996 ± 0.206` | `9,992 + 0` | `37.0` | `1,774` |
| `swa::salience_micro_replay_10kb` | `77.50 ± 3.09%` | `42.50 ± 9.27%` | `90.00 ± 7.13%` | `100%` | `100%` | `97.34 ± 2.11%` (`97.5 / 97.2`) | `2.889 ± 0.215` | `9,989 + 0` | `36.6` | `1,740` |
| `swa::salience_kl_anchor_10kb` | `74.17 ± 3.16%` | `40.00 ± 7.13%` | `86.25 ± 5.23%` | `96.25 ± 5.59%` | `100%` | `95.94 ± 1.02%` (`94.7 / 97.2`) | `2.687 ± 0.250` | `8,025 + 1,964` | `32.4` | `1,492` |
| `swa::uniform_ce_replay_25kb` | **`95.42 ± 3.09%`** | **`88.75 ± 6.85%`** | `97.50 ± 5.59%` | `100%` | `100%` | `97.19 ± 0.89%` (`98.8 / 95.6`) | `2.503 ± 0.313` | `24,992 + 0` | **`59.8`** | `1,789` |
| `swa::salience_micro_replay_25kb` | `83.33 ± 4.66%` | `58.75 ± 7.13%` | `91.25 ± 8.39%` | `100%` | `100%` | **`98.91 ± 0.70%`** (`99.1 / 98.8`) | `2.436 ± 0.316` | `24,989 + 0` | `48.8` | `1,961` |
| `swa::salience_kl_anchor_25kb` | `80.83 ± 5.59%` | `50.00 ± 11.69%` | `95.00 ± 5.23%` | `97.50 ± 5.59%` | `100%` | `98.91 ± 1.05%` (`99.1 / 98.8`) | **`2.344 ± 0.237`** | `19,178 + 5,814` | `44.8` | `1,843` |
| `tmt0::salience_kl_anchor_10kb` | `72.92 ± 4.42%` | `42.50 ± 8.15%` | `81.25 ± 7.65%` | `95.00 ± 5.23%` | `95.00 ± 11.18%` | `38.91 ± 5.13%` (`42.2 / 35.6`) | `3.217 ± 0.482` | `8,024 + 1,964` | `31.6` | `1,904` |

- **Key Findings (`df = 4`, Holm–Bonferroni):**
  - **Uniform replay wins under eviction pressure:** `swa::uniform_ce_replay_25kb` holds **`95.42 ± 3.09%`** mean prior retention (`D1 88.75%`, `59.8/64` unique facts) vs `online_zero_replay` `24.58 ± 4.75%` (**`+70.83 pp`**, Holm CI `[+59.34, +82.33]`, `p_holm = 0.000046`, `5/5`), while `4,000 B` already holds **`74.58 ± 2.72%`** (`+50.00 pp`, Holm CI `[+38.93, +61.07]`, `p_holm = 0.00015`, `5/5`).
  - **Honest negative — salience & KL spend tight caps worse than uniform on old facts:** At `25 KB`, `salience_micro_replay_25kb` trails uniform by **`-12.08 pp`** (`83.33%` vs `95.42%`, `p_holm = 0.0067`, `0/5`) and `salience_kl_anchor_25kb` trails by **`-14.58 pp`** (`80.83%`, `p_holm = 0.0067`, `0/5`) — explicitly decomposed into **`-12.08 pp`** from salience-weighted eviction plus the remaining **`-2.50 pp`** from reserving `5,814 B` for the `T0` KL anchor (`80.83%` vs `83.33%`).
  - **Anchor prose BPB & hybrid SWA live recall:** `salience_kl_anchor_25kb` achieves the lowest Phase-4 prose BPB (**`2.344 ± 0.237`**, `-3.496` vs zero `p_holm = 0.0010`, `0/5`; `-0.159` vs uniform NS `p_holm = 0.66`); `swa::salience_kl_anchor_10kb` beats `tmt0::salience_kl_anchor_10kb` by **`+57.03 pp`** live recall (`p_holm = 0.000029`, `5/5`), while prior retention is a null (`+1.25 pp`, `p_holm = 0.53`).
  - **Exact `D4` acquisition scoping (`M1` closed):** Held-out `D4` acquisition is `100%` for zero replay, all uniform/KL `swa` arms, and `swa::salience_micro_replay_10kb` / `25kb`, vs `98.75 ± 2.80%` on `swa::salience_micro_replay_4kb` and `95.00 ± 11.18%` on `tmt0::salience_kl_anchor_10kb`.

## Honest Limitations & Audit Closure
- VPS Claude `M1` and `L1` are closed cleanly in `docs/w26-swa-cl-tight-budget-4domain.md` (`2051d3ca`); `L2` (gitignored `runs/held_out_w26b_cl_54a2767.json` absent in fresh clones) and `L3` (causality covered via shared `test_hybrid_swa.py` / `test_hybrid_swa_cl.py`) are expected/non-blocking.
- `~42K` parameter scale, synthetic 4-answer facts, and compact prose (`~94 MB` peak RSS); `64` isolated fact strings (`1,472 B`) would not force eviction without the mixed continual stream.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`54a276715f9be8bbddef807de0f85593702ba7f5`)
- **Final Cross-Family Re-Audit (`VPS-REAUDIT-CLAUDE-W26-SWA-CL-TIGHT-BUDGET`):** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)**, **`150 passed in 19.23s`** VPS Linux CPU (`HEAD == 2051d3ca05b96e5f5fe99ec084ac36293eaa07ea`, `0B` diff `54a27671..HEAD` in `src/ test/ scripts/`, `0` `.local` emails across `origin/experiments..HEAD`, `0` tracked `runs/`).
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests (`git show 54a276715f9be8bbddef807de0f85593702ba7f5:<path> | sha256sum`):**
  - `src/tmt/runtime/w26b_tight_budget_cl.py`: `ca206fc5e12911f3304538f07f5cad54d089bdbdab8f53cba41d6ca50401ba8d`
  - `test/runtime/test_w26b_tight_budget_cl.py`: `766b108c5d4c8a14cf0d86fb24bc1654445e6fd78185d7803a8e2a1642a77079`
  - `scripts/run_w26b_tight_budget_cl.py`: `ff066399104d0e35066b141063eb24214fb260fe5b25c317930c607f3b13c65e`
  - Gitignored `runs/held_out_w26b_cl_54a2767.json` *(original host)*: `3f8af30b10ab36066d20c40c49b88a24b93c01c74ca20fd748061a0560878de8`
