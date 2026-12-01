> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-16night-fresh10` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/selective-lwf-16night-power`)*
> - **Commit SHA:** `a621afc22d3c4dd4a5e9713d97f15a4826d0a030` *(strict docs-only post-freeze diff in `docs/selective-lwf-16night-fresh10.md` [+105 lines] over freeze `a590dd707db290787e3243508e6b5c29d7b439c9`; parent of freeze is Wave 16 report `fa63545`; all `5/5` artifact SHA-256 digests and all `20` paired Holm-Bonferroni contrasts reproduced independently; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `a590dd7^..HEAD` with zero co-author trailers)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-AUDIT-CLAUDE-16NIGHT-FRESH10`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` Low** non-blocking wording/label suggestions; **`205 passed, 0 failed, 0 skipped in 791.33s (0:13:11)`** loaded VPS CPU; author run `1003.97s`)

# PR Title: Confirm 16-night selective rolling LwF separation across all four preregistered endpoints on 10 zero-reuse fresh seeds (`docs/selective-lwf-16night-fresh10.md`)

## Summary & Held-Out (`155..254`, `10` Zero-Reuse Fresh Seeds) VPS CPU Results
- **Confirmatory 4/4 Endpoint Separation Over `Online`:** Under deterministic `mx.stream(mx.cpu)` execution across `10` globally unused fresh seeds `(155, 166, 177, 188, 199, 210, 221, 232, 243, 254)` (zero overlap enforced against prior seeds `11..144`, `wall_seconds = 505.517s`), `replay12-strong` outperformed `Online` on **all four** preregistered night-16 endpoints after Holm-Bonferroni adjustment (`m = 4` within contrast, `t_crit(9) = 2.262157`):
  - **Revision overall:** **`+5.98 pp`** (`95% CI [+0.97, +11.00]`, Holm **`p = 0.0478`**)
  - **Combined overall:** **`+4.65 pp`** (`95% CI [+1.50, +7.80]`, Holm **`p = 0.0349`**)
  - **Disjoint:** **`+3.48 pp`** (`95% CI [+0.58, +6.38]`, Holm **`p = 0.0478`**)
  - **Twice-revised latest:** **`+21.88 pp`** (`95% CI [+5.93, +37.82]`, Holm **`p = 0.0380`**)
- **Twice-Revised Probe Counts (`80` identities × `2` formats = `160` probes):** `replay12-strong` scored **`159/160`** (beating `Online` on `7` seeds and tying on `3`) and `replay16-plastic` scored **`160/160`**, vs `Online` **`124/160`** and `Full Sleep Uniform KL` **`37/160`**.
- **Schedule Comparison (`replay12-strong` vs `replay16-plastic`):** Combined overall shifted `+2.50 pp [+0.65, +4.35]` (raw `p = 0.0135`, Holm `p = 0.0541`; Revision Holm `p = 0.168`, Disjoint `p = 0.436`, Twice-revised latest `p = 0.436`), accurately reported as unresolved (`->` 32-night triple-revision sprint `VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF`).
- **Matched Update & Memory Budget:** Across all `1,280` arm-night records (`4` conditions × `20` records × `16` nights), `slow_updates == 64`; Selective retained memory was **`1,028 B`** at N1 and **`1,172 B`** at N2–N16 (vs `0 B` `Online` and **`67,328 B`** `Full Sleep Uniform KL`).

## Cross-Family Audit Notes (`2` Low, Non-Blocking)
1. **Low (`L1` — Statistical Margin):** Although all `4` preregistered Holm criteria passed, two Holm p-values sit at `0.0478`, Disjoint CI lower bound is `+0.58 pp`, and twice-revised latest rests on `16` near-ceiling discrete probes per seed (worth noting explicitly that separation is statistically significant rather than overwhelming if further refined).
2. **Low (`L2` — Artifact Label):** The raw JSON condition label for `Full Sleep Uniform KL` is `"Sleep Uniform KL (100%)"`; optional wording note in docs if touched before upstream PR.
3. **Informational:** Independent audit script (`audit_recompute.py`) reproduced all `5/5` disk SHA-256 digests, all per-condition unclipped & `[0, 100]`-clipped bounds, and all `20` paired contrasts (`5` contrasts × `4` endpoints). Disclosed zero external review scores from Grok or Hydrogen.

## Diff Scope & Verification
- **Post-Freeze Diff (`a590dd7..a621afc`):** Touches ONLY `docs/selective-lwf-16night-fresh10.md` (`105` added lines; `src/` and `test/` untouched after freeze, enforced by `verify_freeze` pre- and post-run and covered by unit tests).
- **Full Pytest Suite (VPS CPU):** `205 passed, 0 failed, 0 skipped in 791.33s (0:13:11)` (`VPS-AUDIT-CLAUDE-16NIGHT-FRESH10` under concurrent VPS load; author run `205 passed, 0 failed, 0 skipped in 1003.97s`).
- **Hygiene:** Zero tracked `runs/` files (`runs/` ignored at `.gitignore:25`), zero PII/local paths, only remote `origin`, and noreply author/committer verified.
