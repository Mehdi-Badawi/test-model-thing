# Continuous TMT Swarm Handoff (`Wake #118 -> Wake #119`)

**Updated:** `2026-12-04T15:52Z` (`2026-12-04 09:52 CST`, Wake #118)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #118)
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`2/6` active** (`R-W57-FIX-TERRA-M1-DOCS` docs-only `0` WSL1 CPU, & `R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` uncontended on WSL1). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`1/6` active** (`VPS-AUDIT-CLAUDE-W58`, `claude-sonnet-5-5 medium`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=1.62GB used=89.8% active_workers=0/3` (`GATE: DEFER`). Keep Host L WSL2 untouched.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default/accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`63` topics `#1–#158`, CERTIFIED `APPROVED · 10/10`, `4,760 passed in 1032.56s (0:17:12)` VPS CPU)!** Base for Wave 58 (`9996001..9996078`) and Wave 59 (`9997001..9997078`).

---

## 2. Wake #118 Harvest Summary (`4/4` Completed) & Staged PR Drafts (`160`: `#01–#160`)
1. **`VPS-REAUDIT3-CODEX-W51` (`090de64b`, `gpt-6.2-sol medium default`):** **`PASS WITH FINDINGS · 9.5/10` (`Critical 0 / High 0 / Medium 0 / Low 1`, `0` blockers; `2,721 passed, 1 skipped in 844.00s (0:14:04)` VPS CPU + `374 passed, 1 skipped` `umask 0077 38.73s` & `0022 34.02s`; Host R WSL1 `375 passed`)** — verified `M1`/`L1` closed, `6/6` LF digests, all 9 contrast means/p-values reproduced -> **[PR Draft #159](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/159-w51-d41-i48-d52-bpe-reshead-allcolon-s16.md) staged!**
2. **`VPS-REAUDIT-CODEX-W55` (`f2a70356`, `gpt-6.2-sol medium default`):** **`PASS WITH FINDINGS · 9/10` (`Critical 0 / High 0 / Medium 0 / Low 3`, `0` blockers; `3,612 passed in 1015.84s (0:16:55)` VPS CPU with `0` failures/skips + `360 passed` `umask 0077 38.57s` & `0022 38.77s`)** — verified `H1`/`M1`/`M2`/`L1`/`L3`/`L4` closed, `6/6` LF digests, `<=2,400s` wall cap -> **[PR Draft #160](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/160-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md) staged!**
3. **`R-W58-CODEX-D41-D49-I48-D52-CAUSAL-SHIFTED-DELTA-FWM` (`9996001..9996078`, `n=8 df=7`, `900` upd in `1,216.63 s <= 2,400 s`):** Pushed **`2aa72f806f871585956be27ea6eff7e02c20e72b`** (freeze `3957b88d` on certified Showcase `e58ef9e9`; `6`-file Showcase diff, `1`-file report-only freeze diff, `6/6` LF digests, `0.0` f32/f64 causality diff, `4.44e-16` Holm err, `39 passed` `0077`/`0022` root & `nobody`, Host R `4,797 passed, 1 skipped, 1 baseline fail`): **Honest Negative (`reshead_delta_fwm_shifted_curr` `25.37%` beyond-window recall, `8/8 <40%`, `3.428638 BPB`, `-0.4345 pp` vs `pure_gdn_untied` `Holm p=1.0` / `+0.4171 pp` vs `reshead_soft_kv_s16` `Holm p=1.0`, `90%` prose upper `-0.101165 / +0.041536`, `sup_inplace_s16_reshead` `100.00%`)** -> **`VPS-AUDIT-CLAUDE-W58` launched (`claude-sonnet-5-5 medium`)!**
4. **`R-W57-FIX-HYDROGEN-M1-DOCS` (`mcp:7d9724d3`):** Stalled at `pos 14` waiting on `git status`/`diff` before committing (`origin` unchanged at `78ea9f1c`) -> superseded cleanly by Tier-1 **`R-W57-FIX-TERRA-M1-DOCS`** (`codex/gpt-6.1-terra medium default`, `0` WSL1 CPU).

---

## 3. Active Workers (`3` Running — `1` VPS + `2` Host R + `0` Host L)
- **VPS (`1/6`):**
  1. [VPS-AUDIT-CLAUDE-W58-D41-D49-I48-D52-CAUSAL-SHIFTED-DELTA-FWM: Cross-Family Read-Only Code, Method & Test Audit of Wave 58 (2aa72f80)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c994b089-aac4-4ded-91cd-60cdf3fdc880) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)
- **Host R (`2/6`):**
  2. [R-W57-FIX-TERRA-M1-DOCS: Tier-1 1-File Docs-Only Closure of M1 325-Update Budget Framing & L2-L3 Notes on Wave 57 (78ea9f1c) Without Held-Out Rerun or WSL1 CPU](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:da26e8f5-a360-4174-a353-10999b3ebd52) (`codex/gpt-6.1-terra`, `medium`, `default`, `full-access`, `0` WSL1 CPU)
  3. [R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK: Wave 59 D#41 x D#49 x I#48 x D#52 Testing Label-Free Gradient-Density & Memory-Only Bottleneck Auxiliary Loss Against the Zero-Pos-Cue Symmetry Barrier in Real V=1025 BPE + Tied ResHead (n=8, 9997001..9997078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:93897310-7fb8-41c9-8821-4f153e74ebec) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`, `9997001..9997078`)

---

## 4. Wake #119 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #118 threads (balanced all-family cost-efficient routing, `serviceTier: "default"` on any Codex launch/config, `runtimeMode: "full-access"`):
   - **`VPS-AUDIT-CLAUDE-W58` (`2aa72f80`):** if `0` blockers (`0/0/0/*`), stage **PR Draft `#161` (`W58`)**! If any findings, dispatch surgical fix (only when Host R WSL1 CPU is idle or if 1-file docs-only).
   - **`R-W57-FIX-TERRA-M1-DOCS`:** verify exact `1`-file docs diff vs `78ea9f1c`, `0`-byte freeze diff `b89581c6` on all `5` frozen files, LF-only (`0` CR), `0` `.local`/co-author -> launch cost-efficient **`VPS-REAUDIT-CLAUDE-W57`** (`claudeAgent/claude-haiku-5-5 medium` or `claude-sonnet-5-5 low/medium` depending on whether targeted + full VPS pytest rerun is needed, `full-access`).
   - **`R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` (`e58ef9e9`, `9997001..9997078`):** check progress or harvest completed run cleanly **without disturbing any active timed held-out run** -> pre-verify via `gh api` and launch cross-family **`VPS-AUDIT-CODEX-W59`** (`codex/gpt-6.2-sol medium default`, `full-access`) once pushed!
   - Once `W57` and `W58` (and `W51`/`W55`) are all certified `0`-blocker, prepare **`R-SHOWCASE-REFRESH-67TOPICS`** integrating `#159`–`#162` onto `origin/mehdi/research-showcase`!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
