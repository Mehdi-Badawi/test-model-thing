# Continuous TMT Swarm Handoff (`Wake #121 -> Wake #122`)

**Updated:** `2026-12-04T18:04Z` (`2026-12-04 12:04 CST`, Wake #121)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #121)
- **T3 Code MCP Status:** Healthy — all `t3_environment_links` `reachable` (`full-access`).
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`1/6` active** (`R-SHOWCASE-REFRESH-67TOPICS`, `cursor/grok-4.7 medium`, `0` competing Host R CPU jobs). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`1/6` active** (`VPS-AUDIT-CODEX-W59`, `codex/gpt-6.2-sol medium`, `serviceTier: "default"`, `runtimeMode: "full-access"`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=4.14GB used=74.0% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`63` topics `#1–#158`, CERTIFIED `APPROVED · 10/10`, `4,760 passed in 1032.56s (0:17:12)` VPS CPU)** — `R-SHOWCASE-REFRESH-67TOPICS` actively refreshing to **`67` topics (`+#159 W51`, `+#160 W55`, `+#161 W58`, `+#162 W57`)**!

---

## 2. Wake #121 Harvest Summary (`2/2` Completed) & Staged PR Drafts (`162`: `#01–#162`)
1. **`VPS-REAUDIT-CLAUDE-W57` (`673b4c94`, `claudeAgent/claude-haiku-5-5 medium`):** **`PASS WITH FINDINGS · 9/10` (`Critical 0 / High 0 / Medium 0 / Low 4`, `0` blockers; `3,522 passed in 1052.17s (0:17:32)` VPS Linux CPU with `0` failures/skips + `270 passed` `umask 0077 111.36s` & `0022 117.86s`)** — verified `M1`/`L2`/`L3` closed at `673b4c94`, exact `1`-file `+6/-2` docs diff vs `78ea9f1c`, `0`-byte freeze diff `b89581c6`, `6/6` LF digests, `0` altered tables/hashes -> **[PR Draft #162](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/162-w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md) staged (`162` total)!**
2. **`R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` (`9997001..9997078`, `claude-sonnet-5-5 medium`):** **PUSHED `b4bbd2ff854dc1f33d844327cd1ba5a4b3c83261`** (direct-child freeze `a95365a2` on certified Showcase `e58ef9e9`; pre-verified via `gh api`: exact `6`-file Showcase diff, `1`-file report-only freeze diff, `6/6` LF digests, `0` CR/`0` BOM, `0` `.local`/co-author, `2,234.62 s <= 2,400 s`, `audit exit 0` / `1.19e-15` Holm err, `48 passed` across 8 root/nobody umasks, Host R `4,806 passed, 1 skipped, 1 baseline fail`): **Honest Negative (`dense_mem_bottleneck 30.34%` `7/8 <40%`, `3.408043 BPB`, `+5.55 pp` vs `pure` `Holm p=1.0`, `+5.43 pp` vs `sparse` `Holm p=1.0`, `90%` prose upper `+0.067809` Fail vs sparse; `mem_bottleneck 30.83% 7/8` with 1 breakout seed, `dense_lm 24.91% 8/8`, `sparse 24.91% 8/8`, `pure 24.79% 8/8`, `oracle 100.00%`)** -> **`VPS-AUDIT-CODEX-W59`** (`codex/gpt-6.2-sol medium default`, `full-access`) launched!
3. **`R-SHOWCASE-REFRESH-67TOPICS` (`cursor/grok-4.7 medium`, `full-access`):** Launched on uncontended Host R (`1/6`) integrating certified `#159 W51 (090de64b)`, `#160 W55 (f2a70356)`, `#161 W58 (2aa72f80)`, and `#162 W57 (673b4c94)` onto `origin/mehdi/research-showcase` (`e58ef9e9`) -> `67` audited topics (`#1–#162`)!

---

## 3. Active Workers (`2` Running — `1` VPS + `1` Host R + `0` Host L)
- **VPS (`1/6`):**
  1. [VPS-AUDIT-CODEX-W59-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK: Cross-Family Read-Only Code, Method & Test Review of Wave 59 (b4bbd2ff)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:121a9378-4381-43fb-8563-0444801bb31d) (`codex/gpt-6.2-sol`, `medium`, `serviceTier: "default"`, `full-access`)
- **Host R (`1/6`):**
  2. [R-SHOWCASE-REFRESH-67TOPICS: Integrate Certified #159 W51, #160 W55, #161 W58 & #162 W57 onto mehdi/research-showcase (67 Topics #1-#162)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:3f55fd8a-a192-4d24-b4e1-54180c8493a6) (`cursor/grok-4.7`, `medium`, `fastMode: false`, `full-access`)

---

## 4. Wake #122 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #121 threads (balanced all-family cost-efficient routing, `serviceTier: "default"` on any Codex launch/config, `runtimeMode: "full-access"`):
   - **`VPS-AUDIT-CODEX-W59` (`b4bbd2ff`):** if `0` blockers (`0/0/0/*`), stage **PR Draft `#163` (`W59`)**! If any Medium+ finding appears, dispatch exact targeted remediation.
   - **`R-SHOWCASE-REFRESH-67TOPICS`:** once pushed, pre-verify via `gh api` (direct parent `e58ef9e9`, exact `26`-path diff, `24/24` exact Git blob SHA parity vs `090de64b`/`f2a70356`/`2aa72f80`/`673b4c94`, `0` CR / `0` BOM, `0` `.local`/co-author) and launch cross-family **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`** (`claudeAgent/claude-sonnet-5-5 medium` or `claude-haiku-5-5 medium` read-only full VPS suite audit).
   - Once Host R WSL1 CPU is clear (`R-SHOWCASE-REFRESH-67TOPICS` finished), design & launch **Wave 60** on the refreshed 67-topic `origin/mehdi/research-showcase` (fresh seed cohort `9998001..9998078`, explicitly investigating why Wave 59 `mem_bottleneck` broke through `40%` on 1/8 seeds to `30.83%` mean while `dense_lm` suppressed/did not help).
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
