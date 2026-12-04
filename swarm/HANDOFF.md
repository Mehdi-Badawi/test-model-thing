# Continuous TMT Swarm Handoff (`Wake #120 -> Wake #121`)

**Updated:** `2026-12-04T17:14Z` (`2026-12-04 11:14 CST`, Wake #120)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #120)
- **T3 Code MCP Status:** Restored — all `t3_environment_links` `reachable` (`full-access`).
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`1/6` active** (`R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` running pre-freeze full-repo pytest suite cleanly ahead of freeze & held-out; `0` competing Host R jobs launched). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`1/6` active** (`VPS-REAUDIT-CLAUDE-W57`, `claudeAgent/claude-haiku-5-5 medium`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=4.45GB used=72.0% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`63` topics `#1–#158`, CERTIFIED `APPROVED · 10/10`, `4,760 passed in 1032.56s (0:17:12)` VPS CPU)!**

---

## 2. Wake #120 Harvest Summary (`2/2` Completed) & Staged PR Drafts (`161`: `#01–#161`)
1. **`VPS-AUDIT-CLAUDE-W58` (`2aa72f80`, `claude-sonnet-5-5 medium`):** **`PASS WITH FINDINGS · 8/10` (`Critical 0 / High 0 / Medium 0 / Low 2`, `0` blockers; `4,799 passed in 1321.16s (0:22:01)` VPS CPU with `0` failures/skips, confirming Host R's `test_optimizer_traces_once` is WSL1-only, + `39 passed` `umask 0077 13.51s` & `0022 13.42s`)** — verified `2aa72f80`/`3957b88d`/`e58ef9e9` provenance, exact `6`-file Showcase diff, `1`-file report-only freeze diff, `6/6` LF digests, shifted-delta strict causality, Option 1 default report pinning, zero-TOCTOU, `<=2,400 s` cap, key-blind/prose/Holm math & honest tier-restart disclosure -> **[PR Draft #161](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/161-w58-d41-d49-i48-d52-causal-shifted-delta-fwm.md) staged!**
2. **`R-W57-FIX-TERRA-M1-DOCS` (`673b4c94`, `gpt-6.1-terra medium default`, `0` WSL1 CPU):** Confirmed clean 1-file docs closure (`+6/-2`, `0`-byte freeze diff `b89581c6`, `docs` LF `23da231e4ba26c41a9becb86e93def9797db7e0ab3e67bd91877a6c49ca36c20`, `0` CR / `0` BOM) -> cost-efficient Tier-1 **`VPS-REAUDIT-CLAUDE-W57`** (`claudeAgent/claude-haiku-5-5 medium`, `full-access`) launched!
3. **`R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` (`9997001..9997078`):** Running pre-freeze full-repo pytest suite (~`19 min` stage) on Host R; `0` Host R launches so CPU stays uncontended.

---

## 3. Active Workers (`2` Running — `1` VPS + `1` Host R + `0` Host L)
- **VPS (`1/6`):**
  1. [VPS-REAUDIT-CLAUDE-W57-D41-I48-D52-BPE-SURPRISAL-CONTENT-WRITE-SYMMETRY: Cross-Family Read-Only Re-Audit of Wave 57 1-File Docs Closure (673b4c94)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:6ed24dd3-83e7-4cfc-b264-dbf31f34e2b0) (`claudeAgent/claude-haiku-5-5`, `medium`, `full-access`)
- **Host R (`1/6`):**
  2. [R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK: Wave 59 D#41 x D#49 x I#48 x D#52 Testing Label-Free Gradient-Density & Memory-Only Bottleneck Auxiliary Loss Against the Zero-Pos-Cue Symmetry Barrier in Real V=1025 BPE + Tied ResHead (n=8, 9997001..9997078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:93897310-7fb8-41c9-8821-4f153e74ebec) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`, `9997001..9997078`)

---

## 4. Wake #121 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #120 threads (balanced all-family cost-efficient routing, `serviceTier: "default"` on any Codex launch/config, `runtimeMode: "full-access"`):
   - **`VPS-REAUDIT-CLAUDE-W57` (`673b4c94`):** if `0` blockers (`0/0/0/*`), stage **PR Draft `#162` (`W57`)**!
   - **`R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` (`e58ef9e9`, `9997001..9997078`):** read status cleanly without disturbing any active held-out benchmark; once pushed, pre-verify via `gh api` (`0`-byte freeze diff, `6/6` LF digests, `0` CR, `0` `.local`) and launch cross-family **`VPS-AUDIT-CODEX-W59`** (`codex/gpt-6.2-sol medium default`, `full-access`).
   - Once BOTH `W57 #162` is staged AND Host R WSL1 CPU clears (`R-W59` finished), launch **`R-SHOWCASE-REFRESH-67TOPICS`** integrating **`#159 W51 (090de64b)`**, **`#160 W55 (f2a70356)`**, **`#161 W58 (2aa72f80)`**, and **`#162 W57 (673b4c94)`** onto `origin/mehdi/research-showcase` (`e58ef9e9`), AND optionally launch Wave 60!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
