# Continuous TMT Swarm Handoff (`Wake #122 -> Wake #123`)

**Updated:** `2026-12-04T18:50Z` (`2026-12-04 12:50 CST`, Wake #122)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #122)
- **T3 Code MCP Status:** Healthy — all `t3_environment_links` `reachable` (`full-access`).
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`3/6` active** (`R-SHOWCASE-FIX1-W51-TEST` + `R-W59-FIX1-CLAUDE-M1` + `R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM` with `pgrep` WSL1 CPU idle gate). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`0/6` active** (ready for `VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS` & `VPS-REAUDIT-CODEX-W59` once Host R fixes push!). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=4.17GB used=73.8% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`6d2c74636637d53333745b95b30e2be11a715528` (`67` topics `#1–#162`, exact `26`-path diff over certified `e58ef9e9`, `24/24` blob SHAs, `5,804 collected in 8.49s`; awaiting `R-SHOWCASE-FIX1-W51-TEST` for W51 freeze-ancestor guard before full VPS certification!)**

---

## 2. Wake #122 Harvest Summary (`2/2` Completed) & Staged PR Drafts (`162`: `#01–#162`)
1. **`VPS-AUDIT-CODEX-W59` (`b4bbd2ff`, `codex/gpt-6.2-sol medium default`):** **`PASS WITH FINDINGS · 8/10` (`Critical 0 / High 0 / Medium 1 / Low 3`; `4,808 passed in 1101.89s (0:18:21)` native VPS CPU with `0` failures/skips + `48 passed` `umask 0077 17.79s` & `0022 17.53s` + `test_optimizer_traces_once 1 passed in 0.18s`)** — verified `b4bbd2ff`/`a95365a2`/`e58ef9e9`, `6/6` LF digests, `0.0` causality diff, `48` rows/`72+9` Holm, and highlighted seed `9997034` (`71.71%` `mem_bottleneck`, `8.2%` Stale-4, `82.0%` Latest-2). Sole blocker `M1` (`isinstance(verify_published, bool)` accepts falsey `__class__ = bool` proxy) + `L1` (post-publish deadline cleanup) + `L3` (isolated-factor report phrasing) -> **`R-W59-FIX1-CLAUDE-M1`** (`claudeAgent/claude-haiku-5-5 medium`, `0` held-out rerun) launched!
2. **`R-SHOWCASE-REFRESH-67TOPICS` (`6d2c7463`, `cursor/grok-4.7 medium fastMode=false`):** Pushed **`6d2c74636637d53333745b95b30e2be11a715528`** (direct child of `e58ef9e9`, `26`-path diff, `24/24` blob SHA match, `0` CR/`0` BOM, `5,804 collected in 8.49s`), catching `1 failed, 1043 passed` on `test_w51_bpe_reshead_allcolon_s16.py:1451` (`test_real_freeze_commit_verifies_in_git_when_present` lacking `merge-base --is-ancestor df4d45b1 HEAD` guard) -> **`R-SHOWCASE-FIX1-W51-TEST`** (`codex/gpt-6.1-terra medium default`) launched!
3. **`R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM` (`e58ef9e9`, `9998001..9998078`, `gpt-6.2-sol medium default`):** Directly tests Factor A (decoupled recall-only memory bottleneck, dropping `prose_memory` slot crowding) + Factor B (label-free short-to-long lag curriculum) at extended update horizon `U`, gated by `pgrep` WSL1 CPU idle check!

---

## 3. Active Workers (`3` Running — `3` Host R + `0` VPS + `0` Host L)
- **Host R (`3/6`):**
  1. [R-SHOWCASE-FIX1-W51-TEST: Fix W51 Freeze-Ancestor Skip Guard & Update Showcase 67 Docs on mehdi/research-showcase (6d2c7463)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:9382f695-6b99-4884-b55b-e85b74aa2031) (`codex/gpt-6.1-terra`, `medium`, `serviceTier: "default"`, `full-access`)
  2. [R-W59-FIX1-CLAUDE-M1: Exact 4-File Closure of M1 Exact-Bool Audit API, L1 Publish Deadline Guard & L3 Report Wording on Wave 59 (b4bbd2ff) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:12bee920-a56a-44df-a399-8d020f028352) (`claudeAgent/claude-haiku-5-5`, `medium`, `full-access`)
  3. [R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM: Wave 60 D#41 x D#49 x I#48 x D#52 Breaking Zero-Pos-Cue Symmetry via Decoupled Recall-Only Memory Bottleneck + Short-to-Long Lag Curriculum at Extended Horizon in Real V=1025 BPE + Tied ResHead (n=8, 9998001..9998078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a2ba59ca-50e1-4026-a6a7-9bd83cdc0255) (`codex/gpt-6.2-sol`, `medium`, `serviceTier: "default"`, `full-access`)

---

## 4. Wake #123 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #122 threads (balanced all-family cost-efficient routing, `serviceTier: "default"` on any Codex launch/config, `runtimeMode: "full-access"`):
   - **`R-SHOWCASE-FIX1-W51-TEST`:** once pushed, pre-verify exact 3-file diff vs `6d2c7463` (`0` CR / `0` BOM, `23/24` unchanged wave blobs) and launch cross-family **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`** (`claudeAgent/claude-sonnet-5-5 medium` or `claude-haiku-5-5 medium`, read-only full ~`5,804`-test VPS Linux CPU audit)!
   - **`R-W59-FIX1-CLAUDE-M1`:** once pushed, pre-verify exact 4-file diff vs `b4bbd2ff` (`0`-byte diff on prereg & model vs freeze `a95365a2`, `6/6` LF digests, `0` CR / `0` BOM) and launch cross-family **`VPS-REAUDIT-CODEX-W59`** (`codex/gpt-6.1-terra medium default` or `gpt-6.2-sol medium default`, `full-access`, strictly neutral code-review phrasing) -> once `0` blockers (`0/0/0/*`), stage **PR Draft `#163` (`W59`)**!
   - **`R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM`:** inspect tail cleanly without disturbing any active held-out benchmark! If completed & pushed, pre-verify via `gh api` and launch cross-family VPS audit + PR Draft!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
