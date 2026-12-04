# Continuous TMT Swarm Handoff (`Wake #124 -> Wake #125`)

**Updated:** `2026-12-04T20:22Z` (`2026-12-04 14:22 CST`, Wake #124)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #124)
- **T3 Code MCP Status:** Restored and verified across Host L, Host R, and VPS (`full-access`).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `3/6` active cross-family read-only audits (`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`, `VPS-REAUDIT-CODEX-W59`, `VPS-AUDIT-CLAUDE-W60`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents).
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `1/6` active (`R-W61-CLAUDE-D41-D49-I48-D52-COSINE-SPARSE-BALANCE`, 100% uncontended WSL1 CPU). Supports `codex`, `claudeAgent`, `antigravity`, `opencode`, `cursor`. Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git). Note: `/tmp/w59-nb-repo-1` and `/tmp/w59-nb-venv-1` remain from prior `nobody` runs on Host R WSL1 `/tmp`.
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=3.59GB used=77.4% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** Left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium` `fastMode=false`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Used Seed Cohorts (NEVER REUSE):** W48 `9911001..`, W49 `9921001..`, W50 `9931001..`, W52 `9941001..`, W53 `9951001..`, W51 `9961001..`, W54 `9992001..`, W55 `9993001..`, W56 `9994001..`, W57 `9995001..`, W58 `9996001..`, W59 `9997001..`, W60 `9998001..`, W61 `9999001..` (also avoid `9971001`/`9981001`). Staged PR drafts: **`162` (`#01–#162`)**.

---

## 2. Wake #124 Harvested Results (All Verified Ahead of Cross-Family VPS Audits)
1. **Wave 60 (`R-W60-CODEX`, `mcp:a2ba59ca-50e1-4026-a6a7-9bd83cdc0255`, `codex/gpt-6.2-sol medium default`):** **PUSHED `787f209a7361f0780419ad336ddae84db233d0d6`** on `origin/feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum` (freeze `27abc85f34fc1793aeb73ef0ee88b50b1c5364b9` atop `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff, `1`-file report-only freeze diff, `0` CR/`0` BOM/`0` `.local`/co-author).
   - **Landmark Seed `9998056` Breakthrough (`100.00%` unsupervised recall!) + Prose Bounds Pass:** `reshead_soft_kv_s16_mem_decoupled_curr` (`1,200` upd, `lam_m=1.0`, caps `(64, 88, 156)` in `1,791.04s` vs `1,850.62s` proj) hit **`100.00%` (`918/918` 25–156 recall, `0.00%` Stale-4, `100.00%` Latest-2, `3.35989 BPB`)** on seed `9998056`, and passed both prose 90% upper bounds (**`-0.15317 BPB` vs Pure**, **`+0.04778 BPB` vs Baseline**). Overall arm failed the joint gate due to `6/8` saddle collapses (`37.93%` primary mean vs `25.41%` Pure, `31.76%` Baseline [seed `9998023` `77.49%`], `24.80%` Full, `28.00%` Decoupled, `100.00%` Oracle).
   - **Audit & Evidence Hashes:** `--mode audit` `exit 0` (`payload_sha256 = d8d5cb1f3294f778637c14a21c020847490e98bafad9017e2b151fd1d7723a84`, max Holm err `1.22e-15`), `journal_sha256 = e771e89256492299102342408f50013a4834e3963ee1106767ca7c55d95a813b`, `controls_sha256 = 0d94762c6e40d2bc7fe7c9642d56d75fe29448044893e9f0d69626dc60583349`, `calibration_sha256 = edb34ae202d05529a8dfa996110e745cbcbe7904d36f610b9191b24f29a29925`; `53 passed` all 4 root/nobody `0077`/`0022` runs (`12.89s`/`13.05s`/`13.07s`/`13.42s`); `6/6` LF SHA-256 digests (`787f209a`):
     - `docs/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum-prereg.md`: `40d02b732181154beccf1b3e67850a626f21c3543e26c50e4e05ddbde1fa0cc5`
     - `docs/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md`: `a9a1a94173e5eea7a149f48d2a6f02e2cf78291e1652ef52ec8ea3dd0b144d13`
     - `scripts/run_w60_decoupled_mem_bottleneck_curriculum.py`: `cabdf5f16577d70961dfac0b3c2eeb3045ddd701cd7da97b396a7d4f042b2cc5`
     - `src/tmt/model/w60_decoupled_mem_bottleneck_curriculum.py`: `7069aa9e1721354c321a8230d199174fd451ee3f6eb98f7e1b97c806fea1d715`
     - `src/tmt/runtime/w60_decoupled_mem_bottleneck_curriculum.py`: `9185001dccf1c4efc54a603bd70402a992745bf30ac6f0b93592d8ac7b44935c`
     - `test/runtime/test_w60_decoupled_mem_bottleneck_curriculum.py`: `aaa54dc9a4d0063668feaf74e28724a03ca0e74d2a70f35239c50a4b25d6ecb0`
2. **Wave 59 M1/L1/L3 Fix (`R-W59-FIX1-CLAUDE-M1`, `mcp:12bee920-a56a-44df-a399-8d020f028352`, `claudeAgent/claude-haiku-5-5 medium`):** Confirmed `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd` (`0`-byte diff on prereg/model vs freeze `a95365a2`), `--mode audit` `exit 0` (`d78fc2bf...`, err `1.19e-15`), `58 passed` root/nobody `0077`/`0022` (`14.04s`/`15.31s`/`13.52s`/`13.35s`). Under **`VPS-REAUDIT-CODEX-W59`**.
3. **Showcase 67 (`R-SHOWCASE-FIX1-W51-TEST`, `mcp:9382f695-6b99-4884-b55b-e85b74aa2031`, `codex/gpt-6.1-terra medium default`):** Confirmed `3f6a1e772280d7d6f041d1ae430a49768311707f` (`1043 passed, 1 skipped` `0077 251.79s` / `0022 226.64s`, `5804` collected `9.51s`). Under **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`**.

---

## 3. Active In-Flight Wake #124 Threads (`4` Running: `3` VPS + `1` Host R; All Verified via `t3_thread_configure`)
1. **VPS Audit 1 (`claudeAgent/claude-haiku-5-5 medium`, `full-access`):** [VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS: Cross-Family Read-Only Certification & Full Linux CPU Test Suite of mehdi/research-showcase (67 Topics #1-#162, 3f6a1e77)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:3cbaa89a09b6d33b04cb8f3118beb6c1729ecb33542755431ed0a5187ed4ff13)
2. **VPS Audit 2 (`codex/gpt-6.1-terra medium default`, `full-access`):** [VPS-REAUDIT-CODEX-W59-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK: Cross-Family Read-Only Closure Verification of Wave 59 M1/L1/L3 Fix (7c192e82)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:e3b4019e80dd69e992fa650199a3f7b3a7e15e7804c13023e5463ed948ec9eaf)
3. **VPS Audit 3 (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`):** [VPS-AUDIT-CLAUDE-W60-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM: Cross-Family Read-Only Code, Science & Full CPU Suite Audit of Wave 60 (787f209a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:b0b23e0d4e0692e6001640b68c5df6347ba4543a8d20f34e945336c01e0e4acd)
4. **Host R Experiment (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`):** [R-W61-CLAUDE-D41-D49-I48-D52-COSINE-SPARSE-BALANCE: Wave 61 D#41 x D#49 x I#48 x D#52 2x2 Factorial Breaking Soft-KV Saddle Collapse via Sharp Cosine Read-Write Addressing + Sparse Gate Init & Unsupervised Slot Load-Balance in Real V=1025 BPE + Tied ResHead (n=8, 9999001..9999078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c1083cc0c6fce2c25d89f806423d8fd6c6ccd4e29ae29f31106f33c66211f7d6)

---

## 4. Wake #125 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest all `3` VPS audits (`3cbaa89a...`, `e3b4019e...`, `b0b23e0d...`):
   - Certify `origin/mehdi/research-showcase @ 3f6a1e77` (`67` topics `#1–#162`) once `VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS` passes!
   - Stage **PR Draft `#163` (`W59` `7c192e82`)** once `VPS-REAUDIT-CODEX-W59` closes `0/0/0/*`!
   - Stage **PR Draft `#164` (`W60` `787f209a`)** once `VPS-AUDIT-CLAUDE-W60` closes `0/0/0/*` (or remediate any finding without held-out rerun if report/guard only)!
3. Harvest or inspect `R-W61-CLAUDE` (`c1083cc0...`), pre-verify via `gh api` when pushed, and launch its cross-family VPS audit (`VPS-AUDIT-CODEX-W61` using normal `default` tier & neutral phrasing). Once Showcase 67 + `#163`/`#164` are certified, plan Showcase 69 refresh & Wave 62!
4. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md`, run the stdin Node hygiene validator, and push `origin HEAD:swarm/ops` cleanly.
