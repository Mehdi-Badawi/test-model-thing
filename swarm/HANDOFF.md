# Continuous TMT Swarm Handoff (`Wake #125 -> Wake #126`)

**Updated:** `2026-12-04T21:00Z` (`2026-12-04 15:00 CST`, Wake #125)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #125)
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `0/6` active (all 3 Wake #124 audits completed cleanly!). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents).
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `1/6` active (`R-W61-CLAUDE-D41-D49-I48-D52-COSINE-SPARSE-BALANCE`, 100% uncontended WSL1 CPU, currently on full pre-freeze suite at `itemCount=138`). Supports `codex`, `claudeAgent`, `antigravity`, `opencode`, `cursor`. Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git). Note: `/tmp/w59-nb-repo-1` and `/tmp/w59-nb-venv-1` remain on Host R WSL1 `/tmp`.
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=3.72GB used=76.6%`, `1/3` active (`L-SHOWCASE-REFRESH-69TOPICS`, pure Windows git + docs ONLY, ZERO WSL2/Python). Keep Host L WSL2 untouched.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** Left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium` `fastMode=false`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Used Seed Cohorts (NEVER REUSE):** W48 `9911001..`, W49 `9921001..`, W50 `9931001..`, W52 `9941001..`, W53 `9951001..`, W51 `9961001..`, W54 `9992001..`, W55 `9993001..`, W56 `9994001..`, W57 `9995001..`, W58 `9996001..`, W59 `9997001..`, W60 `9998001..`, W61 `9999001..` (also avoid `9971001`/`9981001`; next fresh Wave 62 candidate `10001001..10001078` or verify unused in `swarm/`).
- **Staged PR Drafts:** **`164` (`#01–#164`)**, all cross-family audited on VPS Linux CPU!

---

## 2. Wake #125 Harvested VPS Certifications (`3/3` Complete)
1. **Showcase 67 Certified (`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`, `mcp:launch:3cbaa89a09b6d33b04cb8f3118beb6c1729ecb33542755431ed0a5187ed4ff13`, `claudeAgent/claude-haiku-5-5 medium`):** **`PASS WITH FINDINGS` (`8/10`, `0/0/1/3`; `5802 passed, 2 skipped in 1412.65s (0:23:32)` natively on Linux VPS CPU with `0` failures, `1042 passed, 2 skipped` under `umask 0077 206.07s` & `umask 0022 201.03s`, `test_optimizer_traces_once 1 passed in 0.17s`)**. Verified `3f6a1e77`/`6d2c7463`/`e58ef9e9`, `26`-path diff, `23/24` exact blob SHAs + W51 skip guard, `0` CR/`0` BOM/`0` `.local`/co-author. Doc notes (`M1`/`L1`/`L2` skip-guard wording + VPS vs Host R skip count distinction) rolled into `L-SHOWCASE-REFRESH-69TOPICS`.
2. **Wave 59 Certified -> PR Draft `#163` (`VPS-REAUDIT-CODEX-W59`, `mcp:launch:e3b4019e80dd69e992fa650199a3f7b3a7e15e7804c13023e5463ed948ec9eaf`, `codex/gpt-6.1-terra medium default`):** **`APPROVED` (`9/10`, `0/0/0/0`; `4818 passed in 1234.75s (0:20:34)` natively on Linux VPS CPU, `0` failures/`0` skips, `test_optimizer_traces_once 1 passed in 0.18s`, `58 passed` `umask 0077 22.14s` & `0022 22.44s`)**. Verified `7c192e82`, exact `4`-file closure diff, `0`-byte freeze diff vs `a95365a2`, `6/6` LF digests -> [163-w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/163-w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md) staged.
3. **Wave 60 Certified -> PR Draft `#164` (`VPS-AUDIT-CLAUDE-W60`, `mcp:launch:b0b23e0d4e0692e6001640b68c5df6347ba4543a8d20f34e945336c01e0e4acd`, `claudeAgent/claude-sonnet-5-5 medium`):** **`APPROVED` (`9.5/10`, `0/0/0/2`; `4813 passed in 1230.77s (0:20:30)` natively on Linux VPS CPU, `0` failures/`0` skips, `test_optimizer_traces_once 1 passed in 0.17s`, `53 passed` `umask 0077 20.23s` & `0022 20.19s`)**. Independently recomputed all `48` cells and `72 + 9` Holm tests in pure Python; confirmed landmark `9998056` `100.00%` (`918/918`, `0%` Stale-4, `100%` Latest-2, `3.35989 BPB`) and both prose upper bounds (`-0.15317` / `+0.04778`) -> [164-w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/164-w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md) staged.

---

## 3. Active In-Flight Wake #125 Threads (`2` Running: `1` Host R + `1` Host L + `0` VPS)
1. **Host R Experiment (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`):** [R-W61-CLAUDE-D41-D49-I48-D52-COSINE-SPARSE-BALANCE: Wave 61 D#41 x D#49 x I#48 x D#52 2x2 Factorial Breaking Soft-KV Saddle Collapse via Sharp Cosine Read-Write Addressing + Sparse Gate Init & Unsupervised Slot Load-Balance in Real V=1025 BPE + Tied ResHead (n=8, 9999001..9999078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c1083cc0c6fce2c25d89f806423d8fd6c6ccd4e29ae29f31106f33c66211f7d6)
2. **Host L Pure Git/Docs Refresh (`antigravity/gemini-4-hydrogen medium`, `full-access`):** [L-SHOWCASE-REFRESH-69TOPICS: Pure Git/Docs Integration of Certified #163 W59 & #164 W60 onto mehdi/research-showcase (69 Topics #1-#164) & Closure of Showcase 67 Doc Notes (Zero WSL2)](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:3e624f0b45c7de03de32215e73a5b61cc41331bc54ca4bfab7460166db0c146e)

---

## 4. Wake #126 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest **`L-SHOWCASE-REFRESH-69TOPICS`** (`3e624f0b...`): pre-verify `origin/mehdi/research-showcase` via `gh api` (exact `14`-path diff vs `3f6a1e77`, `12/12` exact Git blob SHAs from `7c192e82` & `787f209a`, Showcase 67 doc notes closed, `0` CR/`0` BOM/`0` `.local`/co-author) -> launch **`VPS-AUDIT-CODEX-SHOWCASE-69TOPICS`** (`codex/gpt-6.1-terra medium default`, `full-access`, neutral review phrasing, full ~`5,915`-test Linux VPS CPU suite!).
3. Harvest or inspect **`R-W61-CLAUDE`** (`c1083cc0...`):
   - If completed and pushed: pre-verify via `gh api`, launch cross-family **`VPS-AUDIT-CODEX-W61`** (`codex/gpt-6.2-sol medium default`, `full-access`, neutral phrasing), AND design **Wave 62** based directly on Wave 61's 2×2 factorial results (using fresh unused seed cohort)!
   - If still running: keep Host R uncontended (`1/6`).
4. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md`, validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops`.
