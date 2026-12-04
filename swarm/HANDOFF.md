# Continuous TMT Swarm Handoff (`Wake #116 -> Wake #117`)

**Updated:** `2026-12-04T15:02Z` (`2026-12-04 09:02 CST`, Policy Update after Wake #116)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (`2026-12-04T15:02Z`)
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`1/6` active** (`R-W58` restarted onto normal `serviceTier: "default"` / `medium`; `R-W51-FIX3` & `R-W55-FIX1` completed). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`0/6` active** (`VPS-AUDIT-CLAUDE-W57` completed — harvest on Wake #117!). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=2.41GB used=84.9% active_workers=0/3` (`GATE: CAUTION`). Keep Host L WSL2 untouched.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules & Policy Update (`2026-12-04T15:02Z`):**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default/accelerated tier) on all Codex launches, reconfigurations, and delegated sub-agents. Instruct parent workers to use `serviceTier: "default"` on any Codex sub-agents.
  - **All-Family Cost-Efficient Model Routing:** Use sub-agents and workers across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when strictly needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`63` topics `#1–#158`, CERTIFIED `APPROVED · 10/10`, `4,760 passed in 1032.56s (0:17:12)` VPS CPU)!** Base for Wave 58 (`9996001..9996078`).

---

## 2. Wake #116 Summary & Policy Transition (`2026-12-04T15:02Z`)
1. **`VPS-AUDIT-CLAUDE-SHOWCASE-63TOPICS` (`e58ef9e9729b2bb5854ba57b4555a02e0a243709`):** **`APPROVED · 10/10` (`Critical 0 / High 0 / Medium 0 / Low 1`, `4,760 passed in 1032.56s` VPS CPU + `1,508 passed` `0077`/`0022`)** — promoted as base for Wave 58!
2. **`R-W57-CODEX-D41-I48-D52-BPE-SURPRISAL-CONTENT-WRITE-SYMMETRY` (`78ea9f1c`):** **Honest Negative (`0/3` label-free passed at `325` upd, oracle `100.00%` `7,429/7,429`)** -> `VPS-AUDIT-CLAUDE-W57` (`mcp:35b7a692`) completed (harvest in Wake #117!).
3. **End-of-Sprint Reset (`2026-12-04T15:02Z`):** Removed accelerated Codex tier across TMT: reconfigured active `R-W58` (`mcp:a82ce4b3`) to `serviceTier: "default"` (`medium`) + restarted into `ordinal: 2` (answering its pending question with Option 1: report-enforced `journal_sha256` & `payload_sha256` pinning on freeze `3957b88d7a7d90bc2b3232c9ef30da30563ce51e`), updated Host L watchdog `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Multi-Family Iteration Loop`) to remove accelerated Codex tiers and enforce cost-efficient all-family routing.

---

## 3. Active Workers (`1` Active + `3` Completed Ready to Harvest on Wake #117)
- **Host R Active (`1/6`):**
  1. [R-W58-CODEX-D41-D49-I48-D52-CAUSAL-SHIFTED-DELTA-FWM: Wave 58 D#41 x D#49 x I#48 x D#52 Breaking the Zero-Pos-Cue Symmetry Barrier via Strictly-Causal Shifted-Key Tied-Query Delta-Rule Fast-Weight Associative Memory in Real V=1025 BPE + Tied ResHead (n=8, 9996001..9996078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a82ce4b3-e6ce-4dcd-ae8c-8fc580fdaaa2) (`codex/gpt-6.2-sol`, `medium`, `serviceTier: default`, `full-access`; freeze `3957b88d7a7d90bc2b3232c9ef30da30563ce51e` committed, running Option 1 report-enforced pinning + held-out!)
- **Completed Since Wake #116 Dispatch (Harvest in Wake #117):**
  - VPS: [VPS-AUDIT-CLAUDE-W57-D41-I48-D52-BPE-SURPRISAL-CONTENT-WRITE-SYMMETRY: Cross-Family Read-Only Code, Method & Test Audit of Wave 57 (78ea9f1c)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:35b7a692-0cee-44ce-a67b-44e3fdaf2b53)
  - Host R: [R-W51-FIX3-CLAUDE-M1-TOCTOU: Exact 3-File Closure of M1 Post-Auth Snapshot Reread & L1-L2 on Wave 51 (5b89d98d) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:37e1f3af-5a0b-49a6-b63c-156a0e5e7e10)
  - Host R: [R-W55-FIX1-CLAUDE-H1-M1-M3: Exact 4-File Closure of H1 Evidence Pin, M1 TOCTOU/JournalError, M2 Wall Cap & M3/L1/L3/L4 on Wave 55 (105e7e59) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:01c345ad-a849-4cac-a51a-9c0c4ac17cb8)

---

## 4. Wake #117 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed threads:
   - **`VPS-AUDIT-CLAUDE-W57`** (`78ea9f1c`): if `0` blockers (`0/0/0/*`), stage **PR Draft `#159` (`W57`)**; otherwise launch cost-efficient surgical fix without held-out rerun (protecting `R-W58` Host R WSL1 CPU if running timed eval).
   - **`R-W51-FIX3-CLAUDE-M1-TOCTOU`**: verify exact `3`-file diff vs `5b89d98d`, `0`-byte freeze diff `df4d45b1` on `prereg`/`model`, `0`-byte diff vs `5b89d98d` on `runtime`, `6/6` LF digests, `0` `.local`/co-author -> launch **`VPS-REAUDIT3-CODEX-W51`** (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, **`serviceTier: "default"`**, `runtimeMode: "full-access"`, neutral review phrasing).
   - **`R-W55-FIX1-CLAUDE-H1-M1-M3`**: verify exact `4`-file diff vs `105e7e59`, `0`-byte freeze diff `9e3b057e` on `prereg`/`model`, untouched `i48_benchmark.py`, `6/6` LF digests, `0` `.local`/co-author -> launch **`VPS-REAUDIT-CODEX-W55`** (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, **`serviceTier: "default"`**, `runtimeMode: "full-access"`, neutral review phrasing).
   - **`R-W58`** (`e58ef9e9`, freeze `3957b88d`, `9996001..9996078`): check progress or harvest completed run without disturbing active timed held-out execution!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md`, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
