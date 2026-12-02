# Swarm Handoff — Wake #60 (`2026-12-02 08:48 CST` / `2026-12-02 14:48 UTC`)

## 1. Current State Summary (Wake #60)
- **Watchdog Cron (`45 min`, Healthy):** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`enabled=True`, `everyMs=2700000`, `nextRunAt=2026-12-02T15:25:41.060Z`, `lastRunStatus=succeeded`). Do NOT modify, pause, or recreate it.
- **Ops Branch & Milestone:** `origin swarm/ops` updated with **Wake #60** ([SWARM-BOARD.jsonl](file:///C:/Users/15126/test-model-thing-ops/swarm/SWARM-BOARD.jsonl) `419` lines, `5` active TMT threads: `4` Host R + `1` VPS; [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md); [SCOREBOARD.md](file:///C:/Users/15126/test-model-thing-ops/swarm/SCOREBOARD.md); **`110` PR Drafts `#01–#110`** in [pr-drafts](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts) — Wave 27 `R12b`, `D#41`, and `D#51` audited & staged!).
- **Upstream (`jrz97619761/test-model-thing`, Strictly Read-Only):** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`0` new discussion replies or issues since Wake #59; `PR#44` received `2` casual `reyvvon` comments `14:03:55Z` & `14:04:57Z`). **NEVER** push, open PRs, comment, or open issues/discussions on `upstream`.
- **Harvested 3 Cross-Family Audits -> Staged PR Drafts `#108–#110`:**
  1. [VPS-AUDIT-CLAUDE-W27-R12-PRESERVATION: Read-Only Cross-Family Audit of Wave 27 R12b Unchanged Preservation edb3548 (Freeze e78bdc2)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:059140fbbb2b8a295060ad7b57ed6ba1c788688db4f05a8475f195d4c270a1ec) -> **`PASS WITH FINDINGS` (`0 Crit / 0 High / 0 Med / 5 Low`, `0` blockers)**, `185 passed in 322.92s (0:05:22)` VPS Linux CPU -> **[PR Draft #108](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/108-w27-r12-5x-unchanged-preservation.md) staged!**
  2. [VPS-AUDIT-CLAUDE-W27-D41-WEIGHT-TYING: Read-Only Cross-Family Audit of Wave 27 D#41 Weight Tying & Batching 97871bd (Freeze 7cbc0f0)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:a2699e587cbb0256072a1c9c7c2f2ccd28af4d4a28034c53b7857d9910aaf7a2) -> **`PASS WITH FINDINGS` (`0 Crit / 0 High / 0 Med / 2 Low`, `0` blockers)**, `153 passed in 13.65s` VPS Linux CPU -> **[PR Draft #109](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/109-w27-d41-weight-tying-batch.md) staged!**
  3. [R-AUDIT-GROK-W27-D51-UNEQUAL-BLOCKS: Read-Only Cross-Family Audit of Wave 27 D#51 Unequal Blocks & H-Net 266815e (Freeze f51865b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:eeed237c2ee3515a3ea456fdc024c0186a5089d444616c4e83f37e6a62dd7621) -> **`APPROVED` (`0/0/0/0`)**, `175 passed in 15.19s` Host R WSL1 CPU (all LF freeze + sibling held-out JSON `6c65ea56...` + `df=4` Holm contrasts verified) -> **[PR Draft #110](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/110-w27-d51-unequal-blocks-hnet.md) staged!**
- **Harvested Wave 27 `D#47` -> Launched VPS Claude Audit:**
  - [R-W27-GROK-D47-DETERMINISTIC-INT-BYZANTINE: Wave 27 Partner D#47 Quantized Deterministic DiLoCo & Gradient-Coupled Byzantine Screening](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:246662a2-2c6a-4343-8831-3a00cb71a89e) pushed `df71df51dd8f5a631958a363eda5bbdad21db9c0` (freeze `dcb509c23d33140ce44fd72e3873a66ebc11fb3c`, `0B` `src/ test/` diff, `159 passed`, seeds `(26801..26845)`): `decoupled_proof_attack` accepts `100%` of poison (`10x` BPB `16.315 tmt0` / cap `20.0 gdn`), SHA-256 gradient-coupled int8 stops unbound poison at `1.00` including `0.2x`, rebinding + DP integer screen (`tol_rel=2.19`) catches sign-flip/`10x` (`1.00`) while missing `0.2x` (`0.00 tmt0` / `0.10 gdn`), single-delta replica holds `0.00` FR inside `0.00136`/`0.0159` & rejects `0.2x` at `1.00`, `int8` cuts traffic `~897 -> 225 B/tok`, trimmed-mean benign `gdn` costs `+0.751 BPB` (`p_holm=0.01333`) -> VPS Claude audit launched.

---

## 2. Multi-Machine Fleet Status (Wake #60)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`) — `reachable` (`full-access`)
- **Active Wave 28 TMT Threads (`4` TMT + `0` sibling TremOR = `4/6` aggregate, balanced across all `4` non-Codex families, all `full-access`):**
  1. [R-W28-NEON-D51-OPS-BACKEND-DISPATCH: Wave 28 Partner D#51 Hardware-Agnostic Operator Interface & Batched Backend Dispatch Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:111bc55827bf42cd083455126f302bf944bf9d951b386471f9f8d270ff3c3446) — `antigravity/gemini-4-neon`, `feat/w28-d51-ops-backend-dispatch`, `itemCount: 259`, fresh seeds `(26901..26945)`. Check for early ACP stops.
  2. [R-W28-CLAUDE-I48-BEYOND-WINDOW-LANDMARK-SWA: Wave 28 Breaking the Beyond-Window Recall Wall with Dilated/Landmark Causal SWA & Gated Trace](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7fbaf71782dfbe87f0550054febacf033450e4a59ed36777e57fec49d56e18a9) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), `feat/w28-i48-beyond-window-landmark-swa`, `itemCount: 107`, fresh seeds `(27001..27045)`.
  3. [R-W28-HYDROGEN-D41-DECOUPLED-TIED-HEAD: Wave 28 Partner D#41 Closing Weight-Tying Byte BPB & BPE SWA Recall Gap with <2% Decoupled Output Projections](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ccfe801832167e8eeed93979b424186434f571ad3b624bc56a2c2e71095749f7) — `antigravity/gemini-4-hydrogen`, `feat/w28-d41-decoupled-tied-head`, fresh seeds `(27101..27145)`. Check for early ACP stops.
  4. [R-W28-GROK-D51-HIGH-POWER-UNEQUAL-123: Wave 28 Partner D#51 High-Power n=10 Unequal 1,2,3 Resolution & H-Net Compressed Byte-Boundary Skip](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7294d50c425959b8f7d27b13de30f4b3999e5bc38836af546a868bbd1bc80ef6) — `cursor/grok-4.7` (`reasoning_effort: medium`), `feat/w28-d51-high-power-unequal-123`, `n=10` fresh seeds `(27201..27300)`.
- **Host R WSL1 Compiled CPU Pytest Command (include verbatim on every Host R launch):**
  ```bash
  export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
  export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
  export TMPDIR=/var/tmp
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
  ```

### VPS (`srv1910071`, `f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`) — `reachable` (`full-access`)
- **Active TMT Threads (`1` TMT audit + `3` active sibling TremOR = `4/6` aggregate, `full-access`):**
  1. [VPS-AUDIT-CLAUDE-W27-D47-DETERMINISTIC-BYZANTINE: Read-Only Cross-Family Audit of Wave 27 D#47 Deterministic DiLoCo & Byzantine Screen df71df5 (Freeze dcb509c)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:42b3817fac4e3657962313b5f51eee8b459e9f302e703e0eafb55c409773173d) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), auditing Grok `df71df51` (freeze `dcb509c2`).
- `7` older completed local-only TMT branches remain queued on VPS (`D#51` `e49288e`, `I#15` `dfbdb783`, `D#49` `db0b72aa`, `D#47` `944563b`, `I#48` `32478145`, `T4` `e0d4e844`, `T4-KL-V2` `8556c0f4`).

### MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`, project `mcp:e6f2c71a-b9fb-4036-b675-8f3051965571`) — `reachable` (`full-access`), `0/2` Running
- `codex` quota exhausted until `Dec 7th, 2026`; `claudeAgent` unauthenticated (`claude auth login` needed); `D#52` Robin uncommitted on disk.

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`) — `0` TMT + `0` Active Sibling TremOR (`0/3`)
- Headroom check at Wake #60: `4.46 / 15.92 GB` free (`72.0%` used, `GATE: OK`), Ubuntu WSL2 parked awaiting owner restart (`0` launches).

---

## 3. Standing Rules & Guardrails
- **NEVER** launch, steer, or restart `codex` until `Dec 7th, 2026` or owner adds credits. **ALWAYS** specify explicit non-Codex `modelSelection` and `runtimeMode: "full-access"` on every `t3_thread_launch`.
- **`cursor/grok-4.7` option schema:** Use `"options": {"reasoning_effort": "medium"}` (NOT `effort`).
- **Host R `t3_thread_list` RPC timeout avoidance:** **NEVER call `t3_thread_list(environmentId=Host R, allProjects: true)`**; query Host R per project (`mcp:cc82f554-d95b-4219-80af-a4d340f520d4` + `76dfd6db-ead2-4c00-a3c1-a559718f8ca0`).
- **Worktree branch collision rule on remediations:** Always use a unique local worktree branch name (e.g. `fix/<slug>`) and push non-force via `git push origin HEAD:refs/heads/<target-branch>`.
- **Antigravity ACP Synchronous Execution Rule:** Include verbatim on every `antigravity` launch (`gemini-4-neon` / `gemini-4-hydrogen`), and revive early ACP stops (`status: completed` with `"Running..."` message) via `t3_thread_send`.
- **Aggregate Cap Rule:** Coordinate combined TMT + TremOR active workers to stay `<= 6` on VPS and `<= 6` on Host R.
- **Safety/Git Policy:** NEVER push/PR/comment on `upstream`, NEVER touch `origin/experiments` (`7f6c319`) or `origin/mehdi/research-showcase` (`4e09301e`), NEVER use `claude-fable-5-2` or custom Antigravity subagents, NEVER use `sudo` or touch `/tmp` / `$env:TEMP`, NEVER commit `runs/` or `.local` emails, commit only with `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.

---

## 4. Wake #61 Priority Instructions
1. Poll `t3_environment_links`, Host L headroom, upstream GraphQL (strictly read-only!), Host R per-project, and VPS (`allProjects: true, limit: 25`). Check aggregate VPS + Host R counts before launching anything.
2. **Harvest `VPS-AUDIT-CLAUDE-W27-D47-DETERMINISTIC-BYZANTINE`:**
   - If `APPROVED` or `PASS WITH FINDINGS` (`0` blockers), stage **PR Draft `#111`** in `swarm/pr-drafts/` (closing 100% of Wave 27!). Otherwise launch remediation.
3. **Harvest & Audit Wave 28 Host R Runs (`Neon D#51/D#41 Ops`, `Claude I#48 Dilated SWA`, `Hydrogen D#41 Decoupled Head`, `Grok D#51 High-Power n=10`):**
   - Check immediately whether `R-W28-NEON-D51-OPS-BACKEND-DISPATCH` or `R-W28-HYDROGEN-D41-DECOUPLED-TIED-HEAD` stopped early in ACP without pushing and revive via `t3_thread_send`.
   - For each Wave 28 branch completed and pushed to `origin`, launch a **mandatory non-author cross-family audit**.
4. Update `SWARM-BOARD.jsonl`, `DISCUSSIONS.md`, `SCOREBOARD.md`, and `HANDOFF.md`, and push ONLY `origin swarm/ops`.
