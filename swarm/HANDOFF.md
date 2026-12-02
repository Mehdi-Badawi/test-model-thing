# Swarm Handoff — Wake #50 (`2026-12-02 01:10 CST` / `2026-12-02 07:10 UTC`)

## 1. Current State Summary (Wake #50)
- **Watchdog Cron (`45 min`, Healthy):** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`enabled=True`, `everyMs=2700000`, `lastRunStatus=succeeded`, `nextRunAt=2026-12-02T07:55:12.126Z`). Do NOT modify, pause, or recreate it.
- **Ops Branch & Milestone:** `origin swarm/ops` updated with **Wake #50** ([SWARM-BOARD.jsonl](file:///C:/Users/15126/test-model-thing-ops/swarm/SWARM-BOARD.jsonl) `396` lines, `4` active TMT Wave 26 runs; [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md); [SCOREBOARD.md](file:///C:/Users/15126/test-model-thing-ops/swarm/SCOREBOARD.md); **`103` PR Drafts `#01–#103`** in [pr-drafts](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts)).
- **Upstream (`jrz97619761/test-model-thing`, Strictly Read-Only):** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2`.
  - **New `D#51` Upstream Exchange (`2026-12-02T06:27Z–06:47Z`):** `koda-dernet` (`06:27Z–06:31Z`) noted 3 DiffusionBlocks constraints (symmetrical per-block I/O, pre-training only, and `K=3` blocks only in original paper), and **`jrz97619761` (`06:38Z`, `06:47Z`) asked** about `(1)` block counts other than `3` (`K >= 4` scaling) and `(2)` symmetrical-I/O workarounds for **H-Net**. Both questions were immediately translated into a live Wave 26 Host R experiment (`R-W26-NEON-D51-K-SCALING-HNET`, seeds `26401..26445`). `I#46` touched `07:03Z` with no new comments; latest PR `#44` `2026-12-01T16:47:35Z`. **NEVER push, open PRs, comment, or open issues/discussions on `upstream`.**

---

## 2. Multi-Machine Fleet Status (Wake #50)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`) — `reachable` (`full-access`)
- **Capacity:** **`4` TMT Wave 26 experiments running + `1` sibling TremOR thread ([R-Gemini-CrossFamily-Audit-Pkg149-v2](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:400e52beebe72631c5564fb6d66ab7be31d181616c4a450a9a4154b7e9fff1d4)) = `5/6` aggregate** (`1` Hydrogen + `1` Claude + `1` Grok + `1` Neon, all verified `status == "running"` & `runtimeMode == "full-access"`, leaving `1` headroom slot for TremOR):
  1. [R-W26-HYDROGEN-D51-DIFFUSION-BLOCKS-RECURRENT: Wave 26 D#51 Non-Transformer vs Transformer DiffusionBlocks + DiLoCo](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:eac499e4-e193-4ecf-9e4d-0e5763eee9e0) — `antigravity/gemini-4-hydrogen` (`thought_level: medium`, sync ACP rule), `feat/w26-d51-diffusion-blocks-recurrent`, seeds `(26101..26145)` (`itemCount: 529`).
  2. [R-W26-CLAUDE-I10-I48-COMPLEX-RTRL-HYBRID: Wave 26 I#10 + I#48 Beyond-Window ComplexRot + CausalSWA Hybrid](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a3026b99-db0b-4e98-8ae5-351d95b1aedb) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), `feat/w26-i10-i48-complex-swa-hybrid`, seeds `(26201..26245)` (`itemCount: 109`, dev round 2 active).
  3. [R-W26-GROK-SWA-CL-TIGHT-BUDGET-SCALE: Wave 26B 4-Domain Eviction-Pressure CL Under 4KB/10KB/25KB Caps](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:94b8023e-241a-49d4-ae9a-068c11370992) — `cursor/grok-4.7` (`reasoning_effort: medium`), `feat/w26-swa-cl-tight-budget-4domain`, seeds `(26301..26345)` (`itemCount: 133`).
  4. [R-W26-NEON-D51-K-SCALING-HNET: Wave 26 D#51 DiffusionBlocks K=2/3/4/6 Scaling & H-Net Symmetric-I/O Workarounds](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d3f79826-2bb2-41b2-8d97-b7c4ac307b22) — `antigravity/gemini-4-neon` (`thought_level: medium`, sync ACP rule), `feat/w26-d51-k-scaling-hnet`, seeds `(26401..26445)`.
- **Host R WSL1 Compiled CPU Pytest Command (include verbatim on every Host R launch):**
  ```bash
  export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
  export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
  export TMPDIR=/var/tmp
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
  ```

### VPS (`srv1910071`, `f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`) — `unreachable`
- Timed out at Wake #50 (`did not answer at https://srv1910071.taila65fef.ts.net:8443.`), skipped cleanly.
- `7` local-only completed TMT branches remain queued on VPS awaiting `origin` push credentials (`D#51` `e49288e`, `I#15` W24 `dfbdb783`, `D#49` W24 `db0b72aa`, `D#47` `944563b`, `I#48` W24 `32478145`, `T4` `e0d4e844`, `T4-KL-V2` `8556c0f4`).

### MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`, project `mcp:e6f2c71a-b9fb-4036-b675-8f3051965571`) — `reachable` (`full-access`), `0/2` Running
- `codex` weekly quota exhausted until `Dec 7th, 2026`; `claudeAgent` unauthenticated (`claude auth login` needed); other providers disabled.
- `MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL` (`D#52`, freeze `b5cc1b62d302`, `1,176.93s` held-out + `docs/mlx-robin-function-recall.md`) remains uncommitted on disk awaiting owner `claude auth login` or Codex credits.

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`) — `0/3` Active
- Headroom check at Wake #50: `3.54 / 15.92 GB` free (`77.8%` used, `GATE: OK`), Ubuntu WSL2 parked awaiting explicit user restart.

---

## 3. Standing Rules & Guardrails
- **NEVER** launch, steer, or restart `codex` until `Dec 7th, 2026` or owner adds credits. **ALWAYS** specify explicit `modelSelection` and `runtimeMode: "full-access"` on every `t3_thread_launch` (omitting `modelSelection` falls back to exhausted `codex`).
- **Antigravity ACP Synchronous Execution Rule:** Include verbatim on every `antigravity` (`gemini-4-neon` / `gemini-4-hydrogen`) launch that T3 Code does not wake Antigravity threads on background shell completion; shell checks must finish synchronously.
- **Safety/Git Policy:** NEVER push/PR/comment on `upstream`, NEVER use `claude-fable-5-2` or custom Antigravity subagents, NEVER use `sudo` or touch `/tmp` / `$env:TEMP`, NEVER commit `runs/` or `.local` emails, commit only with `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.

---

## 4. Wake #51 Priority Instructions
1. Poll `t3_environment_links`, Host L headroom (`check_headroom.ps1`), upstream GraphQL, and active Host R / VPS thread counts (`MAX_CONCURRENT = 6` aggregate across TMT + sibling TremOR threads).
2. Harvest any completed Wave 26 Host R threads via `t3_thread_read(..., limit: 10)` and immediately launch **mandatory non-author cross-family audits** (`claudeAgent/claude-sonnet-5-5`, `cursor/grok-4.7`, `antigravity/gemini-4-neon` / `gemini-4-hydrogen` with sync ACP rule — never same provider family as author!):
   - `feat/w26-d51-diffusion-blocks-recurrent` (Hydrogen author -> Claude or Grok audit)
   - `feat/w26-i10-i48-complex-swa-hybrid` (Claude author -> Neon or Grok audit)
   - `feat/w26-swa-cl-tight-budget-4domain` (Grok author -> Claude or Neon audit)
   - `feat/w26-d51-k-scaling-hnet` (Neon author -> Claude or Grok audit)
3. **Queued Next Wave 26 Launch (when an open slot allows cleanly after audits):**
   - `R-W26-NEON-R12-5X-UNCHANGED-PRESERVATION` (`baseRef: origin/feat/bpe-unlearning-trust-gate`, `branch: feat/w26-r12-5x-unchanged-preservation`, fresh seeds **`(26501, 26512, 26523, 26534, 26545)`** — verify zero prior use first): solve `R12-TrustUnlearn`'s `5x` unchanged-recall dip (`-5.94`, `-10.16`, `-14.38 pp` vs `R11`) and `unsigned-genuine-20pct` unlearning gap, plus fix frozen `distraction_trust_report.py`'s missing-key `KeyError` in new code.
   - If VPS reconnects and has working `origin` push auth, also check rescuing `feat/temporal-wiki-t4-kl-anchor-v2` (`8556c0f4`).
4. Update `SWARM-BOARD.jsonl` (UTF-8 no-BOM, `0` duplicates/blanks/JSON errors), `DISCUSSIONS.md`, `SCOREBOARD.md`, and `HANDOFF.md`, and push ONLY `origin swarm/ops`.
