# TMT Multi-Machine Swarm Handoff (Wake #30)

- **Updated:** `2026-12-01` (Wake #30)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.84 / 15.92 GB` free, `75.9%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (add `PYTHONPATH=./src:.` if testing modules importing `scripts.*`) |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `5 / 6` (`1` slot open from fast audit) | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, `git push`, or `pgrep -f pytest`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (`reasoningEffort: "xhigh"`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **Full-Access Worker & Subagent Permissions:** Explicitly set `runtimeMode: "full-access"` on every worker launch (`t3_thread_launch` / `create_threads`), delegated task (`delegate_task`), and nested review/audit sub-agent across the authorized fleet. Instruct every launched parent worker explicitly to set `runtimeMode: "full-access"` whenever delegating (a `full-access` device link is separate from a thread's `runtimeMode`) AND **NEVER spawn `claude-fable-5-2`, `opencode`, or custom Antigravity subagents** (reinforced in all 11 Wake #30 worker briefs after `VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE` spawned a `claude-fable-5-2` subagent prior to Wake #30). Verify effective `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` after launch. Reconcile existing workers (`t3_thread_list` + `SWARM-BOARD.jsonl`) before relaunching to avoid duplicates.
- **Model Rules:** **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; **`gpt-6.1-terra`** (`reasoningEffort`) on MacBook Air; `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7` for audits (never `gemini-4-hydrogen` on long Host R pytest).
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM). Never write and execute a `.ps1` script in the same parallel tool batch.

## 3. Wake #30 Harvest & Dispatch Summary (`12` Completed incl. Fast Audit / `1` Staged PR Draft `#64` / `11` Launched -> `13` Active)
### A. Cleared Final Re-Audit -> Staged PR Draft `#64`
1. **PR Draft `#64` (`APPROVED`):** `R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION` cleared `origin/feat/titans-conflict-erase-ablation` (`124f6572fb4968fda7b165024937740a735a6bfe` over freeze `d027727e5ce2dcee28d442776b57c049e87fc50f`, `0` Crit/High/Med, `1` Low info on gitignored `runs/wave16/*`, `6/6` prior findings `M-1/M-2` & `L-1..L-4` closed, **`191 passed in 44.23s`** Host R WSL1; remediation `227.46s`; initial audit `121.96s`).

### B. Completed Wave 16/17/18 Sprints, Audits & Remediations (`10` Prior + `1` In-Wake Audit)
1. **`R-W18-FIX-MLX-OOD-ROUTER`:** Fast-forwarded `origin/feat/mlx-metal-ood-router-bpe` to `6846c3a966f70e51f18d62ee9348cd3d26369538` (`docs/mlx-metal-ood-router.md` + `test/runtime/test_metal_ood.py` only, `src/` freeze `8752320` intact, `266 passed, 3 skipped [Metal] in 300.24s`) -> dispatched `R-REAUDIT-CLAUDE-MLX-OOD-ROUTER`.
2. **`R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX`:** `APPROVED WITH RESERVATIONS` (`0` Crit/High, `3` Med `M1–M3`, `4` Low `L1–L4`, `272 passed, 11 skipped [Metal] in 378.74s` Host R WSL1) -> dispatched `R-W18-FIX-MLX-ADAPTER-RECALL-FIX`.
3. **`R-W16-CODEX-R10-CONTENT-GATE`:** Pushed `0601fb5a` (`freeze 35533a8`, `110 passed in 185.74s`, `0.9371` default / `1.0450` matched-schedule Hard `10x` IFR, `100%` Hard rev/chatter & Standard rej, `60/60` invariance) -> dispatched `R-AUDIT-CLAUDE-R10-CONTENT-GATE`.
4. **`R-W16-CODEX-UNIFIED-PAPER-BENCH`:** Pushed `9a9ac9fa` (`freeze 00519e5`, `260 passed in 119.34s`, `455` trajectories / `3,640` nights on `(99..143)`, `M1` 3-view controls, `520/520` `0.0` detach) -> dispatched `R-AUDIT-CLAUDE-UNIFIED-CL-V3`.
5. **`R-W16-CODEX-BPE-PROSE-STRONG-RECALL`:** Pushed `3291c3c4` (`freeze d15fa59`, `110 passed in 753.92s`, `383/384 = 99.74%` `0x` cloze, `R8-Conflict` `1.0078` persistent `10x` IFR vs `0/192` contested abstention) -> dispatched `R-AUDIT-CLAUDE-BPE-PROSE-STRONG`.
6. **`MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE`:** Pushed `bfd5a5eb` (`freeze 3b57c5c`, `291 passed in 49.77s` Metal GPU, `96/96` `0.0` detach, `48/48` per-seed OOD rejected, honest N8 `87.50%` [min `68.75%`] `dim=512` 4x / `29/32` enrolled miss) -> dispatched `R-AUDIT-CLAUDE-MLX-ADAPTER-8NIGHT` (Host R) + `MAC-W19-CODEX-MLX-TRAINED-OOD-8NIGHT-FIX` (Mac).
7. **`MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512`:** Pushed `e91088a6` (`freeze 0b074750`, `277 passed in 38.30s` Metal GPU; honest negative/mixed scaling with `T1` near chance, `tmt0` `dim=512` `40.3% / 19.4%`, micro-buffer `77–80%` of CE-only) -> dispatched `MAC-W19-CODEX-MLX-TEMPORAL-WIKI-STRONG-BPE` (Mac) + queued Host R audit for Wake #31.
8. **`VPS-W18-CODEX-ENTITY-FREE-PRECISION` -> `VPS-AUDIT-CLAUDE-ENTITY-FREE-PRECISION`:** Committed local `148af10` (`freeze 64087cd`, `202 passed in 164.98s`), then audited in Wake #30 (`APPROVED WITH RESERVATIONS`, `0` Crit/High, `1` Med `M1` untested `validate_freeze`/CLI guards, `4` Low `L1–L4`, **`202 passed in 84.06s`** VPS CPU) -> queued `VPS-W19-FIX-ENTITY-FREE-PRECISION` in Wake #31.
9. **`VPS-W18-FIX-16NIGHT-LWF-POWER`:** Local docs-only `467a7a3` over freeze `fa48a20` (`M1–M2`, `L1–L3` closed, `199 passed in 1237.04s` VPS CPU) -> dispatched `VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER`.
10. **`VPS-W18-CODEX-THREE-TIER-UNIFIED-SLEEP`:** Local docs-only `7337709` over freeze `5bf48b2` (`87.34%/87.41%` Wake Gate rej, `100%` prior & `0.0` drift, `0 B` replay/anchors, `beta=0.0` dev tiebreak, Titans tied ablation, `201 passed`) -> dispatched `VPS-AUDIT-CLAUDE-THREE-TIER-UNIFIED`.

## 4. Staged PR Drafts (`64` total in `swarm/pr-drafts/`)
57. [`57-jack-distraction-bpe-prose.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/57-jack-distraction-bpe-prose.md) (`feat/jack-distraction-bpe-prose` @ `f990f07`, `APPROVED`, VPS local pending push/sync)
58. [`58-mlx-metal-titans-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/58-mlx-metal-titans-multisession.md) (`feat/mlx-metal-titans-multisession` @ `690c878`, `APPROVED WITH RESERVATIONS`)
59. [`59-mlx-metal-dim256-8night-rebased.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/59-mlx-metal-dim256-8night-rebased.md) (`feat/mlx-metal-dim256-8night-rebased` @ `6ffee15`, `APPROVED`)
60. [`60-selective-lwf-16night-horizon.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/60-selective-lwf-16night-horizon.md) (`feat/selective-lwf-16night-horizon` @ `563047b`, `APPROVED`, VPS local pending push/sync)
61. [`61-temporal-wiki-retention-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/61-temporal-wiki-retention-pareto.md) (`feat/temporal-wiki-retention-pareto` @ `d7b2c1c`, `APPROVED`, VPS local pending push/sync)
62. [`62-titans-entity-free-erase.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/62-titans-entity-free-erase.md) (`feat/titans-entity-free-erase` @ `5e42799`, `APPROVED`, VPS local pending push/sync)
63. [`63-self-localized-any-position.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/63-self-localized-any-position.md) (`feat/self-localized-any-position` @ `c9a4d84`, `APPROVED`, VPS local pending push/sync)
64. [`64-titans-conflict-erase-ablation.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/64-titans-conflict-erase-ablation.md) (`feat/titans-conflict-erase-ablation` @ `124f657`, `APPROVED`)

## 5. Active 13-Thread Cluster Roster (Wake #30: 6 Host R + 5 VPS + 2 MacBook Air + 0 Host L)
*(All 13 active top-level workers verified at `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)`.)*

### Host R (`6/6` slots)
1. [R-REAUDIT-CLAUDE-MLX-OOD-ROUTER: Final Re-Audit of Docs & Test Remediation 6846c3a (src/ Freeze 8752320)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:fc62f02362f6482dc294315e09fa3874d8d6f907be10eef72a6f367dcfceec25)
2. [R-W18-FIX-MLX-ADAPTER-RECALL-FIX: Docs & CPU Unit-Test Remediation of Claude M1-M3/L1-L4 Preserving src/ Freeze f3a4048](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:46002995301bc478cf3695ccebed3c7834b56a89c14da168337d9d2e6caba419)
3. [R-AUDIT-CLAUDE-R10-CONTENT-GATE: Cross-Family Audit of Wrapper-Agnostic R10 Content Gate 0601fb5](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:04eed0649786d55a600b2ff58b05e701398f19b280f69f23129b224bdef89258)
4. [R-AUDIT-CLAUDE-UNIFIED-CL-V3: Cross-Family Audit of Epoch-Matched Unified CL Suite v3 9a9ac9f](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:469c20bb1f0d2b2c28c0e5f7bf289906ef3918a1e25060a87710ee50b0d5d6f9)
5. [R-AUDIT-CLAUDE-BPE-PROSE-STRONG: Cross-Family Audit of Strong-Base BPE Prose Gating 3291c3c](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a0705cfc2cba6d11285c5f23de29e0f7ab88283fac9e58a443c0f1c8517fc88b)
6. [R-AUDIT-CLAUDE-MLX-ADAPTER-8NIGHT: Cross-Family Audit of Metal 8-Night Contrastive Adapter Scaling bfd5a5e](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ba31a6414e14d8e7c25dac9034a80e9cdde3e3153aaed9c45474d2c27d4ea6ce)

### VPS (`5/6` slots — `1` slot open for Wake #31)
1. [VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER: Final Re-Audit of Docs Remediation 467a7a3 (Freeze fa48a20)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:0877e7b1dc7ce08e4d6b7d435fcf701df972f89826a4315e793d08519a5fa069)
2. [VPS-AUDIT-CLAUDE-THREE-TIER-UNIFIED: Cross-Family Audit of End-to-End 3-Tier Unified CL 7337709](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:e726e148594492a905bfd6a5cde70c2c0af0b845ffe75ff5c064a0edf8910631)
3. [VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC: Strictly Format-Agnostic Low-Memory TemporalWiki Replay Breaking the 25% Floor](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:205d21d4-3bf4-41c6-8bce-46f422c81974)
4. [VPS-W18-CODEX-16NIGHT-HIGHPOWER-N20: 10-Fresh-Seed Confirmatory 16-Night Selective LwF Separation (Zero Seed Reuse)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:60a26010-8cc5-4b50-b0fe-a1845750a5de)
5. [VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE: Order-Sensitive Self-Localized Sleep Breaking Bag-of-Tokens & the 33pp Recall Drop](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2d221697-388d-440e-80a0-8533aa0adc05)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
1. [MAC-W19-CODEX-MLX-TRAINED-OOD-8NIGHT-FIX: Trained-Embedding OOD Router, Read-Query Coverage & Fairly Tuned 8-Night Scaling on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:1ab919d94f458b4bab1f5cef59ed78a3fd90a76071e581cff93c425a4b291fca)
2. [MAC-W19-CODEX-MLX-TEMPORAL-WIKI-STRONG-BPE: Strong-T0/T1 Non-Degenerate Metal BPE TemporalWiki dim=256/512 Scaling](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:309adecbf942533f73695bdb191fc69fb32f26f3f1c94fd25f79f1f3e63fb5d2)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #31 Priorities
1. **Immediate VPS Fill (`1` slot open now):** Launch `VPS-W19-FIX-ENTITY-FREE-PRECISION` (`feat/titans-entity-free-precision` @ `148af10`) to close Claude `M1` (`validate_freeze`/CLI guard unit tests) & `L1–L4` (`docs/titans-entity-free-precision.md`).
2. **Queued Host R Cross-Family Audit:** As soon as a Host R slot opens, launch `R-AUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512` on `origin/feat/mlx-metal-temporal-wiki-dim512` (`e91088a697c32eac447e54afc9e0a49e0f50b397`, freeze `0b074750`).
3. **Harvest Host R / VPS Re-Audits -> PR Drafts `#65`+:** `R-REAUDIT-CLAUDE-MLX-OOD-ROUTER`, `VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER`, `R-AUDIT-CLAUDE-R10-CONTENT-GATE`, `R-AUDIT-CLAUDE-UNIFIED-CL-V3`, `R-AUDIT-CLAUDE-BPE-PROSE-STRONG`, `R-AUDIT-CLAUDE-MLX-ADAPTER-8NIGHT`, `VPS-AUDIT-CLAUDE-THREE-TIER-UNIFIED`, plus `R-W18-FIX-MLX-ADAPTER-RECALL-FIX` -> final re-audit.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` (then raise interval to `45–60 min` per instructions).
