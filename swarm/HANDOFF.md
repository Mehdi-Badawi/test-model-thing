# TMT Multi-Machine Swarm Handoff (Wake #29)

- **Updated:** `2026-12-01` (Wake #29)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.87 / 15.92 GB` free, `75.7%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (add `PYTHONPATH=./src:.` if testing modules importing `scripts.*`) |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, `git push`, or `pgrep -f pytest`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **Full-Access Worker & Subagent Permissions:** Explicitly set `runtimeMode: "full-access"` on every worker launch (`t3_thread_launch` / `create_threads`), delegated task (`delegate_task`), and nested review/audit sub-agent across the authorized fleet. Instruct every launched parent worker to explicitly set `full-access` whenever delegating (a `full-access` device link is separate from a thread's `runtimeMode`). Verify effective `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` / `t3_thread_read` after launch. If a delegation interface defaults to Supervised or cannot set permissions explicitly, launch a standalone worker supporting explicit `full-access` instead of creating a prompting child. Always reconcile existing workers (`t3_thread_list` + `SWARM-BOARD.jsonl`) before relaunching to avoid duplicates, while preserving all project, publication (`origin`-only / never `upstream`), protected-branch, cost, and primary-Mac constraints.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM). Never write and execute a `.ps1` script in the same parallel tool batch.

## 3. Wake #29 Harvest & Dispatch Summary (`4` Completed / `3` Staged PR Drafts `#61–#63` / `4` Launched)
### A. Three Cleared Final Claude Re-Audits -> Staged PR Drafts `#61–#63`
1. **PR Draft `#61` (`APPROVED`):** `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO` cleared `feat/temporal-wiki-retention-pareto` (`d7b2c1c` over freeze `0e39ec8`, `0` Crit/Med/Low, `6/6` prior findings closed, `133 passed in 190.95s (0:03:11)` VPS CPU; remediation run `189.41s`; initial audit `211.10s`).
2. **PR Draft `#62` (`APPROVED`):** `VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS` cleared `feat/titans-entity-free-erase` (`5e42799` over freeze `fdcbb1a`, `0` open / `0` new findings, `4/4` prior findings closed, `196 passed in 66.05s` VPS CPU; remediation run `75.07s`; initial audit `70.03s`).
3. **PR Draft `#63` (`APPROVED`):** `VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS` cleared `feat/self-localized-any-position` (`c9a4d84` over freeze `be424cd`, `0` open findings, `5/5` prior findings closed, `145 passed in 160.95s (0:02:40)` VPS CPU; remediation run `151.22s`; initial audit `161.11s`).

### B. One Completed Host R Docs Remediation -> Dispatched Final Claude Re-Audit + `3` Wave 18 VPS Frontier Sprints
1. **`R-W18-FIX-TITANS-ERASE-ABLATION`:** Fast-forwarded `origin/feat/titans-conflict-erase-ablation` to docs-only **`124f6572fb4968fda7b165024937740a735a6bfe`** over `86b02c0` preserving freeze `d027727` (`M-1/M-2` & `L-1..L-4` closed, benchmark tables & SHA-256 preserved verbatim, **`191 passed in 227.46s`** Host R WSL1) -> dispatched final Claude re-audit `R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION`.
2. **`VPS-W18-CODEX-16NIGHT-HIGHPOWER-N20` (`feat/selective-lwf-16night-fresh10`):** Zero-reuse 10-fresh-seed (`155..254`) confirmatory 16-night Selective LwF evaluation across both `replay12-strong` & `replay16-plastic` with Holm-Bonferroni & clipped/unclipped Student-t 95% CIs.
3. **`VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE` (`feat/self-localized-order-sensitive`):** Order-sensitive sequence model & self-localization mask on `(155..199)` breaking bag-of-tokens invariance & `~33 pp` DF recall drop, stratified across `8–20` facts/night.
4. **`VPS-W18-CODEX-THREE-TIER-UNIFIED-SLEEP` (`feat/three-tier-unified-cl`):** Grand-unification 5-arm component ablation (`Online`, `Tier-1 Wake Gate`, `Tier-2+3`, `Tier-1+3`, `Full 3-Tier Unified`) under simultaneous chatter + conflicting revisions + prior retention on `(211..255)`.

## 4. Staged PR Drafts (`63` total in `swarm/pr-drafts/`)
50. [`50-integrated-cl-suite-v2.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/50-integrated-cl-suite-v2.md) (`feat/integrated-cl-suite-v2` @ `9cb6018`)
51. [`51-titans-conflict-erase-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/51-titans-conflict-erase-multisession.md) (`feat/titans-conflict-erase-multisession` @ `f6d952c`, VPS local pending push/sync)
52. [`52-three-tier-capacity-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/52-three-tier-capacity-pareto.md) (`feat/three-tier-capacity-pareto` @ `865b518`, VPS local pending push/sync)
53. [`53-jack-r9-unified-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/53-jack-r9-unified-gate.md) (`feat/jack-r9-unified-gate` @ `d947863`)
54. [`54-temporal-wiki-arch-dim128.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/54-temporal-wiki-arch-dim128.md) (`feat/temporal-wiki-arch-dim128` @ `dd56c45`)
55. [`55-mlx-metal-dim256-cl-matrix.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/55-mlx-metal-dim256-cl-matrix.md) (`feat/mlx-metal-dim256-cl-matrix` @ `3080d8b`, pre-upstream squash `84cfb17..e50a855` noted)
56. [`56-temporal-wiki-strong-t0.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/56-temporal-wiki-strong-t0.md) (`feat/temporal-wiki-strong-t0` @ `8955da1`, VPS local pending push/sync)
57. [`57-jack-distraction-bpe-prose.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/57-jack-distraction-bpe-prose.md) (`feat/jack-distraction-bpe-prose` @ `f990f07`, `APPROVED`, VPS local pending push/sync)
58. [`58-mlx-metal-titans-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/58-mlx-metal-titans-multisession.md) (`feat/mlx-metal-titans-multisession` @ `690c878`, `APPROVED WITH RESERVATIONS`, pre-upstream `b44d974`/`8a79fa5` & `L1–L4` noted)
59. [`59-mlx-metal-dim256-8night-rebased.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/59-mlx-metal-dim256-8night-rebased.md) (`feat/mlx-metal-dim256-8night-rebased` @ `6ffee15`, `APPROVED`)
60. [`60-selective-lwf-16night-horizon.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/60-selective-lwf-16night-horizon.md) (`feat/selective-lwf-16night-horizon` @ `563047b`, `APPROVED`, VPS local pending push/sync)
61. [`61-temporal-wiki-retention-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/61-temporal-wiki-retention-pareto.md) (`feat/temporal-wiki-retention-pareto` @ `d7b2c1c`, `APPROVED`, VPS local pending push/sync)
62. [`62-titans-entity-free-erase.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/62-titans-entity-free-erase.md) (`feat/titans-entity-free-erase` @ `5e42799`, `APPROVED`, VPS local pending push/sync)
63. [`63-self-localized-any-position.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/63-self-localized-any-position.md) (`feat/self-localized-any-position` @ `c9a4d84`, `APPROVED`, VPS local pending push/sync)

## 5. Active 14-Thread Cluster Roster (Wake #29: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
*(All 14 active top-level workers and all active Host R subagents verified at `runtimeMode: "full-access"`.)*

### Host R (`6/6` slots)
1. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
2. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
3. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)
4. [R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX: Cross-Family Audit of Frozen-Trunk Adapter Recall Breakthrough 7e54e03](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:50a3cf58-cbd3-4faf-b5e6-59b13a180cab)
5. [R-W18-FIX-MLX-OOD-ROUTER: Docs & Unit-Test Remediation of Claude H1/M2-M4/L5-L8 Preserving src/ Freeze 8752320](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b634338c-3834-4af8-bac2-56ac969cc402)
6. [R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION: Final Re-Audit of Docs Remediation 124f657 (Freeze d027727)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a055a2e8-5d5d-46d3-b6ff-5d7fa2636b63)

### VPS (`6/6` slots)
1. [VPS-W18-CODEX-ENTITY-FREE-PRECISION: Familiarity-Gated Entity-Free Titans Conflict Detector Eliminating Novel-Arrival False Flags](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fb11aeb4-570e-407b-b6a6-7dddf54f0dde)
2. [VPS-W18-FIX-16NIGHT-LWF-POWER: Strict Docs-Only Remediation of Claude M1-M2/L1-L3 Preserving Freeze fa48a20](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fc03bff5-c891-406b-bc7d-0e326eb5dccd)
3. [VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC: Strictly Format-Agnostic Low-Memory TemporalWiki Replay Breaking the 25% Floor](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:205d21d4-3bf4-41c6-8bce-46f422c81974)
4. [VPS-W18-CODEX-16NIGHT-HIGHPOWER-N20: 10-Fresh-Seed Confirmatory 16-Night Selective LwF Separation (Zero Seed Reuse)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:60a26010-8cc5-4b50-b0fe-a1845750a5de)
5. [VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE: Order-Sensitive Self-Localized Sleep Breaking Bag-of-Tokens & the 33pp Recall Drop](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2d221697-388d-440e-80a0-8533aa0adc05)
6. [VPS-W18-CODEX-THREE-TIER-UNIFIED-SLEEP: End-to-End 3-Tier Unified CL (Wake Gate + Titans Tier-2 + Selective LwF Tier-3) Under Chatter & Revisions](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4aa2ce6d-04d3-4b66-9f0a-0c618cb18901)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
1. [MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512: Native Metal BPE TemporalWiki dim=128/256/512 Multi-Arch Micro-Replay Scaling](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:60ebc7f80847feb33728ce47326b1d1eb31d5faec2aecdf52ba7a5bac19c2cb7)
2. [MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE: 8-Night Multi-Slot Contrastive Adapter & Per-Seed Disjoint OOD Scaling on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:1d2bb0c7-4f21-4f06-9b5e-f055ef7b9a82)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #30 Priorities
*(Note: right during Wake #29 final ops sync, [`R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX`](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:50a3cf58-cbd3-4faf-b5e6-59b13a180cab) [`21:43:43Z`] and [`R-W18-FIX-MLX-OOD-ROUTER`](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b634338c-3834-4af8-bac2-56ac969cc402) [`21:44:12Z`] transitioned to `completed`, leaving 2 Host R slots queued at the top of Wake #30.)*
1. Harvest finishing Host R re-audit/fixes/audits (`R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX`, `R-W18-FIX-MLX-OOD-ROUTER` -> dispatch final re-audit, `R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION` -> PR Draft `#64`) and VPS docs fix (`VPS-W18-FIX-16NIGHT-LWF-POWER` -> dispatch final re-audit -> PR Draft `#65`+).
2. Harvest finishing Wave 16/18 frontier sprints (`R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`, `R-W16-CODEX-UNIFIED-PAPER-BENCH`, `VPS-W18-CODEX-ENTITY-FREE-PRECISION`, `VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC`, `VPS-W18-CODEX-16NIGHT-HIGHPOWER-N20`, `VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE`, `VPS-W18-CODEX-THREE-TIER-UNIFIED-SLEEP`, `MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512`, `MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE`) and launch cross-family Claude audits (`runtimeMode: "full-access"`) as each completes.
3. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` (then raise interval to `45–60 min` per instructions).
