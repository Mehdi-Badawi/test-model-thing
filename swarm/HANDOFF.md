# TMT Multi-Machine Swarm Handoff (Wake #31)

- **Updated:** `2026-12-01` (Wake #31)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.68 / 15.92 GB` free, `76.9%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `4 / 6` (`2` fast audit completions open for Wake #32 fixes) | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (add `PYTHONPATH=./src:.` if testing modules importing `scripts.*`) |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, `git push`, or `pgrep -f pytest`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; use **`gpt-6.1-terra`** (`reasoningEffort: "xhigh"`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **Full-Access Worker & Subagent Permissions:** Explicitly set `runtimeMode: "full-access"` on every worker launch (`t3_thread_launch` / `create_threads`), delegated task (`delegate_task`), and nested review/audit sub-agent across the authorized fleet. Instruct every launched parent worker explicitly to set `runtimeMode: "full-access"` whenever delegating (a `full-access` device link is separate from a thread's `runtimeMode`) AND **NEVER spawn `claude-fable-5-2`, `opencode`, or custom Antigravity subagents** — use `claude-sonnet-5-5` or work directly. Verify effective `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` after launch. Reconcile existing workers (`t3_thread_list` + `SWARM-BOARD.jsonl`) before relaunching to avoid duplicates.
- **Model Rules:** **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; **`gpt-6.1-terra`** (`reasoningEffort`) on MacBook Air; `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7` for audits (never `gemini-4-hydrogen` on long Host R pytest).
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM). Never write and execute a `.ps1` script in the same parallel tool batch.

## 3. Wake #31 Harvest & Dispatch Summary (`9` Completed / `1` Staged PR Draft `#65` / `8` Launched -> `12` Running Active)
### A. Cleared Final Re-Audit -> Staged PR Draft `#65`
1. **PR Draft `#65` (`APPROVED WITH RESERVATIONS`, `0` Crit/High/Med, `1` Low wording nit):** `R-REAUDIT-CLAUDE-MLX-OOD-ROUTER` cleared `origin/feat/mlx-metal-ood-router-bpe` (`6846c3a966f70e51f18d62ee9348cd3d26369538` over `src/` freeze `8752320ecaa57ff1049e79d082c62cc7bd479161`, all `8/8` findings `H1/M2-M4/L5-L8` closed, **`266 passed, 3 skipped [Metal], 0 failed in 178.04s`** Host R WSL1; remediation `300.24s`; `1` Low nit noting sibling commits `7519f31, 30b1762`).

### B. Completed Remediations, Frontier Sprints & Cross-Family Audits (`8` More)
1. **`R-W18-FIX-MLX-ADAPTER-RECALL-FIX`:** Fast-forward pushed `a9b7cd3cbe283d72a70a38e5fa175c57ab62bec2` to `origin/feat/mlx-metal-adapter-recall-fix` (`docs/mlx-metal-adapter-recall-fix.md` + `test/runtime/test_metal_ood.py` only, `src/` freeze `f3a4048` intact, **`281 passed, 12 skipped [Metal], 0 failed in 202.33s`** Host R WSL1) -> dispatched final re-audit `R-REAUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX`.
2. **`R-AUDIT-CLAUDE-UNIFIED-CL-V3`:** `APPROVED WITH RESERVATIONS` on `origin/feat/integrated-cl-suite-v3-8night` (`9a9ac9f`, freeze `00519e5`, **`260 passed in 151.87s`**, `0` Crit/High, `1` Med `M1` combined `cl-suite-v3.json` hash lacks merge script, `4` Low `L1–L4`) -> dispatched docs-only fix `R-W19-FIX-UNIFIED-CL-V3`.
3. **`R-AUDIT-CLAUDE-MLX-ADAPTER-8NIGHT`:** `APPROVED WITH RESERVATIONS` on `origin/feat/mlx-metal-adapter-8night-scale` (`bfd5a5e`, freeze `3b57c5c`, **`277 passed, 14 skipped [Metal], 0 failed in 257.39s`**, `0` Crit/High, `2` Med `M1` unmatched baseline tuning / `M2` `Save`-only enrollment drops `Read` training rows, `5` Low `L1–L5`) -> dispatched fix `R-W19-FIX-MLX-ADAPTER-8NIGHT`.
4. **`R-AUDIT-CLAUDE-R10-CONTENT-GATE`:** `APPROVED WITH RESERVATIONS` on `origin/feat/jack-r10-content-gate` (`0601fb5`, freeze `35533a8`, **`110 passed in 270.44s`**, `0` Crit/High, `2` Med `M1` Seed-55 Hard `10x` stable forgetting `97.5%->67.5%` / `M2` Mixed fixed-answer chatter leak `7–38/720` & `50%` novel drop vs `R9`, `5` Low `L1–L5`) -> ready for Wake #32 fix `R-W19-FIX-R10-CONTENT-GATE`.
5. **`R-AUDIT-CLAUDE-BPE-PROSE-STRONG`:** `APPROVED WITH RESERVATIONS` on `origin/feat/jack-bpe-prose-strong-base` (`3291c3c`, freeze `d15fa59`, **`110 passed in 220.79s`**, `0` Crit/High, `2` Med `M1` conflict gate validated only on construction / `M2` `n=3` seeds & `1.0078` mean vs median `0.9979`, `5` Low `L3–L7`) -> ready for Wake #32 fix `R-W19-FIX-BPE-PROSE-STRONG`.
6. **`VPS-AUDIT-CLAUDE-THREE-TIER-UNIFIED`:** `APPROVED WITH RESERVATIONS` on local `feat/three-tier-unified-cl` (`7337709`, freeze `5bf48b2`, **`201 passed, 0 failed, 0 skipped in 99.81s`**, `0` Crit/High, `2` Med `M1` Wake Gate fit on same generator at `87.5%` ceiling / `M2` `5/6` arms saturate near `100%`, `5` Low `L1–L5`) -> dispatched docs-only fix `VPS-W19-FIX-THREE-TIER-UNIFIED`.
7. **`VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC`:** Local `fbaca61c` (`freeze 1fa8e1f9`, **`139 passed in 427.98s`** VPS CPU): `Salience Micro-Replay` cleared BOTH T2 gates on `5/5` fresh seeds `(154..198)` at **`83.96%` unchanged / `70.62%` revised** with **`17,955 B`** peak (`13.846%` CE-only / `28.484%` compact-CE / `0.457%` Full Sleep KL; `5.570` unseen BPB tradeoff) -> dispatched `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC`.
8. **`VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE`:** Local `043c5e32` (`freeze 0de11857`, **`154 passed in 329.81s`** VPS CPU): `M1` order-reversing test & exact DF parity passed; `M2` honestly open (`100%` N4 recall / `0.0` drift tie across Wake salience, Energy, DF & Oracle via one-hot routing) -> dispatched `VPS-AUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE`.

## 4. Staged PR Drafts (`65` total in `swarm/pr-drafts/`)
58. [`58-mlx-metal-titans-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/58-mlx-metal-titans-multisession.md) (`feat/mlx-metal-titans-multisession` @ `690c878`, `APPROVED WITH RESERVATIONS`)
59. [`59-mlx-metal-dim256-8night-rebased.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/59-mlx-metal-dim256-8night-rebased.md) (`feat/mlx-metal-dim256-8night-rebased` @ `6ffee15`, `APPROVED`)
60. [`60-selective-lwf-16night-horizon.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/60-selective-lwf-16night-horizon.md) (`feat/selective-lwf-16night-horizon` @ `563047b`, `APPROVED`, VPS local pending push/sync)
61. [`61-temporal-wiki-retention-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/61-temporal-wiki-retention-pareto.md) (`feat/temporal-wiki-retention-pareto` @ `d7b2c1c`, `APPROVED`, VPS local pending push/sync)
62. [`62-titans-entity-free-erase.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/62-titans-entity-free-erase.md) (`feat/titans-entity-free-erase` @ `5e42799`, `APPROVED`, VPS local pending push/sync)
63. [`63-self-localized-any-position.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/63-self-localized-any-position.md) (`feat/self-localized-any-position` @ `c9a4d84`, `APPROVED`, VPS local pending push/sync)
64. [`64-titans-conflict-erase-ablation.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/64-titans-conflict-erase-ablation.md) (`feat/titans-conflict-erase-ablation` @ `124f657`, `APPROVED`)
65. [`65-mlx-metal-ood-router-bpe.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/65-mlx-metal-ood-router-bpe.md) (`feat/mlx-metal-ood-router-bpe` @ `6846c3a`, `APPROVED WITH RESERVATIONS`, `0` Crit/High/Med, `1` Low wording nit)

## 5. Active 12-Thread Cluster Roster (Wake #31: 4/6 Host R + 6/6 VPS + 2/2 MacBook Air + 0 Host L)
*(All 12 active top-level workers verified at `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)`.)*

### Host R (`4/6` active — `2` slots open from fast R10 & BPE-Strong audits)
1. [R-REAUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX: Final Re-Audit of Docs & Test Remediation a9b7cd3 (src/ Freeze f3a4048)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:5566758fe402d63c8c5afd969ad35f7f35f15b4e1a5cd3020189e4311510e914)
2. [R-AUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512: Cross-Family Audit of Metal BPE TemporalWiki Scaling e91088a](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7f6fa7d4ffc0876ebd4673bfa8daf28ac450e25f8626e679cf78c1829fc974b5)
3. [R-W19-FIX-UNIFIED-CL-V3: Strict Docs-Only Remediation of Claude M1/L1-L4 Preserving Freeze 00519e5](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9efc231a31a6bee262f8edd93d308db5df0c549872f8e89c9efa42fb49f13535)
4. [R-W19-FIX-MLX-ADAPTER-8NIGHT: Docs & CPU Unit-Test Remediation of Claude M1-M2/L1-L5 Preserving src/ Freeze 3b57c5c](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4bd80008011bc1099b15ceabe16aa28418d4ee2ecf07bbee84b145c0f8697d18)

### VPS (`6/6` slots)
1. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC: Cross-Family Audit of Salience Micro-Replay fbaca61](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:2be2e6e79e3f183522a00beeedbfb134e4ee374e795b1e5d719094d048ffdfa7)
2. [VPS-AUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE: Cross-Family Audit of Order-Sensitive Self-Localized Sleep 043c5e3](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:d68e0db247ce99f4f95ecd2c3ccbbd8cd6fe4c4aaae42a33339ceffe1e7b146d)
3. [VPS-W19-FIX-ENTITY-FREE-PRECISION: Docs & Unit-Test Remediation of Claude M1/L1-L4 Preserving src/ Freeze 64087cd](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5ad2b8cc632a81a0cf86241d45add8ecd9a30c3ad0bf77434ee583cfeadbf434)
4. [VPS-W19-FIX-THREE-TIER-UNIFIED: Strict Docs-Only Remediation of Claude M1-M2/L1-L5 Preserving Freeze 5bf48b2](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:fd15de124e739a04b7d0ea580009ad7229ded0f0b5ab1b2f2abdfa3878f680ff)
5. [VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER: Final Re-Audit of Docs Remediation 467a7a3 (Freeze fa48a20)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:0877e7b1dc7ce08e4d6b7d435fcf701df972f89826a4315e793d08519a5fa069)
6. [VPS-W18-CODEX-16NIGHT-HIGHPOWER-N20: 10-Fresh-Seed Confirmatory 16-Night Selective LwF Separation (Zero Seed Reuse)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:60a26010-8cc5-4b50-b0fe-a1845750a5de)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
1. [MAC-W19-CODEX-MLX-TRAINED-OOD-8NIGHT-FIX: Trained-Embedding OOD Router, Read-Query Coverage & Fairly Tuned 8-Night Scaling on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:1ab919d94f458b4bab1f5cef59ed78a3fd90a76071e581cff93c425a4b291fca)
2. [MAC-W19-CODEX-MLX-TEMPORAL-WIKI-STRONG-BPE: Strong-T0/T1 Non-Degenerate Metal BPE TemporalWiki dim=256/512 Scaling](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:309adecbf942533f73695bdb191fc69fb32f26f3f1c94fd25f79f1f3e63fb5d2)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #32 Priorities
1. **Immediate Host R Refills (`2` slots open right now):**
   - Launch `R-W19-FIX-R10-CONTENT-GATE` on `origin/feat/jack-r10-content-gate` (`0601fb5`, freeze `35533a8`) closing Claude `M1–M2` & `L1–L5` (Seed-55 forgetting callout, Mixed fixed-answer chatter leak & 50% novel drop, wrapper/wording alignment, positive leaky-gate note).
   - Launch `R-W19-FIX-BPE-PROSE-STRONG` on `origin/feat/jack-bpe-prose-strong-base` (`3291c3c`, freeze `d15fa59`) closing Claude `M1–M2` & `L3–L7` (construction-only validation scope, n=3 / replay unchanged-NLL IFR caveat, word-level tokenizer disclosure).
2. **Harvest Completing Re-Audits & Remediations -> PR Drafts `#66`+:** `R-REAUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX`, `VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER`, `R-W19-FIX-UNIFIED-CL-V3`, `R-W19-FIX-MLX-ADAPTER-8NIGHT`, `VPS-W19-FIX-ENTITY-FREE-PRECISION`, `VPS-W19-FIX-THREE-TIER-UNIFIED`, `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC`, `VPS-AUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE`, `R-AUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512`.
3. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` (then raise interval to `45–60 min` per instructions).
