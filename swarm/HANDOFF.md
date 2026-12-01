# TMT Multi-Machine Swarm Handoff (Wake #28)

- **Updated:** `2026-12-01` (Wake #28)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.89 / 15.92 GB` free, `75.6%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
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

## 3. Wake #28 Harvest & Dispatch Summary (`14` Completed / `4` Staged PR Drafts `#57–#60` / `9` Launches + `1` Unblocked)
### A. Three Cleared Final Re-Audits & One Audited Metal Release -> Staged PR Drafts `#57–#60`
1. **PR Draft `#57` (`APPROVED`):** `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` cleared `feat/jack-distraction-bpe-prose` (`f990f07` over freeze `2fbb764`, `0` blocking / `0` reservations / `0` nits, `102 passed in 336.11s (0:05:36)` VPS CPU).
2. **PR Draft `#58` (`APPROVED WITH RESERVATIONS`):** `R-AUDIT-CLAUDE-MLX-TITANS-METAL` audited `origin/feat/mlx-metal-titans-multisession` (`690c878`, `0` Crit / `0` High / `0` Med / `4` Low `L1` pythonpath / `L2` `b44d974` & `8a79fa5` `.local` squash note / `L3` labels & `3.9e-6` NLL / `L4` compact JSON, `203 passed, 22 skipped [Metal] in 369.90s` Host R WSL1 / `225 passed in 50.17s` Metal GPU).
3. **PR Draft `#59` (`APPROVED`):** `R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT` cleared `origin/feat/mlx-metal-dim256-8night-rebased` (`6ffee15`, rebased freeze `a72c2df` on `3080d8b`, `0` Crit/High/Med/Low, `263 passed in 708.43s (0:11:48)` Host R WSL1).
4. **PR Draft `#60` (`APPROVED`):** `VPS-REAUDIT-CLAUDE-16NIGHT-LWF` cleared `feat/selective-lwf-16night-horizon` (`563047b` over freeze `2bfe831`, `0` important / `0` minor findings, `197 passed in 648.48s (0:10:48)` VPS CPU).

### B. Five Completed Cross-Family Audits (`APPROVED WITH RESERVATIONS`) -> Remediated in Wake #28
1. **`VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PARETO`:** `0` Crit/High, `3` Med (`M1` `0.76%` logit-KL denominator vs `~4x` CE-only `~130 kB`, `M2` benchmark-format-specific & `~60%` arrival replacement, `M3` `dev.jsonl` pre-freeze start), `3` Low (`L4–L6`), `133 passed in 211.10s`. Remediated cleanly in `VPS-W18-FIX-TEMPORAL-WIKI-PARETO` (`d7b2c1c`, `133 passed in 189.41s`) -> final Claude re-audit `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO` + Wave 18 format-agnostic sprint `VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC`.
2. **`VPS-AUDIT-CLAUDE-ENTITY-FREE-TITANS`:** `0` Crit/High, `1` Med (`M1` no active `beta>0` helped on dev, `beta=0` excluded), `3` Low (`L1–L3`), `196 passed in 70.03s`. Remediated cleanly in `VPS-W18-FIX-ENTITY-FREE-TITANS` (`5e42799`, `196 passed in 75.07s`) -> final Claude re-audit `VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS` + Wave 18 familiarity+mismatch solver `VPS-W18-CODEX-ENTITY-FREE-PRECISION`.
3. **`VPS-AUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`:** `0` Crit/High, `2` Med (`M1` bag-of-tokens identity vs NL & matched-vocab pretrained gate, `M2` `60%` target context, `Fixed top-16` parity, `~28 vs ~40` DF drift-recall tradeoff), `3` Low (`L3–L5`), `145 passed in 161.11s`. Remediated cleanly in `VPS-W18-FIX-SELF-LOCALIZED-ANYPOS` (`c9a4d84`, `145 passed in 151.22s`) -> final Claude re-audit `VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`.
4. **`VPS-AUDIT-CLAUDE-16NIGHT-LWF-POWER`:** `0` Crit/High, `2` Med (`M1` fresh-5 `99..144` CIs all span `0` vs pooled 10-seed cohort, `M2` dev tie-break at `-0.0834` with no positive twice-rev lower bound), `3` Low (`L1–L3`), `199 passed in 704.63s` -> docs-only remediation `VPS-W18-FIX-16NIGHT-LWF-POWER`.
5. **`R-AUDIT-CLAUDE-MLX-OOD-ROUTER`:** `0` Crit, `1` High (`H1` `never_seen` fixed `{w,x,y,z}` across seeds & Seed-11 diagnostic), `3` Med (`M2` `warmup_only == negatives`, `M3` no negative drift test, `M4` base-negative orthogonality), `4` Low (`L5–L8`), `264 passed, 3 skipped [Metal] in 748.35s` Host R CPU -> docs + test remediation preserving `src/` freeze `8752320` in `R-W18-FIX-MLX-OOD-ROUTER`.
- *(Also dispatched `R-W18-FIX-TITANS-ERASE-ABLATION` over `86b02c0` closing `R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION` `M-1/M-2` & `L-1..L-4`.)*

### C. Completed Metal GPU Breakthrough & MacBook Air Unblock (`2` Threads)
1. **`MAC-W17-CODEX-MLX-ADAPTER-RECALL-FIX`:** Pushed **`7e54e03daa58cf8e2bc2188c71d009f237f9f262`** (`origin/feat/mlx-metal-adapter-recall-fix`, freeze `f3a404816f16c1022505a4b5ad5b0083d9e10091`, **`283 passed`** pre- & post-run Metal GPU): solved frozen-trunk recall via contrastive readout + fact-position weighting + `4x` budget (`64` updates / `16,384` targets/arm), achieving **`93.75%–100%` new and updated recall on every `(dim=256/512 x K=2/4)` config** across `(132, 143, 154)`, rejecting **`16/16` disjoint byte names** per run (reused across configs; `1/32` dim=512 route miss disclosed), and preserving **`0.0` exact detach parity** (`0/34` competing Metal samples) -> Claude audit `R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX` + Wave 18 8-night scaling sprint `MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE`.
2. **`MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512`:** Unblocked corpus prompt (answered `"Use a clearly labeled synthetic corpus"`, directed to use globally fresh seeds `(198, 209, 220)` and compare both format-informed Micro-Replay [vs KL & CE-only denominators] + format-agnostic Hybrid/Rolling LwF).

## 4. Staged PR Drafts (`60` total in `swarm/pr-drafts/`)
47. [`47-self-localized-shared-vocab.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/47-self-localized-shared-vocab.md) (`feat/self-localized-shared-vocab` @ `e24bd33`, VPS local pending push/sync)
48. [`48-titans-fast-kernel-bench.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/48-titans-fast-kernel-bench.md) (`feat/titans-fast-kernel-bench` @ `f999b2c`)
49. [`49-selective-lwf-beat-online.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/49-selective-lwf-beat-online.md) (`feat/selective-lwf-beat-online` @ `9d0bbac`)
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

## 5. Active 14-Thread Cluster Roster (Wake #28: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
*(All 14 active top-level workers and active Host R subagents verified at `runtimeMode: "full-access"`.)*

### Host R (`6/6` slots)
1. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
2. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
3. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)
4. [R-W18-FIX-TITANS-ERASE-ABLATION: Strict Docs-Only Remediation of Claude M-1/M-2/L-1..L-4 Preserving Freeze d027727](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d7812e47-029e-4c7f-ba03-a402ee1598ed)
5. [R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX: Cross-Family Audit of Frozen-Trunk Adapter Recall Breakthrough 7e54e03](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:50a3cf58-cbd3-4faf-b5e6-59b13a180cab)
6. [R-W18-FIX-MLX-OOD-ROUTER: Docs & Unit-Test Remediation of Claude H1/M2-M4/L5-L8 Preserving src/ Freeze 8752320](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b634338c-3834-4af8-bac2-56ac969cc402)

### VPS (`6/6` slots)
1. [VPS-W18-CODEX-ENTITY-FREE-PRECISION: Familiarity-Gated Entity-Free Titans Conflict Detector Eliminating Novel-Arrival False Flags](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fb11aeb4-570e-407b-b6a6-7dddf54f0dde)
2. [VPS-W18-FIX-16NIGHT-LWF-POWER: Strict Docs-Only Remediation of Claude M1-M2/L1-L3 Preserving Freeze fa48a20](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fc03bff5-c891-406b-bc7d-0e326eb5dccd)
3. [VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO: Final Re-Audit of Docs Remediation d7b2c1c (Freeze 0e39ec8)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:052306bd-c226-4878-a5bf-d0200f7ff43c)
4. [VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS: Final Re-Audit of Docs Remediation 5e42799 (Freeze fdcbb1a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:25a16cb9-c7a5-4f71-b009-e601cb74df7c)
5. [VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS: Final Re-Audit of Docs Remediation c9a4d84 (Freeze be424cd)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c90acc45-76a7-4575-b22a-3846bbbea78e)
6. [VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC: Strictly Format-Agnostic Low-Memory TemporalWiki Replay Breaking the 25% Floor](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:205d21d4-3bf4-41c6-8bce-46f422c81974)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
1. [MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512: Native Metal BPE TemporalWiki dim=128/256/512 Multi-Arch Micro-Replay Scaling](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:60ebc7f80847feb33728ce47326b1d1eb31d5faec2aecdf52ba7a5bac19c2cb7)
2. [MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE: 8-Night Multi-Slot Contrastive Adapter & Per-Seed Disjoint OOD Scaling on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:1d2bb0c7-4f21-4f06-9b5e-f055ef7b9a82)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #29 Priorities
1. Harvest finishing VPS Claude re-audits (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO` -> PR Draft `#61`, `VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS` -> `#62`, `VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS` -> `#63`), plus `VPS-W18-FIX-16NIGHT-LWF-POWER` (dispatch final re-audit) and Host R remediations/audits (`R-W18-FIX-TITANS-ERASE-ABLATION`, `R-W18-FIX-MLX-OOD-ROUTER`, `R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX` -> PR Draft `#64`+ / follow-ups).
2. Harvest long-running Wave 16/18 frontier sprints (`R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`, `R-W16-CODEX-UNIFIED-PAPER-BENCH`, `VPS-W18-CODEX-ENTITY-FREE-PRECISION`, `VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC`, `MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512`, `MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE`) and launch cross-family Claude audits (`runtimeMode: "full-access"`) as each completes.
3. Also note docs-only remediation for `R-AUDIT-CLAUDE-MLX-DIM512` (`1883b55`) if Host R slots open and higher-priority frontier sprints are covered.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
