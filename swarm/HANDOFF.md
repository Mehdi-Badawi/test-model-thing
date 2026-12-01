# TMT Multi-Machine Swarm Handoff (Wake #27)

- **Updated:** `2026-12-01` (Wake #27)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.66 / 15.92 GB` free, `77.0%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, `git push`, or `pgrep -f pytest`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **Full-Access Worker & Subagent Permissions:** Explicitly set `runtimeMode: "full-access"` on every worker launch (`t3_thread_launch` / `create_threads`), delegated task (`delegate_task`), and nested review/audit sub-agent across the authorized fleet. Instruct every launched parent worker to explicitly set `full-access` whenever delegating (a `full-access` device link is separate from a thread's `runtimeMode`). Verify effective `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` / `t3_thread_read` after launch. If a delegation interface defaults to Supervised or cannot set permissions explicitly, launch a standalone worker supporting explicit `full-access` instead of creating a prompting child. Always reconcile existing workers (`t3_thread_list` + `SWARM-BOARD.jsonl`) before relaunching to avoid duplicates, while preserving all project, publication (`origin`-only / never `upstream`), protected-branch, cost, and primary-Mac constraints.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM).

## 3. Wake #27 Harvest Summary (`10` Completed Host R, VPS & MacBook Threads)
### A. Two Completed Cross-Family Audits (`APPROVED WITH RESERVATIONS`)
1. **`R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION`:** **`APPROVED WITH RESERVATIONS`** on `86b02c0` (freeze `d027727`, **`191 passed in 121.96s`** Host R WSL1; `0` Crit, `0` High, `2` Med `M-1` abstract overstates 1-fact-per-seed `5 pp` effect & `88.06%` latest tie / `M-2` ignored JSONs, `4` Low `L-1..L-4`).
2. **`R-AUDIT-CLAUDE-MLX-DIM512`:** **`APPROVED WITH RESERVATIONS`** on `1883b55` (freeze `14f32ca`, **`261 passed in 353.55s`** Host R WSL1; `0` Crit, `0` High, `3` Med `M1` 5 stacked `.local` ancestors & pre-`3080d8b` base / `M2` missing negative detach drift & `run_router` CPU tests / `M3` CLI commands, `4` Low `L1–L4`).

### B. Two Remediations Completed -> Dispatched for Final Re-Audits (`#58`, `#59`)
1. **`R-W16-FIX-MLX-DIM256-8NIGHT`:** Pushed **`6ffee15254df158b464688e6269b6f35e3146eaf`** (`origin/feat/mlx-metal-dim256-8night-rebased`, rebased freeze `a72c2df9c4701acd03511166da3a0e13d6319691` mapped from `7519f31`, code `f834fc5` cleanly stacked on `3080d8b`, noreply author, preserving `30b1762` intact for `MAC-W16`, **`263 passed in 530.34s`** Host R WSL1, Gemini `10/10` & Claude `8/10` sub-reviews) -> `R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT`.
2. **`VPS-W16-FIX-16NIGHT-LWF`:** Local docs-only **`563047b1c05c5a18da092f9dce7620f44c2341e8`** over freeze `2bfe831` (`docs/selective-lwf-16night.md` only, `M1/M2` & `L1–L3/L6` closed, `L4/L5` deferred cleanly, **`197 passed in 1554.95s`** VPS CPU) -> `VPS-REAUDIT-CLAUDE-16NIGHT-LWF`.

### C. Six Completed Wave 16/17 Research Sprints -> Cross-Family Claude Audits Launched
1. **`VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS` (`a87485f`, freeze `0e39ec8`, `133 passed in 166.76s`):** **`Lead-Stratified Micro-Replay`** hit **`67.50%`** T2 unchanged & **`63.33%`** T2 revised at **`30,024 B`** (**`0.76%`** of `Full Sleep KL`) across fresh unseen seeds `99..143` (`0` 8-byte/4-word overlap in `0.27s`; Seed 110 `54.17%` rev; `5.345` unseen BPB tradeoff) -> `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PARETO`.
2. **`VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER` (`fa63545`, freeze `fa48a20`, `199 passed in 1,497.71s`):** 10-seed `(44..144)` N16 Revision **`94.87%`** vs `Online 84.51%` (**`+10.36 [2.09, 18.62]`**), Combined `96.77%` (`+5.08 [1.30, 8.87]`), twice-revised `96.25%` (`154/160`, `+23.75 [-1.08, 48.58]`), `<= 1,172 B`, `EPISODE_BYTES` deduped, `M1` Seed-88 stack discrepancy pinned + CPU determinism regression -> `VPS-AUDIT-CLAUDE-16NIGHT-LWF-POWER`.
3. **`VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS` (`05fa87f`, freeze `be424cd`, `145 passed in 236.14s`):** Exact `start`/`middle`/`end` invariance (`Adaptive` `63.04%` Disjoint N4, `61.82%` Shared N4, `S3 12.50->58.12->53.12%`, `48.87%` F1; `Fixed top-16` & `Top-1/3 Energy` `65.00%` Disjoint N4) & exact combined DF parity (`8.9286%` add / `7.1429%` dedup) -> `VPS-AUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`.
4. **`MAC-W17-CODEX-MLX-OOD-ROUTER-BPE` (`6cf58b0`, freeze `8752320`, `267 passed` Metal):** Contrastive OOD router hit **`0/12` never-seen off-key activations** across `dim=256/512` & `K=2/4`, `100%` precision, `>=96.9%` acc, `24/24` exact `0.0` detach parity; honest adapter recall deficit (`31.2%` K=2 / `35.4%` K=4 vs `81.2%` Online at `dim=512`) -> `R-AUDIT-CLAUDE-MLX-OOD-ROUTER` & `MAC-W17-CODEX-MLX-ADAPTER-RECALL-FIX`.
5. **`MAC-W13-CODEX-MLX-TITANS-METAL` (`690c878`, `225 passed` Metal):** Native chunk checkpointing bounded meta-grad memory with `<= 1e-6` parity across `640` arm-nights & `560` exact `0.0` drift checks (`1.06x` dim=128 / `1.02x` dim=256 N8 speedups, honest `32.19%` dim=256 N8 sequential recall) -> `R-AUDIT-CLAUDE-MLX-TITANS-METAL`.
6. **`VPS-W17-CODEX-ENTITY-FREE-TITANS-ERASE` (`fc707c4`, freeze `fdcbb1a`, `196 passed`):** Strictly entity-free Tier-2 detector reached `60.76%` 4N / `57.39%` 8N F1 (`88.84%` R / `42.39%` P, novel false flags) over `64` rev facts/endpoint across `8` fresh seeds (`0.0` drift across `224` arm-nights, `+3.12 [-4.26, +10.51]` 8N rev CI) -> `VPS-AUDIT-CLAUDE-ENTITY-FREE-TITANS`.

## 4. Staged PR Drafts (`56` total in `swarm/pr-drafts/`)
44. [`44-selective-lwf-8night-revisions.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/44-selective-lwf-8night-revisions.md) (`feat/selective-lwf-8night-revisions` @ `d71bcd5`)
45. [`45-jack-adversarial-importance-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/45-jack-adversarial-importance-gate.md) (`feat/jack-adversarial-importance-gate` @ `14bfdaa`)
46. [`46-jack-distraction-wake-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/46-jack-distraction-wake-gate.md) (`feat/jack-distraction-wake-gate` @ `44f2c3e`)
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

## 5. Active 14-Thread Cluster Roster (Wake #27: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
*(All active top-level workers and active Host R subagents verified at `runtimeMode: "full-access"`.)*

### Host R (`6/6` slots)
1. [R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT: Final Re-Audit of Rebased 8-Night & Multi-Slot Router 6ffee15](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0c8ea012c8b34a18d15cf367478dea71cbc1b849fb2893413128284e1fc1c187)
2. [R-AUDIT-CLAUDE-MLX-OOD-ROUTER: Cross-Family Audit of Contrastive OOD Multi-Slot Router 6cf58b0](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e4d839b9e3edede50fbf828da04c3e1e09c8dad1d066062b7e227e6f51a33c18)
3. [R-AUDIT-CLAUDE-MLX-TITANS-METAL: Cross-Family Audit of Metal Compiled Titans & 8N Sleep 690c878](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d7dc53de3ca9de764464a8438ce7af017fa3b38ae79d14a28daedf0872557da2)
4. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
5. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
6. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)

### VPS (`6/6` slots — note `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` finished right at `21:15Z`, queued for Wake #28 harvest/refill)
1. [VPS-REAUDIT-CLAUDE-DISTRACTION-BPE: Final Re-Audit of Docs & Script Remediation f990f07 (Freeze 2fbb764)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:004be81d0d4907f17076d3fc13e035695d0c0082cabe5d82e716fdf533a46c98)
2. [VPS-REAUDIT-CLAUDE-16NIGHT-LWF: Final Re-Audit of Docs Remediation 563047b (Freeze 2bfe831)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:835e6fc9e8d70eaf619cd697c193841ac79df7c80574d7d1f87cea93526b044d)
3. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PARETO: Cross-Family Audit of Micro-Replay Pareto a87485f (Freeze 0e39ec8)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:d896a1b3c38ba0ceaf5f1c198b5d9a0511f4911c86d8dc11b0764fead0b592a8)
4. [VPS-AUDIT-CLAUDE-16NIGHT-LWF-POWER: Cross-Family Audit of 10-Seed 16-Night Selective LwF fa63545](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:653740075c001be453de0e013ab26171a3b381e03ef1b86fb8838cee10339d1c)
5. [VPS-AUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS: Cross-Family Audit of Arbitrary-Position Self-Localization 05fa87f](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:2865de5c95e9c0cb38928206530c9e6b646e95ca96f5c8e671b0d6dd9dddb082)
6. [VPS-AUDIT-CLAUDE-ENTITY-FREE-TITANS: Cross-Family Audit of Entity-Free Titans Conflict Detector fc707c4](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:f76eee646f20e02e6efea4a605c1777e3d1054854b0afe0a9e97b1fb1cefd65b)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
1. [MAC-W17-CODEX-MLX-ADAPTER-RECALL-FIX: Closing the Frozen-Trunk Multi-Slot Adapter Recall Deficit on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:34a2a95bfd6fa3c7832a44ce0d9e2e4ba267115dd1bddd3d54bf1a4d0cca9f47)
2. [MAC-W17-CODEX-MLX-TEMPORAL-WIKI-DIM512: Native Metal BPE TemporalWiki dim=128/256/512 Multi-Arch Micro-Replay Scaling](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:60ebc7f80847feb33728ce47326b1d1eb31d5faec2aecdf52ba7a5bac19c2cb7)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #28 Priorities
1. Harvest `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` -> stage PR Draft `#57`, `VPS-REAUDIT-CLAUDE-16NIGHT-LWF` -> `#58`, `R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT` -> `#59`.
2. Harvest pending Wave 16/17 Claude audits (`R-AUDIT-CLAUDE-MLX-OOD-ROUTER`, `R-AUDIT-CLAUDE-MLX-TITANS-METAL`, `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PARETO`, `VPS-AUDIT-CLAUDE-16NIGHT-LWF-POWER`, `VPS-AUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`, `VPS-AUDIT-CLAUDE-ENTITY-FREE-TITANS`), remediate any findings cleanly, and address approved-with-reservations items on `feat/titans-conflict-erase-ablation` & `feat/mlx-metal-dim512-router-bpe` if desired.
3. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
