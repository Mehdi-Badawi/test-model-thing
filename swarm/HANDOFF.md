# TMT Multi-Machine Swarm Handoff (Wake #26)

- **Updated:** `2026-12-01` (Wake #26)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.76 / 15.92 GB` free, `76.4%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **Full-Access Worker & Subagent Permissions:** Explicitly set `runtimeMode: "full-access"` on every worker launch (`t3_thread_launch` / `create_threads`), delegated task (`delegate_task`), and nested review/audit sub-agent across the authorized fleet. Instruct every launched parent worker to explicitly set `full-access` whenever delegating (a `full-access` device link is separate from a thread's `runtimeMode`). Verify effective `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` / `t3_thread_read` after launch. If a delegation interface defaults to Supervised or cannot set permissions explicitly, launch a standalone worker supporting explicit `full-access` instead of creating a prompting child. Always reconcile existing workers (`t3_thread_list` + `SWARM-BOARD.jsonl`) before relaunching to avoid duplicates, while preserving all project, publication (`origin`-only / never `upstream`), protected-branch, cost, and primary-Mac constraints.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM).

## 3. Wake #26 Harvest Summary (`4` Completed Host R, VPS & MacBook Threads)
### A. Two Final Re-Audits Cleared -> Staged PR Drafts `#55`–`#56` (`56` Total Staged)
1. **`R-REAUDIT-CLAUDE-MLX-DIM256` -> PR Draft `#55`:** **`APPROVED WITH RESERVATIONS`** (`3080d8bd8aaaccb3bfbba7a6ec57e25916432cd6`, `+89/-21` vs `e50a855` preserving all 84 table lines verbatim, **`253 passed in 523.06s (0:08:43)`** Host R WSL1 CPU; `0` Crit/High/Med, `1` documented Low condition to squash/rebase `84cfb17..e50a855` onto noreply identity before public/upstream PR; pushed on `origin`).
2. **`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0` -> PR Draft `#56`:** **`APPROVED`** (`8955da19ac3fd6cb198f95a37f1b52d9e517fa68`, docs-only `+210` in `docs/temporal-wiki-strong-t0.md` over freeze `4af70c4`, `6/6` findings closed / `0` new findings, **`132 passed in 189.45s (0:03:09)`** VPS CPU; VPS local pending push/sync).

### B. Two Wave 16 Frontier Sprints Completed -> Audited & Attacked in Wave 17
1. **`R-W16-CODEX-TITANS-ERASE-ABLATION` (`mcp:af253135-3c23-43e4-9a97-f15f37009078`):** Pushed **`86b02c075f66130d00c9fde8a5c178419379809f`** (freeze `d027727e5ce2dcee28d442776b57c049e87fc50f`, base `f999b2c`, docs-only post-freeze, noreply author, **`191 passed in 161.36s`** / `96.01s` pre-freeze Host R WSL1 CPU): Tier-2 value-prediction mismatch detector achieved **`97.9%` 8N F1** vs `66.7%` `seen_ids` under unchanged-repeat stress (`M1`); matched 4-arm `M=0` ablation at `beta=1.0` (`8N rev 90.00% Erase+mask` vs `85.00% Mask only / Erase only` vs `80.00% Scoped KL`, `88.06%` latest tie; `M2`); direct-read Wake teacher raised Seed 88 Wake `38.28% -> 70.31%` (`M3`) -> Claude audit `R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION` + Wave 17 entity-free high-power sprint `VPS-W17-CODEX-ENTITY-FREE-TITANS-ERASE`.
2. **`MAC-W16-CODEX-MLX-DIM512-SCALE` (`mcp:f98624e9-963e-4227-8268-0689d323ad74`):** Pushed **`1883b55048a561eb493371f04c2ec03facad688b`** (freeze `14f32caef5c27e1095a4cfdacce831e7847188d4`, base `30b1762`, docs-only post-freeze, noreply author, **`261 passed in 137.68s (0:02:17)`** Apple Silicon Metal `Device(gpu, 0)`): `dim=512` (`3.36M–3.44M` params, `2.44%` spread) 3-seed `(99, 110, 121)` curve + exact `0.0` detach parity + lookup-free contextual prototype router (`95.8–100%` seen/template precision vs honest **`58.3%` `7/12` never-seen off-key false activation**; competing Metal process in `206/214` matrix & `34/34` router samples) -> Claude audit `R-AUDIT-CLAUDE-MLX-DIM512` + Wave 17 OOD-calibrated router sprint `MAC-W17-CODEX-MLX-OOD-ROUTER-BPE`.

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
*(Drafts `01`–`43` remain listed in Wake #22 / `swarm/pr-drafts/`.)*

## 5. Active 14-Thread Cluster Roster (Wake #26: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION: Cross-Family Audit of Titans Conflict-Erase Ablation 86b02c0](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:acbc96346ad1de55d1b58382c463392da582b88582aa1f18bcd1a732459759b0)
2. [R-AUDIT-CLAUDE-MLX-DIM512: Cross-Family Audit of Metal dim=512 Scaling & Prototype Router 1883b55](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:944a5af2f65acc545458d99c16a371a91a87586064ce8114a4437e9d2013f869)
3. [R-W16-FIX-MLX-DIM256-8NIGHT: Rebase onto 3080d8b & Remediate Claude H1/H2/M1-M2/L1-L5](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a09c89c27d29bde07c2cde61298f2300330de2a3930241ce3d8293629b95786d)
4. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
5. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
6. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)

### VPS (`6/6` slots)
1. [VPS-REAUDIT-CLAUDE-DISTRACTION-BPE: Final Re-Audit of Docs & Script Remediation f990f07 (Freeze 2fbb764)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:004be81d0d4907f17076d3fc13e035695d0c0082cabe5d82e716fdf533a46c98)
2. [VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS: Arbitrary-Position Entity Self-Localization with Context-Matched DF & Strong N4 Accuracy](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:610eeb88-ae92-4c73-91f6-326ec6e9f4e7)
3. [VPS-W16-FIX-16NIGHT-LWF: Docs-Only Remediation of Claude M1/M2 & L1-L6 Preserving Freeze 2bfe831](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4b6c4a44-086c-4b2b-8f86-87915e6ae4be)
4. [VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS: Low-Peak TemporalWiki Breaking the 25% Unchanged Floor on Fresh Seeds (99..143)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d59db392-09c3-4ce9-b3a0-a8a2bd0b0b94)
5. [VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER: Pin Seed-88 Nondeterminism & 10-Seed High-Power 16-Night Selective LwF Evaluation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:bd1babbf-e9f4-4ef1-8982-32aa1b643931)
6. [VPS-W17-CODEX-ENTITY-FREE-TITANS-ERASE: Entity-Free Content-Addressed Titans Conflict Detector & High-Power 8N Ablation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:81eabdc96c159df4a2c06b86aabccb3fc697ca448562ffe3e36a881bb2a385cf)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W17-CODEX-MLX-OOD-ROUTER-BPE: OOD-Calibrated Multi-Slot Router & Active-Slot Gradient Norm on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:99b52c3bfe487a6341f71f2b225bf469ca2f47372ad1b4ee48beec01a092c1f1) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #27 Priorities
1. Harvest `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` -> stage PR Draft `#57`, `VPS-W16-FIX-16NIGHT-LWF` -> final Claude re-audit (`#58`), and `R-W16-FIX-MLX-DIM256-8NIGHT` -> final Claude re-audit on `feat/mlx-metal-dim256-8night-rebased` (`#59`).
2. Harvest Claude audits (`R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION`, `R-AUDIT-CLAUDE-MLX-DIM512`) and remaining Wave 16/17 frontier sprints (`R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`, `R-W16-CODEX-UNIFIED-PAPER-BENCH`, `VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS`, `VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`, `VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER`, `VPS-W17-CODEX-ENTITY-FREE-TITANS-ERASE`, `MAC-W13-CODEX-MLX-TITANS-METAL`, `MAC-W17-CODEX-MLX-OOD-ROUTER-BPE`).
3. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
