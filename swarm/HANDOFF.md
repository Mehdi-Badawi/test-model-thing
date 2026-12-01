# TMT Multi-Machine Swarm Handoff (Wake #24)

- **Updated:** `2026-12-01` (Wake #24)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.67 / 15.92 GB` free, `76.9%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM).

## 3. Wake #24 Harvest Summary (`7` Completed Host R, VPS & MacBook Threads)
### A. Four Final Re-Audits Cleared -> Staged PR Drafts `#51`–`#54` (`54` Total Staged)
1. **`VPS-REAUDIT-CLAUDE-TITANS-CONFLICT-8N` -> PR Draft `#51`:** **`APPROVED`** (`f6d952c`, freeze `0bfb06d`, docs-only `+70/-9`, `194 passed in 104.55s` VPS CPU, ALL `M1–M3` & `L1–L4` closed, 1 non-blocking `S5/S7` nit; local VPS branch pending push/sync).
2. **`VPS-REAUDIT-CLAUDE-3TIER-CAPACITY` -> PR Draft `#52`:** **`APPROVED`** (`865b518`, freeze `9724a11`, docs-only `+250/-3`, `173 passed in 80.8s` VPS CPU, **`0` findings remain**, ALL `M1` & `L1–L4` closed; local VPS branch pending push/sync).
3. **`R-REAUDIT-CLAUDE-R9-UNIFIED-GATE` -> PR Draft `#53`:** **`APPROVED WITH RESERVATIONS`** (`d947863`, freeze `2860880`, docs-only `+165/-28`, `105 passed in 192.35s` Host R WSL1, `0` blockers, live `git archive 14bfdaa` golden trace verified; pushed on `origin`).
4. **`R-REAUDIT-CLAUDE-TEMPORAL-WIKI-128` -> PR Draft `#54`:** **`APPROVED WITH RESERVATIONS`** (`dd56c45`, zero `src/test` edits vs freeze `d339dd8`, `239 passed in 109.49s` Host R WSL1, all `4` dev scores recomputed identically from `36`-row dev JSONL, `0` blockers; pushed on `origin`).

### B. Two VPS Audits Requiring Docs Fix + Fresh-Seed Frontier (`M-a/M-b`, `M1/M2`)
1. **`VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0`:** **`APPROVED WITH RESERVATIONS`** on `c4827ea` (freeze `4af70c4`, `132 passed in 234.98s` VPS CPU, `24` templates & `8.36%` memory peak verified, `0` Crit/High, `2` Med `M-a` reused seeds `44..88` & `M-b` `Streaming Hybrid` `25.00%` / `Selective Rolling` `15.62%` `<= 25%` chance floor + SD overlap vs `Online`, `4` Low `L-a..L-d`) -> `VPS-W16-FIX-TEMPORAL-WIKI-STRONG-T0` & fresh-seed frontier `VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`.
2. **`VPS-AUDIT-CLAUDE-16NIGHT-LWF`:** **`APPROVED WITH RESERVATIONS`** on `4bab69a` (freeze `2bfe831`, `197 passed in 786.07s` VPS CPU, `960` rows & CIs exact vs JSONL, `0` leakage, `0` Crit/High, `2` Med `M1` unexplained `41/800` baseline nondeterminism & `M2` `n=5` no detectable diff vs `Online`, `6` Low `L1–L6`) -> `VPS-W16-FIX-16NIGHT-LWF` & 10-seed frontier `VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER`.

### C. Completed MacBook Air Metal Sprint -> Cross-Family Audit & Wave 16 `dim=512` Launched
1. **`MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT`:** Pushed `30b17621a74cdec4582f320bd2334998e176e7a0` (freeze `7519f311596b26886b115bdb295c2b79cf201f08`, `254 passed in 89.94s (0:01:29)` on `Device(gpu, 0)`): `4L` `dim=256` 8-night N8 updated (`tmt0 67.5%`, `tmt1 78.8%`, `gdn 73.8%`, `cms 68.8%`; `1:1 replay` higher unchanged) + multi-slot exact-key-table router (`Single 60.0/31.2%`, `K=2 62.5/38.8%`, `K=4 65.0/53.8%`, `0.0` detach/off-key diff `30/30`; `44, 55` overlap & competing benchmark in `824/831` + `87/87` samples) -> `R-AUDIT-CLAUDE-MLX-DIM256-8NIGHT` & Wave 16 fuzzy/dim=512 sprint `MAC-W16-CODEX-MLX-DIM512-SCALE`.

## 4. Staged PR Drafts (`54` total in `swarm/pr-drafts/`)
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
*(Drafts `01`–`43` remain listed in Wake #22 / `swarm/pr-drafts/`.)*

## 5. Active 14-Thread Cluster Roster (Wake #24: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-W16-FIX-MLX-DIM256: Remediate Claude M1-M3 & L1-L6 on feat/mlx-metal-dim256-cl-matrix](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:af9a0310-8ac0-4062-a843-1023d5a3acf3)
2. [R-W16-CODEX-TITANS-ERASE-ABLATION: Unchanged-Repeat Stress & Active Beta>0 vs Mask-Only Titans Sleep Ablation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:af253135-3c23-43e4-9a97-f15f37009078)
3. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
4. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
5. [R-AUDIT-CLAUDE-MLX-DIM256-8NIGHT: Cross-Family Audit of Metal dim=256 8-Night & Multi-Slot Router 30b1762](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:2cde48e7-a92e-4589-ad08-78471dc7b9dd)
6. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)

### VPS (`6/6` slots)
1. [VPS-W16-FIX-DISTRACTION-BPE: Docs & Audit-Script Remediation Preserving Freeze 2fbb764](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:51699c60-96e6-430d-8f5c-83d06a8c60ac)
2. [VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS: Arbitrary-Position Entity Self-Localization with Context-Matched DF & Strong N4 Accuracy](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:610eeb88-ae92-4c73-91f6-326ec6e9f4e7)
3. [VPS-W16-FIX-TEMPORAL-WIKI-STRONG-T0: Docs-Only Remediation of Claude M-a/M-b & L-a..L-d Preserving Freeze 4af70c4](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d31d6332-48e6-46ce-81f0-6e9cc139ee24)
4. [VPS-W16-FIX-16NIGHT-LWF: Docs-Only Remediation of Claude M1/M2 & L1-L6 Preserving Freeze 2bfe831](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4b6c4a44-086c-4b2b-8f86-87915e6ae4be)
5. [VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS: Low-Peak TemporalWiki Breaking the 25% Unchanged Floor on Fresh Seeds (99..143)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d59db392-09c3-4ce9-b3a0-a8a2bd0b0b94)
6. [VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER: Pin Seed-88 Nondeterminism & 10-Seed High-Power 16-Night Selective LwF Evaluation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:bd1babbf-e9f4-4ef1-8982-32aa1b643931)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W16-CODEX-MLX-DIM512-SCALE: Apple Silicon Metal dim=512 (3.5M) Scaling Curve & Fuzzy Learned Multi-Slot Router](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:f98624e9-963e-4227-8268-0689d323ad74) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #25 Priorities
1. Harvest completed docs remediations (`VPS-W16-FIX-DISTRACTION-BPE`, `VPS-W16-FIX-TEMPORAL-WIKI-STRONG-T0`, `VPS-W16-FIX-16NIGHT-LWF`, `R-W16-FIX-MLX-DIM256`) -> dispatch quick final Claude re-audits (`#55`–`#58`) + harvest `R-AUDIT-CLAUDE-MLX-DIM256-8NIGHT`.
2. Harvest finished Wave 16 frontier sprints (`VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS`, `R-W16-CODEX-TITANS-ERASE-ABLATION`, `R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`, `R-W16-CODEX-UNIFIED-PAPER-BENCH`, `VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`, `VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER`, `MAC-W13-CODEX-MLX-TITANS-METAL`, `MAC-W16-CODEX-MLX-DIM512-SCALE`) -> dispatch mandatory non-author cross-family audits.
3. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
